"""Per-asset evaluation bot — 50 cycles per OTC asset, ensemble trading, CSV log.

Fetches all OTC assets from IQ Option, iterates each one sequentially for
50 evaluation cycles.  Each cycle:
1. Fetches 1-min candles → computes indicators → builds prompt
2. Sends to DeepSeek Chat AND Gemini 2.5 Flash in parallel
3. If both agree CALL/PUT → places $1 trade → waits for result
4. If PASS or disagree → records pass, moves on
5. Logs everything to eval_trades.csv (signals, indicator values, results)
"""

import asyncio
import csv
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pandas_ta as ta  # noqa: F401  # registers .ta accessor

from binary_trader.config import config
from binary_trader.deepseek_api import DeepSeekTrader
from binary_trader.iq_trader import IQTrader
from binary_trader.prompt_builder import build_trading_prompt

warnings.filterwarnings("ignore")

log = logging.getLogger("eval_bot")

CYCLES_PER_ASSET = 30
CSV_FILE = "PR03-{ts}-pass{run}.csv"
CSV_COLUMNS = [
    "timestamp",
    "run_id",
    "asset",
    "cycle",
    "ds_signal",
    "gm_signal",
    "agreed",
    "traded",
    "order_id",
    "win",
    "pnl",
    "balance",
    "price",
    "rsi",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "bb_upper",
    "bb_middle",
    "bb_lower",
    "atr",
    "stoch_k",
    "stoch_d",
    "cci",
    "mfi",
    "adx",
    "dmp",
    "dmn",
    "last_closes",
    "volume_ratio",
    "prompt",
    "ds_raw",
    "gm_raw",
]


def _extract_signal(text: str) -> str:
    upper = text.strip().upper()
    for w in ("CALL", "PUT", "PASS"):
        if w in upper:
            return w
    return "PASS"


def _indicator_values(df: pd.DataFrame) -> dict:
    """Extract current indicator values from a DataFrame with applied indicators."""
    row = df.iloc[-1]

    rsi_col = next((c for c in df.columns if c.startswith("RSI")), None)
    macd_l = next((c for c in df.columns if "MACD_" in c and not c.startswith(("MACDs_", "MACDh_"))), None)
    macd_s = next((c for c in df.columns if c.startswith("MACDs_")), None)
    macd_h = next((c for c in df.columns if c.startswith("MACDh_")), None)
    bb_u = next((c for c in df.columns if c.startswith("BBU_")), None)
    bb_m = next((c for c in df.columns if c.startswith("BBM_")), None)
    bb_l = next((c for c in df.columns if c.startswith("BBL_")), None)
    atr_c = next((c for c in df.columns if c.startswith("ATR")), None)
    stoch_k_col = next((c for c in df.columns if c.startswith("STOCHk_")), None)
    stoch_d_col = next((c for c in df.columns if c.startswith("STOCHd_")), None)
    cci_c = next((c for c in df.columns if c.startswith("CCI_")), None)
    mfi_c = next((c for c in df.columns if c.startswith("MFI_")), None)
    adx_c = next((c for c in df.columns if c.startswith("ADX_")), None)
    dip_c = next((c for c in df.columns if c.startswith("DMP_")), None)
    dim_c = next((c for c in df.columns if c.startswith("DMN_")), None)

    vol = df["volume"].tail(14).mean()
    vratio = row["volume"] / vol if vol > 0 else 0

    closes = df["close"].tail(5).tolist()
    closes_str = ",".join(f"{v:.5f}" for v in closes)

    return {
        "rsi": round(float(row[rsi_col]), 1) if rsi_col else "",
        "macd_line": round(float(row[macd_l]), 8) if macd_l else "",
        "macd_signal": round(float(row[macd_s]), 8) if macd_s else "",
        "macd_histogram": round(float(row[macd_h]), 8) if macd_h else "",
        "bb_upper": round(float(row[bb_u]), 8) if bb_u else "",
        "bb_middle": round(float(row[bb_m]), 8) if bb_m else "",
        "bb_lower": round(float(row[bb_l]), 8) if bb_l else "",
        "atr": round(float(row[atr_c]), 8) if atr_c else "",
        "stoch_k": round(float(row[stoch_k_col]), 1) if stoch_k_col else "",
        "stoch_d": round(float(row[stoch_d_col]), 1) if stoch_d_col else "",
        "cci": round(float(row[cci_c]), 1) if cci_c else "",
        "mfi": round(float(row[mfi_c]), 1) if mfi_c else "",
        "adx": round(float(row[adx_c]), 1) if adx_c else "",
        "dmp": round(float(row[dip_c]), 1) if dip_c else "",
        "dmn": round(float(row[dim_c]), 1) if dim_c else "",
        "last_closes": closes_str,
        "volume_ratio": round(vratio, 2),
    }


def _rule_check(indicators: dict, signal: str) -> bool:
    """Verify signal against Reasoner-optimized indicator thresholds."""
    try:
        rsi = float(indicators.get("rsi", 50))
        stoch_k = float(indicators.get("stoch_k", 50))
        adx = float(indicators.get("adx", 0))
        dmp = float(indicators.get("dmp", 0))
        dmn = float(indicators.get("dmn", 0))
    except (ValueError, TypeError):
        return False
    if signal == "CALL":
        return rsi < 42 and stoch_k < 35 and dmn > dmp and adx > 18
    if signal == "PUT":
        return rsi > 58 and stoch_k > 65 and dmp > dmn and adx > 18
    return False


class EvalBot:
    """Evaluates every OTC asset one by one — 50 cycles, $1 trades on agreement."""

    def __init__(self, dry_run: bool = False, no_gemini: bool = False) -> None:
        self.dry_run = dry_run
        self.no_gemini = no_gemini
        self.iq = IQTrader()
        self.deepseek = DeepSeekTrader(
            api_key=config.deepseek.api_key,
            chat_model=config.deepseek.chat_model,
            google_api_key="" if no_gemini else config.deepseek.google_api_key,
            gemini_model=config.deepseek.gemini_model,
        )
        self.running = True
        self._csv_file = Path(CSV_FILE)
        self._csv_handle = None
        self._csv_writer: csv.DictWriter | None = None
        self._csv_lock = asyncio.Lock()
        self._trade_sem = asyncio.Semaphore(5)  # max 5 concurrent trades across assets

    async def _safe_balance(self) -> float | None:
        try:
            return await self.iq.get_balance()
        except Exception:
            return None

    def _cycles_done(self, asset: str) -> int:
        if not self._csv_file.exists():
            return 0
        try:
            df = pd.read_csv(self._csv_file)
            if "asset" not in df.columns:
                return 0
            return int(df[df["asset"] == asset].shape[0])
        except Exception:
            return 0

    def _csv_path_for_run(self, run_num: int) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        return Path(CSV_FILE.replace("{ts}", ts).replace("{run}", str(run_num)))

    async def run(self) -> None:
        run_number = 0
        while self.running:
            run_number += 1
            self._csv_file = self._csv_path_for_run(run_number)
            self._init_csv()
            run_id = f"run_{run_number}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            self._run_id = run_id
            log.info("╔══════════════════════════════════════════════════╗")
            log.info("║  EVAL BOT — %s", run_id)
            log.info("║  %d cycles/asset | $1 trades | Reasoner-optimized", CYCLES_PER_ASSET)
            log.info("║  Dry run: %-37s ║", str(self.dry_run))
            log.info("╚══════════════════════════════════════════════════╝")

            if not await self.iq.connect(config.iqoption.email, config.iqoption.password):
                log.error("❌ IQ Option connection failed — retrying in 10s")
                await asyncio.sleep(10)
                continue
            await self.iq.switch_to_practice()

            if not self.dry_run:
                self.iq.allow_trading = True

            balance = await self._safe_balance()
            log.info("💰 Balance: $%.2f", balance or 0)

            live = await self.iq.get_available_assets()
            assets = [a for a in live if a.endswith("-OTC")] if live else config.assets.fallback_pairs
            total = len(assets)

            log.info("📊 %d OTC assets loaded", total)
            print(f"\n{'='*70}")
            print(f"  {run_id} — {total} assets × {CYCLES_PER_ASSET} cycles")
            print(f"  CSV: {self._csv_file}")
            print(f"{'='*70}\n")

            batch_size = 10
            for batch_start in range(0, total, batch_size):
                batch = assets[batch_start:batch_start + batch_size]
                batch_num = batch_start // batch_size + 1
                total_batches = (total + batch_size - 1) // batch_size

                print(f"\n{'='*70}")
                print(f"  BATCH {batch_num}/{total_batches} — {len(batch)} assets")
                print(f"  {', '.join(batch)}")
                print(f"{'='*70}")

                tasks = []
                for i, asset in enumerate(batch):
                    if not self.running:
                        break
                    global_idx = batch_start + i
                    done = self._cycles_done(asset)
                    if done >= CYCLES_PER_ASSET:
                        print(f"  [{global_idx+1:3d}/{total}] {asset} — already done ({done} cycles)")
                        continue
                    tasks.append(asyncio.create_task(
                        self._eval_asset(asset, global_idx, total, start_cycle=done + 1)
                    ))

                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            if self._csv_handle:
                self._csv_handle.close()
                self._csv_handle = None
            log.info("Run %s complete — restarting", run_id)
            await asyncio.sleep(5)

        await self._close_iq()

    # ------------------------------------------------------------------
    async def _eval_asset(self, asset: str, idx: int, total: int, start_cycle: int = 1) -> None:
        asset_header = f"  [{idx+1:3d}/{total}] {asset}"
        if start_cycle > 1:
            asset_header += f" (resuming from cycle {start_cycle})"
        print(f"\n{'─'*70}")
        print(f"{asset_header}")
        print(f"{'─'*70}")

        trades = 0
        wins = 0
        passes = 0
        pnl_total = 0.0

        for cycle in range(start_cycle, CYCLES_PER_ASSET + 1):
            if not self.running:
                break

            now_str = datetime.now(timezone.utc).strftime("%H:%M:%S")

            df = await self.iq.fetch_candles(asset, 1, config.features.lookback_candles)
            if df is None or len(df) < 20:
                print(f"  [{now_str}] ⚠ CYCLE {cycle:2d} — no data, skip")
                continue

            try:
                prompt = build_trading_prompt(df, asset, interval_min=1, last_n_closes=10)
            except ValueError:
                print(f"  [{now_str}] ⚠ CYCLE {cycle:2d} — prompt error, skip")
                continue

            ind_df = df.copy()
            ind_df.ta.rsi(length=7, append=True)
            ind_df.ta.macd(fast=5, slow=13, signal=5, append=True)
            ind_df.ta.bbands(length=20, std=2, append=True)
            ind_df.ta.atr(length=14, append=True)
            ind_df.ta.stoch(k=5, d=3, smooth_k=3, append=True)
            ind_df.ta.cci(length=20, append=True)
            ind_df.ta.mfi(length=14, append=True)
            ind_df.ta.adx(length=14, append=True)
            ind = _indicator_values(ind_df)

            if self.no_gemini:
                raw = await self.deepseek.get_signal(prompt, use_gemini=False, timeout=15)
                ds_sig = _extract_signal(raw)
                gm_sig = "PASS"
                agreed = ds_sig in ("CALL", "PUT")
                ds_raw = raw
                gm_raw = "GEMINI_DISABLED"
                decision = ds_sig if agreed else "PASS"
            else:
                decision, ds_raw, gm_raw = await self.deepseek.ensemble_signal(prompt)
                ds_sig = _extract_signal(ds_raw)
                gm_sig = _extract_signal(gm_raw)
                agreed = ds_sig == gm_sig and ds_sig in ("CALL", "PUT")
            price_now = float(df.iloc[-1]["close"])

            if agreed and not _rule_check(ind, ds_sig):
                log.info("RULE REJECT — %s %s (rsi=%s sk=%s dmp=%s dmn=%s adx=%s)",
                         asset, ds_sig,
                         ind.get("rsi"), ind.get("stoch_k"),
                         ind.get("dmp"), ind.get("dmn"), ind.get("adx"))
                print(f"  [{now_str}] #{cycle:2d}  RULE REJECT  DS={ds_sig:<4s} GM={gm_sig:<4s}")
                agreed = False

            if not agreed:
                passes += 1
                total_pass = passes + (trades - wins)  # rough: passes + losses
                print(
                    f"  [{now_str}] #{cycle:2d}  PASS  "
                    f"DS={ds_sig:<4s} GM={gm_sig:<4s}  "
                    f"│ {asset}  ${price_now:.5f}  "
                    f"│ {trades}t/{wins}w  ≈{pnl_total:+.2f}"
                )
                await self._csv_row(
                    asset=asset, cycle=cycle,
                    ds_sig=ds_sig, gm_sig=gm_sig, agreed=False,
                    traded=False, order_id="", win=None, pnl=0.0,
                    balance=await self._safe_balance(),
                    price=price_now, indicators=ind,
                    ds_raw=ds_raw, gm_raw=gm_raw, prompt=prompt,
                )
                continue

            sys.stdout.write(
                f"  [{now_str}] #{cycle:2d}  {ds_sig:<4s} ──▶ trading... "
            )
            sys.stdout.flush()

            order_id = None
            pnl = 0.0
            won = None

            if self.dry_run:
                print(f"[DRY] would trade {ds_sig} $1")
                trades += 1
                # Simulate random result for testing
                import random
                won = random.random() < 0.55
                pnl = 0.80 if won else -1.0
                pnl_total += pnl
                if won:
                    wins += 1
            else:
                try:
                    async with self._trade_sem:
                        order_id = await self.iq.place_trade(1.0, asset, ds_sig, 1)
                except Exception as exc:
                    print(f"place_trade error: {exc}")
                    order_id = None

                if order_id is None:
                    print(f"REJECTED")
                    passes += 1
                    await self._csv_row(
                        asset=asset, cycle=cycle,
                        ds_sig=ds_sig, gm_sig=gm_sig, agreed=True,
                        traded=False, order_id="", win=None, pnl=0.0,
                        balance=await self._safe_balance(),
                        price=price_now, indicators=ind,
                        ds_raw=ds_raw, gm_raw=gm_raw,
                    )
                    continue

                print(f"order={order_id} waiting...")
                sys.stdout.flush()
                trades += 1
                try:
                    pnl, won = await self._wait_result(order_id, 1)
                except Exception:
                    pnl, won = 0.0, False
                pnl_total += pnl
                if won:
                    wins += 1
                result = "WIN" if won else "LOSS"
                print(f" {result} pnl=${pnl:+.2f}")
                await asyncio.sleep(1.5)  # pause between trades

            wr = f"{wins/trades*100:.0f}%" if trades > 0 else "n/a"
            try:
                bal = await self._safe_balance()
            except Exception:
                bal = None

            await self._csv_row(
                asset=asset, cycle=cycle,
                ds_sig=ds_sig, gm_sig=gm_sig, agreed=True,
                traded=True, order_id=str(order_id or "dry"),
                win=won, pnl=pnl,
                balance=bal,
                price=price_now, indicators=ind,
                ds_raw=ds_raw, gm_raw=gm_raw, prompt=prompt,
            )

        # Asset summary
        wr_str = f"{wins/trades*100:.1f}%" if trades > 0 else "n/a"
        print(f"  ──────────────────────────────────────────────────")
        print(f"  ✅ {asset} done — {trades} trades, {wins} wins ({wr_str}), "
              f"{passes} passes, P&L=${pnl_total:+.2f}")

    # ------------------------------------------------------------------
    async def _wait_result(self, order_id: int, exp_min: int):
        timeout_s = (exp_min + 3) * 60
        try:
            result = await asyncio.wait_for(
                self.iq.client.check_order(order_id, expiration=exp_min),
                timeout=timeout_s,
            )
            if result and result[0]:
                pnl = float(result[2])
                return pnl, pnl > 0
        except asyncio.TimeoutError:
            log.warning("Timeout on order %s", order_id)
        except Exception:
            log.exception("Check order %s failed", order_id)
        return 0.0, False

    # ------------------------------------------------------------------
    def _init_csv(self) -> None:
        exists = self._csv_file.exists()
        self._csv_handle = open(self._csv_file, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_handle, fieldnames=CSV_COLUMNS)
        if not exists:
            self._csv_writer.writeheader()
            self._csv_handle.flush()

    async def _csv_row(
        self,
        asset, cycle, ds_sig, gm_sig, agreed, traded,
        order_id, win, pnl, balance, price, indicators,
        ds_raw, gm_raw, prompt="",
    ):
        if self._csv_writer is None:
            return
        async with self._csv_lock:
            self._csv_writer.writerow({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "run_id": getattr(self, '_run_id', ''),
                "asset": asset,
                "cycle": str(cycle),
                "ds_signal": ds_sig,
                "gm_signal": gm_sig,
                "agreed": str(agreed),
                "traded": str(traded),
                "order_id": str(order_id),
                "win": "1" if win else "0",
                "pnl": f"{pnl:+.2f}",
                "balance": f"{balance:.2f}" if balance else "",
                "price": f"{price:.5f}" if price else "",
                "rsi": str(indicators.get("rsi", "")),
                "macd_line": str(indicators.get("macd_line", "")),
                "macd_signal": str(indicators.get("macd_signal", "")),
                "macd_histogram": str(indicators.get("macd_histogram", "")),
                "bb_upper": str(indicators.get("bb_upper", "")),
                "bb_middle": str(indicators.get("bb_middle", "")),
                "bb_lower": str(indicators.get("bb_lower", "")),
                "atr": str(indicators.get("atr", "")),
                "stoch_k": str(indicators.get("stoch_k", "")),
                "stoch_d": str(indicators.get("stoch_d", "")),
                "cci": str(indicators.get("cci", "")),
                "mfi": str(indicators.get("mfi", "")),
                "adx": str(indicators.get("adx", "")),
                "dmp": str(indicators.get("dmp", "")),
                "dmn": str(indicators.get("dmn", "")),
                "last_closes": str(indicators.get("last_closes", "")),
                "volume_ratio": str(indicators.get("volume_ratio", "")),
                "prompt": (prompt or "").replace("\n", "\\n"),
                "ds_raw": (ds_raw or "").replace("\n", "\\n"),
                "gm_raw": (gm_raw or "").replace("\n", "\\n"),
            })
            self._csv_handle.flush()

    # ------------------------------------------------------------------
    async def _close_iq(self) -> None:
        if self.iq.client:
            await self.iq.client.close()


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main() -> None:
    global CYCLES_PER_ASSET

    import argparse

    parser = argparse.ArgumentParser(description="Per-asset evaluation bot")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run without placing real trades")
    parser.add_argument("--no-gemini", action="store_true",
                        help="Use DeepSeek Chat only (skip Gemini)")
    parser.add_argument("--cycles", type=int, default=CYCLES_PER_ASSET,
                        help=f"Cycles per asset (default: {CYCLES_PER_ASSET})")
    args = parser.parse_args()

    CYCLES_PER_ASSET = args.cycles

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    bot = EvalBot(dry_run=args.dry_run, no_gemini=args.no_gemini)
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        bot.running = False
        log.info("Interrupted by user")


if __name__ == "__main__":
    main()
