"""Hunt for 65%% win rate — DeepSeek Chat trades, Reasoner tunes indicators.

Flow:
  1. Take 10 assets from IQ Option
  2. Trade 50 × 1-min using DeepSeek Chat alone
  3. Drop assets < 40% WR, rotate in fresh
  4. Send results to reasoner → get new indicator config
  5. Apply + repeat until 6/10 at 65%+
"""

import asyncio
import csv
import json
import logging
import re
import signal
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import google.genai as genai

# Suppress Google SDK noisy logging
logging.getLogger("google_genai.models").setLevel(logging.WARNING)
import pandas as pd
import pandas_ta as ta  # pylint: disable=unused-import
from openai import AsyncOpenAI

from binary_trader.config import config
from binary_trader.iq_trader import IQTrader
from binary_trader.prompt_builder import build_trading_prompt

log = logging.getLogger(__name__)

TRADES_ROUND = 50
TARGET_WR = 0.65
DROP_WR = 0.40
TARGET_ASSETS = 6

DEFAULT_IND = {
    "rsi": 14,
    "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
    "bb_length": 20, "bb_std": 2,
    "atr": 14,
}

@dataclass
class Stats:
    name: str
    trades: int = 0
    wins: int = 0
    pnl: float = 0.0

    @property
    def wr(self) -> float:
        return self.wins / self.trades if self.trades > 0 else 0.0


class HuntBot:
    def __init__(self) -> None:
        self.iq = IQTrader()
        self.ds = AsyncOpenAI(api_key=config.deepseek.api_key, base_url="https://api.deepseek.com")
        self.gemini = genai.Client(api_key=config.deepseek.google_api_key)
        self.gemini_models = ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-2.0-flash"]
        self._gemini_idx = 0
        self.running = True
        self.inds = dict(DEFAULT_IND)
        self.assets: dict[str, Stats] = {}
        self._pool: list[str] = []
        self._round = 0
        self._notes: list[str] = []

    async def run(self) -> None:
        log.info("Hunt — DS Chat trades, Gemini Pool consensus, target 65%% on 6/10")

        if not await self.iq.connect(config.iqoption.email, config.iqoption.password):
            return log.error("Connect failed")
        await self.iq.switch_to_practice()
        self.iq.allow_trading = True

        bal = await self.iq.get_balance()
        log.info("Balance: $%.2f", bal)

        live = await self.iq.get_available_assets()
        ootc = [a for a in live if a.endswith("-OTC")] if live else config.assets.fallback_pairs
        log.info("Available OTC assets (%d total): %s", len(ootc), ootc[:15])
        initial, self._pool = ootc[:10], ootc[10:]
        for name in initial:
            self.assets[name] = Stats(name=name)
        log.info("Initial 10 assets: %s", list(self.assets.keys()))
        log.info("%d assets, pool=%d", len(self.assets), len(self._pool))

        for s in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(
                s, lambda: asyncio.create_task(self._shutdown()))

        await self._hunt()

    async def _hunt(self) -> None:
        while self.running:
            self._round += 1
            log.info("══ ROUND %d — %s ══", self._round, json.dumps(self.inds))

            tasks = [self._trade_asset(name) for name in list(self.assets)]
            await asyncio.gather(*tasks)

            self._log_scores()
            above = sum(1 for a in self.assets.values() if a.wr >= TARGET_WR)
            log.info("Round %d — %d/%d at ≥65%%", self._round, above, len(self.assets))

            if above >= TARGET_ASSETS:
                log.info("★★★ TARGET ★★★")
                self._write_notes()
                await self._finalize()
                return

            drops = [n for n, a in self.assets.items() if a.trades > 0 and a.wr < DROP_WR]
            for name in drops:
                a = self.assets.pop(name)
                self._add_note(f"DROP {name}: {a.trades}t {a.wins}w {a.wr*100:.1f}%")
                log.info("✗ DROP %s (%.1f%%)", name, a.wr * 100)
                if self._pool:
                    new = self._pool.pop(0)
                    self.assets[new] = Stats(name=new)
                    log.info("  ↳ +%s", new)

            await self._reasoner_tune()
            self._write_notes()

    # ------------------------------------------------------------------
    async def _trade_asset(self, name: str) -> None:
        if name not in self.assets:
            return
        s = self.assets[name]
        iteration = 0
        max_iterations = TRADES_ROUND * 5
        while s.trades < TRADES_ROUND and iteration < max_iterations and self.running:
            iteration += 1
            df = await self.iq.fetch_candles(name, config.assets.timeframe, config.features.lookback_candles)
            if df is None or len(df) < 20:
                continue

            df = self._apply(df.copy())
            prompt = self._prompt(df, name)
            sig = await self._ensemble(prompt)
            if s.trades == 0:
                log.info("%s ROUND %d — first signal: %s", name, self._round, sig)
            if sig not in ("CALL", "PUT"):
                continue

            log.info("%s — trading %s (trade %d of %d)", name, sig, s.trades + 1, TRADES_ROUND)
            oid = await self.iq.place_trade(1.0, name, sig, 1)
            if oid is None:
                log.warning("%s — place_trade returned None for %s", name, sig)
                continue

            pnl, won = await self._wait(oid, 1)
            s.trades += 1
            s.pnl += float(pnl)
            if won:
                s.wins += 1

            log.info("%s  %s  %s  pnl=$%+.2f  wr=%.1f%%", "WIN " if won else "LOSS", name, sig, pnl, s.wr * 100)
            self._csv(name, sig, oid, pnl, won, s)

    def _apply(self, df: pd.DataFrame) -> pd.DataFrame:
        ind = self.inds
        df.ta.rsi(length=ind["rsi"], append=True)
        df.ta.macd(fast=ind["macd_fast"], slow=ind["macd_slow"], signal=ind["macd_signal"], append=True)
        df.ta.bbands(length=ind["bb_length"], std=ind["bb_std"], append=True)
        df.ta.atr(length=ind["atr"], append=True)
        return df

    def _prompt(self, df: pd.DataFrame, asset: str) -> str:
        last = df.iloc[-1]
        ind = self.inds
        decimals = 5

        closes = [f"{v:.{decimals}f}" for v in df["close"].tail(10)]
        price_now = f"{last['close']:.{decimals}f}"

        def _col(prefix: str) -> float | None:
            for c in df.columns:
                if c.startswith(prefix):
                    return last[c]
            return None

        rsi = _col("RSI")
        macd_line = _col("MACD_")
        macd_sig_cols = [c for c in df.columns if c.startswith("MACDs_")]
        macd_hist_cols = [c for c in df.columns if c.startswith("MACDh_")]
        macd_s = last[macd_sig_cols[0]] if macd_sig_cols else None
        macd_h = last[macd_hist_cols[0]] if macd_hist_cols else None
        bb_u = _col("BBU_")
        bb_m = _col("BBM_")
        bb_l = _col("BBL_")
        atr = _col("ATR")

        # BB position note
        if bb_u is not None and bb_l is not None and last["close"] >= bb_u:
            bb_note = "above upper band (overbought)"
        elif bb_l is not None and last["close"] <= bb_l:
            bb_note = "below lower band (oversold)"
        elif bb_m is not None and last["close"] > bb_m:
            bb_note = "between middle and upper band"
        elif bb_m is not None:
            bb_note = "between lower and middle band"
        else:
            bb_note = "N/A"

        # Volume ratio
        vol_avg = df["volume"].tail(14).mean()
        vol_ratio = f"{last['volume'] / vol_avg:.2f}x" if vol_avg > 0 else "0.00x"

        return (
            f"You are a disciplined binary options strategist for a 1-minute expiry.\n"
            f"Given the data, output exactly one word: CALL, PUT, or PASS.\n\n"
            f"Asset: {asset}\n"
            f"Current price: {price_now}\n\n"
            f"Last 10 closing prices (1m candles):\n{', '.join(closes)}\n\n"
            f"Indicators (pre-calculated):\n"
            f"- RSI({ind['rsi']}): {rsi:.1f}\n"
            if rsi is not None else f"- RSI({ind['rsi']}): N/A\n"
            f"- MACD({ind['macd_fast']},{ind['macd_slow']},{ind['macd_signal']}): "
            f"Line {macd_line:.5f}, Signal {macd_s:.5f}, Histogram {macd_h:.5f}\n"
            if macd_line is not None else ""
            f"- Bollinger Bands({ind['bb_length']},{ind['bb_std']}): "
            f"Upper {bb_u:.5f}, Middle {bb_m:.5f}, Lower {bb_l:.5f} "
            f"(price is {bb_note})\n"
            if bb_u is not None else ""
            f"- ATR({ind['atr']}): {atr:.5f}\n"
            if atr is not None else ""
            f"- Volume vs 14-period avg: {vol_ratio}\n\n"
            f"Signal (CALL/PUT/PASS):"
        )

    async def _ensemble(self, prompt: str) -> str:
        """DeepSeek Chat + Gemini 2.5 Flash — both must agree."""

        async def _chat():
            try:
                r = await self.ds.chat.completions.create(
                    model="deepseek-chat", messages=[{"role": "user", "content": prompt}],
                    temperature=0.0, max_tokens=64,
                )
                txt = (r.choices[0].message.content or "").strip().upper()
                for w in ("CALL", "PUT", "PASS"):
                    if w in txt:
                        return w
                return "PASS"
            except Exception:
                return "PASS"

        async def _gem():
            try:
                model = self.gemini_models[self._gemini_idx % len(self.gemini_models)]
                self._gemini_idx += 1
                r = await self.gemini.aio.models.generate_content(
                    model=model, contents=prompt,
                )
                txt = (r.text or "").strip().upper()
                for w in ("CALL", "PUT", "PASS"):
                    if w in txt:
                        return w
                return "PASS"
            except Exception:
                return "PASS"

        chat, gem = await asyncio.gather(_chat(), _gem())
        if chat == gem and chat in ("CALL", "PUT"):
            return chat
        if chat != gem and chat not in ("PASS",) and gem not in ("PASS",):
            log.info("DISAGREE — DS=%s Gem=%s", chat, gem)
        return "PASS"

    async def _wait(self, order_id: int, exp: int) -> tuple[float, bool]:
        try:
            r = await asyncio.wait_for(self.iq.client.check_order(order_id, expiration=exp), timeout=(exp + 3) * 60)
            if r and r[0]:
                p = float(r[2])
                return p, p > 0
        except Exception:
            pass
        return 0.0, False

    # ------------------------------------------------------------------
    async def _reasoner_tune(self) -> None:
        summary = "\n".join(
            f"{n:<20s} t={a.trades:>3d} w={a.wins:>3d} wr={a.wr*100:4.1f}% pnl=${a.pnl:+5.2f}"
            for n, a in sorted(self.assets.items())
        )
        prompt = (
            f"Round {self._round} results (10 assets, 50 × 1-min trades):\n\n{summary}\n\n"
            f"Current indicators: {json.dumps(self.inds)}\n\n"
            "Goal: 6/10 at 65%+ win rate. Suggest new parameter values.\n"
            "Reply in valid JSON with these keys only:\n"
            '{"rsi":<int>,"macd_fast":<int>,"macd_slow":<int>,"macd_signal":<int>,'
            '"bb_length":<int>,"bb_std":<float>,"atr":<int>,"reason":"<1 sentence>"}'
        )
        try:
            r = await asyncio.wait_for(self.gemini.aio.models.generate_content(
                model="gemini-2.5-flash", contents=prompt,
            ), timeout=30)
            content = r.text or ""
            log.info("══ TUNER (Gemini 2.5 Flash) ══\n%s", content.strip()[:600])
            self._add_note(f"Round {self._round}:\n{content.strip()[:600]}")

            m = re.search(r"\{.*?\}", content, re.DOTALL)
            if m:
                new = json.loads(m.group())
                valid = set(DEFAULT_IND) | {"reason"} | {"note"}
                for k in list(new):
                    if k not in valid and not k.startswith("_"):
                        del new[k]
                changed = {k: v for k, v in new.items() if k in self.inds and self.inds.get(k) != v}
                if changed:
                    self.inds.update(changed)
                    log.info("Applied: %s", json.dumps(changed))
        except Exception:
            log.exception("Tuner failed")

    # ------------------------------------------------------------------
    def _log_scores(self) -> None:
        for line in f"\n{json.dumps({n: {'t': a.trades, 'w': a.wins, 'wr': f'{a.wr*100:.1f}%', 'pnl': f'{a.pnl:+.2f}'} for n, a in sorted(self.assets.items())}, indent=2)}".split("\n"):
            log.info("  %s", line)

    def _add_note(self, text: str) -> None:
        self._notes.append(f"[{datetime.now(timezone.utc).isoformat()}] {text}")

    def _write_notes(self) -> None:
        with open("hunt_notes.csv", "w", encoding="utf-8") as f:
            f.write("\n---\n".join(self._notes))

    def _csv(self, name, sig, oid, pnl, won, stats):
        p = Path("hunt_trades.csv")
        e = p.exists()
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not e:
                w.writerow(["timestamp", "round", "asset", "signal", "order_id", "pnl", "win", "wr", "indicators"])
            w.writerow([datetime.now(timezone.utc).isoformat(), self._round, name, sig, str(oid), f"{pnl:.2f}", "1" if won else "0", f"{stats.wr:.4f}", json.dumps(self.inds)])

    async def _shutdown(self) -> None:
        self.running = False
        if self.iq.client:
            await self.iq.client.close()
        try:
            await self.ds.close()
        except Exception:
            pass
        try:
            await self.gemini.aio.close()
        except Exception:
            pass

    async def _finalize(self) -> None:
        bal = await self.iq.get_balance()
        log.info("FINAL — $%.2f", bal or 0)


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    if a.dry_run:
        log.info("DRY RUN")
        return
    bot = HuntBot()
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        log.info("Interrupted")

if __name__ == "__main__":
    main()
