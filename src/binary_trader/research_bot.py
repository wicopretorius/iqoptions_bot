"""Research bot — tests every asset at 1/2/3-min expiry, drops losers, uses reasoner.

Flow per cycle on 10 active assets:
  1. Trade 50× at 1-min expiry
  2. Trade 50× at 2-min expiry  
  3. Trade 50× at 3-min expiry
  4. DeepSeek-reasoner analyses results → suggests drops
  5. Drop assets with overall WR < 60%
  6. Rotate in fresh assets from the pool
  7. Repeat until all 195+ assets tested

Every trade logged to research_trades.csv with expiry, cycle, and result.
Summary per asset saved to research_summary.csv after each 3-phase cycle.
"""

import argparse
import asyncio
import csv
import logging
import signal
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import google.generativeai as genai_g
from openai import AsyncOpenAI

from binary_trader.config import config
from binary_trader.deepseek_api import _extract_signal
from binary_trader.iq_trader import IQTrader
from binary_trader.prompt_builder import build_trading_prompt

log = logging.getLogger(__name__)

TRADE_CSV = "research_trades.csv"
SUMMARY_CSV = "research_summary.csv"
ANALYSIS_CSV = "research_analysis.csv"
CYCLE_TRADES = 50
EXPIRIES = [1, 2, 3]
WIN_THRESHOLD = 0.60


@dataclass
class ExpiryStats:
    expiry_min: int = 1
    trades: int = 0
    wins: int = 0
    pnl: float = 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades if self.trades > 0 else 0.0


@dataclass
class AssetRecord:
    name: str
    stats: dict[int, ExpiryStats] = field(default_factory=dict)
    cycles: int = 0

    @property
    def total_trades(self) -> int:
        return sum(s.trades for s in self.stats.values())

    @property
    def total_wins(self) -> int:
        return sum(s.wins for s in self.stats.values())

    @property
    def total_pnl(self) -> float:
        return sum(s.pnl for s in self.stats.values())

    @property
    def overall_wr(self) -> float:
        t = self.total_trades
        return self.total_wins / t if t > 0 else 0.0

    def best_expiry(self) -> int | None:
        best = None
        best_wr = -1.0
        for e, s in self.stats.items():
            if s.trades > 0 and s.win_rate > best_wr:
                best_wr = s.win_rate
                best = e
        return best


class ResearchBot:
    def __init__(self) -> None:
        self.iq = IQTrader()
        # deepseek-chat client for signals
        self.ds_chat = AsyncOpenAI(
            api_key=config.deepseek.api_key,
            base_url="https://api.deepseek.com",
        )
        # deepseek-reasoner for analysis
        self.ds_reasoner = AsyncOpenAI(
            api_key=config.deepseek.api_key,
            base_url="https://api.deepseek.com",
        )
        # gemini client
        warnings.filterwarnings("ignore", category=FutureWarning, module="google")
        genai_g.configure(api_key=config.deepseek.google_api_key)
        self.gemini = genai_g.GenerativeModel(config.deepseek.gemini_model)

        self.running = True
        self.semaphore = asyncio.Semaphore(config.adaptive.max_concurrency)
        self._pool_lock = asyncio.Lock()
        self._fallback_pool: list[str] = []
        self._assets: dict[str, AssetRecord] = {}
        self._total_cycles = 0

    # ------------------------------------------------------------------
    async def run(self) -> None:
        log.info("Research Bot — 10 assets × 1/2/3min × 50 trades, 60%% threshold")

        if not await self.iq.connect(config.iqoption.email, config.iqoption.password):
            log.error("Connect failed")
            return
        if not await self.iq.switch_to_practice():
            log.error("Practice failed")
            return

        bal = await self.iq.get_balance()
        log.info("Balance: $%.2f", bal)
        self.iq.allow_trading = True

        # Discover assets
        live = await self.iq.get_available_assets()
        ootc = [a for a in live if a.endswith("-OTC")] if live else []
        if not ootc:
            ootc = config.assets.fallback_pairs

        initial, self._fallback_pool = ootc[:10], ootc[10:]
        for name in initial:
            rec = AssetRecord(name=name)
            for e in EXPIRIES:
                rec.stats[e] = ExpiryStats(expiry_min=e)
            self._assets[name] = rec

        log.info("%d initial, %d in pool", len(initial), len(self._fallback_pool))

        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(s, lambda: asyncio.create_task(self.shutdown()))

        await self._research_loop()

    async def _research_loop(self) -> None:
        while self.running and self._assets:
            # One full 3-phase cycle for 10 assets
            await self._run_cycle()

            # Analyse with reasoner
            await self._reasoner_analysis()

            # Drop losers, rotate in fresh
            await self._evaluate_and_rotate()

            if not self._fallback_pool and not self._assets:
                log.info("Pool exhausted — research complete")
                break

        await self._finalize()

    # ------------------------------------------------------------------
    async def _run_cycle(self) -> None:
        self._total_cycles += 1
        log.info("═══ CYCLE %d — 10 assets × 1/2/3min × %d trades ═══",
                 self._total_cycles, CYCLE_TRADES)

        for expiry in EXPIRIES:
            log.info("── Phase: %d-min expiry ──", expiry)
            await self._trade_phase(expiry, CYCLE_TRADES)

        self._write_summary()

    async def _trade_phase(self, expiry_min: int, count: int) -> None:
        tasks = [self._trade_asset(name, expiry_min, count)
                 for name in list(self._assets.keys())]
        await asyncio.gather(*tasks)

    async def _trade_asset(self, name: str, expiry_min: int, count: int) -> None:
        if name not in self._assets:
            return
        stats = self._assets[name].stats[expiry_min]
        for _ in range(count):
            if not self.running:
                return
            async with self.semaphore:
                await self._trade_once(name, expiry_min, stats)
                if not self.running:
                    return

    async def _trade_once(self, name: str, expiry_min: int, stats: ExpiryStats) -> None:
        df = await self.iq.fetch_candles(
            asset=name, interval_min=config.assets.timeframe,
            limit=config.features.lookback_candles,
        )
        if df is None or len(df) < 20:
            return
        try:
            prompt = build_trading_prompt(
                df, name, interval_min=expiry_min, last_n_closes=10,
            )
        except ValueError:
            return

        decision, _, _ = await self._ensemble(prompt)
        if decision not in ("CALL", "PUT"):
            return

        order_id = await self.iq.place_trade(
            amount=1.0, asset=name, direction=decision,
            duration_minutes=expiry_min,
        )
        if order_id is None:
            return

        pnl, won = await self._wait_result(order_id, expiry_min)
        stats.trades += 1
        stats.pnl += pnl
        if won:
            stats.wins += 1

        rec = self._assets[name]
        self._log_trade(name, expiry_min, decision, order_id, pnl, won, rec)
        log.info(
            "%s  %s  %dmin  %s  pnl=$%+.2f  │  %s  wr=%.1f%%",
            "WIN " if won else "LOSS", name, expiry_min, decision, pnl,
            name, rec.overall_wr * 100,
        )

    async def _ensemble(self, prompt: str) -> tuple[str, str, str]:
        async def _chat() -> str:
            try:
                r = await self.ds_chat.chat.completions.create(
                    model=config.deepseek.chat_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0, max_tokens=64,
                )
                return (r.choices[0].message.content or "").strip().upper()
            except Exception:
                return "PASS"

        async def _gemini() -> str:
            try:
                r = await self.gemini.generate_content_async(prompt)
                return (r.text or "").strip().upper()
            except Exception:
                return "PASS"

        chat, gem = await asyncio.gather(_chat(), _gemini())
        cw = _extract_signal(chat)
        gw = _extract_signal(gem)
        decision = cw if cw == gw else "PASS"
        return decision, chat, gem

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
            log.warning("Timeout order %s", order_id)
        except Exception:
            log.exception("Order %s check", order_id)
        return 0.0, False

    # ------------------------------------------------------------------
    async def _reasoner_analysis(self) -> None:
        """Use deepseek-reasoner to analyse current cycle results."""
        summary = self._build_summary_text()
        prompt = f"""You are a quantitative trading analyst. Below are results from a binary options research cycle: 10 assets, each tested at 1-min, 2-min, and 3-min expiries, 50 trades each.

{summary}

Based on these results:
1. Which 3 assets are the strongest and why?
2. Which 3 assets should definitely be dropped (WR < 60%)?
3. Is there a pattern — does a specific expiry tend to perform better?
4. Should the strategy be adjusted (different indicators, entry conditions)?
5. Any other observations?

Be concise, 3-4 sentences per answer."""

        try:
            r = await asyncio.wait_for(
                self.ds_reasoner.chat.completions.create(
                    model="deepseek-reasoner",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=512,
                ),
                timeout=30,
            )
            msg = r.choices[0].message
            content = msg.content or getattr(msg, "reasoning_content", "") or ""
            log.info("══ REASONER ══\n%s", content.strip())

            # Save analysis
            with open(ANALYSIS_CSV, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([datetime.now(timezone.utc).isoformat(), f"cycle_{self._total_cycles}", content.strip()])
        except Exception:
            log.exception("Reasoner analysis failed")

    def _build_summary_text(self) -> str:
        lines = ["Asset               | 1min WR  pnl   | 2min WR  pnl   | 3min WR  pnl   | Overall WR   PnL"]
        lines.append("-" * 85)
        for name, rec in sorted(self._assets.items()):
            s1 = rec.stats[1]
            s2 = rec.stats[2]
            s3 = rec.stats[3]
            lines.append(
                f"{name:<20s} | {s1.win_rate*100:4.0f}% ${s1.pnl:+6.2f} | "
                f"{s2.win_rate*100:4.0f}% ${s2.pnl:+6.2f} | "
                f"{s3.win_rate*100:4.0f}% ${s3.pnl:+6.2f} | "
                f"{rec.overall_wr*100:4.0f}% ${rec.total_pnl:+7.2f}"
            )
        return "\n".join(lines)

    async def _evaluate_and_rotate(self) -> None:
        drops = []
        for name, rec in list(self._assets.items()):
            if rec.total_trades == 0:
                continue
            if rec.overall_wr < WIN_THRESHOLD:
                drops.append(name)

        for name in drops:
            rec = self._assets.pop(name)
            best = rec.best_expiry()
            log.info("✗ DROP %s (wr %.1f%%) best_expiry=%dmin pnl=$%.2f",
                     name, rec.overall_wr * 100, best or 0, rec.total_pnl)

            # Rotate in fresh
            async with self._pool_lock:
                if self._fallback_pool:
                    new = self._fallback_pool.pop(0)
                    new_rec = AssetRecord(name=new)
                    for e in EXPIRIES:
                        new_rec.stats[e] = ExpiryStats(expiry_min=e)
                    self._assets[new] = new_rec
                    log.info("  ↳ rotate in %s (%d pool left)", new, len(self._fallback_pool))
                else:
                    log.info("  ↳ no replacements — pool empty")

        # Also keep summary of dropped
        self._write_summary()

    # ------------------------------------------------------------------
    def _write_summary(self) -> None:
        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["asset", "cycles", "total_trades", "total_wins", "overall_wr",
                        "total_pnl", "best_expiry",
                        "wr_1min", "pnl_1min", "trades_1min",
                        "wr_2min", "pnl_2min", "trades_2min",
                        "wr_3min", "pnl_3min", "trades_3min"])
            for name, rec in sorted(self._assets.items()):
                s1 = rec.stats[1]
                s2 = rec.stats[2]
                s3 = rec.stats[3]
                w.writerow([
                    name, rec.cycles, rec.total_trades, rec.total_wins,
                    f"{rec.overall_wr:.4f}", f"{rec.total_pnl:.2f}", rec.best_expiry() or "",
                    f"{s1.win_rate:.4f}", f"{s1.pnl:.2f}", s1.trades,
                    f"{s2.win_rate:.4f}", f"{s2.pnl:.2f}", s2.trades,
                    f"{s3.win_rate:.4f}", f"{s3.pnl:.2f}", s3.trades,
                ])
        log.info("Summary written to %s", SUMMARY_CSV)

    def _log_trade(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, name, expiry, signal_word, oid, pnl, won, rec,
    ) -> None:
        path = Path(TRADE_CSV)
        exists = path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(["timestamp", "asset", "expiry_min", "signal", "order_id",
                           "pnl", "win", "cycle", "overall_wr"])
            w.writerow([
                datetime.now(timezone.utc).isoformat(), name, expiry, signal_word,
                str(oid), f"{pnl:.2f}", "1" if won else "0",
                self._total_cycles, f"{rec.overall_wr:.4f}",
            ])

    # ------------------------------------------------------------------
    async def shutdown(self) -> None:
        log.info("Shutdown…")
        self.running = False
        if self.iq.client:
            await self.iq.client.close()

    async def _finalize(self) -> None:
        self._write_summary()
        bal = await self.iq.get_balance()
        log.info("FINAL — Balance: $%.2f", bal or 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Research bot — expiry rotation + reasoner")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.dry_run:
        log.info("DRY RUN")
        return
    bot = ResearchBot()
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        log.info("Interrupted")


if __name__ == "__main__":
    main()
