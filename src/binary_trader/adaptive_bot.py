"""Adaptive trading — dynamic asset discovery, 20 concurrent slots, 60% threshold.

After connecting, fetches the live list of open binary-option assets from
IQ Option.  Trades 20 pairs simultaneously.  After 50 trades per pair:
  - Win rate ≥ 60% → keep the pair, reset counter
  - Win rate < 60%  → swap for a fresh asset from the pool
"""

import argparse
import asyncio
import csv
import logging
import signal
from datetime import datetime, timezone
from pathlib import Path

from binary_trader.config import config
from binary_trader.deepseek_api import DeepSeekTrader
from binary_trader.iq_trader import IQTrader
from binary_trader.prompt_builder import build_trading_prompt

log = logging.getLogger(__name__)

CSV_FIELDS = [
    "timestamp", "asset", "signal", "stake", "order_id",
    "pnl", "win", "trades_on_pair", "wins_on_pair", "win_rate_pct",
]


class PairTracker:
    def __init__(self, name: str, stake: float = 1.0) -> None:
        self.name = name
        self.stake = stake
        self.trades = 0
        self.wins = 0
        self.pnl = 0.0

    @property
    def win_rate(self) -> float:
        return self.wins / self.trades if self.trades > 0 else 0.0

    def record(self, won: bool, profit: float) -> None:
        self.trades += 1
        self.pnl += profit
        if won:
            self.wins += 1

    def summary(self) -> str:
        return (
            f"{self.name:<16s} stake=${self.stake:.0f}  "
            f"trades={self.trades:>3d}  wins={self.wins:>3d}  "
            f"wr={self.win_rate*100:5.1f}%  pnl=${self.pnl:+.2f}"
        )


class AdaptiveBot:
    def __init__(self) -> None:
        self.iq = IQTrader()
        self.deepseek = DeepSeekTrader(
            api_key=config.deepseek.api_key,
            google_api_key=config.deepseek.google_api_key,
        )
        self.running = True
        self.semaphore = asyncio.Semaphore(config.adaptive.max_concurrency)
        self._pool_lock = asyncio.Lock()
        self._fallback_pool: list[str] = []
        self._csv_writer: csv.DictWriter | None = None
        self._csv_handle = None

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    async def run(self) -> None:
        log.info("Adaptive Bot — 20 slots, 50-trade eval, 60%% threshold")

        if not await self.iq.connect(config.iqoption.email, config.iqoption.password):
            log.error("Connection failed")
            return
        if not await self.iq.switch_to_practice():
            log.error("Practice switch failed")
            return

        balance = await self.iq.get_balance()
        log.info("Starting balance: $%.2f", balance)
        self.iq.allow_trading = True
        self._init_csv()

        # Discover available assets from IQ Option
        live_assets = await self.iq.get_available_assets()
        if live_assets:
            ootc = [a for a in live_assets if a.endswith("-OTC")]
            if not ootc:
                ootc = live_assets  # fallback if no -OTC suffixes
            log.info("Live assets: %d total (%d OTC)", len(live_assets), len(ootc))
            initial = ootc[: config.adaptive.active_slots]
            self._fallback_pool = ootc[config.adaptive.active_slots:]
        else:
            log.warning("Dynamic fetch failed — using static config")
            initial = config.assets.assets[: config.adaptive.active_slots]
            self._fallback_pool = list(config.assets.fallback_pairs)

        log.info("%d initial slots, %d in fallback pool", len(initial), len(self._fallback_pool))

        loop = asyncio.get_running_loop()
        for s in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(s, lambda: asyncio.create_task(self.shutdown()))

        tasks = [asyncio.create_task(self._run_slot(name)) for name in initial]
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._finalize()

    # ------------------------------------------------------------------
    # Slot coroutine
    # ------------------------------------------------------------------

    async def _run_slot(self, start_name: str) -> None:
        current_name = start_name
        evals = config.adaptive.trades_per_evaluation  # 50

        while self.running:
            tracker = PairTracker(current_name, stake=1.0)

            for _ in range(evals):
                if not self.running:
                    return
                async with self.semaphore:
                    await self._trade_once(tracker)
                    if not self.running:
                        return

            wr = tracker.win_rate
            threshold = config.adaptive.win_rate_threshold
            if wr >= threshold:
                log.info("✓ %s KEPT  (wr %.1f%% ≥ %d%%) — %s",
                         current_name, wr * 100, int(threshold * 100), tracker.summary())
                continue  # keep same pair, another 50 trades

            log.info("✗ %s SWAPPED (wr %.1f%% < %d%%)",
                     current_name, wr * 100, int(threshold * 100))

            next_name = await self._pick_fallback()
            if next_name is None:
                log.warning("Pool exhausted — slot retiring")
                return
            current_name = next_name

    # ------------------------------------------------------------------
    # Single trade
    # ------------------------------------------------------------------

    async def _trade_once(self, tracker: PairTracker) -> tuple[bool, float]:
        df = await self.iq.fetch_candles(
            asset=tracker.name, interval_min=config.assets.timeframe,
            limit=config.features.lookback_candles,
        )
        if df is None or len(df) < 20:
            return False, 0.0

        try:
            prompt = build_trading_prompt(
                df, tracker.name,
                interval_min=config.trading.trade_duration,
                last_n_closes=10,
            )
        except ValueError:
            return False, 0.0

        decision, _, _ = await self.deepseek.ensemble_signal(prompt)
        if decision not in ("CALL", "PUT"):
            return False, 0.0

        order_id = await self.iq.place_trade(
            amount=tracker.stake, asset=tracker.name,
            direction=decision,
            duration_minutes=config.trading.trade_duration,
        )
        if order_id is None:
            return False, 0.0

        pnl, won = await self._wait_for_result(order_id, config.trading.trade_duration)
        tracker.record(won, pnl)

        self._log_csv(tracker, decision, order_id, pnl, won)
        log.info(
            "%s  %s  $%.0f  %s  pnl=$%+.2f  │  %s",
            "WIN " if won else "LOSS",
            tracker.name, tracker.stake, decision, pnl,
            tracker.summary(),
        )
        return won, pnl

    # ------------------------------------------------------------------
    # Result polling
    # ------------------------------------------------------------------

    async def _wait_for_result(self, order_id: int, expiration_min: int):
        timeout_s = (expiration_min + 3) * 60
        try:
            result = await asyncio.wait_for(
                self.iq.client.check_order(order_id, expiration=expiration_min),
                timeout=timeout_s,
            )
            if result and result[0]:
                pnl = float(result[2])
                return pnl, pnl > 0
        except asyncio.TimeoutError:
            log.warning("Timeout waiting for order %s", order_id)
        except Exception:
            log.exception("Order %s check failed", order_id)
        return 0.0, False

    # ------------------------------------------------------------------
    # Fallback pool
    # ------------------------------------------------------------------

    async def _pick_fallback(self) -> str | None:
        async with self._pool_lock:
            if not self._fallback_pool:
                return None
            name = self._fallback_pool.pop(0)
            log.info("  ↳ rotating in %s (%d left)", name, len(self._fallback_pool))
            return name

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def shutdown(self) -> None:
        log.info("Shutting down…")
        self.running = False
        if self.iq.client is not None:
            await self.iq.client.close()

    async def _finalize(self) -> None:
        balance = await self.iq.get_balance()
        log.info("FINAL — Balance: $%.2f", balance or 0)

    # ------------------------------------------------------------------
    # CSV
    # ------------------------------------------------------------------

    def _init_csv(self) -> None:
        path = Path("adaptive_trades.csv")
        exists = path.exists()
        self._csv_handle = open(path, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_handle, fieldnames=CSV_FIELDS)
        if not exists:
            self._csv_writer.writeheader()
        self._csv_handle.flush()

    def _log_csv(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, tracker: PairTracker, signal_word: str,
        order_id: int, pnl: float, won: bool,
    ) -> None:
        if self._csv_writer is None:
            return
        self._csv_writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "asset": tracker.name,
            "signal": signal_word,
            "stake": f"{tracker.stake:.2f}",
            "order_id": str(order_id),
            "pnl": f"{pnl:+.2f}",
            "win": "1" if won else "0",
            "trades_on_pair": str(tracker.trades),
            "wins_on_pair": str(tracker.wins),
            "win_rate_pct": f"{tracker.win_rate * 100:.1f}",
        })
        if self._csv_handle is not None:
            self._csv_handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive trading strategy bot")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.dry_run:
        log.info("DRY RUN — no trades placed")
        return

    bot = AdaptiveBot()
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        log.info("Interrupted")


if __name__ == "__main__":
    main()
