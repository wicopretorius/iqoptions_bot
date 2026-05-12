"""Main event loop: wires IQTrader, DeepSeekTrader and prompt_builder together."""

import argparse
import asyncio
import csv
import logging
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from binary_trader.config import config
from binary_trader.deepseek_api import DeepSeekTrader
from binary_trader.iq_trader import IQTrader
from binary_trader.prompt_builder import build_trading_prompt

log = logging.getLogger(__name__)

CSV_FIELDS = ["timestamp", "asset", "signal", "amount", "order_id", "status"]


class BotRunner:
    """Orchestrates the full trading loop for a 5-day binary options competition.

    Competition rules and how the bot respects them:

    **$10 entry, $50 prize** — the bot trades on a PRACTICE (demo) account
    throughout the 5-day window.  ``switch_to_practice()`` is called on
    startup and every ``place_trade()`` verifies ``balance_type == 4`` so
    real money is never touched.

    **Profit optimisation** — the bot uses an ensemble of DeepSeek Chat and
    Gemini 2.5 Flash.  Both models must independently agree on CALL or PUT
    before a trade is placed.  Disagreement (CALL + PUT) or PASS from
    either model skips the trade, reducing false signals and conserving
    capital for high-conviction setups.

    **Daily loss limit** — the bot tracks the UTC day's starting balance.
    If P&L drops by more than ``max_daily_loss_pct`` (configurable,
    default 20%) the bot halts all trading for the rest of that UTC day.
    Stats and the daily trade counter reset at midnight UTC.

    **Max trades per day** — hard cap from ``max_trades_per_day`` (default
    20).  Once hit the bot skips further cycles until the next UTC day.

    **Max concurrent trades** — tracked by asset → expiry timestamp.
    Before opening a new position the bot checks how many are currently
    active.  Exceeding ``max_concurrent_trades`` blocks new entries.

    **Design rationale:**
      * **Dry-run mode** (``--dry-run``) runs the full pipeline (fetch →
        indicator calculation → prompt → dual-model inference) without
        calling ``place_trade()``.  All decisions are logged identically.
      * **CSV logging** records every trade attempt with timestamp, asset,
        signal, amount, order_id, and status for post-competition analysis.
      * **Graceful shutdown** via SIGINT/SIGTERM closes the IQ Option
        websocket cleanly and prints final balance, day P&L, and trade
        count.
    """

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run

        self.iq = IQTrader()
        self.deepseek = DeepSeekTrader(
            api_key=config.deepseek.api_key,
            chat_model=config.deepseek.chat_model,
            google_api_key=config.deepseek.google_api_key,
            gemini_model=config.deepseek.gemini_model,
        )

        self.running = True
        self.open_positions: dict[str, float] = {}  # asset -> expiry unix ts
        self.stats = {
            "signals": {"CALL": 0, "PUT": 0, "PASS": 0},
            "trades_executed": 0,
            "trades_skipped": 0,
        }
        self._day_start_balance: float | None = None
        self._current_day: int | None = None
        self._csv_writer: csv.DictWriter | None = None
        self._csv_handle = None
        self._csv_path: Path = Path(config.trading.csv_log_path)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Connect, authenticate, then enter the main trading loop."""
        log.info("Starting bot (dry_run=%s)", self.dry_run)

        if not await self.iq.connect(config.iqoption.email, config.iqoption.password):
            log.error("Failed to connect — exiting")
            return
        if not await self.iq.switch_to_practice():
            log.error("Failed to switch to PRACTICE — exiting")
            return

        balance = await self.iq.get_balance()
        if balance is not None:
            log.info("Starting balance: $%.2f", balance)

        if not self.dry_run:
            self.iq.allow_trading = True
            log.info("Trading ENABLED")
        else:
            log.info("DRY RUN — no real trades will be placed")

        self._init_csv()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(self.shutdown()))

        while self.running:
            cycle_start = time.monotonic()
            await self._cycle()
            elapsed = time.monotonic() - cycle_start
            sleep = max(0.0, config.trading.check_interval_seconds - elapsed)
            if sleep > 0 and self.running:
                await asyncio.sleep(sleep)

        await self._finalize()

    # ------------------------------------------------------------------
    # Per-cycle logic
    # ------------------------------------------------------------------

    async def _cycle(self) -> None:
        self._check_day_reset()
        self._cleanup_positions()

        if await self._exceeds_daily_loss():
            return

        for asset in config.assets.assets:
            if not self.running:
                return
            if asset in self.open_positions:
                continue
            if len(self.open_positions) >= config.trading.max_concurrent_trades:
                break
            if self.stats["trades_executed"] >= config.trading.max_trades_per_day:
                log.info("Daily trade limit (%d) reached", config.trading.max_trades_per_day)
                return

            df = await self.iq.fetch_candles(
                asset=asset,
                interval_min=config.assets.timeframe,
                limit=config.features.lookback_candles,
            )
            if df is None or len(df) < 20:
                log.warning("Skipping %s — insufficient candle data", asset)
                continue

            try:
                prompt = build_trading_prompt(
                    df, asset,
                    interval_min=config.trading.trade_duration,
                    last_n_closes=10,
                )
            except ValueError as exc:
                log.warning("Skipping %s — prompt error: %s", asset, exc)
                continue

            decision, chat_raw, gemini_raw = await self.deepseek.ensemble_signal(prompt)
            self.stats["signals"][decision] += 1

            if decision in ("CALL", "PUT"):
                await self._execute_trade(asset, decision)
            else:
                log.info("PASS on %s (chat=%s gemini=%s)",
                         asset, chat_raw[:20], gemini_raw[:20])

        await self._print_dashboard()

    async def _execute_trade(self, asset: str, direction: str) -> None:
        amount = config.trading.trade_amount
        duration = config.trading.trade_duration

        if self.dry_run:
            log.info("[DRY] Would trade: %s %s $%.2f (%dmin)", asset, direction, amount, duration)
            self.stats["trades_executed"] += 1
            self._log_csv(asset, direction, amount, "dry_run", "dry_run")
            return

        order_id = await self.iq.place_trade(
            amount=amount, asset=asset,
            direction=direction, duration_minutes=duration,
        )

        if order_id is not None:
            self.open_positions[asset] = time.time() + duration * 60
            self.stats["trades_executed"] += 1
            self._log_csv(asset, direction, amount, order_id, "placed")
            log.info("TRADE: %s %s $%.2f — order=%s", asset, direction, amount, order_id)
        else:
            self.stats["trades_skipped"] += 1
            self._log_csv(asset, direction, amount, "", "rejected")
            log.warning("TRADE REJECTED: %s %s $%.2f", asset, direction, amount)

    # ------------------------------------------------------------------
    # Risk helpers
    # ------------------------------------------------------------------

    def _cleanup_positions(self) -> None:
        now = time.time()
        for asset in list(self.open_positions):
            if now >= self.open_positions[asset]:
                del self.open_positions[asset]

    def _check_day_reset(self) -> None:
        today = datetime.now(timezone.utc).day
        if today != self._current_day:
            self._current_day = today
            self._day_start_balance = None
            self.stats["trades_executed"] = 0
            self.stats["signals"] = {"CALL": 0, "PUT": 0, "PASS": 0}
            log.info("——— New trading day ———")

    async def _exceeds_daily_loss(self) -> bool:
        balance = await self.iq.get_balance()
        if balance is None:
            return False
        if self._day_start_balance is None:
            self._day_start_balance = balance
            return False

        drop_pct = (self._day_start_balance - balance) / self._day_start_balance * 100
        if drop_pct > config.trading.max_daily_loss_pct:
            log.warning("Daily loss %.1f%% > %.1f%% limit — halting for the day",
                        drop_pct, config.trading.max_daily_loss_pct)
            return True
        return False

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------

    async def _print_dashboard(self) -> None:
        balance = await self.iq.get_balance()
        today_pnl = 0.0
        if self._day_start_balance is not None and balance is not None:
            today_pnl = balance - self._day_start_balance

        lines = [
            "",
            "=" * 55,
            f"  DASHBOARD @ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            "=" * 55,
        ]
        if balance is not None:
            lines.append(f"  Balance:         ${balance:.2f}")
        if self._day_start_balance is not None:
            lines.append(f"  Day P&L:         ${today_pnl:+.2f}")
        lines += [
            f"  Open positions:  {len(self.open_positions)}"
            f" / {config.trading.max_concurrent_trades}",
            f"  Signals:         CALL={self.stats['signals']['CALL']}  "
            f"PUT={self.stats['signals']['PUT']}  "
            f"PASS={self.stats['signals']['PASS']}",
            f"  Trades placed:   {self.stats['trades_executed']}",
            f"  Trades skipped:  {self.stats['trades_skipped']}",
            "-" * 55,
        ]
        log.info("\n".join(lines))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def shutdown(self) -> None:
        """Graceful shutdown — stop the loop and close connections."""
        log.info("Shutdown requested…")
        self.running = False
        if self.iq.client is not None:
            await self.iq.client.close()
            log.info("IQ Option connection closed")

    async def _finalize(self) -> None:
        balance = await self.iq.get_balance()
        pnl = 0.0
        if balance is not None:
            pnl = balance - (self._day_start_balance or balance)
        log.info(
            "FINAL — Balance: $%.2f  Day P&L: $%+.2f  Trades: %d",
            balance or 0, pnl, self.stats["trades_executed"],
        )

    # ------------------------------------------------------------------
    # CSV logging
    # ------------------------------------------------------------------

    def _init_csv(self) -> None:
        exists = self._csv_path.exists()
        self._csv_handle = open(self._csv_path, "a", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_handle, fieldnames=CSV_FIELDS)
        if not exists:
            self._csv_writer.writeheader()
        self._csv_handle.flush()

    def _log_csv(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, asset: str, signal_word: str, amount: float,
        order_id: str, status: str,
    ) -> None:
        if self._csv_writer is None:
            return
        self._csv_writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "asset": asset,
            "signal": signal_word,
            "amount": f"{amount:.2f}",
            "order_id": str(order_id) if order_id else "",
            "status": status,
        })
        if self._csv_handle is not None:
            self._csv_handle.flush()


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Binary Trader — IQ Option competition bot",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run the full pipeline without placing real trades",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    runner = BotRunner(dry_run=args.dry_run)
    try:
        asyncio.run(runner.run())
    except KeyboardInterrupt:
        log.info("Interrupted by user")


if __name__ == "__main__":
    main()
