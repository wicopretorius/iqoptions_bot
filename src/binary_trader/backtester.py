"""Backtest the trading strategy against historical IQ Option candle data.

Data collection for backtesting
--------------------------------
Practice accounts do **not** expose a historical candle API beyond the most
recent ~1000 candles, so you need to collect data *before* the competition.
Suggestion: run a "collector" for 3-5 days before the competition::

    async def collect():
        iq = IQTrader()
        await iq.connect(email, pw)
        await iq.switch_to_practice()
        for asset in ASSETS:
            df = await iq.fetch_candles(asset, interval_min=1, limit=1000)
            if df is not None:
                df.to_csv(f"data/{asset}.csv", index=False)
        # Repeat every hour to accumulate enough candles over several days

This gives you a realistic data set drawn from the same practice environment
the competition uses.
"""

import argparse
import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from binary_trader.config import config
from binary_trader.deepseek_api import DeepSeekTrader, _extract_signal
from binary_trader.prompt_builder import build_trading_prompt

log = logging.getLogger(__name__)

VotingMode = Literal["ensemble", "chat", "gemini", "any"]


@dataclass
class TradeRecord:
    timestamp: datetime
    asset: str
    signal: str
    entry_price: float
    exit_price: float
    pnl: float
    balance: float
    win: bool


@dataclass
class BacktestReport:
    mode: str
    assets: list[str]
    start_date: str
    end_date: str
    initial_balance: float
    final_balance: float
    payout_rate: float
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    gross_profit: float
    gross_loss: float
    profit_factor: float
    max_drawdown_pct: float
    sharpe: float
    trades: list[TradeRecord] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------


class Backtester:
    """Replay the bot's trading logic over historical CSV candle data.

    Parameters
    ----------
    deepseek : DeepSeekTrader
        LLM client instance.
    mode : VotingMode
        ``"ensemble"`` — both models must agree (default).\n
        ``"chat"`` — only deepseek-chat.\n
        ``"gemini"`` — only gemini-2.5-flash.\n
        ``"any"`` — trade if *either* model votes CALL or PUT (but not if
        they conflict).
    payout_rate : float
        Fraction of stake credited on a win (IQ Option typical: 0.80).
    initial_balance : float
        Demo balance at the start of the backtest.
    trade_amount : float
        Stake per trade.
    trade_duration_min : int
        Candle duration used for prompt building and outcome simulation.
    lookback_candles : int
        How many candles the prompt receives.
    concurrency : int
        Max parallel DeepSeek API calls (default 5 — respects rate limits).
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        deepseek: DeepSeekTrader,
        mode: VotingMode = "ensemble",
        payout_rate: float = 0.80,
        initial_balance: float = 1000.0,
        trade_amount: float = 1.0,
        trade_duration_min: int = 1,
        lookback_candles: int = 100,
        concurrency: int = 5,
    ) -> None:
        self.deepseek = deepseek
        self.mode = mode
        self.payout_rate = payout_rate
        self.initial_balance = initial_balance
        self.trade_amount = trade_amount
        self.trade_duration_min = trade_duration_min
        self.lookback_candles = lookback_candles
        self.semaphore = asyncio.Semaphore(concurrency)
        self._concurrency = concurrency

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self,
        data_dir: str | Path,
        window_days: int = 5,
    ) -> BacktestReport:
        """Run the backtest over all CSV files in *data_dir*.

        Each CSV must have columns: ``timestamp, open, high, low, close, volume``
        and be named ``{ASSET_NAME}.csv`` (e.g. ``EURUSD-OTC.csv``).

        The last *window_days* of data are used.  If an asset has fewer
        candles than ``lookback_candles + 2`` it is skipped.
        """
        data_dir = Path(data_dir)
        report = BacktestReport(
            mode=self.mode,
            assets=[],
            start_date="",
            end_date="",
            initial_balance=self.initial_balance,
            final_balance=self.initial_balance,
            payout_rate=self.payout_rate,
            total_trades=0,
            wins=0,
            losses=0,
            win_rate=0.0,
            gross_profit=0.0,
            gross_loss=0.0,
            profit_factor=0.0,
            max_drawdown_pct=0.0,
            sharpe=0.0,
        )

        csv_files = sorted(data_dir.glob("*.csv"))
        if not csv_files:
            log.error("No CSV files found in %s", data_dir)
            return report

        log.info("Loading %d CSV files from %s", len(csv_files), data_dir)

        all_windows: list[dict[str, Any]] = []
        for csv_path in csv_files:
            asset = csv_path.stem
            df = pd.read_csv(csv_path, parse_dates=["timestamp"])
            df = df.sort_values("timestamp").reset_index(drop=True)

            if len(df) < self.lookback_candles + 2:
                log.warning("Skipping %s — only %d rows", asset, len(df))
                continue

            # Trim to the last window_days
            if window_days:
                cutoff = df["timestamp"].max() - pd.Timedelta(days=window_days)
                df = df[df["timestamp"] >= cutoff].reset_index(drop=True)

            report.assets.append(asset)
            if not report.start_date or df["timestamp"].min() < pd.Timestamp(report.start_date):
                report.start_date = df["timestamp"].min().isoformat()
            if not report.end_date or df["timestamp"].max() > pd.Timestamp(report.end_date):
                report.end_date = df["timestamp"].max().isoformat()

            # Build a list of (timestamp, asset, df_window, entry_close, exit_close)
            for i in range(self.lookback_candles, len(df) - 1):
                window = df.iloc[i - self.lookback_candles + 1: i + 1].copy()
                entry_price = df.iloc[i]["close"]
                exit_price = df.iloc[i + 1]["close"]
                ts = df.iloc[i]["timestamp"]
                all_windows.append({
                    "timestamp": ts,
                    "asset": asset,
                    "window": window,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                })

        if not all_windows:
            log.error("No trade windows generated — check your data")
            return report

        log.info(
            "Generated %d trade windows across %d assets",
            len(all_windows), len(report.assets),
        )

        # Build prompts (fast, no I/O)
        prompts: list[str] = []
        for w in all_windows:
            try:
                prompt = build_trading_prompt(
                    w["window"],
                    w["asset"],
                    interval_min=self.trade_duration_min,
                    last_n_closes=10,
                )
            except ValueError:
                prompt = ""
            prompts.append(prompt)

        # Send prompts concurrently (I/O-bound)
        log.info(
            "Sending %d prompts to DeepSeek (concurrency=%d)…",
            len(prompts), self._concurrency,
        )
        t0 = time.monotonic()
        tasks = [self._get_signal(p) for p in prompts]
        signals = await asyncio.gather(*tasks)
        elapsed = time.monotonic() - t0
        avg_call = elapsed / max(len(signals), 1)
        log.info("LLM calls completed in %.1fs (avg %.2fs/call)", elapsed, avg_call)

        # Simulate trades sequentially (balance-dependent)
        balance = self.initial_balance
        peak_balance = balance
        max_drawdown = 0.0
        trade_returns: list[float] = []

        for window_dict, signal in zip(all_windows, signals):
            if signal not in ("CALL", "PUT"):
                continue

            entry = window_dict["entry_price"]
            exit_ = window_dict["exit_price"]
            is_call = signal == "CALL"
            win = (exit_ > entry) if is_call else (exit_ < entry)

            if win:
                pnl = self.trade_amount * self.payout_rate
            else:
                pnl = -self.trade_amount

            balance += pnl
            trade_returns.append(pnl / self.trade_amount)

            peak_balance = max(peak_balance, balance)
            drawdown = (peak_balance - balance) / peak_balance * 100
            max_drawdown = max(max_drawdown, drawdown)

            report.trades.append(TradeRecord(
                timestamp=window_dict["timestamp"],
                asset=window_dict["asset"],
                signal=signal,
                entry_price=entry,
                exit_price=exit_,
                pnl=pnl,
                balance=balance,
                win=win,
            ))

        # Calculate aggregate metrics
        report.total_trades = len(report.trades)
        report.wins = sum(1 for t in report.trades if t.win)
        report.losses = report.total_trades - report.wins
        report.win_rate = (report.wins / report.total_trades * 100) if report.total_trades else 0.0
        report.final_balance = balance
        report.max_drawdown_pct = max_drawdown

        report.gross_profit = sum(t.pnl for t in report.trades if t.pnl > 0)
        report.gross_loss = abs(sum(t.pnl for t in report.trades if t.pnl < 0))
        report.profit_factor = (
            report.gross_profit / report.gross_loss if report.gross_loss > 0
            else 99.0 if report.gross_profit > 0 else 0.0
        )

        # Simplified Sharpe (per trade, assuming risk-free = 0)
        if len(trade_returns) > 1:
            mean_r = sum(trade_returns) / len(trade_returns)
            variance = sum((r - mean_r) ** 2 for r in trade_returns) / (len(trade_returns) - 1)
            std_r = math.sqrt(variance) if variance > 0 else 0.0
            report.sharpe = (mean_r / std_r * math.sqrt(len(trade_returns))) if std_r > 0 else 0.0
        else:
            report.sharpe = 0.0

        return report

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_signal(  # pylint: disable=too-many-return-statements
        self, prompt: str) -> str:
        """Get a single-word signal according to *self.mode*."""
        if not prompt:
            return "PASS"
        async with self.semaphore:
            try:
                if self.mode == "ensemble":
                    decision, _, _ = await self.deepseek.ensemble_signal(prompt)
                    return decision
                if self.mode == "chat":
                    raw = await self.deepseek.get_signal(prompt, use_gemini=False)
                    return _extract_signal(raw)
                if self.mode == "gemini":
                    raw = await self.deepseek.get_signal(prompt, use_gemini=True)
                    return _extract_signal(raw)
                if self.mode == "any":
                    chat_raw, gemini_raw = await asyncio.gather(
                        self.deepseek.get_signal(prompt, use_gemini=False),
                        self.deepseek.get_signal(prompt, use_gemini=True),
                    )
                    chat_sig = _extract_signal(chat_raw)
                    gemini_sig = _extract_signal(gemini_raw)
                    if chat_sig == gemini_sig and chat_sig in ("CALL", "PUT"):
                        return chat_sig
                    if chat_sig in ("CALL", "PUT") and gemini_sig == "PASS":
                        return chat_sig
                    if gemini_sig in ("CALL", "PUT") and chat_sig == "PASS":
                        return gemini_sig
                    return "PASS"
            except Exception:
                log.exception("LLM call failed during backtest")
                return "PASS"
        return "PASS"


# ---------------------------------------------------------------------------
# Report formatter
# ---------------------------------------------------------------------------


def print_report(report: BacktestReport) -> None:
    """Print a formatted backtest report to the log."""
    assets_str = ", ".join(report.assets[:4])
    if len(report.assets) > 4:
        assets_line = f"  Assets:          {len(report.assets)} ({assets_str}…)"
    else:
        assets_line = f"  Assets:          {len(report.assets)} ({assets_str})"
    lines = [
        "",
        "=" * 55,
        "  BACKTEST REPORT",
        "=" * 55,
        f"  Period:          {report.start_date[:10]} → {report.end_date[:10]}",
        f"  Mode:            {report.mode}",
        assets_line,
        f"  Payout rate:     {report.payout_rate * 100:.0f}%",
        "",
        "  Results:",
        f"    Starting balance:  ${report.initial_balance:>8.2f}",
        f"    Final balance:     ${report.final_balance:>8.2f}",
        f"    Total P&L:         ${report.final_balance - report.initial_balance:>+8.2f}",
        f"    Total trades:      {report.total_trades:>5d}",
        f"    Wins / Losses:     {report.wins} / {report.losses}",
        f"    Win rate:          {report.win_rate:>5.1f}%",
        f"    Profit factor:     {report.profit_factor:>5.2f}",
        f"    Max drawdown:      {report.max_drawdown_pct:>5.1f}%",
        f"    Sharpe ratio:      {report.sharpe:>5.2f}",
        "-" * 55,
    ]
    if report.trades:
        lines.append("  Recent trades:")
        for t in report.trades[-10:]:
            ts = t.timestamp.strftime("%m-%d %H:%M")
            result = "WIN " if t.win else "LOSS"
            lines.append(
                f"    {ts}  {t.asset:<12s} {t.signal:<4s} "
                f"{result}  ${t.pnl:>+6.2f}  bal=${t.balance:.2f}"
            )
        lines.append("-" * 55)

    log.info("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


async def _run_cli(args: Any) -> None:
    deepseek = DeepSeekTrader(
        api_key=config.deepseek.api_key,
        chat_model=config.deepseek.chat_model,
        google_api_key=config.deepseek.google_api_key,
        gemini_model=config.deepseek.gemini_model,
    )
    bt = Backtester(
        deepseek=deepseek,
        mode=args.mode,
        payout_rate=args.payout,
        initial_balance=args.balance,
        trade_amount=args.stake,
        trade_duration_min=args.interval,
        concurrency=args.concurrency,
    )
    report = await bt.run(args.data, window_days=args.days)
    print_report(report)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest the binary trading strategy")
    parser.add_argument("--data", default="data", help="Directory with CSV files (default: data/)")
    parser.add_argument("--days", type=int, default=5, help="Window in days (default: 5)")
    parser.add_argument("--mode", default="ensemble",
                        choices=["ensemble", "chat", "gemini", "any"],
                        help="Voting logic (default: ensemble)")
    parser.add_argument("--payout", type=float, default=0.80,
                        help="Payout rate on win (default: 0.80)")
    parser.add_argument("--balance", type=float, default=1000.0,
                        help="Starting demo balance (default: 1000)")
    parser.add_argument("--stake", type=float, default=1.0,
                        help="Trade stake (default: 1.0)")
    parser.add_argument("--interval", type=int, default=1,
                        help="Candle interval in minutes (default: 1)")
    parser.add_argument("--concurrency", type=int, default=5,
                        help="Max parallel API calls (default: 5)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    asyncio.run(_run_cli(args))


if __name__ == "__main__":
    main()
