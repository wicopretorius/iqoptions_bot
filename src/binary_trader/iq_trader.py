"""IQ Option trading interface using the unofficial iqoption_async library."""

import asyncio
import logging
import time

import pandas as pd
from iqoption_async.client import IQOptionClient
from iqoption_async.constants import ACTIVES

from binary_trader.config import config

log = logging.getLogger(__name__)

REQUIRED_CANDLES = 50


def _candles_to_dataframe(raw_candles: list[dict]) -> pd.DataFrame:
    # pylint: disable=unsupported-assignment-operation,unsubscriptable-object
    """Convert raw IQ Option candle dicts to a clean DataFrame.

    The API returns a list of dicts with keys:
        id (int):        candle sequence id
        from (int):      Unix timestamp of the candle open (seconds)
        to (int):        Unix timestamp of the candle close (seconds)
        at (int):        nanosecond-precision timestamp
        open (float):    opening price
        close (float):   closing price
        min (float):     lowest price during the candle  ← named ``min``
        max (float):     highest price during the candle  ← named ``max``
        volume (int):    tick volume (often 0 for OTC pairs)

    The returned DataFrame has columns:
        timestamp (datetime), open, high, low, close, volume
    """
    df = pd.DataFrame(raw_candles)
    df = df.rename(columns={
        "from": "timestamp",
        "min": "low",
        "max": "high",
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


class IQTrader:
    """High-level wrapper around IQOptionClient for binary options trading.

    Operates exclusively on the PRACTICE (demo) account.  A safety flag
    ``allow_trading`` must be set to ``True`` before any trade is executed.
    """

    def __init__(self) -> None:
        self.client: IQOptionClient | None = None
        self.allow_trading: bool = False
        self._start_balance: float | None = None
        self._reconnect_lock = asyncio.Lock()

    async def connect(self, email: str, password: str) -> bool:
        """Authenticate with IQ Option.

        Returns True on success, False on failure.
        """
        self.client = IQOptionClient(email, password)
        try:
            success, reason = await self.client.connect()
            if not success:
                log.error("Connection failed: %s", reason)
                return False
            log.info("Connected to IQ Option")
            return True
        except Exception:
            log.exception("Connection error")
            return False

    async def switch_to_practice(self) -> bool:
        """Switch the active balance to PRACTICE (demo) mode.

        Returns True if the switch succeeded or was already on practice.
        """
        if self.client is None:
            log.error("Not connected")
            return False
        try:
            await self.client.change_balance("PRACTICE")
            log.info("Switched to PRACTICE balance")
            await asyncio.sleep(1)  # Wait for balance switch to fully propagate
            return True
        except Exception:
            log.exception("Failed to switch to PRACTICE")
            return False

    async def get_balance(self) -> float | None:
        """Return the current PRACTICE account balance, or None on error."""
        if self.client is None:
            log.error("Not connected")
            return None
        try:
            balance = await self.client.get_balance()
            return float(balance) if balance is not None else None
        except Exception:
            log.exception("Failed to fetch balance")
            return None

    async def get_available_assets(self) -> list[str]:
        """Return currently-open binary option symbols from IQ Option."""
        if self.client is None:
            return []
        try:
            opens = self.client.OPEN_TIME
            available: list[str] = []
            for opt_type in ("turbo", "binary"):
                for name, info in opens.get(opt_type, {}).items():
                    if info.get("open") and name in ACTIVES:
                        available.append(name)
            return sorted(set(available))
        except Exception:
            log.exception("Failed to fetch available assets")
            return []

    async def fetch_candles(
        self,
        asset: str,
        interval_min: int = 1,
        limit: int = REQUIRED_CANDLES,
    ) -> pd.DataFrame | None:
        """Fetch OHLCV candles and return a clean DataFrame."""
        if self.client is None:
            log.error("Not connected")
            return None
        try:
            raw = await self.client.get_candles(asset, interval_min, limit, time.time())
            if raw is None:
                return None
            return _candles_to_dataframe(raw)
        except Exception as e:
            log.debug("Candle fetch failed for %s: %s", asset, str(e)[:50])
            async with self._reconnect_lock:
                # Force a hard reset of the client
                if self.client is not None:
                    try:
                        await self.client.close()
                    except Exception:
                        pass
                self.client = None
                await asyncio.sleep(2)
                ok = await self.connect(config.iqoption.email, config.iqoption.password)
                if ok:
                    await self.switch_to_practice()
                    log.info("Hard reconnect after candle fetch failed")
            return None

    async def place_trade(
        self,
        amount: float,
        asset: str,
        direction: str,
        duration_minutes: int = 1,
    ) -> int | None:
        # pylint: disable=too-many-return-statements
        """Place a binary option on the PRACTICE account.

        Parameters
        ----------
        amount : float
            Trade amount in dollars.
        asset : str
            IQ Option symbol name.
        direction : str
            ``"call"`` or ``"put"``.
        duration_minutes : int
            Option expiry in minutes (valid: 1, 2, 3, 4, 5).

        Returns
        -------
        int | None
            The order id if the trade was accepted, or None on failure.

        Raises
        ------
        RuntimeError
            If ``allow_trading`` is False.
        """
        if not self.allow_trading:
            raise RuntimeError(
                "Trading is disabled — set allow_trading = True to enable"
            )

        if self.client is None:
            log.error("Not connected")
            return None

        # Double-check we are on the practice account
        try:
            balances_raw = await self.client.get_balances()
            balances = balances_raw.get("msg", [])
            current_id = self.client.api.profile.balance_id
            on_practice = any(
                b.get("id") == current_id and b.get("type") == 4
                for b in (balances if isinstance(balances, list) else [balances])
            )
            if not on_practice:
                log.error("Not on PRACTICE account — balance_id=%s", current_id)
                return None
        except Exception:
            log.exception("Failed to verify account type")
            return None

        try:
            result = await self.client.buy(amount, asset, direction.lower(), duration_minutes)
            # buy returns (order_result, order_id_or_message, order_expiration)
            if isinstance(result, tuple) and len(result) >= 2:
                order_result, order_id = result[0], result[1]
            else:
                log.error("Unexpected buy() return: %s", result)
                return None

            if order_result is True and order_id is not None:
                log.info(
                    "Trade placed: %s %s $%.2f (%dmin) — order_id=%s",
                    asset, direction, amount, duration_minutes, order_id,
                )
                return int(order_id)

            log.warning(
                "Trade rejected: %s %s $%.2f — result=%s",
                asset, direction, amount, result,
            )
            return None
        except Exception:
            log.exception("Failed to place trade on %s", asset)
            return None

    async def daily_pnl_update(self) -> float | None:
        """Calculate profit / loss since the first time this method was called.

        Call this once at competition start to set the baseline, then
        periodically to get the running P&L.

        Returns
        -------
        float | None
            P&L in dollars (positive = profit), or None on error.
        """
        balance = await self.get_balance()
        if balance is None:
            return None
        if self._start_balance is None:
            self._start_balance = balance
            log.info("Baseline balance set: $%.2f", balance)
            return 0.0
        pnl = balance - self._start_balance
        log.info("P&L update: current=$%.2f  start=$%.2f  pnl=$%+.2f",
                 balance, self._start_balance, pnl)
        return pnl
