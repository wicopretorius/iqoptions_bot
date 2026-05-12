import asyncio
import logging

from iqoption_async.api import IQOptionAPI

log = logging.getLogger(__name__)


class TradeExecutor:
    def __init__(self, api: IQOptionAPI) -> None:
        self.api = api

    async def set_practice_mode(self) -> bool:
        await self.api.get_balances()
        await asyncio.sleep(1)

        if self.api.balances_raw is None:
            log.warning("No balance data received, trying demo attribute fallback")
            return False

        msg = self.api.balances_raw.get("msg", [])
        if isinstance(msg, list):
            for balance in msg:
                if balance.get("is_demo") is True:
                    self.api.profile.balance_id = balance.get("id")
                    log.info("Switched to PRACTICE balance (id=%s)", balance.get("id"))
                    return True
        elif isinstance(msg, dict):
            self.api.profile.balance_id = msg.get("id")
            log.info("Using balance id=%s", msg.get("id"))

        return True

    async def place_trade(
        self,
        active_id: int,
        direction: str,
        amount: float,
        duration: int = 60,
    ) -> bool:
        request_id = self.api.generate_request_id()
        self.api.result[request_id] = {}

        try:
            await self.api.buy(int(amount), active_id, direction, duration, request_id)
        except Exception:
            log.exception("Failed to send buy request")
            return False

        for _ in range(30):
            entry = self.api.result.get(request_id, {})
            if entry.get("result") is not None:
                success = entry["result"]
                log.info("TRADE: active=%d %s $%.2f (%ds) — %s",
                         active_id, direction, amount, duration,
                         "SUCCESS" if success else "FAILED")
                return success
            await asyncio.sleep(0.5)

        log.warning("Timed out waiting for trade result (active %d)", active_id)
        return False
