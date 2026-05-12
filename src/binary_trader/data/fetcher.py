import asyncio
import logging
import time
from typing import Any

from iqoption_async.api import IQOptionAPI

log = logging.getLogger(__name__)


class DataFetcher:
    def __init__(self, api: IQOptionAPI) -> None:
        self.api = api

    async def fetch_candles(
        self,
        active_id: int,
        interval: int = 60,
        count: int = 100,
    ) -> list[dict[str, Any]] | None:
        request_id = self.api.generate_request_id()
        self.api.candles.add_request_id(request_id)

        try:
            await self.api.get_candles(active_id, interval, count, time.time(), request_id)
        except Exception:
            log.exception("Failed to request candles for active %d", active_id)
            return None

        for _ in range(30):
            data = self.api.candles.get_candles_data(request_id)
            if data is not None:
                return data
            await asyncio.sleep(0.5)

        log.warning("Timed out waiting for candle data (active %d)", active_id)
        return None
