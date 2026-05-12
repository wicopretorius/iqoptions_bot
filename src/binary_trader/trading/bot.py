import asyncio
import logging
from datetime import datetime, timezone

from iqoption_async.api import IQOptionAPI

from binary_trader.config import AppConfig
from binary_trader.data.fetcher import DataFetcher
from binary_trader.features.indicators import candles_to_dataframe, compute_indicators
from binary_trader.llm.client import DeepSeekClient
from binary_trader.llm.prompts import build_user_prompt
from binary_trader.strategies.ensemble import EnsembleStrategy
from binary_trader.trading.executor import TradeExecutor

log = logging.getLogger(__name__)


class TradingBot:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        _ = config.is_valid  # validate on init

        self.api = IQOptionAPI(
            host=config.assets.iqoption_host,
            username=config.iqoption.email,
            password=config.iqoption.password,
        )
        self.fetcher = DataFetcher(self.api)
        self.executor = TradeExecutor(self.api)
        self.strategy = EnsembleStrategy()
        self.chat_client = DeepSeekClient(
            api_key=config.deepseek.api_key,
            model=config.deepseek.chat_model,
            base_url=config.deepseek.base_url,
            temperature=config.deepseek.temperature,
        )
        self.reasoner_client = DeepSeekClient(
            api_key=config.deepseek.api_key,
            model=config.deepseek.reasoner_model,
            base_url=config.deepseek.base_url,
        )

        self.trades_today = 0
        self._reset_day = datetime.now(timezone.utc).day

    def _asset_id(self, name: str) -> int:
        return self.config.assets.asset_ids.get(name, 1)

    async def run_cycle(self) -> None:
        for name in self.config.assets.assets:
            if self.trades_today >= self.config.trading.max_trades_per_day:
                log.info("Daily trade limit reached (%d)", self.config.trading.max_trades_per_day)
                return

            active_id = self._asset_id(name)
            log.info("Processing %s (id=%d)", name, active_id)

            candles = await self.fetcher.fetch_candles(
                active_id=active_id,
                interval=self.config.assets.timeframe,
                count=self.config.features.lookback_candles,
            )
            if not candles or len(candles) < 20:
                log.warning("Not enough data for %s — skipping", name)
                continue

            df = candles_to_dataframe(candles)
            df = compute_indicators(df)

            prompt = build_user_prompt(df, name)
            chat_signal, reasoner_signal = await asyncio.gather(
                self.chat_client.get_signal(prompt),
                self.reasoner_client.get_signal(prompt),
            )

            should_trade, direction = self.strategy.evaluate(chat_signal, reasoner_signal)

            if should_trade:
                await self.executor.place_trade(
                    active_id=active_id,
                    direction=direction,
                    amount=self.config.trading.trade_amount,
                    duration=self.config.trading.trade_duration,
                )
                self.trades_today += 1
            else:
                log.info("No trade on %s (chat=%s reasoner=%s)", name,
                         chat_signal.get("signal"), reasoner_signal.get("signal"))

            await asyncio.sleep(self.config.trading.cooldown_seconds)

    async def run(self) -> None:
        success, reason = await self.api.connect()
        if not success:
            raise ConnectionError(f"Failed to connect to IQ Option: {reason}")

        log.info("Connected to IQ Option")
        await self.executor.set_practice_mode()

        while True:
            today = datetime.now(timezone.utc).day
            if today != self._reset_day:
                self.trades_today = 0
                self._reset_day = today
                log.info("Day reset — trades_today = 0")

            await self.run_cycle()
            await asyncio.sleep(self.config.trading.cooldown_seconds)
