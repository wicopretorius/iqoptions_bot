"""Trading bot configuration — read from env vars with sensible defaults."""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class IQOptionConfig:
    email: str = os.getenv("IQ_EMAIL", "")
    password: str = os.getenv("IQ_PASSWORD", "")


@dataclass
class DeepSeekConfig:
    api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    base_url: str = "https://api.deepseek.com/v1"
    chat_model: str = "deepseek-chat"
    temperature: float = 0.0  # deterministic signals
    max_tokens: int = 256
    # Gemini (replaces deepseek-reasoner)
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    gemini_model: str = "gemini-3.1-flash-lite"
    # Legacy: used by the older llm/client.py + trading/bot.py pipeline
    reasoner_model: str = "deepseek-reasoner"


@dataclass
class TradingConfig:
    trade_amount: float = 5.0  # $ per trade (practice account)
    trade_duration: int = 1  # minutes (valid: 1, 2, 3, 4, 5)
    max_trades_per_day: int = 20
    max_concurrent_trades: int = 3
    max_daily_loss_pct: float = 20.0  # stop trading if daily loss exceeds this %
    check_interval_seconds: int = 60
    cooldown_seconds: int = 60  # between trades
    max_spread_pct: float = 0.05  # skip if spread > 5%
    csv_log_path: str = "trades.csv"


@dataclass
class AdaptiveConfig:
    """Settings for the per-pair adaptive strategy."""
    base_trade_amount: float = 1.0
    trades_per_evaluation: int = 50
    win_rate_threshold: float = 0.60  # 60% to keep the pair
    active_slots: int = 20  # trade this many pairs concurrently
    max_concurrency: int = 5  # max simultaneous open trades


@dataclass
class CompetitionConfig:
    entry_fee: float = 10.0
    prize: float = 50.0
    duration_days: int = 5


@dataclass
class AssetConfig:
    iqoption_host: str = "iqoption.com"
    # Initial pairs (used if dynamic fetch fails)
    assets: list = field(default_factory=lambda: [
        "EURUSD-OTC", "GBPUSD-OTC", "USDJPY-OTC",
        "AUDUSD-OTC", "EURJPY-OTC",
    ])
    # Static fallback pool (used if dynamic fetch fails or pool runs low)
    fallback_pairs: list = field(default_factory=lambda: [
        "AUDCAD-OTC", "AUDCHF-OTC", "AUDJPY-OTC", "AUDNZD-OTC",
        "CADJPY-OTC", "CHFJPY-OTC", "EURGBP-OTC", "EURCAD-OTC",
        "EURCHF-OTC", "EURAUD-OTC", "EURNZD-OTC",
        "GBPJPY-OTC", "GBPCAD-OTC", "GBPCHF-OTC", "GBPAUD-OTC", "GBPNZD-OTC",
        "NZDCAD-OTC", "NZDJPY-OTC", "NZDCHF-OTC",
        "USDCAD-OTC", "USDCHF-OTC", "USDBRL-OTC", "USDMXN-OTC",
        "USDZAR-OTC", "USDSEK-OTC", "USDNOK-OTC", "USDTRY-OTC",
        "USDSGD-OTC", "USDHKD-OTC", "USDTHB-OTC",
        "EURTHB-OTC", "NOKJPY-OTC", "JPYTHB-OTC",
        "PENUSD-OTC", "USDCOP-OTC",
    ])
    # Integer asset IDs used by the IQ Option API
    asset_ids: dict = field(default_factory=lambda: {
        "EURUSD-OTC": 1,
        "EURUSD": 1,
        "GBPUSD-OTC": 2,
        "GBPUSD": 2,
        "USDCAD-OTC": 5,
        "USDCAD": 5,
        "AUDUSD-OTC": 9,
        "AUDUSD": 9,
        "EURJPY-OTC": 10,
        "EURJPY": 10,
    })
    # Fallback pairs for adaptive strategy rotation
    fallback_pairs: list = field(default_factory=lambda: [
        "EURCHF-OTC",
        "USDJPY-OTC",
        "GBPJPY-OTC",
        "EURCAD-OTC",
        "GBPCHF-OTC",
        "AUDCAD-OTC",
        "NZDUSD-OTC",
        "USDCHF-OTC",
    ])
    timeframe: int = 60  # seconds (60 = 1-minute candles)


@dataclass
class FeatureConfig:
    lookback_candles: int = 500  # fetched per cycle — more = better indicators
    indicators: list = field(default_factory=lambda: [
        "rsi",
        "macd",
        "bbands",
        "ema",
        "stoch",
    ])


@dataclass
class AppConfig:
    iqoption: IQOptionConfig = field(default_factory=IQOptionConfig)
    deepseek: DeepSeekConfig = field(default_factory=DeepSeekConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)
    competition: CompetitionConfig = field(default_factory=CompetitionConfig)
    assets: AssetConfig = field(default_factory=AssetConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)

    @property
    def is_valid(self) -> bool:
        errors = []
        if not self.iqoption.email:
            errors.append("IQ_EMAIL not set")
        if not self.iqoption.password:
            errors.append("IQ_PASSWORD not set")
        if not self.deepseek.api_key:
            errors.append("DEEPSEEK_API_KEY not set")
        if errors:
            raise ValueError("Missing config: " + ", ".join(errors))
        return True


# Singleton
config = AppConfig()
