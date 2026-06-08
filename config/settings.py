"""
Central configuration for the Options Trading Bot.
All sensitive values are loaded from environment variables.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class KiteConfig:
    api_key: str = field(default_factory=lambda: os.getenv("KITE_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.getenv("KITE_API_SECRET", ""))
    access_token: str = field(default_factory=lambda: os.getenv("KITE_ACCESS_TOKEN", ""))
    # Paper trading mode — no real orders placed when True
    paper_trade: bool = field(default_factory=lambda: os.getenv("PAPER_TRADE", "true").lower() == "true")


@dataclass
class LLMConfig:
    """Anthropic / Azure AI Foundry via langchain-anthropic ChatAnthropic."""
    api_key: str = field(default_factory=lambda: (
        os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("API_KEY")
        or os.getenv("LLM_API_KEY", "")
    ))
    base_url: str = field(default_factory=lambda: (
        os.getenv("FOUNDRY_BASE_URL")
        or os.getenv("LLM_ENDPOINT")
        or os.getenv("ENDPOINT", "")
    ))
    model: str = field(default_factory=lambda: os.getenv("AI_MODEL_NAME", "claude-sonnet-4-20250514"))


@dataclass
class TradingConfig:
    # Instruments to trade
    instruments: list = field(default_factory=lambda: ["NIFTY", "BANKNIFTY"])
    # Capital allocation per trade (in INR)
    capital_per_trade: float = float(os.getenv("CAPITAL_PER_TRADE", "50000"))
    # Max simultaneous open positions
    max_positions: int = int(os.getenv("MAX_POSITIONS", "1"))
    # Max loss per day as % of capital
    max_daily_loss_pct: float = float(os.getenv("MAX_DAILY_LOSS_PCT", "2.0"))

    # Entry time window (IST, 24h format)
    entry_start_time: str = "09:30"
    entry_end_time: str = "11:00"
    # Hard exit time
    hard_exit_time: str = "15:15"

    # Strategy exit targets
    profit_target_pct: float = 40.0      # Exit at 40% of max profit
    stop_loss_pct: float = 100.0         # Exit at 100% of premium received (2x loss)

    # Strike selection
    target_delta: float = 0.16           # ~1 SD OTM for short options
    min_oi_threshold: int = 500          # Minimum OI for liquidity
    min_volume_threshold: int = 100      # Minimum daily volume

    # IV thresholds for strategy selection
    high_iv_rank_threshold: float = 60.0
    low_iv_rank_threshold: float = 40.0


@dataclass
class AppConfig:
    kite: KiteConfig = field(default_factory=KiteConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    log_dir: str = "logs"
    db_path: str = "paper_trades.db"


CONFIG = AppConfig()