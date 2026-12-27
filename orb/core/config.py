"""Central configuration loader for ORB V1.

Reads runtime values from environment variables / .env files and holds
the frozen V1 specification constants in one place.
"""

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime and specification settings for ORB V1."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment
    orb_env: Literal["development", "production"] = "development"
    orb_log_level: str = "INFO"

    # PostgreSQL database
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "orb"
    postgres_user: str = "orb"
    postgres_password: str = "change-me-to-a-strong-password"
    database_url: str = (
        "postgresql://orb:change-me-to-a-strong-password@localhost:5432/orb"
    )

    # Local data directory (Parquet files for SOL L2 and historical research)
    orb_data_dir: Path = Path("./data")

    # Public exchange endpoints (no API keys required)
    binance_futures_rest_url: str = "https://fapi.binance.com"
    binance_futures_ws_url: str = "wss://fstream.binance.com"
    hyperliquid_info_url: str = "https://api.hyperliquid.xyz/info"
    hyperliquid_ws_url: str = "wss://api.hyperliquid.xyz/ws"

    # SOL full L2 order-book settings (locked at 250ms for V1)
    sol_l2_binance_speed_ms: int = 250
    sol_l2_checkpoint_interval_sec: int = 300

    @field_validator("sol_l2_binance_speed_ms")
    @classmethod
    def validate_sol_speed(cls, v: int) -> int:
        if v not in (100, 250, 500):
            raise ValueError("SOL_L2_BINANCE_SPEED_MS must be 100, 250, or 500")
        return v

    # Telegram stale-feed alerts
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    stale_feed_alert_seconds: int = 180

    # ------------------------------------------------------------------
    # Frozen V1 Specification Constants (docs/v1_spec.md)
    # ------------------------------------------------------------------
    cost_floor: float = Field(default=0.0015, description="0.15% round-trip cost floor")
    alpha_primary: float = Field(default=0.5, description="Primary scenario hold rule")
    alpha_sensitivity: float = Field(default=1.0, description="Sensitivity hold rule")
    volatility_warmup_days: int = 7
    min_minutes_per_valid_hour: int = 55
    max_bad_hours_in_24h: int = 2
    target_ladder_sigmas: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0)

    # Track A locked final test window (UTC) — NEVER touch during development
    holdout_start_utc: datetime = datetime(2026, 7, 1, 0, 0, 0, tzinfo=timezone.utc)
    holdout_end_utc: datetime = datetime(2026, 12, 23, 23, 59, 59, tzinfo=timezone.utc)

    @property
    def telegram_enabled(self) -> bool:
        """Return True if both Telegram bot token and chat ID are configured."""
        return bool(self.telegram_bot_token.strip() and self.telegram_chat_id.strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance without import-time side effects."""
    return Settings()