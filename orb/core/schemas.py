"""Canonical Pydantic v2 data schemas for ORB V1.

Enforces UTC timestamps, preserves missing values as None (never fake 0),
checks that the 6 fixed scenario probabilities sum to 1.0, and guarantees
monotonicity on the target-attainment ladder.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from orb.core.assets import Horizon, Venue


def _require_utc(value: datetime) -> datetime:
    """Reject timezone-naive datetimes and normalize to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timestamp must include timezone info (UTC).")
    return value.astimezone(timezone.utc)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ----------------------------------------------------------------------
# Outcome & Scenario Enums
# ----------------------------------------------------------------------


class TerminalClass(str, Enum):
    """3-way terminal outcome using theta_term."""

    UP = "up"
    RANGE = "range"
    DOWN = "down"


class ScenarioClass(str, Enum):
    """6 fixed, mutually exclusive scenarios from docs/v1_spec.md."""

    WHIPSAW = "whipsaw"
    RISE_AND_HOLD = "rise_and_hold"
    RISE_THEN_REVERSE = "rise_then_reverse"
    FALL_AND_HOLD = "fall_and_hold"
    FALL_THEN_RECOVER = "fall_then_recover"
    RANGE = "range"


# ----------------------------------------------------------------------
# Market Data Schemas (Stored in PostgreSQL)
# ----------------------------------------------------------------------


class Candle1m(BaseModel):
    """Standard 1-minute trade candle (OHLCV + taker buy flow)."""

    venue: Venue
    symbol: str
    open_time_utc: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume_base: float = Field(ge=0)
    volume_quote: float = Field(ge=0)
    taker_buy_base: Optional[float] = Field(default=None, ge=0)
    taker_buy_quote: Optional[float] = Field(default=None, ge=0)
    trade_count: Optional[int] = Field(default=None, ge=0)
    is_complete: bool = True
    ingested_at_utc: datetime = Field(default_factory=_utc_now)

    @field_validator("open_time_utc", "ingested_at_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class MarkCandle1m(BaseModel):
    """1-minute mark-price candle (Binance mark price is V1 reference price)."""

    venue: Venue
    symbol: str
    open_time_utc: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    is_complete: bool = True
    ingested_at_utc: datetime = Field(default_factory=_utc_now)

    @field_validator("open_time_utc", "ingested_at_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class FundingRate(BaseModel):
    """Settled or predicted funding rate with explicit interval length."""

    venue: Venue
    symbol: str
    funding_time_utc: datetime
    rate: float
    is_settled: bool
    funding_interval_hours: int = Field(gt=0)
    ingested_at_utc: datetime = Field(default_factory=_utc_now)

    @field_validator("funding_time_utc", "ingested_at_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class MarketContext1m(BaseModel):
    """1-minute derivatives snapshot: OI (base & USD), mark/index/oracle, basis."""

    venue: Venue
    symbol: str
    minute_utc: datetime
    mark_price: Optional[float] = Field(default=None, gt=0)
    index_price: Optional[float] = Field(default=None, gt=0)
    oracle_price: Optional[float] = Field(default=None, gt=0)
    open_interest_base: Optional[float] = Field(default=None, ge=0)
    open_interest_usd: Optional[float] = Field(default=None, ge=0)
    predicted_funding_rate: Optional[float] = None
    basis_bps: Optional[float] = None
    is_complete: bool = True
    ingested_at_utc: datetime = Field(default_factory=_utc_now)

    @field_validator("minute_utc", "ingested_at_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class OrderbookSummary1m(BaseModel):
    """Stream-computed 1-minute order-book & liquidity summary (never single-snapshot)."""

    venue: Venue
    symbol: str
    minute_utc: datetime
    spread_bps_min: Optional[float] = Field(default=None, ge=0)
    spread_bps_median: Optional[float] = Field(default=None, ge=0)
    spread_bps_max: Optional[float] = Field(default=None, ge=0)
    spread_bps_close: Optional[float] = Field(default=None, ge=0)
    best_bid_size_median: Optional[float] = Field(default=None, ge=0)
    best_ask_size_median: Optional[float] = Field(default=None, ge=0)
    bid_depth_10bps_median: Optional[float] = Field(default=None, ge=0)
    ask_depth_10bps_median: Optional[float] = Field(default=None, ge=0)
    bid_withdrawal_count: int = Field(default=0, ge=0)
    ask_withdrawal_count: int = Field(default=0, ge=0)
    bid_replenish_count: int = Field(default=0, ge=0)
    ask_replenish_count: int = Field(default=0, ge=0)
    update_count: int = Field(default=0, ge=0)
    is_complete: bool = True
    ingested_at_utc: datetime = Field(default_factory=_utc_now)

    @field_validator("minute_utc", "ingested_at_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class TradeFlow1m(BaseModel):
    """Per-minute aggressive buy/sell volume and CVD delta."""

    venue: Venue
    symbol: str
    minute_utc: datetime
    buy_volume_usd: Optional[float] = Field(default=None, ge=0)
    sell_volume_usd: Optional[float] = Field(default=None, ge=0)
    cvd_delta_usd: Optional[float] = None
    trade_count: Optional[int] = Field(default=None, ge=0)
    largest_trade_usd: Optional[float] = Field(default=None, ge=0)
    is_complete: bool = True
    ingested_at_utc: datetime = Field(default_factory=_utc_now)

    @field_validator("minute_utc", "ingested_at_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class LiquidationEvent(BaseModel):
    """Forced liquidation event (Binance forceOrder is throttled to 1/sec/symbol)."""

    venue: Venue
    symbol: str
    event_time_utc: datetime
    side: Literal["buy", "sell"]
    price: float = Field(gt=0)
    qty_base: float = Field(gt=0)
    notional_usd: float = Field(gt=0)
    is_throttled: bool = True
    ingested_at_utc: datetime = Field(default_factory=_utc_now)

    @field_validator("event_time_utc", "ingested_at_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


# ----------------------------------------------------------------------
# Prediction, Reversal & Outcome Schemas (Append-Only)
# ----------------------------------------------------------------------


class ScenarioProbabilities(BaseModel):
    """Mutually exclusive probabilities for the 6 fixed scenarios (must sum to 1.0)."""

    whipsaw: float = Field(ge=0.0, le=1.0)
    rise_and_hold: float = Field(ge=0.0, le=1.0)
    rise_then_reverse: float = Field(ge=0.0, le=1.0)
    fall_and_hold: float = Field(ge=0.0, le=1.0)
    fall_then_recover: float = Field(ge=0.0, le=1.0)
    range: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum_to_one(self) -> "ScenarioProbabilities":
        total = (
            self.whipsaw
            + self.rise_and_hold
            + self.rise_then_reverse
            + self.fall_and_hold
            + self.fall_then_recover
            + self.range
        )
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"The 6 scenario probabilities must sum to 1.0 (got {total:.6f})."
            )
        return self

    @property
    def reversal_readout(self) -> dict[str, float]:
        """Dedicated pre-move reversal readout required by docs/v1_spec.md §4.1."""
        return {
            "rise_then_reverse": self.rise_then_reverse,
            "fall_then_recover": self.fall_then_recover,
            "whipsaw": self.whipsaw,
            "total_reversal_risk": (
                self.rise_then_reverse + self.fall_then_recover + self.whipsaw
            ),
        }


class TargetLadderLevel(BaseModel):
    """One rung on the non-exclusive target-attainment ladder."""

    sigma_multiple: float = Field(gt=0)
    target_price: float = Field(gt=0)
    probability: float = Field(ge=0.0, le=1.0)


class TargetLadder(BaseModel):
    """Separate non-exclusive upside & downside price-target probabilities."""

    upside: list[TargetLadderLevel]
    downside: list[TargetLadderLevel]

    @model_validator(mode="after")
    def validate_ladder_order_and_monotonicity(self) -> "TargetLadder":
        for side_name, levels in (("upside", self.upside), ("downside", self.downside)):
            if not levels:
                raise ValueError(f"TargetLadder.{side_name} must not be empty.")
            for i in range(len(levels) - 1):
                if levels[i + 1].sigma_multiple <= levels[i].sigma_multiple:
                    raise ValueError(
                        f"TargetLadder.{side_name} must be sorted by strictly increasing sigma_multiple."
                    )
                if levels[i + 1].probability > levels[i].probability + 1e-9:
                    raise ValueError(
                        f"TargetLadder.{side_name} violates monotonicity: "
                        f"farther target ({levels[i + 1].sigma_multiple}σ) has higher "
                        f"probability ({levels[i + 1].probability}) than nearer target "
                        f"({levels[i].sigma_multiple}σ, {levels[i].probability})."
                    )
        return self


class PredictionRecord(BaseModel):
    """Immutable forecast issued at t0 (never overwritten after creation)."""

    prediction_id: str = Field(default_factory=lambda: str(uuid4()))
    model_version: str
    feature_version: str
    vol_model_version: str
    symbol: str
    horizon: Horizon
    issued_at_utc: datetime
    window_end_utc: datetime
    reference_price: float = Field(gt=0)
    sigma_h: float = Field(gt=0)
    k_terminal: float = Field(gt=0)
    k_scenario: float = Field(gt=0)
    alpha: float = Field(default=0.5, gt=0)
    theta_term: float = Field(gt=0)
    theta_scen: float = Field(gt=0)
    theta_act: float = Field(gt=0)
    scenario_probs: ScenarioProbabilities
    target_ladder: TargetLadder
    eligibility_passed: bool
    eligibility_reason: Optional[str] = None
    top_features: dict[str, float] = Field(default_factory=dict)
    data_quality: dict[str, Any] = Field(default_factory=dict)

    @field_validator("issued_at_utc", "window_end_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class ReversalTouchForecast(BaseModel):
    """Separate forecast appended when price first touches +theta_scen or -theta_scen."""

    touch_forecast_id: str = Field(default_factory=lambda: str(uuid4()))
    parent_prediction_id: str
    model_version: str
    symbol: str
    horizon: Horizon
    touched_side: Literal["upper", "lower"]
    touched_at_utc: datetime
    window_end_utc: datetime
    touch_price: float = Field(gt=0)
    prob_reverse_half: float = Field(ge=0.0, le=1.0)
    prob_reverse_past_start: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_features: dict[str, float] = Field(default_factory=dict)
    data_quality: dict[str, Any] = Field(default_factory=dict)

    @field_validator("touched_at_utc", "window_end_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class PredictionOutcome(BaseModel):
    """Realized outcome stored separately from the immutable PredictionRecord."""

    prediction_id: str
    scored_at_utc: datetime = Field(default_factory=_utc_now)
    end_price: float = Field(gt=0)
    terminal_return: float
    terminal_class: TerminalClass
    scenario_class_alpha_05: ScenarioClass
    scenario_class_alpha_10: ScenarioClass
    max_up_excursion: float = Field(ge=0.0)
    max_down_excursion: float = Field(le=0.0)
    max_price: float = Field(gt=0)
    min_price: float = Field(gt=0)
    time_of_max_utc: datetime
    time_of_min_utc: datetime
    reversed_past_start_intrawindow: bool
    reversed_past_start_at_end: bool
    upside_ladder_hits: dict[str, bool] = Field(default_factory=dict)
    downside_ladder_hits: dict[str, bool] = Field(default_factory=dict)

    @field_validator("scored_at_utc", "time_of_max_utc", "time_of_min_utc")
    @classmethod
    def check_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)


class RecorderHealth(BaseModel):
    """Feed health record used for monitoring and Telegram stale-feed alerts."""

    venue: Venue
    stream_name: str
    checked_at_utc: datetime = Field(default_factory=_utc_now)
    last_event_utc: Optional[datetime] = None
    ingestion_lag_ms: Optional[float] = Field(default=None, ge=0)
    dropped_events: int = Field(default=0, ge=0)
    reconnect_count: int = Field(default=0, ge=0)
    status: Literal["ok", "degraded", "stale"]

    @field_validator("checked_at_utc")
    @classmethod
    def check_checked_utc(cls, v: datetime) -> datetime:
        return _require_utc(v)

    @field_validator("last_event_utc")
    @classmethod
    def check_last_event_utc(cls, v: Optional[datetime]) -> Optional[datetime]:
        return _require_utc(v) if v is not None else None