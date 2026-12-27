"""Unit tests for ORB V1 core settings, asset registry, and canonical schemas."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orb.core import (
    ALL_ASSETS,
    AssetTier,
    Candle1m,
    Horizon,
    MarketContext1m,
    ScenarioProbabilities,
    Settings,
    TargetLadder,
    TargetLadderLevel,
    Venue,
    from_venue_symbol,
    get_asset,
    get_assets_by_tier,
    get_full_l2_assets,
)


def test_frozen_v1_constants() -> None:
    settings = Settings()
    assert settings.cost_floor == pytest.approx(0.0015)
    assert settings.alpha_primary == pytest.approx(0.5)
    assert settings.alpha_sensitivity == pytest.approx(1.0)
    assert settings.sol_l2_binance_speed_ms == 250
    assert settings.target_ladder_sigmas == (0.25, 0.5, 1.0, 1.5, 2.0)
    assert settings.holdout_start_utc == datetime(2026, 7, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert settings.holdout_end_utc == datetime(2026, 12, 23, 23, 59, 59, tzinfo=timezone.utc)


def test_asset_universe_and_tiers() -> None:
    assert len(ALL_ASSETS) == 13
    assert [a.symbol for a in get_assets_by_tier(AssetTier.PRIMARY)] == ["BTC", "ETH", "SOL"]
    assert [a.symbol for a in get_assets_by_tier(AssetTier.SHADOW)] == ["XRP", "HYPE", "ZEC", "DOGE"]
    assert [a.symbol for a in get_assets_by_tier(AssetTier.COLLECTION)] == [
        "SUI",
        "AVAX",
        "LINK",
        "NEAR",
        "ARB",
        "OP",
    ]


def test_only_sol_captures_full_l2_in_v1() -> None:
    l2_assets = get_full_l2_assets()
    assert [a.symbol for a in l2_assets] == ["SOL"]
    assert get_asset("BTC").is_market_factor is True


def test_venue_symbol_roundtrip() -> None:
    for asset in ALL_ASSETS:
        assert from_venue_symbol(Venue.BINANCE, asset.binance_symbol) == asset
        assert from_venue_symbol(Venue.HYPERLIQUID, asset.hyperliquid_symbol) == asset


def test_horizons() -> None:
    assert Horizon.H1.hours == 1 and Horizon.H1.is_primary is True
    assert Horizon.H4.hours == 4 and Horizon.H4.is_primary is True
    assert Horizon.H24.hours == 24 and Horizon.H24.is_primary is False


def test_scenario_probabilities_must_sum_to_one() -> None:
    valid = ScenarioProbabilities(
        whipsaw=0.05,
        rise_and_hold=0.30,
        rise_then_reverse=0.10,
        fall_and_hold=0.30,
        fall_then_recover=0.10,
        range=0.15,
    )
    assert valid.reversal_readout["total_reversal_risk"] == pytest.approx(0.25)

    with pytest.raises(ValidationError):
        ScenarioProbabilities(
            whipsaw=0.10,
            rise_and_hold=0.30,
            rise_then_reverse=0.10,
            fall_and_hold=0.30,
            fall_then_recover=0.10,
            range=0.20,  # sums to 1.10
        )


def test_target_ladder_enforces_monotonic_probabilities() -> None:
    valid_ladder = TargetLadder(
        upside=[
            TargetLadderLevel(sigma_multiple=0.25, target_price=100.25, probability=0.80),
            TargetLadderLevel(sigma_multiple=0.50, target_price=100.50, probability=0.62),
            TargetLadderLevel(sigma_multiple=1.00, target_price=101.00, probability=0.32),
        ],
        downside=[
            TargetLadderLevel(sigma_multiple=0.25, target_price=99.75, probability=0.79),
            TargetLadderLevel(sigma_multiple=0.50, target_price=99.50, probability=0.60),
        ],
    )
    assert len(valid_ladder.upside) == 3

    # Farther target cannot have higher probability than nearer target
    with pytest.raises(ValidationError):
        TargetLadder(
            upside=[
                TargetLadderLevel(sigma_multiple=0.25, target_price=100.25, probability=0.50),
                TargetLadderLevel(sigma_multiple=0.50, target_price=100.50, probability=0.70),
            ],
            downside=[
                TargetLadderLevel(sigma_multiple=0.25, target_price=99.75, probability=0.79),
            ],
        )


def test_naive_timestamp_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Candle1m(
            venue=Venue.BINANCE,
            symbol="SOL",
            open_time_utc=datetime(2026, 12, 26, 12, 0, 0),  # missing tzinfo
            open=200.0,
            high=201.0,
            low=199.5,
            close=200.5,
            volume_base=100.0,
            volume_quote=20050.0,
        )


def test_missing_market_values_stay_none() -> None:
    ctx = MarketContext1m(
        venue=Venue.HYPERLIQUID,
        symbol="SOL",
        minute_utc=datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert ctx.open_interest_usd is None
    assert ctx.mark_price is None
    assert ctx.predicted_funding_rate is None