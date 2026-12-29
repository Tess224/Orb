"""Strictly causal feature engineering for Phase 2 (hourly + touch-reversal).

Implements the five research feature families from docs/v1_spec.md and the
Master Blueprint:
- Volatility & calendar (Benchmark 3: vol_only)
- Historical price / chart patterns (Model A: model_a_chart)
- Derivatives & market structure (Model B: model_b_deriv)
- Volume, aggressive order flow & BTC context (Model C: model_c_flow)
- Combined without chart patterns (Model D: model_d_no_chart)
- Full combined with coin-specific context (Model E: model_e_full)
- Minute-level clues up to the exact touch minute (After-Touch Reversal model)

Every single feature at timestamp t uses strictly observations available <= t.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

HOUR_MS = 3_600_000
MIN_MS = 60_000
EPS = 1e-12

# ----------------------------------------------------------------------
# Feature Family Definitions (Single Source of Truth for Step 2.4B)
# ----------------------------------------------------------------------

VOL_FEATURES: tuple[str, ...] = (
    "rv_1h",
    "rv_4h",
    "rv_24h",
    "rv_168h",
    "vol_ratio_1h_24h",
    "vol_ratio_24h_168h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
)

CHART_FEATURES: tuple[str, ...] = (
    "ret_1h",
    "ret_4h",
    "ret_12h",
    "ret_24h",
    "ret_72h",
    "ret_168h",
    "ret_1h_norm",
    "ret_4h_norm",
    "ret_24h_norm",
    "ret_168h_norm",
    "body_to_range_1h",
    "upper_wick_ratio_1h",
    "lower_wick_ratio_1h",
    "body_to_range_4h_avg",
    "upper_wick_4h_avg",
    "lower_wick_4h_avg",
    "ret_accel_1h_4h",
    "consec_dir_hours",
    "pos_in_24h_range",
    "pos_in_168h_range",
    "dist_high_24h_vol",
    "dist_low_24h_vol",
    "range_comp_24h_168h",
    "sign_flips_24h",
    "trend_efficiency_24h",
)

DERIV_FEATURES: tuple[str, ...] = (
    "funding_rate",
    "funding_zscore_14d",
    "funding_chg_8h",
    "funding_chg_24h",
    "oi_chg_1h",
    "oi_chg_4h",
    "oi_chg_24h",
    "oi_zscore_7d",
    "ret_oi_quad_1h",
    "ret_oi_quad_4h",
    "basis_bps",
    "basis_chg_4h",
    "toptrader_ls_ratio",
    "toptrader_ls_chg_4h",
    "account_ls_ratio",
    "taker_ls_vol_ratio",
)

FLOW_FEATURES: tuple[str, ...] = (
    "taker_buy_ratio_1h",
    "taker_buy_ratio_4h",
    "taker_buy_ratio_24h",
    "cvd_norm_1h",
    "cvd_norm_4h",
    "cvd_norm_24h",
    "vol_spike_1h_24h",
    "vol_spike_4h_168h",
    "trade_count_spike_1h_24h",
    "price_cvd_div_1h",
    "price_cvd_div_4h",
)

CROSS_MARKET_FEATURES: tuple[str, ...] = (
    "btc_ret_1h_norm",
    "btc_ret_4h_norm",
    "btc_ret_24h_norm",
    "btc_vol_ratio_1h_24h",
    "btc_cvd_norm_4h",
    "btc_funding_rate",
    "rel_btc_ret_4h",
    "rel_btc_ret_24h",
)

COIN_ID_FEATURES: tuple[str, ...] = (
    "is_btc",
    "is_eth",
    "is_sol",
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "vol_only": VOL_FEATURES,
    "model_a_chart": CHART_FEATURES,
    "model_b_deriv": DERIV_FEATURES,
    "model_c_flow": FLOW_FEATURES + CROSS_MARKET_FEATURES,
    "model_d_no_chart": VOL_FEATURES + DERIV_FEATURES + FLOW_FEATURES + CROSS_MARKET_FEATURES,
    "model_e_full": (
        VOL_FEATURES
        + CHART_FEATURES
        + DERIV_FEATURES
        + FLOW_FEATURES
        + CROSS_MARKET_FEATURES
        + COIN_ID_FEATURES
    ),
}

TOUCH_FEATURES: tuple[str, ...] = (
    "minutes_remaining",
    "frac_window_remaining",
    "is_upper_touch",
    "overshoot_ratio",
    "dir_flow_last_3m",
    "dir_flow_last_10m",
    "flow_fade_3m_vs_10m",
    "vol_fade_3m_vs_10m",
    "touch_candle_wick_rejection",
    "touch_candle_body_dir",
    "ret_last_1m_dir",
    "ret_last_5m_dir",
    "effort_vs_result_5m",
    "oi_chg_15m_to_touch",
    "oi_chg_60m_to_touch",
    "funding_rate",
    "funding_zscore_14d",
    "vol_ratio_1h_24h",
    "is_btc",
    "is_eth",
    "is_sol",
)


def _safe_div(num: np.ndarray | pd.Series, den: np.ndarray | pd.Series) -> np.ndarray:
    n = np.asarray(num, dtype=np.float64)
    d = np.asarray(den, dtype=np.float64)
    out = np.full(n.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(n) & np.isfinite(d) & (np.abs(d) > EPS)
    out[ok] = n[ok] / d[ok]
    return out


def _consecutive_direction_streak(ret_1h: np.ndarray, max_abs: int = 12) -> np.ndarray:
    """Count consecutive up (+) or down (-) valid hourly returns strictly causally."""
    out = np.full(len(ret_1h), np.nan, dtype=np.float64)
    streak = 0
    for i, r in enumerate(ret_1h):
        if not np.isfinite(r):
            streak = 0
            continue
        if r > 0:
            streak = streak + 1 if streak > 0 else 1
        elif r < 0:
            streak = streak - 1 if streak < 0 else -1
        else:
            streak = 0
        streak = max(-max_abs, min(max_abs, streak))
        out[i] = float(streak)
    return out


# ----------------------------------------------------------------------
# 1. Load Raw Hourly Aligned Inputs from Parquet via DuckDB
# ----------------------------------------------------------------------


def load_hourly_feature_inputs(
    hist_root: Path,
    symbol: str,
    end_before_utc: datetime,
    min_minutes_per_hour: int = 55,
) -> pd.DataFrame:
    """Aggregate 1m trade/mark candles and as-of join index, funding, and 5m metrics.

    Every row is keyed by decision_time_ms (UTC ms top-of-hour) and contains ONLY
    data strictly closed/published <= decision_time_ms.
    """
    end_ms = int(end_before_utc.astimezone(timezone.utc).timestamp() * 1000)

    k1_glob = hist_root / "klines_1m" / f"symbol={symbol}" / "*.parquet"
    m1_glob = hist_root / "mark_klines_1m" / f"symbol={symbol}" / "*.parquet"
    ix_glob = hist_root / "index_klines_1h" / f"symbol={symbol}" / "*.parquet"
    fn_glob = hist_root / "funding_rate" / f"symbol={symbol}" / "*.parquet"
    ox_glob = hist_root / "metrics_5m" / f"symbol={symbol}" / "*.parquet"

    con = duckdb.connect()
    try:
        # Hourly trade candles + aggressive taker volume (closed at hour_start + 1h)
        df_k = con.execute(
            f"""
            SELECT
                ((open_time_ms // {HOUR_MS}) * {HOUR_MS}) + {HOUR_MS} AS decision_time_ms,
                COUNT(*) AS trade_min_count,
                arg_min(open, open_time_ms) AS open,
                MAX(high) AS high,
                MIN(low) AS low,
                arg_max(close, open_time_ms) AS close,
                SUM(volume_quote) AS volume_quote,
                SUM(taker_buy_quote) AS taker_buy_quote,
                SUM(trade_count) AS trade_count
            FROM read_parquet('{k1_glob}')
            WHERE open_time_ms < {end_ms} AND open > 0 AND close > 0
            GROUP BY 1
            ORDER BY 1
            """
        ).df()

        # Hourly 5m realized variance & mark close (strictly from mark_klines_1m)
        df_m = con.execute(
            f"""
            WITH raw_1m AS (
                SELECT
                    open_time_ms,
                    open,
                    close,
                    (open_time_ms // 300000) * 300000 AS bucket_5m,
                    (open_time_ms // {HOUR_MS}) * {HOUR_MS} AS hour_start_ms
                FROM read_parquet('{m1_glob}')
                WHERE open_time_ms < {end_ms} AND open > 0 AND close > 0
            ),
            bars_5m AS (
                SELECT
                    bucket_5m,
                    (bucket_5m // {HOUR_MS}) * {HOUR_MS} AS hour_start_ms,
                    arg_min(open, open_time_ms) AS open_5m,
                    arg_max(close, open_time_ms) AS close_5m
                FROM raw_1m
                GROUP BY bucket_5m
            ),
            ret_5m AS (
                SELECT
                    hour_start_ms,
                    CASE
                        WHEN LAG(bucket_5m) OVER (ORDER BY bucket_5m) = bucket_5m - 300000
                        THEN LN(close_5m / LAG(close_5m) OVER (ORDER BY bucket_5m))
                        ELSE LN(close_5m / open_5m)
                    END AS r5
                FROM bars_5m
            ),
            rv_1h AS (
                SELECT hour_start_ms, COUNT(*) AS bins_5m, SUM(r5 * r5) AS rv_5m
                FROM ret_5m
                GROUP BY hour_start_ms
            ),
            mark_1h AS (
                SELECT
                    hour_start_ms,
                    COUNT(*) AS mark_min_count,
                    arg_max(close, open_time_ms) AS mark_close
                FROM raw_1m
                GROUP BY hour_start_ms
            )
            SELECT
                m.hour_start_ms + {HOUR_MS} AS decision_time_ms,
                m.mark_min_count,
                COALESCE(r.bins_5m, 0) AS bins_5m,
                m.mark_close,
                r.rv_5m
            FROM mark_1h m
            LEFT JOIN rv_1h r ON m.hour_start_ms = r.hour_start_ms
            ORDER BY 1
            """
        ).df()

        # Hourly index close (closed at open_time_ms + 1h)
        df_ix = con.execute(
            f"""
            SELECT
                open_time_ms + {HOUR_MS} AS decision_time_ms,
                close AS index_close
            FROM read_parquet('{ix_glob}')
            WHERE open_time_ms < {end_ms} AND close > 0
            ORDER BY 1
            """
        ).df()

        # Settled funding history (available at funding_time_ms)
        df_fn = con.execute(
            f"""
            SELECT funding_time_ms, funding_rate
            FROM read_parquet('{fn_glob}')
            WHERE funding_time_ms <= {end_ms}
            ORDER BY 1
            """
        ).df()

        # 5-minute Open Interest & L/S ratios (available at time_ms)
        df_ox = con.execute(
            f"""
            SELECT
                time_ms,
                sum_open_interest_value AS oi_value,
                count_toptrader_long_short_ratio AS toptrader_ls_ratio,
                count_long_short_ratio AS account_ls_ratio,
                sum_taker_long_short_vol_ratio AS taker_ls_vol_ratio
            FROM read_parquet('{ox_glob}')
            WHERE time_ms <= {end_ms}
            ORDER BY 1
            """
        ).df()
    finally:
        con.close()

    # Complete UTC hourly ms grid (missing hours stay NaN, never skipped or zero-filled)
    start_ms = int(min(df_k["decision_time_ms"].iloc[0], df_m["decision_time_ms"].iloc[0]))
    stop_ms = int(max(df_k["decision_time_ms"].iloc[-1], df_m["decision_time_ms"].iloc[-1]))
    grid = pd.DataFrame(
        {"decision_time_ms": np.arange(start_ms, stop_ms + HOUR_MS, HOUR_MS, dtype=np.int64)}
    )

    df = grid.merge(df_k, on="decision_time_ms", how="left")
    df = df.merge(df_m, on="decision_time_ms", how="left")
    df = df.merge(df_ix, on="decision_time_ms", how="left")

    # Enforce >= 55/60 minute completeness on hourly bars
    k_ok = df["trade_min_count"].fillna(0) >= min_minutes_per_hour
    for col in ("open", "high", "low", "close", "volume_quote", "taker_buy_quote", "trade_count"):
        df[col] = np.where(k_ok, df[col], np.nan)

    m_ok = (df["mark_min_count"].fillna(0) >= min_minutes_per_hour) & (df["bins_5m"].fillna(0) >= 11)
    df["mark_close"] = np.where(m_ok, df["mark_close"], np.nan)
    df["rv_5m"] = np.where(m_ok & (df["rv_5m"] > 0), df["rv_5m"], np.nan)

    # Strictly backward as-of joins (<= decision_time_ms)
    if not df_fn.empty:
        df_fn = df_fn.drop_duplicates("funding_time_ms", keep="last").sort_values("funding_time_ms")
        df_fn["funding_time_ms"] = df_fn["funding_time_ms"].astype(np.int64)
        df = pd.merge_asof(
            df,
            df_fn,
            left_on="decision_time_ms",
            right_on="funding_time_ms",
            direction="backward",
            tolerance=24 * HOUR_MS,
        ).drop(columns=["funding_time_ms"])
    else:
        df["funding_rate"] = np.nan

    if not df_ox.empty:
        df_ox = df_ox.drop_duplicates("time_ms", keep="last").sort_values("time_ms")
        df_ox["time_ms"] = df_ox["time_ms"].astype(np.int64)
        df = pd.merge_asof(
            df,
            df_ox,
            left_on="decision_time_ms",
            right_on="time_ms",
            direction="backward",
            tolerance=HOUR_MS,
        ).drop(columns=["time_ms"])
    else:
        for col in ("oi_value", "toptrader_ls_ratio", "account_ls_ratio", "taker_ls_vol_ratio"):
            df[col] = np.nan

    df["symbol"] = symbol.upper()
    return df


# ----------------------------------------------------------------------
# 2. Pure Causal Hourly Feature Computation (Unit-Tested for Zero Leakage)
# ----------------------------------------------------------------------


def compute_hourly_features_from_frame(df_in: pd.DataFrame) -> pd.DataFrame:
    """Compute Volatility, Chart, Derivatives, Flow, and Coin-ID features causally.

    Expects a complete hourly grid sorted ascending by decision_time_ms.
    """
    df = df_in.sort_values("decision_time_ms").reset_index(drop=True)
    out = pd.DataFrame(
        {
            "symbol": df["symbol"].astype(str),
            "decision_time_ms": df["decision_time_ms"].astype(np.int64),
        }
    )

    ts_utc = pd.to_datetime(df["decision_time_ms"], unit="ms", utc=True)
    hour = ts_utc.dt.hour.to_numpy(dtype=np.float64)
    dow = ts_utc.dt.day_of_week.to_numpy(dtype=np.float64)

    # --- A. Volatility & Calendar ---
    rv_5m = df["rv_5m"].astype(np.float64)
    rv_1h = np.sqrt(rv_5m)
    rv_4h = np.sqrt(rv_5m.rolling(4, min_periods=3).sum())
    rv_24h = np.sqrt(rv_5m.rolling(24, min_periods=18).sum())
    rv_168h = np.sqrt(rv_5m.rolling(168, min_periods=120).sum())

    out["rv_1h"] = rv_1h
    out["rv_4h"] = rv_4h
    out["rv_24h"] = rv_24h
    out["rv_168h"] = rv_168h
    out["vol_ratio_1h_24h"] = np.clip(_safe_div(rv_1h, rv_24h / np.sqrt(24.0)), 0.0, 10.0)
    out["vol_ratio_24h_168h"] = np.clip(_safe_div(rv_24h, rv_168h / np.sqrt(7.0)), 0.0, 10.0)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["is_weekend"] = (dow >= 5).astype(np.float64)

    # --- B. Historical Chart Patterns (Model A) ---
    o = df["open"].astype(np.float64)
    h = df["high"].astype(np.float64)
    lo = df["low"].astype(np.float64)
    c = df["close"].astype(np.float64)

    ret_1h = np.log(_safe_div(c, c.shift(1)))
    ret_1h_s = pd.Series(ret_1h)
    ret_4h = np.log(_safe_div(c, c.shift(4)))
    ret_12h = np.log(_safe_div(c, c.shift(12)))
    ret_24h = np.log(_safe_div(c, c.shift(24)))
    ret_72h = np.log(_safe_div(c, c.shift(72)))
    ret_168h = np.log(_safe_div(c, c.shift(168)))

    out["ret_1h"] = ret_1h
    out["ret_4h"] = ret_4h
    out["ret_12h"] = ret_12h
    out["ret_24h"] = ret_24h
    out["ret_72h"] = ret_72h
    out["ret_168h"] = ret_168h

    ret_1h_norm = np.clip(_safe_div(ret_1h, rv_1h), -10.0, 10.0)
    ret_4h_norm = np.clip(_safe_div(ret_4h, rv_4h), -10.0, 10.0)
    ret_24h_norm = np.clip(_safe_div(ret_24h, rv_24h), -10.0, 10.0)
    ret_168h_norm = np.clip(_safe_div(ret_168h, rv_168h), -10.0, 10.0)
    out["ret_1h_norm"] = ret_1h_norm
    out["ret_4h_norm"] = ret_4h_norm
    out["ret_24h_norm"] = ret_24h_norm
    out["ret_168h_norm"] = ret_168h_norm

    candle_range = h - lo
    body_to_range = pd.Series(np.clip(_safe_div(c - o, candle_range), -1.0, 1.0))
    upper_wick = pd.Series(np.clip(_safe_div(h - np.maximum(o, c), candle_range), 0.0, 1.0))
    lower_wick = pd.Series(np.clip(_safe_div(np.minimum(o, c) - lo, candle_range), 0.0, 1.0))

    out["body_to_range_1h"] = body_to_range
    out["upper_wick_ratio_1h"] = upper_wick
    out["lower_wick_ratio_1h"] = lower_wick
    out["body_to_range_4h_avg"] = body_to_range.rolling(4, min_periods=3).mean()
    out["upper_wick_4h_avg"] = upper_wick.rolling(4, min_periods=3).mean()
    out["lower_wick_4h_avg"] = lower_wick.rolling(4, min_periods=3).mean()

    out["ret_accel_1h_4h"] = ret_1h - (ret_4h / 4.0)
    out["consec_dir_hours"] = _consecutive_direction_streak(ret_1h)

    high_24h = h.rolling(24, min_periods=18).max()
    low_24h = lo.rolling(24, min_periods=18).min()
    high_168h = h.rolling(168, min_periods=120).max()
    low_168h = lo.rolling(168, min_periods=120).min()

    out["pos_in_24h_range"] = np.clip(_safe_div(c - low_24h, high_24h - low_24h), 0.0, 1.0)
    out["pos_in_168h_range"] = np.clip(_safe_div(c - low_168h, high_168h - low_168h), 0.0, 1.0)
    out["dist_high_24h_vol"] = np.clip(_safe_div(c - high_24h, c * rv_24h), -10.0, 0.0)
    out["dist_low_24h_vol"] = np.clip(_safe_div(c - low_24h, c * rv_24h), 0.0, 10.0)
    out["range_comp_24h_168h"] = np.clip(
        _safe_div(high_24h - low_24h, high_168h - low_168h), 0.0, 1.0
    )

    sign_s = np.sign(ret_1h_s)
    flipped = ((sign_s * sign_s.shift(1)) < 0).astype(np.float64)
    flipped = flipped.where(ret_1h_s.notna() & ret_1h_s.shift(1).notna())
    out["sign_flips_24h"] = flipped.rolling(24, min_periods=18).mean()

    abs_ret_sum_24h = ret_1h_s.abs().rolling(24, min_periods=18).sum()
    out["trend_efficiency_24h"] = np.clip(_safe_div(np.abs(ret_24h), abs_ret_sum_24h), 0.0, 1.0)

    # --- C. Derivatives & Market Structure (Model B) ---
    fund = df["funding_rate"].astype(np.float64)
    fund_mean_14d = fund.rolling(336, min_periods=168).mean()
    fund_std_14d = fund.rolling(336, min_periods=168).std()
    out["funding_rate"] = fund
    out["funding_zscore_14d"] = np.clip(_safe_div(fund - fund_mean_14d, fund_std_14d), -10.0, 10.0)
    out["funding_chg_8h"] = fund - fund.shift(8)
    out["funding_chg_24h"] = fund - fund.shift(24)

    oi = df["oi_value"].astype(np.float64)
    oi_chg_1h = np.clip(_safe_div(oi - oi.shift(1), oi.shift(1)), -0.5, 0.5)
    oi_chg_4h = np.clip(_safe_div(oi - oi.shift(4), oi.shift(4)), -1.0, 1.0)
    oi_chg_24h = np.clip(_safe_div(oi - oi.shift(24), oi.shift(24)), -2.0, 2.0)
    oi_chg_4h_s = pd.Series(oi_chg_4h)
    out["oi_chg_1h"] = oi_chg_1h
    out["oi_chg_4h"] = oi_chg_4h
    out["oi_chg_24h"] = oi_chg_24h
    out["oi_zscore_7d"] = np.clip(
        _safe_div(
            oi_chg_4h_s - oi_chg_4h_s.rolling(168, min_periods=72).mean(),
            oi_chg_4h_s.rolling(168, min_periods=72).std(),
        ),
        -10.0,
        10.0,
    )
    out["ret_oi_quad_1h"] = ret_1h_norm * oi_chg_1h
    out["ret_oi_quad_4h"] = ret_4h_norm * oi_chg_4h

    mark_c = df["mark_close"].astype(np.float64)
    idx_c = df["index_close"].astype(np.float64)
    basis_bps = pd.Series(np.clip(_safe_div(mark_c - idx_c, idx_c) * 10_000.0, -200.0, 200.0))
    out["basis_bps"] = basis_bps
    out["basis_chg_4h"] = basis_bps - basis_bps.shift(4)

    tt_ls = df["toptrader_ls_ratio"].astype(np.float64)
    out["toptrader_ls_ratio"] = tt_ls
    out["toptrader_ls_chg_4h"] = tt_ls - tt_ls.shift(4)
    out["account_ls_ratio"] = df["account_ls_ratio"].astype(np.float64)
    out["taker_ls_vol_ratio"] = df["taker_ls_vol_ratio"].astype(np.float64)

    # --- D. Volume & Aggressive Order Flow (Model C) ---
    vq = df["volume_quote"].astype(np.float64)
    tbq = df["taker_buy_quote"].astype(np.float64)
    tc = df["trade_count"].astype(np.float64)

    tbr_1h = np.clip(_safe_div(tbq, vq), 0.0, 1.0)
    tbr_4h = np.clip(
        _safe_div(tbq.rolling(4, min_periods=3).sum(), vq.rolling(4, min_periods=3).sum()),
        0.0,
        1.0,
    )
    tbr_24h = np.clip(
        _safe_div(tbq.rolling(24, min_periods=18).sum(), vq.rolling(24, min_periods=18).sum()),
        0.0,
        1.0,
    )
    cvd_1h = 2.0 * tbr_1h - 1.0
    cvd_4h = 2.0 * tbr_4h - 1.0
    cvd_24h = 2.0 * tbr_24h - 1.0

    out["taker_buy_ratio_1h"] = tbr_1h
    out["taker_buy_ratio_4h"] = tbr_4h
    out["taker_buy_ratio_24h"] = tbr_24h
    out["cvd_norm_1h"] = cvd_1h
    out["cvd_norm_4h"] = cvd_4h
    out["cvd_norm_24h"] = cvd_24h

    vq_24h_mean = vq.rolling(24, min_periods=18).mean()
    vq_4h_sum = vq.rolling(4, min_periods=3).sum()
    vq_168h_mean = vq.rolling(168, min_periods=120).mean()
    tc_24h_mean = tc.rolling(24, min_periods=18).mean()

    out["vol_spike_1h_24h"] = np.log(_safe_div(vq + 1.0, vq_24h_mean + 1.0))
    out["vol_spike_4h_168h"] = np.log(_safe_div(vq_4h_sum + 1.0, vq_168h_mean * 4.0 + 1.0))
    out["trade_count_spike_1h_24h"] = np.log(_safe_div(tc + 1.0, tc_24h_mean + 1.0))
    out["price_cvd_div_1h"] = ret_1h_norm - cvd_1h
    out["price_cvd_div_4h"] = ret_4h_norm - cvd_4h

    # --- E. Coin Identity (for Model E coin-specific context) ---
    sym = str(df["symbol"].iloc[0]).upper()
    out["is_btc"] = 1.0 if sym == "BTC" else 0.0
    out["is_eth"] = 1.0 if sym == "ETH" else 0.0
    out["is_sol"] = 1.0 if sym == "SOL" else 0.0

    return out.replace([np.inf, -np.inf], np.nan)


def attach_cross_market_features(all_hourly: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal BTC common-factor features onto BTC, ETH, and SOL."""
    btc = all_hourly[all_hourly["symbol"] == "BTC"][
        [
            "decision_time_ms",
            "ret_1h_norm",
            "ret_4h_norm",
            "ret_24h_norm",
            "vol_ratio_1h_24h",
            "cvd_norm_4h",
            "funding_rate",
            "ret_4h",
            "ret_24h",
        ]
    ].rename(
        columns={
            "ret_1h_norm": "btc_ret_1h_norm",
            "ret_4h_norm": "btc_ret_4h_norm",
            "ret_24h_norm": "btc_ret_24h_norm",
            "vol_ratio_1h_24h": "btc_vol_ratio_1h_24h",
            "cvd_norm_4h": "btc_cvd_norm_4h",
            "funding_rate": "btc_funding_rate",
            "ret_4h": "_btc_ret_4h_raw",
            "ret_24h": "_btc_ret_24h_raw",
        }
    )

    merged = all_hourly.merge(btc, on="decision_time_ms", how="left")
    merged["rel_btc_ret_4h"] = merged["ret_4h"] - merged["_btc_ret_4h_raw"]
    merged["rel_btc_ret_24h"] = merged["ret_24h"] - merged["_btc_ret_24h_raw"]
    return merged.drop(columns=["_btc_ret_4h_raw", "_btc_ret_24h_raw"]).replace(
        [np.inf, -np.inf], np.nan
    )


# ----------------------------------------------------------------------
# 3. Minute-Level Touch-Reversal Features (Strictly <= touch_observable_time_ms)
# ----------------------------------------------------------------------


def compute_touch_features_from_arrays(
    touches_df: pd.DataFrame,
    horizon_hours: int,
    k_ts: np.ndarray,
    k_open: np.ndarray,
    k_high: np.ndarray,
    k_low: np.ndarray,
    k_close: np.ndarray,
    k_vol_quote: np.ndarray,
    k_buy_quote: np.ndarray,
    oi_ts: np.ndarray,
    oi_val: np.ndarray,
    hourly_ctx: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly causal minute-level reversal clues at each touch event.

    Uses ONLY 1m candles with open_time_ms < touch_observable_time_ms (i.e.
    already closed by touch_observable_time_ms) and 5m OI prints <= touch_observable_time_ms.
    """
    horizon_minutes = float(horizon_hours * 60)

    def _latest_oi(target_ms: int, max_age_ms: int = 15 * MIN_MS) -> float:
        if len(oi_ts) == 0:
            return float("nan")
        idx = int(np.searchsorted(oi_ts, target_ms, side="right")) - 1
        if idx < 0 or (target_ms - int(oi_ts[idx])) > max_age_ms:
            return float("nan")
        val = float(oi_val[idx])
        return val if np.isfinite(val) and val > 0 else float("nan")

    rows: list[dict[str, Any]] = []
    for row in touches_df.itertuples(index=False):
        t_obs = int(row.touch_observable_time_ms)
        sign = 1.0 if row.touched_side == "upper" else -1.0
        ref_px = float(row.reference_price)
        theta = float(row.theta_scen)
        touch_px = float(row.touch_price)

        # Strictly closed 1m candles: open_time_ms < t_obs (close_time <= t_obs)
        hi = int(np.searchsorted(k_ts, t_obs, side="left"))
        lo_3m = int(np.searchsorted(k_ts, t_obs - 3 * MIN_MS, side="left"))
        lo_5m = int(np.searchsorted(k_ts, t_obs - 5 * MIN_MS, side="left"))
        lo_10m = int(np.searchsorted(k_ts, t_obs - 10 * MIN_MS, side="left"))
        lo_30m = int(np.searchsorted(k_ts, t_obs - 30 * MIN_MS, side="left"))

        def _dir_flow(lo_i: int) -> tuple[float, float]:
            if hi <= lo_i:
                return float("nan"), 0.0
            vq = float(np.sum(k_vol_quote[lo_i:hi]))
            if vq <= EPS:
                return float("nan"), 0.0
            tbq = float(np.sum(k_buy_quote[lo_i:hi]))
            cvd_norm = (2.0 * tbq - vq) / vq
            return sign * cvd_norm, vq

        flow_3m, vq_3m = _dir_flow(lo_3m)
        flow_10m, vq_10m = _dir_flow(lo_10m)
        flow_fade = flow_3m - flow_10m if (np.isfinite(flow_3m) and np.isfinite(flow_10m)) else float("nan")

        n_3m = max(1, hi - lo_3m)
        n_10m = max(1, hi - lo_10m)
        vol_fade = (
            float(np.log((vq_3m / n_3m + 1.0) / (vq_10m / n_10m + 1.0)))
            if (hi > lo_3m and hi > lo_10m)
            else float("nan")
        )

        # Touch candle wick rejection & directional body (only if exact touch minute exists)
        wick_rej = float("nan")
        body_dir = float("nan")
        ret_1m_dir = float("nan")
        if hi > 0 and int(k_ts[hi - 1]) == (t_obs - MIN_MS):
            ko = float(k_open[hi - 1])
            kh = float(k_high[hi - 1])
            kl = float(k_low[hi - 1])
            kc = float(k_close[hi - 1])
            rng = kh - kl
            if rng > EPS:
                if sign > 0:
                    wick_rej = (kh - max(ko, kc)) / rng
                else:
                    wick_rej = (min(ko, kc) - kl) / rng
                body_dir = sign * (kc - ko) / rng
            if ko > EPS and theta > EPS:
                ret_1m_dir = sign * ((kc - ko) / ko) / theta

        # 5-minute directional progress & effort-vs-result (stalling on heavy volume)
        ret_5m_dir = float("nan")
        effort_5m = float("nan")
        if hi > lo_5m and theta > EPS:
            p_start = float(k_open[lo_5m])
            p_end = float(k_close[hi - 1])
            if p_start > EPS:
                raw_r5 = (p_end - p_start) / p_start
                ret_5m_dir = sign * raw_r5 / theta
                if hi > lo_30m:
                    vq_5m = float(np.sum(k_vol_quote[lo_5m:hi])) / max(1, hi - lo_5m)
                    vq_30m = float(np.sum(k_vol_quote[lo_30m:hi])) / max(1, hi - lo_30m)
                    vol_ratio = (vq_5m / vq_30m) if vq_30m > EPS else 1.0
                    effort_5m = abs(ret_5m_dir) / (float(np.log1p(max(0.0, vol_ratio))) + 0.1)

        # Open Interest shift into the touch (falling OI = squeeze losing fuel)
        oi_now = _latest_oi(t_obs)
        oi_15m = _latest_oi(t_obs - 15 * MIN_MS)
        oi_60m = _latest_oi(t_obs - 60 * MIN_MS)
        oi_chg_15m = (
            float(np.clip((oi_now - oi_15m) / oi_15m, -0.5, 0.5))
            if (np.isfinite(oi_now) and np.isfinite(oi_15m))
            else float("nan")
        )
        oi_chg_60m = (
            float(np.clip((oi_now - oi_60m) / oi_60m, -0.5, 0.5))
            if (np.isfinite(oi_now) and np.isfinite(oi_60m))
            else float("nan")
        )

        overshoot = (
            sign * ((touch_px - ref_px) / ref_px) / theta
            if (ref_px > EPS and theta > EPS)
            else float("nan")
        )

        rows.append(
            {
                "symbol": row.symbol,
                "decision_time_ms": int(row.decision_time_ms),
                "touch_observable_time_ms": t_obs,
                "minutes_remaining": float(row.minutes_remaining),
                "frac_window_remaining": float(row.minutes_remaining) / horizon_minutes,
                "is_upper_touch": 1.0 if row.touched_side == "upper" else 0.0,
                "overshoot_ratio": overshoot,
                "dir_flow_last_3m": flow_3m,
                "dir_flow_last_10m": flow_10m,
                "flow_fade_3m_vs_10m": flow_fade,
                "vol_fade_3m_vs_10m": vol_fade,
                "touch_candle_wick_rejection": wick_rej,
                "touch_candle_body_dir": body_dir,
                "ret_last_1m_dir": ret_1m_dir,
                "ret_last_5m_dir": ret_5m_dir,
                "effort_vs_result_5m": effort_5m,
                "oi_chg_15m_to_touch": oi_chg_15m,
                "oi_chg_60m_to_touch": oi_chg_60m,
            }
        )

    tf = pd.DataFrame(rows)
    if tf.empty:
        return tf

    ctx_cols = [
        "symbol",
        "decision_time_ms",
        "funding_rate",
        "funding_zscore_14d",
        "vol_ratio_1h_24h",
        "is_btc",
        "is_eth",
        "is_sol",
    ]
    tf = tf.merge(hourly_ctx[ctx_cols], on=["symbol", "decision_time_ms"], how="left")
    return tf.replace([np.inf, -np.inf], np.nan)