"""Volatility models, seasonality, and QLIKE diagnostics for Phase 2.

Implements the frozen volatility rules in docs/v1_spec.md:
- Reference price: Binance 1m mark-price candles (mark_klines_1m).
- Realized target: 5-minute realized variance summed over (t, t + H].
- Valid hour: >= 55 of 60 one-minute candles; missing hours skipped (never 0).
- Warm-up: >= 7 days (168 valid hours) before issuing sigma_H.
- Pause rule: forecast paused if > 2 of the last 24 ended hours are invalid.
- Multi-horizon: sum expected variances over upcoming H hours, then sqrt.
- Strict causality: every value at decision_time t uses only data <= t.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize

MIN_VAR = 1e-12
HOUR_MS = 3_600_000


# ----------------------------------------------------------------------
# 1. Load Hourly Panel + 5-Minute Realized Variance via DuckDB
# ----------------------------------------------------------------------


def load_hourly_mark_panel(
    hist_root: Path,
    symbol: str,
    end_before_utc: datetime,
    min_minutes_per_hour: int = 55,
    warmup_hours: int = 168,
    max_bad_hours_24h: int = 2,
) -> pd.DataFrame:
    """Build a complete UTC hourly grid indexed by decision_time_utc (t0).

    Row t0 represents the exact top of the hour when a forecast is issued:
    - Past info on row t0 comes strictly from [t0 - 1h, t0) (already closed).
    - Future targets on row t0 come from [t0, t0 + H) (never used as inputs).
    """
    glob_path = hist_root / "mark_klines_1m" / f"symbol={symbol}" / "*.parquet"
    if not list((hist_root / "mark_klines_1m" / f"symbol={symbol}").glob("*.parquet")):
        raise FileNotFoundError(f"No mark_klines_1m Parquet files found for {symbol}")

    end_before_ms = int(end_before_utc.astimezone(timezone.utc).timestamp() * 1000)

    con = duckdb.connect()
    df_raw = con.execute(
        f"""
        WITH raw_1m AS (
            SELECT
                open_time_ms,
                open,
                high,
                low,
                close,
                (open_time_ms // 300000) * 300000 AS bucket_5m,
                (open_time_ms // 3600000) * 3600000 AS hour_start_ms
            FROM read_parquet('{glob_path}')
            WHERE open_time_ms < {end_before_ms}
              AND open > 0 AND close > 0
        ),
        bars_5m AS (
            SELECT
                bucket_5m,
                (bucket_5m // 3600000) * 3600000 AS hour_start_ms,
                arg_min(open, open_time_ms) AS open_5m,
                arg_max(close, open_time_ms) AS close_5m
            FROM raw_1m
            GROUP BY bucket_5m
        ),
        ret_5m AS (
            SELECT
                hour_start_ms,
                bucket_5m,
                CASE
                    WHEN LAG(bucket_5m) OVER (ORDER BY bucket_5m) = bucket_5m - 300000
                    THEN LN(close_5m / LAG(close_5m) OVER (ORDER BY bucket_5m))
                    ELSE LN(close_5m / open_5m)
                END AS r5
            FROM bars_5m
        ),
        rv_1h AS (
            SELECT
                hour_start_ms,
                COUNT(*) AS bins_5m,
                SUM(r5 * r5) AS rv_5m
            FROM ret_5m
            GROUP BY hour_start_ms
        ),
        bars_1h AS (
            SELECT
                hour_start_ms,
                COUNT(*) AS minute_count,
                arg_min(open, open_time_ms) AS open,
                MAX(high) AS high,
                MIN(low) AS low,
                arg_max(close, open_time_ms) AS close
            FROM raw_1m
            GROUP BY hour_start_ms
        )
        SELECT
            b.hour_start_ms + {HOUR_MS} AS decision_time_ms,
            b.hour_start_ms,
            b.minute_count,
            COALESCE(r.bins_5m, 0) AS bins_5m,
            b.open,
            b.high,
            b.low,
            b.close,
            r.rv_5m
        FROM bars_1h b
        LEFT JOIN rv_1h r ON b.hour_start_ms = r.hour_start_ms
        ORDER BY b.hour_start_ms
        """
    ).df()
    con.close()

    return build_hourly_panel_from_bars(
        df_raw,
        min_minutes_per_hour=min_minutes_per_hour,
        warmup_hours=warmup_hours,
        max_bad_hours_24h=max_bad_hours_24h,
    )


def build_hourly_panel_from_bars(
    df_bars: pd.DataFrame,
    min_minutes_per_hour: int = 55,
    warmup_hours: int = 168,
    max_bad_hours_24h: int = 2,
) -> pd.DataFrame:
    """Reindex hourly bars onto a strict UTC grid and enforce data-quality rules."""
    if df_bars.empty:
        raise ValueError("Input hourly bars DataFrame is empty.")

    df = df_bars.copy()
    df["decision_time_utc"] = pd.to_datetime(df["decision_time_ms"], unit="ms", utc=True)
    df = df.sort_values("decision_time_utc").drop_duplicates("decision_time_utc")

    full_index = pd.date_range(
        start=df["decision_time_utc"].iloc[0],
        end=df["decision_time_utc"].iloc[-1],
        freq="1h",
        tz="UTC",
    )
    df = df.set_index("decision_time_utc").reindex(full_index)
    df.index.name = "decision_time_utc"

    df["minute_count"] = df["minute_count"].fillna(0).astype(int)
    df["bins_5m"] = df["bins_5m"].fillna(0).astype(int)

    # Valid hour: >= 55/60 1m candles and valid positive RV
    df["is_valid_hour"] = (
        (df["minute_count"] >= min_minutes_per_hour)
        & (df["bins_5m"] >= 11)
        & (df["open"] > 0)
        & (df["close"] > 0)
        & df["rv_5m"].notna()
        & (df["rv_5m"] > 0)
    )

    # Missing/invalid hours must stay NaN (never zero!)
    prev_close = df["close"].shift(1)
    prev_valid = df["is_valid_hour"].shift(1).fillna(False).astype(bool)
    ret_consec = np.log(df["close"] / prev_close)
    ret_intra = np.log(df["close"] / df["open"])
    raw_ret = np.where(prev_valid, ret_consec, ret_intra)
    df["ret_1h"] = np.where(df["is_valid_hour"], raw_ret, np.nan)
    df["rv_5m"] = np.where(df["is_valid_hour"], df["rv_5m"], np.nan)

    # Hour of week (0..167, Mon 00:00 UTC = 0):
    # - next_how: start hour-of-week of the upcoming hour [t0, t0 + 1h)
    # - ended_how: start hour-of-week of the just-closed hour [t0 - 1h, t0)
    next_how = (df.index.dayofweek * 24 + df.index.hour).to_numpy(dtype=int)
    df["next_how"] = next_how
    df["ended_how"] = (next_how - 1) % 168

    # Warm-up (>= 168 valid hours) and pause rule (<= 2 bad hours in last 24h)
    valid_int = df["is_valid_hour"].astype(int)
    df["valid_hours_cum"] = valid_int.cumsum()
    df["bad_hours_24h"] = (1 - valid_int).rolling(24, min_periods=1).sum().astype(int)
    df["eligible"] = (
        df["is_valid_hour"]
        & (df["valid_hours_cum"] >= warmup_hours)
        & (df["bad_hours_24h"] <= max_bad_hours_24h)
    )

    return df


def attach_future_realized_variance(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 4, 24),
) -> pd.DataFrame:
    """Attach strictly future realized variance targets for evaluation only.

    At row t0, target_rv_{H}h sums rv_5m over rows t0+1h .. t0+Hh
    (which represent the future clock intervals [t0, t0+1h) .. [t0+(H-1)h, t0+Hh)).
    """
    out = df.copy()
    rv = out["rv_5m"].to_numpy(dtype=float)
    valid = out["is_valid_hour"].to_numpy(dtype=bool)
    n = len(out)

    for h in horizons:
        target = np.full(n, np.nan, dtype=float)
        for i in range(n - h):
            if np.all(valid[i + 1 : i + 1 + h]):
                target[i] = float(np.sum(rv[i + 1 : i + 1 + h]))
        out[f"target_rv_{h}h"] = target
    return out


# ----------------------------------------------------------------------
# 2. Time-of-Day & Weekend Variance Seasonality (Train-Only)
# ----------------------------------------------------------------------


def fit_weekly_seasonality(train_df: pd.DataFrame) -> np.ndarray:
    """Learn 168 hourly-of-week variance multipliers strictly from training data.

    Returns an array of shape (168,) normalized so mean == 1.0.
    """
    valid = train_df[train_df["is_valid_hour"] & train_df["rv_5m"].notna()]
    if valid.empty:
        return np.ones(168, dtype=float)

    overall_mean = float(valid["rv_5m"].mean())
    grouped = valid.groupby("ended_how")["rv_5m"].mean()
    factors = np.ones(168, dtype=float)
    for how in range(168):
        if how in grouped.index and np.isfinite(grouped.loc[how]) and overall_mean > 0:
            factors[how] = float(grouped.loc[how]) / overall_mean

    # Clip extreme sparse bins and re-normalize to mean 1.0
    factors = np.clip(factors, 0.25, 4.0)
    factors /= float(np.mean(factors))
    return factors


def future_season_sum(next_how: np.ndarray, season: np.ndarray, horizon_hours: int) -> np.ndarray:
    """Sum the 168-hour seasonal variance multipliers for the next H hours."""
    total = np.zeros(len(next_how), dtype=float)
    for step in range(horizon_hours):
        total += season[(next_how + step) % 168]
    return total


# ----------------------------------------------------------------------
# 3. Competing Volatility Models (All Strictly Causal)
# ----------------------------------------------------------------------


def forecast_flat_baseline(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    horizons: tuple[int, ...] = (1, 4, 24),
) -> dict[int, np.ndarray]:
    """Dumb flat ruler: constant mean training hourly variance x H."""
    valid_train = train_mask & df["is_valid_hour"].to_numpy(dtype=bool)
    mean_var = float(np.nanmean(df.loc[valid_train, "rv_5m"].to_numpy(dtype=float)))
    mean_var = max(mean_var, MIN_VAR)
    eligible = df["eligible"].to_numpy(dtype=bool)

    out: dict[int, np.ndarray] = {}
    for h in horizons:
        arr = np.full(len(df), mean_var * h, dtype=float)
        arr[~eligible] = np.nan
        out[h] = arr
    return out


def forecast_ewma(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    season: np.ndarray,
    half_life_hours: float,
    horizons: tuple[int, ...] = (1, 4, 24),
) -> dict[int, np.ndarray]:
    """Seasonally adjusted EWMA of past 1h log returns.

    Missing hours are skipped cleanly (state carries forward without feeding 0).
    For horizon H > 1, sums expected seasonal variances across the next H hours.
    """
    ret = df["ret_1h"].to_numpy(dtype=float)
    ended_how = df["ended_how"].to_numpy(dtype=int)
    next_how = df["next_how"].to_numpy(dtype=int)
    valid = df["is_valid_hour"].to_numpy(dtype=bool)
    eligible = df["eligible"].to_numpy(dtype=bool)

    deseas_sq = np.where(valid, (ret * ret) / season[ended_how], np.nan)
    init_vals = deseas_sq[train_mask & valid]
    init_var = max(float(np.nanmean(init_vals)), MIN_VAR) if len(init_vals) else 1e-5

    decay = 0.5 ** (1.0 / float(half_life_hours))
    alpha = 1.0 - decay
    n = len(df)
    level = np.full(n, np.nan, dtype=float)
    curr = init_var
    for i in range(n):
        if valid[i] and np.isfinite(deseas_sq[i]):
            curr = decay * curr + alpha * float(deseas_sq[i])
        level[i] = max(curr, MIN_VAR)

    out: dict[int, np.ndarray] = {}
    for h in horizons:
        f_var = level * future_season_sum(next_how, season, h)
        f_var[~eligible] = np.nan
        out[h] = f_var
    return out


def _fit_har_qlike(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit non-negative HAR weights [omega, b_1h, b_24h, b_168h] by minimizing QLIKE."""
    y_safe = np.maximum(y, MIN_VAR)
    mean_y = float(np.mean(y_safe))
    x0 = np.array([0.05 * mean_y, 0.35, 0.35, 0.25], dtype=float)
    bounds = [(1e-11, None), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0)]

    def loss(params: np.ndarray) -> float:
        pred = np.maximum(
            params[0] + params[1] * X[:, 0] + params[2] * X[:, 1] + params[3] * X[:, 2],
            MIN_VAR,
        )
        ratio = y_safe / pred
        return float(np.mean(ratio - np.log(ratio) - 1.0))

    res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds)
    return res.x if res.success else x0


def forecast_har_rv(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    season: np.ndarray,
    horizons: tuple[int, ...] = (1, 4, 24),
) -> dict[int, np.ndarray]:
    """Seasonally adjusted HAR-RV (1h, 24h, 168h lags) fit via train-only QLIKE."""
    rv = df["rv_5m"].to_numpy(dtype=float)
    ended_how = df["ended_how"].to_numpy(dtype=int)
    next_how = df["next_how"].to_numpy(dtype=int)
    valid = df["is_valid_hour"].to_numpy(dtype=bool)
    eligible = df["eligible"].to_numpy(dtype=bool)

    deseas_rv = pd.Series(
        np.where(valid, rv / season[ended_how], np.nan),
        index=df.index,
    )
    rv_1h = deseas_rv.to_numpy(dtype=float)
    rv_24h = deseas_rv.rolling(24, min_periods=18).mean().to_numpy(dtype=float)
    rv_168h = deseas_rv.rolling(168, min_periods=120).mean().to_numpy(dtype=float)
    X_all = np.column_stack([rv_1h, rv_24h, rv_168h])
    x_ok = np.all(np.isfinite(X_all), axis=1)

    df_targets = attach_future_realized_variance(df, horizons=horizons)
    out: dict[int, np.ndarray] = {}

    for h in horizons:
        s_sum = future_season_sum(next_how, season, h)
        # Purge last h rows of training so no future window leaks past train end
        train_idx = np.where(train_mask)[0]
        purged_train = train_mask.copy()
        if len(train_idx) > h:
            purged_train[train_idx[-h:]] = False

        y_raw = df_targets[f"target_rv_{h}h"].to_numpy(dtype=float)
        y_deseas_avg = y_raw / s_sum
        fit_mask = purged_train & eligible & x_ok & np.isfinite(y_deseas_avg)
        params = _fit_har_qlike(X_all[fit_mask], y_deseas_avg[fit_mask])

        pred_avg = np.maximum(
            params[0]
            + params[1] * X_all[:, 0]
            + params[2] * X_all[:, 1]
            + params[3] * X_all[:, 2],
            MIN_VAR,
        )
        f_var = pred_avg * s_sum
        f_var[~(eligible & x_ok)] = np.nan
        out[h] = f_var

    return out


def forecast_garch11(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    season: np.ndarray,
    horizons: tuple[int, ...] = (1, 4, 24),
) -> dict[int, np.ndarray]:
    """Seasonally adjusted GARCH(1,1) (Student-t) fit on train, filtered causally."""
    ret = df["ret_1h"].to_numpy(dtype=float)
    ended_how = df["ended_how"].to_numpy(dtype=int)
    next_how = df["next_how"].to_numpy(dtype=int)
    valid = df["is_valid_hour"].to_numpy(dtype=bool)
    eligible = df["eligible"].to_numpy(dtype=bool)

    r_deseas = np.where(valid, ret / np.sqrt(season[ended_how]), np.nan)
    train_returns = r_deseas[train_mask & valid & np.isfinite(r_deseas)]
    emp_var = max(float(np.mean(train_returns**2)), MIN_VAR)

    # Fit GARCH(1,1) on percentage returns (scale=100) for numerical stability
    am = arch_model(
        train_returns * 100.0,
        mean="Zero",
        vol="Garch",
        p=1,
        q=1,
        dist="t",
        rescale=False,
    )
    res = am.fit(disp="off")
    omega = max(float(res.params["omega"]) / 10_000.0, 1e-12)
    alpha = max(float(res.params["alpha[1]"]), 0.0)
    beta = max(float(res.params["beta[1]"]), 0.0)
    persistence = min(alpha + beta, 0.995)
    h_uncond = (omega / (1.0 - persistence)) if (alpha + beta < 0.995) else emp_var

    # Causal forward recursion across the entire series
    n = len(df)
    h_next = np.full(n, np.nan, dtype=float)
    h_curr = h_uncond
    for i in range(n):
        if valid[i] and np.isfinite(r_deseas[i]):
            h_curr = max(omega + alpha * (float(r_deseas[i]) ** 2) + beta * h_curr, MIN_VAR)
        h_next[i] = h_curr

    # Multi-horizon: sum expected seasonal variance across upcoming hours 0..H-1
    out: dict[int, np.ndarray] = {}
    for h in horizons:
        total_var = np.zeros(n, dtype=float)
        for step in range(h):
            exp_deseas = h_uncond + (persistence**step) * (h_next - h_uncond)
            exp_deseas = np.maximum(exp_deseas, MIN_VAR)
            total_var += exp_deseas * season[(next_how + step) % 168]
        total_var[~eligible] = np.nan
        out[h] = total_var

    return out


# ----------------------------------------------------------------------
# 4. Scoring (QLIKE) & Honesty Diagnostics
# ----------------------------------------------------------------------


def qlike_score(realized_var: np.ndarray, forecast_var: np.ndarray) -> float:
    """Patton QLIKE variance loss (0.0 is perfect; lower is better)."""
    mask = np.isfinite(realized_var) & np.isfinite(forecast_var)
    if not np.any(mask):
        return float("nan")
    rv = np.maximum(realized_var[mask], MIN_VAR)
    fv = np.maximum(forecast_var[mask], MIN_VAR)
    ratio = rv / fv
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def non_overlapping_mask(index: pd.DatetimeIndex, horizon_hours: int) -> np.ndarray:
    """Return True on non-overlapping anchor timestamps (1h=every h, 4h=0/4/8.., 24h=00:00)."""
    if horizon_hours == 1:
        return np.ones(len(index), dtype=bool)
    return np.asarray(index.hour % horizon_hours == 0, dtype=bool)


@dataclass
class HonestyDiagnostics:
    """Calm-to-stormy quintile ratios and weekend vs. US-open balance."""

    quintile_ratios: list[tuple[str, float]]
    weekend_ratio: float
    us_open_weekday_ratio: float
    overall_ratio: float


def compute_honesty_diagnostics(
    df: pd.DataFrame,
    eval_mask: np.ndarray,
    realized_var: np.ndarray,
    forecast_var: np.ndarray,
) -> HonestyDiagnostics:
    """Check actual_vol / predicted_vol across 5 regimes & weekend vs. weekday."""
    mask = eval_mask & np.isfinite(realized_var) & np.isfinite(forecast_var)
    rv = np.maximum(realized_var[mask], MIN_VAR)
    fv = np.maximum(forecast_var[mask], MIN_VAR)
    idx = df.index[mask]

    def _vol_ratio(r_arr: np.ndarray, f_arr: np.ndarray) -> float:
        if len(r_arr) == 0:
            return float("nan")
        return float(np.sqrt(np.mean(r_arr) / np.mean(f_arr)))

    # 5 quintiles sorted by predicted volatility (Q1=calmest 20%, Q5=wildest 20%)
    order = np.argsort(fv)
    chunks = np.array_split(order, 5)
    labels = ["Q1 (calmest)", "Q2", "Q3", "Q4", "Q5 (wildest)"]
    q_ratios = [(lbl, _vol_ratio(rv[ch], fv[ch])) for lbl, ch in zip(labels, chunks)]

    is_weekend = idx.dayofweek >= 5
    is_us_open = (idx.dayofweek < 5) & (idx.hour >= 13) & (idx.hour <= 17)

    return HonestyDiagnostics(
        quintile_ratios=q_ratios,
        weekend_ratio=_vol_ratio(rv[is_weekend], fv[is_weekend]),
        us_open_weekday_ratio=_vol_ratio(rv[is_us_open], fv[is_us_open]),
        overall_ratio=_vol_ratio(rv, fv),
    )


def evaluate_all_models(
    df: pd.DataFrame,
    train_end_utc: datetime,
    val_end_utc: datetime,
    horizons: tuple[int, ...] = (1, 4, 24),
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, np.ndarray]], np.ndarray]:
    """Run all 6 volatility models on one asset and return validation QLIKE scores."""
    df_t = attach_future_realized_variance(df, horizons=horizons)
    train_mask = np.asarray(df_t.index < train_end_utc, dtype=bool)
    val_mask = np.asarray((df_t.index >= train_end_utc) & (df_t.index < val_end_utc), dtype=bool)

    season = fit_weekly_seasonality(df_t.loc[train_mask])

    forecasts: dict[str, dict[int, np.ndarray]] = {
        "flat_baseline": forecast_flat_baseline(df_t, train_mask, horizons),
        "ewma_12h": forecast_ewma(df_t, train_mask, season, 12.0, horizons),
        "ewma_24h": forecast_ewma(df_t, train_mask, season, 24.0, horizons),
        "ewma_48h": forecast_ewma(df_t, train_mask, season, 48.0, horizons),
        "har_rv": forecast_har_rv(df_t, train_mask, season, horizons),
        "garch_11": forecast_garch11(df_t, train_mask, season, horizons),
    }

    scores: dict[str, dict[int, float]] = {m: {} for m in forecasts}
    for h in horizons:
        non_ov = non_overlapping_mask(df_t.index, h)
        # Ensure future window ends strictly before val_end_utc (never touches holdout!)
        window_ok = np.asarray((df_t.index + pd.Timedelta(hours=h)) <= val_end_utc, dtype=bool)
        eval_mask = val_mask & non_ov & window_ok
        rv_target = df_t[f"target_rv_{h}h"].to_numpy(dtype=float)
        for model_name, f_map in forecasts.items():
            scores[model_name][h] = qlike_score(rv_target[eval_mask], f_map[h][eval_mask])

    return scores, forecasts, season