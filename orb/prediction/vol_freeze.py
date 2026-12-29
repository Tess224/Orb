"""Export and apply frozen HAR-RV volatility parameters for zero-drift live V1 inference.

Fits the exact Phase 2 HAR-RV weights and 168-hour weekly seasonality factors
strictly on training history (< 2025-07-01 UTC) so live sigma_H matches
orb/research/build_labels.py to machine precision.

One-time export on AWS Lightsail:
    sudo docker compose run --rm --no-deps recorder python -m orb.prediction.vol_freeze
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orb.core.config import get_settings
from orb.research.volatility import (
    MIN_VAR,
    _fit_har_qlike,
    attach_future_realized_variance,
    fit_weekly_seasonality,
    future_season_sum,
    load_hourly_mark_panel,
)

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (1, 4, 24)
TRAIN_END_UTC = datetime(2025, 7, 1, 0, 0, 0, tzinfo=timezone.utc)


def fit_frozen_har_params_from_panel(
    panel: pd.DataFrame,
    train_end_utc: datetime = TRAIN_END_UTC,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[str, Any]:
    """Fit 168-hour seasonality and HAR-RV QLIKE weights strictly on < train_end_utc."""
    train_mask = np.asarray(panel.index < train_end_utc, dtype=bool)
    season = fit_weekly_seasonality(panel.loc[train_mask])

    rv = panel["rv_5m"].to_numpy(dtype=float)
    ended_how = panel["ended_how"].to_numpy(dtype=int)
    next_how = panel["next_how"].to_numpy(dtype=int)
    valid = panel["is_valid_hour"].to_numpy(dtype=bool)
    eligible = panel["eligible"].to_numpy(dtype=bool)

    deseas_rv = pd.Series(
        np.where(valid, rv / season[ended_how], np.nan),
        index=panel.index,
    )
    rv_1h = deseas_rv.to_numpy(dtype=float)
    rv_24h = deseas_rv.rolling(24, min_periods=18).mean().to_numpy(dtype=float)
    rv_168h = deseas_rv.rolling(168, min_periods=120).mean().to_numpy(dtype=float)
    X_all = np.column_stack([rv_1h, rv_24h, rv_168h])
    x_ok = np.all(np.isfinite(X_all), axis=1)

    df_targets = attach_future_realized_variance(panel, horizons=horizons)
    params_by_h: dict[str, list[float]] = {}

    for h in horizons:
        s_sum = future_season_sum(next_how, season, h)
        train_idx = np.where(train_mask)[0]
        purged_train = train_mask.copy()
        if len(train_idx) > h:
            purged_train[train_idx[-h:]] = False

        y_raw = df_targets[f"target_rv_{h}h"].to_numpy(dtype=float)
        y_deseas_avg = y_raw / s_sum
        fit_mask = purged_train & eligible & x_ok & np.isfinite(y_deseas_avg)
        weights = _fit_har_qlike(X_all[fit_mask], y_deseas_avg[fit_mask])
        params_by_h[f"{h}h"] = [float(w) for w in weights]

    return {
        "season": [float(s) for s in season],
        "params": params_by_h,
    }


def compute_live_har_sigma(
    decision_times_ms: np.ndarray,
    rv_5m: np.ndarray,
    valid_hour: np.ndarray,
    symbol_params: dict[str, Any],
    horizons: tuple[int, ...] = HORIZONS,
    warmup_hours: int = 168,
    max_bad_hours_24h: int = 2,
) -> tuple[dict[int, float], dict[str, Any]]:
    """Compute exact live HAR-RV sigma_H at the final timestamp of an hourly grid.

    Returns:
        sigmas: mapping horizon_hours -> float sigma_H (NaN if ineligible/missing)
        diagnostics: valid_hours_avail, bad_hours_24h, last_hour_valid, eligible_vol
    """
    ts = pd.to_datetime(np.asarray(decision_times_ms, dtype=np.int64), unit="ms", utc=True)
    rv = np.asarray(rv_5m, dtype=np.float64)
    valid = np.asarray(valid_hour, dtype=bool) & np.isfinite(rv) & (rv > 0.0)

    season = np.asarray(symbol_params["season"], dtype=np.float64)
    next_how = (ts.day_of_week * 24 + ts.hour).to_numpy(dtype=int)
    ended_how = (next_how - 1) % 168

    deseas = pd.Series(np.where(valid, rv / season[ended_how], np.nan))
    rv_1h = deseas.to_numpy(dtype=np.float64)
    rv_24h = deseas.rolling(24, min_periods=18).mean().to_numpy(dtype=np.float64)
    rv_168h = deseas.rolling(168, min_periods=120).mean().to_numpy(dtype=np.float64)

    valid_int = valid.astype(int)
    valid_hours_avail = int(np.sum(valid_int))
    bad_hours_24h = int(np.sum(1 - valid_int[-24:])) if len(valid_int) > 0 else 24
    last_valid = bool(valid[-1]) if len(valid) > 0 else False

    x_last = np.array([rv_1h[-1], rv_24h[-1], rv_168h[-1]], dtype=np.float64) if len(rv) > 0 else np.full(3, np.nan)
    x_ok = bool(np.all(np.isfinite(x_last)))
    vol_eligible = (
        last_valid
        and (valid_hours_avail >= warmup_hours)
        and (bad_hours_24h <= max_bad_hours_24h)
        and x_ok
    )

    sigmas: dict[int, float] = {}
    for h in horizons:
        if not x_ok or not last_valid:
            sigmas[h] = float("nan")
            continue
        w = symbol_params["params"][f"{h}h"]
        pred_avg = max(
            float(w[0]) + float(w[1]) * x_last[0] + float(w[2]) * x_last[1] + float(w[3]) * x_last[2],
            MIN_VAR,
        )
        s_sum = float(future_season_sum(np.array([next_how[-1]], dtype=int), season, h)[0])
        sigmas[h] = float(np.sqrt(max(pred_avg * s_sum, MIN_VAR)))

    diag = {
        "valid_hours_avail": valid_hours_avail,
        "bad_hours_24h": bad_hours_24h,
        "last_hour_valid": last_valid,
        "vol_eligible": vol_eligible,
    }
    return sigmas, diag


def export_frozen_har_params(
    hist_root: Path,
    out_path: Path,
    min_minutes_per_hour: int = 55,
    warmup_hours: int = 168,
    max_bad_hours_24h: int = 2,
) -> dict[str, Any]:
    """Fit and atomically save frozen HAR-RV parameters strictly from < 2025-07-01 UTC."""
    payload: dict[str, Any] = {
        "vol_model": "har_rv",
        "train_end_utc": TRAIN_END_UTC.isoformat(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "horizons": list(HORIZONS),
        "symbols": {},
    }

    for sym in SYMBOLS:
        panel = load_hourly_mark_panel(
            hist_root=hist_root,
            symbol=sym,
            end_before_utc=TRAIN_END_UTC,
            min_minutes_per_hour=min_minutes_per_hour,
            warmup_hours=warmup_hours,
            max_bad_hours_24h=max_bad_hours_24h,
        )
        payload["symbols"][sym] = fit_frozen_har_params_from_panel(
            panel=panel,
            train_end_utc=TRAIN_END_UTC,
            horizons=HORIZONS,
        )
        w1 = payload["symbols"][sym]["params"]["1h"]
        print(
            f"Frozen HAR-RV {sym} (1h weights): "
            f"omega={w1[0]:.2e}, b1h={w1[1]:.3f}, b24h={w1[2]:.3f}, b168h={w1[3]:.3f}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_path)
    print(f"Saved frozen HAR-RV parameters -> {out_path}")
    return payload


def main() -> None:
    settings = get_settings()
    export_frozen_har_params(
        hist_root=settings.orb_data_dir / "historical" / "binance",
        out_path=settings.orb_data_dir / "models" / "v1" / "har_rv_frozen.json",
        min_minutes_per_hour=settings.min_minutes_per_valid_hour,
        warmup_hours=settings.volatility_warmup_days * 24,
        max_bad_hours_24h=settings.max_bad_hours_in_24h,
    )


if __name__ == "__main__":
    main()