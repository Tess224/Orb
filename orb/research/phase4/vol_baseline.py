"""Step 6 (Phase 4): Volatility-Only Baseline across all 4 horizons and tasks.

Uses ONLY strictly causal SOL Mark Price and realized-volatility features (no
volume, trades, order flow, depth, or cross-asset inputs) to establish the
minimum standard that every Phase 4 candidate must beat:
- Task 1: Event probability (``event_any_k`` and secondary ``event_any_3pct``).
- Task 2: 4-class direction (none / up_only / down_only / both).
- Task 3: Excursion magnitude distribution (``max_excursion_z`` -> CRPS).
- Task 4: Time-to-event survival curve (``time_to_first_k_min`` -> IBS).

Evaluates across the 12 frozen quarterly expanding walk-forward folds
(2022 Q3 -> 2025 Q2) with strict purge + embargo and saves out-of-sample
predictions + scoreboard JSON for paired model comparisons in Steps 9-10.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.vol_baseline
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from orb.core.config import get_settings
from orb.research.phase4.evaluation import (
    QUANTILE_GRID,
    brier_score,
    build_walk_forward_folds,
    crps_from_quantiles,
    fold_masks,
    integrated_brier_score,
    log_loss_binary,
    multiclass_brier,
    multiclass_log_loss,
    regime_calibration_report,
    survival_checkpoints,
    warning_usefulness_metrics,
)
from orb.research.phase4.event_labels import (
    DECISION_STEP_MIN,
    HORIZONS_MIN,
    SIGMA_FLOOR,
    compute_causal_rv_1m,
    load_mark_price_grid,
)
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic

VOL_BASELINE_FEATURES: tuple[str, ...] = (
    "log_rv_15m",
    "log_rv_1h",
    "log_rv_4h",
    "log_rv_24h",
    "log_rv_7d",
    "log_rv_24h_sq",
    "rv_ratio_15m_24h",
    "rv_ratio_1h_24h",
    "rv_ratio_4h_24h",
    "rv_ratio_24h_7d",
    "log_parkinson_1h",
    "log_parkinson_4h",
    "abs_ret_15m_z",
    "abs_ret_1h_z",
    "abs_ret_4h_z",
    "abs_ret_24h_z",
    "signed_ret_1h_z",
    "signed_ret_4h_z",
    "recent_max_exc_4h_z",
    "hist_event_rate_7d",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)


def _causal_parkinson_1m(high: np.ndarray, low: np.ndarray, window_min: int) -> np.ndarray:
    """Strictly causal trailing Parkinson per-minute volatility known at slot ``i``."""
    n = int(high.size)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window_min:
        return out
    ok = np.isfinite(high) & np.isfinite(low) & (high > 0.0) & (low > 0.0) & (high >= low)
    hl_sq = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=np.int64)
    idx = np.flatnonzero(ok)
    if idx.size > 0:
        lr = np.log(high[idx] / low[idx])
        hl_sq[idx] = (lr * lr) / (4.0 * math.log(2.0))
        valid[idx] = 1
    cs_v = np.concatenate(([0.0], np.cumsum(hl_sq)))
    cs_c = np.concatenate(([0], np.cumsum(valid)))
    s_v = np.maximum(cs_v[window_min:n] - cs_v[0 : n - window_min], 0.0)
    s_c = cs_c[window_min:n] - cs_c[0 : n - window_min]
    min_req = max(int(0.9 * window_min), 1)
    good = s_c >= min_req
    vals = np.full(n - window_min, np.nan, dtype=np.float64)
    vals[good] = np.maximum(np.sqrt(s_v[good] / s_c[good]), SIGMA_FLOOR)
    out[window_min:n] = vals
    return out


def _causal_recent_max_excursion(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    dec_idx: np.ndarray,
    window_min: int = 240,
) -> np.ndarray:
    """Strictly causal trailing range excursion over ``[i - window_min .. i - 1]``."""
    n_dec = int(dec_idx.size)
    out = np.full(n_dec, np.nan, dtype=np.float64)
    hi_v = np.lib.stride_tricks.sliding_window_view(high, window_min)
    lo_v = np.lib.stride_tricks.sliding_window_view(low, window_min)
    valid_dec = dec_idx >= window_min
    idx_ok = dec_idx[valid_dec]
    if idx_ok.size == 0:
        return out

    # At slot i, strictly past window is [i - window_min .. i - 1] -> view index i - window_min
    res = np.empty(idx_ok.size, dtype=np.float64)
    chunk = 10_000
    for s in range(0, idx_ok.size, chunk):
        e = min(s + chunk, idx_ok.size)
        v_idx = idx_ok[s:e] - window_min
        p_ref = close[idx_ok[s:e] - 1]
        max_hi = np.nanmax(hi_v[v_idx], axis=1)
        min_lo = np.nanmin(lo_v[v_idx], axis=1)
        res[s:e] = np.maximum(max_hi - p_ref, p_ref - min_lo) / np.maximum(p_ref, 1e-12)
    out[valid_dec] = res
    return out


def compute_causal_hist_event_rate(
    open_time_ms: np.ndarray,
    event_any: np.ndarray,
    horizon_min: int,
    lookback_days: int = 7,
    step_min: int = DECISION_STEP_MIN,
) -> np.ndarray:
    """Rolling trailing event rate using ONLY windows completed strictly at or before ``t0``.

    A window starting at ``t_prev`` finishes at ``t_prev + horizon_min``; therefore, at
    ``t0``, only windows with ``t_prev <= t0 - horizon_min`` are observable without leakage.
    """
    n = int(open_time_ms.size)
    out = np.full(n, 0.05, dtype=np.float64)
    if n == 0:
        return out

    h_ms = int(horizon_min) * 60_000
    win_ms = int(lookback_days) * 86_400_000
    ev_f = np.asarray(event_any, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(ev_f)))

    # Right index (exclusive) = first position with open_time_ms > t0 - h_ms
    right = np.searchsorted(open_time_ms, open_time_ms - h_ms, side="right")
    # Left index (inclusive) = first position with open_time_ms >= t0 - h_ms - win_ms
    left = np.searchsorted(open_time_ms, open_time_ms - h_ms - win_ms, side="left")
    cnt = right - left
    min_obs = max(int((lookback_days * 1440 / step_min) * 0.25), 10)
    ok = cnt >= min_obs
    out[ok] = (cs[right[ok]] - cs[left[ok]]) / cnt[ok]
    return out


def build_vol_only_features(
    grid: dict[str, np.ndarray],
    label_table: pa.Table,
    horizon_min: int,
) -> np.ndarray:
    """Build strictly causal 24-column volatility-only feature matrix aligned to ``label_table``."""
    ts_grid = grid["open_time_ms"]
    high = grid["high"]
    low = grid["low"]
    close = grid["close"]
    start_ms = int(ts_grid[0])

    lab_ts = label_table["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    ev_k = label_table["event_any_k"].to_numpy(zero_copy_only=False)
    dec_idx = ((lab_ts - start_ms) // 60_000).astype(np.intp)

    # Multi-scale strictly causal realized volatilities (known at bar open i)
    rv_15m = compute_causal_rv_1m(close, lookback_min=15, min_valid_returns=13)[dec_idx]
    rv_1h = compute_causal_rv_1m(close, lookback_min=60, min_valid_returns=54)[dec_idx]
    rv_4h = compute_causal_rv_1m(close, lookback_min=240, min_valid_returns=220)[dec_idx]
    rv_24h = compute_causal_rv_1m(close, lookback_min=1440, min_valid_returns=1380)[dec_idx]
    rv_7d = compute_causal_rv_1m(close, lookback_min=7 * 1440, min_valid_returns=int(0.95 * 7 * 1440))[dec_idx]

    # Fill rare early/gap NaNs in secondary windows with rv_24h so every valid label row stays usable
    rv_15m = np.where(np.isfinite(rv_15m), rv_15m, rv_24h)
    rv_1h = np.where(np.isfinite(rv_1h), rv_1h, rv_24h)
    rv_4h = np.where(np.isfinite(rv_4h), rv_4h, rv_24h)
    rv_7d = np.where(np.isfinite(rv_7d), rv_7d, rv_24h)

    pk_1h = _causal_parkinson_1m(high, low, 60)[dec_idx]
    pk_4h = _causal_parkinson_1m(high, low, 240)[dec_idx]
    pk_1h = np.where(np.isfinite(pk_1h), pk_1h, rv_1h)
    pk_4h = np.where(np.isfinite(pk_4h), pk_4h, rv_4h)

    # Strictly past log returns ending at close[i - 1]
    p0 = close[dec_idx - 1]

    def _scaled_ret(lb_min: int) -> np.ndarray:
        prev_idx = np.maximum(dec_idx - 1 - lb_min, 0)
        p_prev = close[prev_idx]
        ok = (dec_idx - 1 - lb_min >= 0) & np.isfinite(p_prev) & (p_prev > 0.0) & (p0 > 0.0)
        r = np.zeros(dec_idx.size, dtype=np.float64)
        r[ok] = np.log(p0[ok] / p_prev[ok]) / (rv_24h[ok] * math.sqrt(float(lb_min)))
        return np.clip(r, -15.0, 15.0)

    r15 = _scaled_ret(15)
    r1h = _scaled_ret(60)
    r4h = _scaled_ret(240)
    r24h = _scaled_ret(1440)

    rec_exc = _causal_recent_max_excursion(high, low, close, dec_idx, window_min=240)
    rec_exc_z = np.clip(
        np.where(np.isfinite(rec_exc), rec_exc / (rv_24h * math.sqrt(240.0)), 0.0),
        0.0,
        20.0,
    )

    hist_rate_7d = compute_causal_hist_event_rate(lab_ts, ev_k, horizon_min=horizon_min, lookback_days=7)

    # Calendar clock features (UTC hour of day & day of week)
    sec_in_day = (lab_ts // 1000) % 86400
    hour_angle = 2.0 * math.pi * (sec_in_day / 86400.0)
    # 1970-01-01 was Thursday (day 3 in Monday=0..Sunday=6)
    dow = ((lab_ts // 86_400_000) + 3) % 7
    dow_angle = 2.0 * math.pi * (dow / 7.0)

    log_rv_24h = np.log(rv_24h)
    feats = np.column_stack(
        [
            np.log(rv_15m),
            np.log(rv_1h),
            np.log(rv_4h),
            log_rv_24h,
            np.log(rv_7d),
            log_rv_24h * log_rv_24h,
            np.clip(rv_15m / rv_24h, 0.05, 10.0),
            np.clip(rv_1h / rv_24h, 0.05, 10.0),
            np.clip(rv_4h / rv_24h, 0.05, 10.0),
            np.clip(rv_24h / rv_7d, 0.10, 10.0),
            np.log(pk_1h),
            np.log(pk_4h),
            np.abs(r15),
            np.abs(r1h),
            np.abs(r4h),
            np.abs(r24h),
            r1h,
            r4h,
            rec_exc_z,
            hist_rate_7d,
            np.sin(hour_angle),
            np.cos(hour_angle),
            np.sin(dow_angle),
            np.cos(dow_angle),
        ]
    ).astype(np.float64)

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _make_logit(c_reg: float = 0.5, max_iter: int = 500) -> LogisticRegression:
    """Create LogisticRegression using ``alpha=1/C`` on sklearn >= 1.10 (zero warnings)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / float(c_reg), max_iter=max_iter)
    return LogisticRegression(C=c_reg, max_iter=max_iter)


def _fit_predict_binary_logit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    c_reg: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit regularized logistic regression and return ``(p_train, p_test)``."""
    y_int = y_tr.astype(np.int32)
    if np.unique(y_int).size < 2:
        const = float(np.mean(y_int))
        return np.full(X_tr.shape[0], const), np.full(X_te.shape[0], const)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", _make_logit(c_reg=c_reg, max_iter=500)),
        ]
    )
    pipe.fit(X_tr, y_int)
    p_tr = pipe.predict_proba(X_tr)[:, 1]
    p_te = pipe.predict_proba(X_te)[:, 1]
    return p_tr, p_te


def _fit_predict_multiclass_logit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_classes: int = 4,
    c_reg: float = 0.5,
) -> np.ndarray:
    """Fit 4-class multinomial logistic regression and return aligned ``(N, 4)`` probs."""
    y_int = y_tr.astype(np.int32)
    present = np.unique(y_int)
    probs = np.zeros((X_te.shape[0], n_classes), dtype=np.float64)
    if present.size < 2:
        probs[:, int(present[0])] = 1.0
        return probs
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", _make_logit(c_reg=c_reg, max_iter=500)),
        ]
    )
    pipe.fit(X_tr, y_int)
    raw = pipe.predict_proba(X_te)
    for col_i, cls_id in enumerate(pipe.named_steps["clf"].classes_):
        probs[:, int(cls_id)] = raw[:, col_i]
    return probs


def _fit_predict_magnitude_quantiles(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    quantiles: tuple[float, ...] = QUANTILE_GRID,
) -> np.ndarray:
    """Fast heteroskedastic log-linear quantile baseline (guaranteed non-crossing)."""
    z_tr = np.log1p(np.maximum(y_tr, 0.0))
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_te = scaler.transform(X_te)

    loc_model = Ridge(alpha=10.0)
    loc_model.fit(Xs_tr, z_tr)
    mu_tr = loc_model.predict(Xs_tr)
    mu_te = loc_model.predict(Xs_te)

    resid_tr = z_tr - mu_tr
    scale_model = Ridge(alpha=50.0)
    scale_model.fit(Xs_tr, np.log(np.abs(resid_tr) + 1e-3))
    sc_tr = np.clip(np.exp(scale_model.predict(Xs_tr)), 1e-3, 10.0)
    sc_te = np.clip(np.exp(scale_model.predict(Xs_te)), 1e-3, 10.0)

    std_resid = resid_tr / sc_tr
    q_resid = np.quantile(std_resid, quantiles)  # strictly non-decreasing
    z_q = mu_te[:, None] + sc_te[:, None] * q_resid[None, :]
    return np.maximum(np.expm1(np.clip(z_q, -5.0, 6.0)), 0.0)


def _fit_predict_survival_curve(
    X_tr: np.ndarray,
    ev_tr: np.ndarray,
    tf_tr: np.ndarray,
    X_te: np.ndarray,
    checkpoints: tuple[int, ...],
    c_reg: float = 0.5,
) -> np.ndarray:
    """Fit discrete-time survival baseline ``S(t | x) = P(T > t | x)`` with monotonicity."""
    n_te = X_te.shape[0]
    surv = np.empty((n_te, len(checkpoints)), dtype=np.float64)
    for j, t_val in enumerate(checkpoints):
        y_surv = (~ev_tr) | (tf_tr > t_val)
        _, p_surv = _fit_predict_binary_logit(X_tr, y_surv, X_te, c_reg=c_reg)
        surv[:, j] = p_surv
    # Enforce monotonically non-increasing survival curve across time checkpoints
    return np.minimum.accumulate(np.clip(surv, 0.0, 1.0), axis=1)


def run_vol_baseline_horizon(
    grid: dict[str, np.ndarray],
    label_table: pa.Table,
    horizon_name: str,
    horizon_min: int,
) -> tuple[dict[str, Any], pa.Table]:
    """Run all 4 Volatility-Only Baseline tasks across the 12 walk-forward folds."""
    t0 = time.perf_counter()
    X = build_vol_only_features(grid, label_table, horizon_min=horizon_min)

    ts = label_table["open_time_ms"].to_numpy(zero_copy_only=False)
    ev_k = label_table["event_any_k"].to_numpy(zero_copy_only=False)
    ev_3 = label_table["event_any_3pct"].to_numpy(zero_copy_only=False)
    cls_k = label_table["event_class_k"].to_numpy(zero_copy_only=False)
    tf_k = label_table["time_to_first_k_min"].to_numpy(zero_copy_only=False)
    exc_z = label_table["max_excursion_z"].to_numpy(zero_copy_only=False)
    reg = label_table["vol_regime"].to_numpy(zero_copy_only=False)
    ext = label_table["vol_extreme"].to_numpy(zero_copy_only=False)

    folds = build_walk_forward_folds(horizon_min=horizon_min)
    checkpoints = survival_checkpoints(horizon_min)

    oof_idx_parts: list[np.ndarray] = []
    oof_fold_parts: list[np.ndarray] = []
    oof_p_k_parts: list[np.ndarray] = []
    oof_p_3_parts: list[np.ndarray] = []
    oof_cls_parts: list[np.ndarray] = []
    oof_q50_parts: list[np.ndarray] = []
    oof_q90_parts: list[np.ndarray] = []
    oof_crps_fold: list[float] = []
    oof_ibs_fold: list[float] = []
    oof_q_all: list[np.ndarray] = []
    oof_surv_all: list[np.ndarray] = []
    fold_reports: list[dict[str, Any]] = []
    oof_th_2x_parts: list[np.ndarray] = []
    oof_th_top5_parts: list[np.ndarray] = []

    for fold in folds:
        tr_m, te_m = fold_masks(ts, fold)
        te_idx = np.flatnonzero(te_m)
        if te_idx.size == 0 or int(np.count_nonzero(tr_m)) < 100:
            continue

        X_tr, X_te = X[tr_m], X[te_m]

        # 1. Event probability (primary k-sigma + secondary fixed 3%)
        p_tr_k, p_te_k = _fit_predict_binary_logit(X_tr, ev_k[tr_m], X_te)
        _, p_te_3 = _fit_predict_binary_logit(X_tr, ev_3[tr_m], X_te)
        train_prev = float(np.mean(ev_k[tr_m]))
        oof_th_2x_parts.append(np.full(te_idx.size, 2.0 * train_prev, dtype=np.float64))
        oof_th_top5_parts.append(np.full(te_idx.size, float(np.quantile(p_tr_k, 0.95)), dtype=np.float64))

        # 2. Direction (4-class)
        p_cls_te = _fit_predict_multiclass_logit(X_tr, cls_k[tr_m], X_te, n_classes=4)

        # 3. Magnitude distribution (CRPS on max_excursion_z)
        q_te = _fit_predict_magnitude_quantiles(X_tr, exc_z[tr_m], X_te)
        fold_crps = crps_from_quantiles(exc_z[te_m], q_te)

        # 4. Timing / Survival curve (IBS)
        surv_te = _fit_predict_survival_curve(X_tr, ev_k[tr_m], tf_k[tr_m], X_te, checkpoints)
        fold_ibs = integrated_brier_score(ev_k[te_m], tf_k[te_m], surv_te, checkpoints)

        # Fold metrics
        f_brier = brier_score(ev_k[te_m], p_te_k)
        f_ll = log_loss_binary(ev_k[te_m], p_te_k)
        f_brier_3 = brier_score(ev_3[te_m], p_te_3)
        f_ll_3 = log_loss_binary(ev_3[te_m], p_te_3)
        f_mc_ll = multiclass_log_loss(cls_k[te_m], p_cls_te)
        f_mc_brier = multiclass_brier(cls_k[te_m], p_cls_te)

        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "test_start": fold.test_start_iso,
                "test_end": fold.test_end_iso,
                "n_train": int(np.count_nonzero(tr_m)),
                "n_test": int(te_idx.size),
                "events_k": int(np.count_nonzero(ev_k[te_m])),
                "brier": round(f_brier, 6),
                "log_loss": round(f_ll, 6),
                "brier_3pct": round(f_brier_3, 6),
                "log_loss_3pct": round(f_ll_3, 6),
                "multiclass_log_loss": round(f_mc_ll, 6),
                "multiclass_brier": round(f_mc_brier, 6),
                "crps_z": round(fold_crps, 6),
                "ibs": round(fold_ibs, 6),
            }
        )

        oof_idx_parts.append(te_idx)
        oof_fold_parts.append(np.full(te_idx.size, fold.fold_id, dtype=object))
        oof_p_k_parts.append(p_te_k)
        oof_p_3_parts.append(p_te_3)
        oof_cls_parts.append(p_cls_te)
        oof_q50_parts.append(q_te[:, QUANTILE_GRID.index(0.50)])
        oof_q90_parts.append(q_te[:, QUANTILE_GRID.index(0.90)])
        oof_q_all.append(q_te)
        oof_surv_all.append(surv_te)
        oof_crps_fold.append(fold_crps)
        oof_ibs_fold.append(fold_ibs)

    oof_idx = np.concatenate(oof_idx_parts)
    oof_folds = np.concatenate(oof_fold_parts)
    p_k = np.concatenate(oof_p_k_parts)
    p_3 = np.concatenate(oof_p_3_parts)
    p_cls = np.vstack(oof_cls_parts)
    q_all = np.vstack(oof_q_all)
    surv_all = np.vstack(oof_surv_all)
    th_2x = np.concatenate(oof_th_2x_parts)
    th_top5 = np.concatenate(oof_th_top5_parts)

    y_k = ev_k[oof_idx]
    y_3 = ev_3[oof_idx]
    y_cls = cls_k[oof_idx]
    y_tf = tf_k[oof_idx]
    y_exc = exc_z[oof_idx]
    y_reg = reg[oof_idx]
    y_ext = ext[oof_idx]

    # Constant climatology reference (predicting exact OOF prevalence) to verify baseline skill
    const_p = np.full(y_k.size, float(np.mean(y_k)))
    clim_brier = brier_score(y_k, const_p)
    clim_ll = log_loss_binary(y_k, const_p)

    # Full 12-fold summary + Depth-aligned 10-fold (F03..F12: 2023-01 -> 2025-06) summary
    reg_report = regime_calibration_report(y_k, p_k, y_reg, y_ext)
    warn_2x = warning_usefulness_metrics(y_k, p_k, y_tf, horizon_min, alert_threshold=th_2x)
    warn_top5 = warning_usefulness_metrics(y_k, p_k, y_tf, horizon_min, alert_threshold=th_top5)

    depth_mask = oof_folds >= "F03_2023Q1"
    depth_folds = [f for f in fold_reports if f["fold_id"] >= "F03_2023Q1"]
    depth_summary = (
        {
            "folds": len(depth_folds),
            "n_test": int(np.count_nonzero(depth_mask)),
            "brier": round(brier_score(y_k[depth_mask], p_k[depth_mask]), 6),
            "log_loss": round(log_loss_binary(y_k[depth_mask], p_k[depth_mask]), 6),
            "brier_3pct": round(brier_score(y_3[depth_mask], p_3[depth_mask]), 6),
            "crps_z": round(crps_from_quantiles(y_exc[depth_mask], q_all[depth_mask]), 6),
            "ibs": round(
                integrated_brier_score(y_k[depth_mask], y_tf[depth_mask], surv_all[depth_mask], checkpoints),
                6,
            ),
        }
        if bool(np.any(depth_mask))
        else {}
    )

    overall_brier = brier_score(y_k, p_k)
    overall_ll = log_loss_binary(y_k, p_k)
    overall_crps = crps_from_quantiles(y_exc, q_all)
    overall_ibs = integrated_brier_score(y_k, y_tf, surv_all, checkpoints)

    # Conditional directional accuracy on actual single-direction events (up_only vs down_only)
    dir_mask = (y_cls == 1) | (y_cls == 2)
    if bool(np.any(dir_mask)):
        p_up_cond = p_cls[dir_mask, 1] / np.maximum(p_cls[dir_mask, 1] + p_cls[dir_mask, 2], 1e-12)
        y_up_cond = (y_cls[dir_mask] == 1).astype(np.float64)
        cond_dir_brier = round(brier_score(y_up_cond, p_up_cond), 6)
        cond_dir_acc = round(100.0 * float(np.mean((p_up_cond >= 0.5) == (y_up_cond > 0.5))), 2)
    else:
        cond_dir_brier = None
        cond_dir_acc = None

    summary = {
        "horizon": horizon_name,
        "horizon_min": horizon_min,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_folds": len(fold_reports),
        "n_oof_windows": int(oof_idx.size),
        "overall": {
            "brier": round(overall_brier, 6),
            "log_loss": round(overall_ll, 6),
            "climatology_brier": round(clim_brier, 6),
            "climatology_log_loss": round(clim_ll, 6),
            "brier_skill_vs_const_pct": round(100.0 * (clim_brier - overall_brier) / max(clim_brier, 1e-12), 2),
            "log_loss_skill_vs_const_pct": round(100.0 * (clim_ll - overall_ll) / max(clim_ll, 1e-12), 2),
            "brier_3pct": round(brier_score(y_3, p_3), 6),
            "log_loss_3pct": round(log_loss_binary(y_3, p_3), 6),
            "multiclass_log_loss": round(multiclass_log_loss(y_cls, p_cls), 6),
            "multiclass_brier": round(multiclass_brier(y_cls, p_cls), 6),
            "cond_up_vs_down_brier": cond_dir_brier,
            "cond_up_vs_down_acc_pct": cond_dir_acc,
            "crps_z": round(overall_crps, 6),
            "ibs": round(overall_ibs, 6),
            "survival_checkpoints_min": list(checkpoints),
        },
        "regimes": reg_report,
        "warning_2x_prevalence": warn_2x,
        "warning_top5pct_budget": warn_top5,
        "depth_window_10fold": depth_summary,
        "folds": fold_reports,
    }

    oof_table = pa.table(
        {
            "open_time_ms": ts[oof_idx],
            "fold_id": oof_folds.tolist(),
            "p_event_k": p_k,
            "p_event_3pct": p_3,
            "p_cls_none": p_cls[:, 0],
            "p_cls_up": p_cls[:, 1],
            "p_cls_down": p_cls[:, 2],
            "p_cls_both": p_cls[:, 3],
            "q50_exc_z": np.concatenate(oof_q50_parts),
            "q90_exc_z": np.concatenate(oof_q90_parts),
            "surv_end": surv_all[:, -1],
        }
    )
    return summary, oof_table


def run_all_vol_baselines(
    data_dir: Path,
    symbol: str = "SOL",
    horizons: tuple[str, ...] = ("5m", "15m", "1h", "4h"),
    min_free_gb: float = 20.0,
) -> dict[str, Any]:
    """Run and save Step 6 Volatility-Only Baselines across all 4 horizons."""
    t0 = time.perf_counter()
    check_disk_headroom(data_dir, min_free_gb=min_free_gb)
    hist_dir = data_dir / "historical" / "binance"
    p4_dir = data_dir / "research" / "phase4"
    label_dir = p4_dir / "labels"
    base_dir = p4_dir / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)

    grid = load_mark_price_grid(hist_dir, symbol=symbol)
    horizon_results: dict[str, Any] = {}
    total_oof_bytes = 0

    for h_name in horizons:
        h_min = HORIZONS_MIN[h_name]
        lbl_path = label_dir / f"{symbol.lower()}_labels_{h_name}.parquet"
        lbl_tbl = pq.read_table(lbl_path)
        summary, oof_tbl = run_vol_baseline_horizon(grid, lbl_tbl, h_name, h_min)
        oof_path = base_dir / f"vol_baseline_oof_{h_name}.parquet"
        total_oof_bytes += write_parquet_atomic(oof_tbl, oof_path)
        horizon_results[h_name] = summary

    scoreboard = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": symbol,
        "features": list(VOL_BASELINE_FEATURES),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "oof_parquet_total_mb": round(total_oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(data_dir, min_free_gb=min_free_gb),
        "horizons": horizon_results,
    }
    (base_dir / "vol_baseline_scoreboard.json").write_text(
        json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8"
    )
    return scoreboard


def format_baseline_report(sb: dict[str, Any]) -> str:
    """Format the Step 6 Volatility-Only Baseline scoreboard cleanly."""
    lines = [
        "=" * 98,
        "PHASE 4 STEP 6 — VOLATILITY-ONLY BASELINE SCOREBOARD (12 QUARTERLY WALK-FORWARD FOLDS: 2022Q3-2025Q2)",
        f"Built in {sb['elapsed_sec']:.1f}s | OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        "=" * 98,
        "\n1. MINIMUM STANDARD TO BEAT (EVENT PROBABILITY, DIRECTION, MAGNITUDE CRPS, TIMING IBS)",
        f"  {'Hor':<4} | {'Brier':>8} | {'LogLoss':>8} | {'LL Skill':>8} | {'ECE':>7} | "
        f"{'MC-LL':>7} | {'Up/Dn%':>6} | {'CRPS_z':>7} | {'IBS':>7} | {'3% Brier':>8}",
        "  " + "-" * 98,
    ]
    for h_name in ("5m", "15m", "1h", "4h"):
        if h_name not in sb["horizons"]:
            continue
        h = sb["horizons"][h_name]
        o = h["overall"]
        ece = h["regimes"]["overall"]["ece"]
        ud = f"{o['cond_up_vs_down_acc_pct']:.1f}%" if o["cond_up_vs_down_acc_pct"] is not None else "n/a"
        lines.append(
            f"  {h_name:<4} | {o['brier']:8.6f} | {o['log_loss']:8.6f} | "
            f"{o['log_loss_skill_vs_const_pct']:+7.2f}% | {ece:7.5f} | "
            f"{o['multiclass_log_loss']:7.5f} | {ud:>6} | "
            f"{o['crps_z']:7.5f} | {o['ibs']:7.5f} | {o['brier_3pct']:8.6f}"
        )

    lines.append("\n2. REGIME CALIBRATION CHECK (ECE <= 0.03 & COUNT RATIO IN [0.75, 1.25])")
    for h_name in ("5m", "15m", "1h", "4h"):
        if h_name not in sb["horizons"]:
            continue
        r = sb["horizons"][h_name]["regimes"]
        parts = []
        for rk in ("calm", "normal", "wild"):
            d = r[rk]
            ece_s = f"{d['ece']:.4f}" if d.get("ece") is not None else "n/a"
            cnt_s = f"{d['count_ratio']:.2f}x" if d.get("count_ratio") is not None else "n/a"
            parts.append(f"{rk}: ECE={ece_s} cnt={cnt_s} ({d.get('actual_events', 0):,})")
        lines.append(f"  {h_name:<4} | " + " | ".join(parts))

    lines.append("\n3. WARNING USEFULNESS (2x-PREVALENCE THRESHOLD vs TOP-5% ALERT BUDGET)")
    for h_name in ("5m", "15m", "1h", "4h"):
        if h_name not in sb["horizons"]:
            continue
        h = sb["horizons"][h_name]
        w2 = h["warning_2x_prevalence"]["all_windows"]
        w5 = h["warning_top5pct_budget"]["all_windows"]
        l2 = f"{w2['precision_lift']:.2f}x" if w2["precision_lift"] is not None else "n/a"
        ld2 = f"{100.0 * w2['median_lead_frac']:.1f}%" if w2["median_lead_frac"] is not None else "n/a"
        l5 = f"{w5['precision_lift']:.2f}x" if w5["precision_lift"] is not None else "n/a"
        ld5 = f"{100.0 * w5['median_lead_frac']:.1f}%" if w5["median_lead_frac"] is not None else "n/a"
        lines.append(
            f"  {h_name:<4} | 2x-prev: lift={l2:>6} lead={ld2:>5} alerts={w2['alerts']:6,d} | "
            f"top-5%: lift={l5:>6} lead={ld5:>5} rec={100.0*(w5['recall'] or 0):.1f}%"
        )

    lines.append("\n4. DEPTH-ALIGNED 10-FOLD BENCHMARK (2023 Q1 -> 2025 Q2, FOR LATER BOOK_DEPTH A/B)")
    for h_name in ("5m", "15m", "1h", "4h"):
        if h_name not in sb["horizons"]:
            continue
        ds = sb["horizons"][h_name]["depth_window_10fold"]
        if ds:
            lines.append(
                f"  {h_name:<4} | n={ds['n_test']:7,d} | Brier={ds['brier']:.6f} | "
                f"LogLoss={ds['log_loss']:.6f} | CRPS_z={ds['crps_z']:.5f} | IBS={ds['ibs']:.5f}"
            )

    lines.append("=" * 98)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 6: Build Volatility-Only Baseline.")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args(argv)

    sb = run_all_vol_baselines(
        data_dir=settings.orb_data_dir,
        symbol=args.symbol,
        min_free_gb=args.min_free_gb,
    )
    print(format_baseline_report(sb))
    print(
        f"\nSaved scoreboard -> {settings.orb_data_dir / 'research' / 'phase4' / 'baseline' / 'vol_baseline_scoreboard.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())