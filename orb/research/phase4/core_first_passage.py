"""Step 9D (Phase 4 — Core Model 4): First-Passage Barrier Models.

Implements both frozen variants of ``FIRST_PASSAGE_SPEC`` under ``phase4_v1.0_frozen``:

1. **Variant A — ``drift_diffusion_physics``** (Analytical Log-Space Barrier Physics):
   - Exact asymmetric log-barriers ``a = log(1 + theta_k)`` and ``b = -log(1 - theta_k)``.
   - Exact one-sided barrier-touch probabilities ``P(tau_+k <= T)`` and ``P(tau_-k <= T)``
     via the log-space reflection principle (overflow-free ``erfcx`` formulation).
   - Exact unconditional two-sided competing-barrier probability ``P(tau_+k < tau_-k)``
     via the drifted Brownian scale function (overflow-free across all drift regimes).
   - Exact finite-horizon two-sided competing-barrier probabilities
     ``P(tau_+k <= T, tau_+k < tau_-k)``, ``P(tau_-k <= T, tau_-k < tau_+k)``,
     ``P(tau_+k < tau_-k | min <= T)``, and checkpoint survival curves ``S(t_m | X)``
     via the exact Method-of-Images series (``n = -8..8``, NEVER dividing one-sided touches).
   - Per-fold causal Ridge calibration of horizon-normalized drift and realized log-volatility
     scale plus a 2-scalar causal barrier scale calibration on purged inner validation.
   - Explicitly records the Gaussian drift-diffusion approximation caveat in every output.

2. **Variant B — ``competing_risks_cloglog``** (Cause-Specific Discrete-Time Hazards):
   - Fits cause-specific discrete-time complementary log-log hazards ``h_+(t_m | X)`` and
     ``h_-(t_m | X)`` with exact Prentice et al. competing-event right-censoring.
   - Computes exact overall survival ``S_both(t_m | X) = S_+(t_m | X) * S_-(t_m | X)``,
     exact Cumulative Incidence Functions ``CIF_+(T)`` and ``CIF_-(T)`` satisfying
     ``CIF_+(T) + CIF_-(T) = 1 - S_both(T)`` identically, exact conditional direction-first
     probability ``CIF_+(T) / (CIF_+(T) + CIF_-(T))``, marginal one-sided touches
     ``1 - S_+(T)`` & ``1 - S_-(T)``, and Timing IBS.

Run on Kaggle (or Lightsail) using the pre-built Dev bundle:
    python -m orb.research.phase4.core_first_passage \
        --prepared-bundle /kaggle/input/datasets/tessodas/orb-phase4-dev-v1 \
        --out-dir /kaggle/working/orb_out --tracks both --horizons 5m,15m,1h,4h
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from scipy.optimize import minimize
from scipy.special import erfcx, ndtr

from orb.research.phase4.causal_folds import compute_causal_fold_labels, purged_inner_val_split
from orb.research.phase4.core_common import (
    Phase4ModelMatrix,
    assemble_horizon_summary,
    build_master_feature_matrix,
    compute_track_pairwise_gates,
    fit_transform_median_scale,
    verify_and_load_baseline,
)
from orb.research.phase4.core_survival import (
    CloglogSurvivalFit,
    _hazard_ratio_w,
    _init_alpha_empirical,
    _neg_log1mexp,
)
from orb.research.phase4.coverage_audit import DEV_END_MS, DEV_END_YM, DEV_SOL_START_MS
from orb.research.phase4.evaluation import (
    _iso_date_to_ms,
    brier_score,
    build_walk_forward_folds,
    integrated_brier_score,
    log_loss_binary,
    survival_checkpoints,
)
from orb.research.phase4.event_labels import HORIZONS_MIN
from orb.research.phase4.experiment_spec import (
    FIRST_PASSAGE_SPEC,
    TRACK1_FOLDS_SPEC,
    TRACK2_FOLDS_SPEC,
    TRACK2_MIN_TRAIN_ISO,
)
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic
from orb.research.phase4.kaggle_bundle import load_prepared_bundle

CR_L2_GRID: tuple[float, ...] = tuple(
    float(v) for v in FIRST_PASSAGE_SPEC["variants"]["competing_risks_cloglog"]["l2_lambda_grid"]
)
RIDGE_ALPHA_GRID: tuple[float, ...] = (10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)
APPROXIMATION_NOTE: str = str(
    FIRST_PASSAGE_SPEC["variants"]["drift_diffusion_physics"]["documented_approximation_note"]
)
_INV_SQRT2 = float(1.0 / np.sqrt(2.0))
_FOUR_LN2 = float(4.0 * np.log(2.0))
_MATVEC_CHUNK = 65_536
_N_IMAGES_DEFAULT = 8


# ---------------------------------------------------------------------------
# Exact analytical log-space barrier physics (Variant A)
# ---------------------------------------------------------------------------


def _exp_ndtr(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Overflow-free evaluation of ``exp(c) * Phi(x)`` across the entire real line.

    For ``x < 0``, uses ``0.5 * exp(c - 0.5 * x^2) * erfcx(-x / sqrt(2))``, avoiding
    ``inf * 0 = nan`` whenever ``c`` is large and positive while ``x`` is negative.
    """
    c_arr, x_arr = np.broadcast_arrays(np.asarray(c, dtype=np.float64), np.asarray(x, dtype=np.float64))
    out = np.empty_like(x_arr, dtype=np.float64)
    neg = x_arr < 0.0
    if bool(np.any(neg)):
        xn = x_arr[neg]
        expo = np.clip(c_arr[neg] - 0.5 * xn * xn, -745.0, 500.0)
        out[neg] = 0.5 * np.exp(expo) * erfcx(-xn * _INV_SQRT2)
    pos = ~neg
    if bool(np.any(pos)):
        out[pos] = np.exp(np.clip(c_arr[pos], -745.0, 500.0)) * ndtr(x_arr[pos])
    return out


def asymmetric_log_barriers(theta_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact asymmetric log-space barriers ``(a, b) = (log(1+th), -log(1-th))``."""
    th = np.clip(np.asarray(theta_k, dtype=np.float64), 1e-6, 0.99)
    a = np.log1p(th)
    b = -np.log1p(-th)
    return a, b


def one_sided_touch_prob(
    barrier: np.ndarray,
    drift: np.ndarray,
    vol: np.ndarray,
) -> np.ndarray:
    """Exact one-sided reflection-principle touch probability ``P(max_{t<=1} (m*t + s*B_t) >= barrier)``."""
    d, m, s = np.broadcast_arrays(
        np.maximum(np.asarray(barrier, dtype=np.float64), 1e-9),
        np.asarray(drift, dtype=np.float64),
        np.maximum(np.asarray(vol, dtype=np.float64), 1e-9),
    )
    inv_s = 1.0 / s
    p = ndtr((-d + m) * inv_s) + _exp_ndtr(2.0 * m * d * inv_s * inv_s, (-d - m) * inv_s)
    return np.clip(p, 0.0, 1.0)


def two_sided_unconditional_up_first(
    a: np.ndarray,
    b: np.ndarray,
    drift: np.ndarray,
    vol: np.ndarray,
) -> np.ndarray:
    """Exact infinite-horizon competing-barrier probability ``P(tau_+a < tau_-b)``."""
    aa, bb, m, s = np.broadcast_arrays(
        np.maximum(np.asarray(a, dtype=np.float64), 1e-9),
        np.maximum(np.asarray(b, dtype=np.float64), 1e-9),
        np.asarray(drift, dtype=np.float64),
        np.maximum(np.asarray(vol, dtype=np.float64), 1e-9),
    )
    L = aa + bb
    gamma = (2.0 * m) / (s * s)
    gL = gamma * L

    out = np.empty_like(aa, dtype=np.float64)
    small = np.abs(gL) < 1e-6
    pos = (~small) & (gamma > 0.0)
    neg = (~small) & (gamma < 0.0)

    if bool(np.any(small)):
        # Exact first-order Taylor expansion around gamma = 0
        out[small] = (bb[small] / L[small]) * (1.0 + 0.5 * gamma[small] * aa[small])
    if bool(np.any(pos)):
        gp = gamma[pos]
        num = -np.expm1(-np.minimum(gp * bb[pos], 700.0))
        den = -np.expm1(-np.minimum(gp * L[pos], 700.0))
        out[pos] = num / np.maximum(den, 1e-300)
    if bool(np.any(neg)):
        gn = -gamma[neg]
        scale = np.exp(-np.minimum(gn * aa[neg], 745.0))
        num = -np.expm1(-np.minimum(gn * bb[neg], 700.0))
        den = -np.expm1(-np.minimum(gn * L[neg], 700.0))
        out[neg] = scale * (num / np.maximum(den, 1e-300))
    return np.clip(out, 0.0, 1.0)


def two_sided_up_first_by_T(
    a: np.ndarray,
    b: np.ndarray,
    drift: np.ndarray,
    vol: np.ndarray,
    n_images: int = _N_IMAGES_DEFAULT,
) -> np.ndarray:
    """Exact finite-horizon ``P(tau_+a <= T and tau_+a < tau_-b)`` via Method of Images (``n = -8..8``).

    Every term in the alternating flux-integral series is proven overflow-free across all
    ``(a, b, drift, vol)`` with zero division by drift (continuous at ``drift = 0``).
    """
    aa, bb, m, s = np.broadcast_arrays(
        np.maximum(np.asarray(a, dtype=np.float64), 1e-9),
        np.maximum(np.asarray(b, dtype=np.float64), 1e-9),
        np.asarray(drift, dtype=np.float64),
        np.maximum(np.asarray(vol, dtype=np.float64), 1e-9),
    )
    L = aa + bb
    inv_s = 1.0 / s
    inv_s2 = inv_s * inv_s
    tot = np.zeros_like(aa, dtype=np.float64)

    for k in range(0, int(n_images) + 1):
        d = aa + 2.0 * k * L
        tot += _exp_ndtr(-2.0 * k * L * m * inv_s2, (-d + m) * inv_s)
        tot += _exp_ndtr(2.0 * (aa + k * L) * m * inv_s2, (-d - m) * inv_s)
    for n in range(1, int(n_images) + 1):
        e = 2.0 * n * L - aa
        tot -= _exp_ndtr(2.0 * (aa - n * L) * m * inv_s2, (-e + m) * inv_s)
        tot -= _exp_ndtr(2.0 * n * L * m * inv_s2, (-e - m) * inv_s)
    return np.clip(tot, 0.0, 1.0)


def drift_diffusion_barrier_probs(
    theta_k: np.ndarray,
    drift: np.ndarray,
    vol: np.ndarray,
    n_images: int = _N_IMAGES_DEFAULT,
) -> dict[str, np.ndarray]:
    """Compute all exact first-passage probabilities for asymmetric barriers ``theta_k``."""
    a, b = asymmetric_log_barriers(theta_k)
    m = np.asarray(drift, dtype=np.float64)
    s = np.maximum(np.asarray(vol, dtype=np.float64), 1e-9)

    p_up_touch = one_sided_touch_prob(a, m, s)
    p_dn_touch = one_sided_touch_prob(b, -m, s)

    p_up_first = two_sided_up_first_by_T(a, b, m, s, n_images=n_images)
    p_dn_first = two_sided_up_first_by_T(b, a, -m, s, n_images=n_images)

    # Guarantee coherent joint partition (guards 1e-15 floating rounding when exit ~ 1)
    p_any = np.clip(p_up_first + p_dn_first, 0.0, 1.0)
    over = (p_up_first + p_dn_first) > 1.0
    if bool(np.any(over)):
        tot_o = p_up_first[over] + p_dn_first[over]
        p_up_first[over] /= tot_o
        p_dn_first[over] /= tot_o

    p_up_inf = two_sided_unconditional_up_first(a, b, m, s)
    denom = p_up_first + p_dn_first
    p_up_cond = np.where(denom > 1e-12, p_up_first / np.maximum(denom, 1e-12), p_up_inf)
    return {
        "p_up_touch": p_up_touch,
        "p_dn_touch": p_dn_touch,
        "p_up_first": p_up_first,
        "p_dn_first": p_dn_first,
        "p_any": p_any,
        "p_up_before_down_inf": p_up_inf,
        "p_up_before_down_cond": np.clip(p_up_cond, 0.0, 1.0),
    }


def _drift_diffusion_survival_curve(
    theta_k: np.ndarray,
    drift: np.ndarray,
    vol: np.ndarray,
    checkpoints: tuple[int, ...],
    horizon_min: int,
    n_images: int = _N_IMAGES_DEFAULT,
) -> np.ndarray:
    """Compute exact two-sided survival curve ``S(c_m | X)`` at every checkpoint ``c_m``."""
    a, b = asymmetric_log_barriers(theta_k)
    m = np.asarray(drift, dtype=np.float64)
    s = np.maximum(np.asarray(vol, dtype=np.float64), 1e-9)
    n_rows = a.size
    surv = np.empty((n_rows, len(checkpoints)), dtype=np.float64)
    for j, t_min in enumerate(checkpoints):
        tau = float(t_min) / float(horizon_min)
        m_tau = m * tau
        s_tau = s * np.sqrt(tau)
        pu = two_sided_up_first_by_T(a, b, m_tau, s_tau, n_images=n_images)
        pd = two_sided_up_first_by_T(b, a, -m_tau, s_tau, n_images=n_images)
        surv[:, j] = np.clip(1.0 - pu - pd, 0.0, 1.0)
    return np.minimum.accumulate(surv, axis=1)


# ---------------------------------------------------------------------------
# Causal per-fold Ridge + 2-scalar barrier calibration for Variant A
# ---------------------------------------------------------------------------


def _compute_realized_drift_and_vol_targets(
    mark_grid: dict[str, np.ndarray],
    open_time_ms: np.ndarray,
    sigma_h: np.ndarray,
    horizon_min: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract realized normalized log-return and log-vol ratio strictly for training rows."""
    grid_ts = mark_grid["open_time_ms"]
    close = np.asarray(mark_grid["close"], dtype=np.float64)
    high = np.asarray(mark_grid["high"], dtype=np.float64)
    low = np.asarray(mark_grid["low"], dtype=np.float64)
    grid_start_ms = int(grid_ts[0])

    # Blended 1m variance (50% close-to-close + 50% Parkinson) via O(1) prefix sum
    n_g = close.size
    r1_sq = np.zeros(n_g, dtype=np.float64)
    ok_c = (close[1:] > 0.0) & (close[:-1] > 0.0)
    r1 = np.zeros(n_g - 1, dtype=np.float64)
    r1[ok_c] = np.log(close[1:][ok_c] / close[:-1][ok_c])
    r1_sq[1:] = r1 * r1

    ok_hl = (high > 0.0) & (low > 0.0) & (high >= low)
    hl_v = np.zeros(n_g, dtype=np.float64)
    hl_v[ok_hl] = (np.log(high[ok_hl] / low[ok_hl]) ** 2) / _FOUR_LN2
    v1m = 0.5 * r1_sq + 0.5 * hl_v
    cs_v = np.concatenate(([0.0], np.cumsum(v1m)))

    g_idx = ((open_time_ms - grid_start_ms) // 60_000).astype(np.intp)
    p0 = close[g_idx - 1]
    p_end = close[g_idx + horizon_min - 1]
    ret_h = np.log(np.maximum(p_end, 1e-12) / np.maximum(p0, 1e-12))

    var_h = np.maximum(cs_v[g_idx + horizon_min] - cs_v[g_idx], 1e-12)
    real_vol_h = np.sqrt(var_h)
    sig_safe = np.maximum(np.asarray(sigma_h, dtype=np.float64), 1e-6)

    y_drift_z = np.clip(ret_h / sig_safe, -10.0, 10.0)
    y_log_vol = np.clip(np.log(np.maximum(real_vol_h, 1e-6) / sig_safe), -3.0, 3.0)
    return y_drift_z, y_log_vol


def _xtx_xty_f64(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute ``(X^T X, X^T y, mean(y))`` in float64 chunks without duplicating float32 ``X``."""
    n, p = int(X.shape[0]), int(X.shape[1])
    y64 = np.asarray(y, dtype=np.float64)
    y_mean = float(np.mean(y64))
    yc = y64 - y_mean
    xtx = np.zeros((p, p), dtype=np.float64)
    xty = np.zeros(p, dtype=np.float64)
    for s in range(0, n, _MATVEC_CHUNK):
        e = min(s + _MATVEC_CHUNK, n)
        xb = np.asarray(X[s:e], dtype=np.float64)
        xtx += xb.T @ xb
        xty += xb.T @ yc[s:e]
    return xtx, xty, y_mean


def _predict_linear_f64(X: np.ndarray, w: np.ndarray, b0: float) -> np.ndarray:
    n = int(X.shape[0])
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, _MATVEC_CHUNK):
        e = min(s + _MATVEC_CHUNK, n)
        out[s:e] = np.asarray(X[s:e], dtype=np.float64) @ w + b0
    return out


def _tune_and_fit_ridge(
    X_itr: np.ndarray,
    y_itr: np.ndarray,
    X_iva: np.ndarray,
    y_iva: np.ndarray,
    alpha_grid: tuple[float, ...] = RIDGE_ALPHA_GRID,
) -> tuple[float, np.ndarray]:
    """Select Ridge ``alpha`` strictly on purged inner-val MSE and return ``(best_alpha, va_pred)``."""
    xtx, xty, y_mean = _xtx_xty_f64(X_itr, y_itr)
    p = xtx.shape[0]
    eye = np.eye(p, dtype=np.float64)
    y_iva64 = np.asarray(y_iva, dtype=np.float64)

    best_alpha = alpha_grid[-1]
    best_mse = float("inf")
    best_pred = np.full(X_iva.shape[0], y_mean, dtype=np.float64)
    for alpha in alpha_grid:
        w = np.linalg.solve(xtx + float(alpha) * eye, xty)
        pred = _predict_linear_f64(X_iva, w, y_mean)
        mse = float(np.mean((y_iva64 - pred) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
            best_pred = pred
    return best_alpha, best_pred


def _fit_ridge_full(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    xtx, xty, y_mean = _xtx_xty_f64(X_tr, y_tr)
    w = np.linalg.solve(xtx + float(alpha) * np.eye(xtx.shape[0], dtype=np.float64), xty)
    return w, y_mean


def _calibrate_physics_scales(
    theta_va: np.ndarray,
    m_raw_va: np.ndarray,
    s_raw_va: np.ndarray,
    hu_va: np.ndarray,
    hd_va: np.ndarray,
    ev_va: np.ndarray,
) -> tuple[float, float, float]:
    """Fit 2 causal scalars ``(drift_mult, vol_mult)`` minimizing purged inner-val barrier NLL."""
    a_va, _ = asymmetric_log_barriers(theta_va)
    m_cap = 2.0 * a_va
    hu_f = hu_va.astype(np.float64)
    hd_f = hd_va.astype(np.float64)
    ev_f = ev_va.astype(np.float64)

    def _loss(params: np.ndarray) -> float:
        c_m = float(params[0])
        c_s = float(np.exp(params[1]))
        m_eff = np.clip(c_m * m_raw_va, -m_cap, m_cap)
        s_eff = np.maximum(c_s * s_raw_va, 1e-6)
        pr = drift_diffusion_barrier_probs(theta_va, m_eff, s_eff, n_images=4)
        return (
            log_loss_binary(hu_f, pr["p_up_touch"])
            + log_loss_binary(hd_f, pr["p_dn_touch"])
            + log_loss_binary(ev_f, pr["p_any"])
        )

    res = minimize(
        _loss,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, 3.0), (np.log(0.4), np.log(3.0))],
        options={"maxiter": 40, "ftol": 1e-6},
    )
    c_m_hat = float(np.clip(res.x[0], 0.0, 3.0))
    c_s_hat = float(np.exp(np.clip(res.x[1], np.log(0.4), np.log(3.0))))

    pr_hat = drift_diffusion_barrier_probs(
        theta_va,
        np.clip(c_m_hat * m_raw_va, -m_cap, m_cap),
        np.maximum(c_s_hat * s_raw_va, 1e-6),
        n_images=4,
    )
    th5_va = float(np.quantile(pr_hat["p_any"], 0.95))
    return c_m_hat, c_s_hat, th5_va


def run_drift_diffusion_track_version_horizon(
    matrix: Phase4ModelMatrix,
    lbl_cols: dict[str, np.ndarray],
    lbl_to_master: np.ndarray,
    horizon_name: str,
    horizon_min: int,
    feature_set: str,
    folds_spec: tuple[tuple[str, str, str], ...],
    min_train_ms: int | None = None,
    row_mask: np.ndarray | None = None,
    track_label: str = "track1",
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run Core Model 4 Variant A (Exact Drift-Diffusion Barrier Physics) across all folds."""
    t0 = time.perf_counter()
    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)
    checkpoints = survival_checkpoints(horizon_min)

    oof_ts, oof_fold = [], []
    oof_ev_k, oof_hu_k, oof_hd_k, oof_fh_k, oof_tf_k, oof_reg, oof_ext = [], [], [], [], [], [], []
    oof_pk, oof_phu, oof_phd, oof_puf_cond, oof_puf_inf, oof_surv = [], [], [], [], [], []
    oof_drift, oof_vol_scale, oof_th2x, oof_th5 = [], [], [], []
    fold_reports: list[dict[str, Any]] = []

    for f_i, fold in enumerate(folds, 1):
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue

        X_tr_raw, X_te_raw, _ = matrix.extract_fold_matrices(cfd, lbl_to_master, feature_set, dtype=np.float32)
        tr, te = cfd.train_labels, cfd.test_labels
        y_dz_tr, y_lv_tr = _compute_realized_drift_and_vol_targets(
            matrix.mark_grid, tr["open_time_ms"], tr["sigma_h"], horizon_min
        )

        in_tr_m, in_va_m = purged_inner_val_split(tr["open_time_ms"], horizon_min=horizon_min)
        if int(np.count_nonzero(in_tr_m)) >= 100 and int(np.count_nonzero(in_va_m)) >= 50:
            X_itr_s, X_iva_s = fit_transform_median_scale(X_tr_raw[in_tr_m], X_tr_raw[in_va_m], out_dtype=np.float32)
            a_drift, dz_va = _tune_and_fit_ridge(X_itr_s, y_dz_tr[in_tr_m], X_iva_s, y_dz_tr[in_va_m])
            a_vol, lv_va = _tune_and_fit_ridge(X_itr_s, y_lv_tr[in_tr_m], X_iva_s, y_lv_tr[in_va_m])
            del X_itr_s, X_iva_s

            sig_va = np.asarray(tr["sigma_h"][in_va_m], dtype=np.float64)
            th_va = cfd.k_fold * sig_va
            m_raw_va = dz_va * sig_va
            s_raw_va = np.exp(np.clip(lv_va, -2.5, 2.5)) * sig_va
            c_m, c_s, th5_val = _calibrate_physics_scales(
                th_va, m_raw_va, s_raw_va,
                tr["hit_up_k"][in_va_m], tr["hit_down_k"][in_va_m], tr["event_any_k"][in_va_m],
            )
        else:
            a_drift = a_vol = 1_000.0
            c_m, c_s, th5_val = 1.0, 1.0, float("nan")

        Xs_tr, Xs_te = fit_transform_median_scale(X_tr_raw, X_te_raw, out_dtype=np.float32)
        del X_tr_raw, X_te_raw
        w_d, b_d = _fit_ridge_full(Xs_tr, y_dz_tr, a_drift)
        w_v, b_v = _fit_ridge_full(Xs_tr, y_lv_tr, a_vol)

        dz_te = _predict_linear_f64(Xs_te, w_d, b_d)
        lv_te = _predict_linear_f64(Xs_te, w_v, b_v)
        sig_te = np.asarray(te["sigma_h"], dtype=np.float64)
        th_te = cfd.k_fold * sig_te
        a_te, _ = asymmetric_log_barriers(th_te)
        m_te = np.clip(c_m * dz_te * sig_te, -2.0 * a_te, 2.0 * a_te)
        s_te = np.maximum(c_s * np.exp(np.clip(lv_te, -2.5, 2.5)) * sig_te, 1e-6)

        probs = drift_diffusion_barrier_probs(th_te, m_te, s_te, n_images=_N_IMAGES_DEFAULT)
        surv_te = _drift_diffusion_survival_curve(th_te, m_te, s_te, checkpoints, horizon_min, n_images=_N_IMAGES_DEFAULT)

        if not np.isfinite(th5_val):
            dz_tr_p = _predict_linear_f64(Xs_tr, w_d, b_d)
            lv_tr_p = _predict_linear_f64(Xs_tr, w_v, b_v)
            sig_tr = np.asarray(tr["sigma_h"], dtype=np.float64)
            th_tr = cfd.k_fold * sig_tr
            a_tr, _ = asymmetric_log_barriers(th_tr)
            p_tr_any = drift_diffusion_barrier_probs(
                th_tr,
                np.clip(c_m * dz_tr_p * sig_tr, -2.0 * a_tr, 2.0 * a_tr),
                np.maximum(c_s * np.exp(np.clip(lv_tr_p, -2.5, 2.5)) * sig_tr, 1e-6),
                n_images=4,
            )["p_any"]
            th5_val = float(np.quantile(p_tr_any, 0.95))
        del Xs_tr, Xs_te

        tr_prev = float(np.mean(tr["event_any_k"]))
        oof_th2x.append(np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64))
        oof_th5.append(np.full(cfd.test_idx.size, th5_val, dtype=np.float64))

        f_ibs = integrated_brier_score(te["event_any_k"], te["time_to_first_k_min"], surv_te, checkpoints)
        te_dir_m = (te["first_hit_k"] == 1) | (te["first_hit_k"] == -1)
        f_dir_br = (
            round(brier_score((te["first_hit_k"][te_dir_m] == 1).astype(np.float64), probs["p_up_before_down_cond"][te_dir_m]), 6)
            if int(np.count_nonzero(te_dir_m)) >= 10
            else None
        )
        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "k_fold": cfd.k_fold,
                "ridge_alpha_drift": a_drift,
                "ridge_alpha_vol": a_vol,
                "drift_mult": round(c_m, 4),
                "vol_mult": round(c_s, 4),
                "n_train": int(cfd.train_idx.size),
                "n_test": int(cfd.test_idx.size),
                "events_k": int(np.count_nonzero(te["event_any_k"])),
                "brier": round(brier_score(te["event_any_k"], probs["p_any"]), 6),
                "log_loss": round(log_loss_binary(te["event_any_k"], probs["p_any"]), 6),
                "ibs": round(f_ibs, 6),
                "fp_up_touch_brier": round(brier_score(te["hit_up_k"], probs["p_up_touch"]), 6),
                "fp_down_touch_brier": round(brier_score(te["hit_down_k"], probs["p_dn_touch"]), 6),
                "fp_up_before_down_brier": f_dir_br,
            }
        )

        oof_ts.append(te["open_time_ms"])
        oof_fold.append(np.full(cfd.test_idx.size, fold.fold_id, dtype=object))
        oof_ev_k.append(te["event_any_k"])
        oof_hu_k.append(te["hit_up_k"])
        oof_hd_k.append(te["hit_down_k"])
        oof_fh_k.append(te["first_hit_k"])
        oof_tf_k.append(te["time_to_first_k_min"])
        oof_reg.append(te["vol_regime"])
        oof_ext.append(te["vol_extreme"])
        oof_pk.append(probs["p_any"])
        oof_phu.append(probs["p_up_touch"])
        oof_phd.append(probs["p_dn_touch"])
        oof_puf_cond.append(probs["p_up_before_down_cond"])
        oof_puf_inf.append(probs["p_up_before_down_inf"])
        oof_surv.append(surv_te)
        oof_drift.append(m_te / np.maximum(sig_te, 1e-6))
        oof_vol_scale.append(s_te / np.maximum(sig_te, 1e-6))

        if verbose and (f_i % 4 == 0 or f_i == len(folds)):
            print(
                f"  [fp_dd {track_label} {feature_set} {horizon_name}] fold {f_i}/{len(folds)} "
                f"cm={c_m:.2f} cs={c_s:.2f} Br={fold_reports[-1]['brier']:.5f} "
                f"IBS={f_ibs:.5f} dirBr={f_dir_br} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not oof_ts:
        raise ValueError(f"No valid folds produced for fp_drift_diffusion {track_label} {feature_set} {horizon_name}")

    p_k = np.concatenate(oof_pk)
    p_hu = np.concatenate(oof_phu)
    p_hd = np.concatenate(oof_phd)
    p_uf_c = np.concatenate(oof_puf_cond)
    p_uf_i = np.concatenate(oof_puf_inf)
    surv_all = np.vstack(oof_surv)

    summary = assemble_horizon_summary(
        model_name="core_4a_fp_drift_diffusion",
        track_label=track_label,
        feature_set=feature_set,
        horizon_name=horizon_name,
        horizon_min=horizon_min,
        elapsed_sec=time.perf_counter() - t0,
        fold_reports=fold_reports,
        y_k=np.concatenate(oof_ev_k),
        p_k=p_k,
        tf_k=np.concatenate(oof_tf_k),
        reg=np.concatenate(oof_reg),
        ext=np.concatenate(oof_ext),
        th_2x=np.concatenate(oof_th2x),
        th_top5=np.concatenate(oof_th5),
        y_hu=np.concatenate(oof_hu_k),
        p_hu=p_hu,
        y_hd=np.concatenate(oof_hd_k),
        p_hd=p_hd,
        y_fh=np.concatenate(oof_fh_k),
        p_uf=p_uf_c,
        surv_probs=surv_all,
        checkpoints=checkpoints,
        extra_meta={"documented_approximation_note": APPROXIMATION_NOTE, "n_images": _N_IMAGES_DEFAULT},
    )

    oof_tbl = pa.table(
        {
            "open_time_ms": np.concatenate(oof_ts),
            "fold_id": np.concatenate(oof_fold).tolist(),
            "p_event_k": p_k.astype(np.float32),
            "p_hit_up_k": p_hu.astype(np.float32),
            "p_hit_down_k": p_hd.astype(np.float32),
            "p_up_before_down": p_uf_c.astype(np.float32),
            "p_up_before_down_inf": p_uf_i.astype(np.float32),
            "drift_z_eff": np.concatenate(oof_drift).astype(np.float32),
            "vol_scale_eff": np.concatenate(oof_vol_scale).astype(np.float32),
        }
    )
    return summary, oof_tbl


# ---------------------------------------------------------------------------
# Fast exact cause-specific Competing-Risks Cloglog Hazards (Variant B)
# ---------------------------------------------------------------------------


def _fast_matvec(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Use direct BLAS SGEMV on float32 matrices (zero extra copy) or exact float64 matvec."""
    if X.dtype == np.float32:
        return (X @ v.astype(np.float32)).astype(np.float64)
    return np.asarray(X, dtype=np.float64) @ v


def _fast_rmatvec(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    if X.dtype == np.float32:
        return (X.T @ g.astype(np.float32)).astype(np.float64)
    return np.asarray(X, dtype=np.float64).T @ g


def encode_competing_risk_outcomes(
    first_hit_k: np.ndarray,
    tf_min: np.ndarray,
    cause_code: int,
    checkpoints: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode cause-specific survival outcomes with exact competing-event right-censoring.

    - Censored (``first_hit_k == 0``): ``surv_count = M`` (survived all ``M`` bins).
    - Target cause (``first_hit_k == cause_code``): fails in bin ``b_i``, ``surv_count = b_i``.
    - Competing exit (``first_hit_k != 0`` and ``!= cause_code``): right-censored at bin
      ``b_i`` (survived ``0..b_i-1``, left the risk set at ``b_i`` without target cause).
    """
    fh = np.asarray(first_hit_k, dtype=np.int8)
    tf = np.asarray(tf_min, dtype=np.float64)
    cp = np.asarray(checkpoints, dtype=np.float64)
    m = cp.size

    surv_count = np.full(fh.size, m, dtype=np.int32)
    any_exit = fh != 0
    if not bool(np.any(any_exit)):
        return surv_count, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.int32)

    exit_idx = np.flatnonzero(any_exit)
    exit_bins = np.clip(np.searchsorted(cp, tf[exit_idx], side="left"), 0, m - 1).astype(np.int32)
    surv_count[exit_idx] = exit_bins

    is_target = fh[exit_idx] == int(cause_code)
    ev_idx = exit_idx[is_target]
    ev_bins = exit_bins[is_target]
    return surv_count, ev_idx, ev_bins


def _cause_cloglog_nll_grad(
    theta: np.ndarray,
    X: np.ndarray,
    surv_count: np.ndarray,
    ev_idx: np.ndarray,
    ev_bins: np.ndarray,
    n_bins: int,
    l2_lambda: float,
) -> tuple[float, np.ndarray]:
    n = float(X.shape[0])
    alpha = theta[:n_bins]
    beta = theta[n_bins:]

    eta = np.clip(_fast_matvec(X, beta), -20.0, 20.0)
    exp_eta = np.exp(eta)
    exp_alpha = np.exp(np.clip(alpha, -25.0, 12.0))

    A = np.empty(n_bins + 1, dtype=np.float64)
    A[0] = 0.0
    np.cumsum(exp_alpha, out=A[1:])

    surv_term = exp_eta * A[surv_count]
    nll_sum = float(np.sum(surv_term))
    g_eta = surv_term.copy()

    r_by_k = np.bincount(surv_count, weights=exp_eta, minlength=n_bins + 1)
    s_at_risk = np.cumsum(r_by_k[:0:-1])[::-1]
    grad_alpha = exp_alpha * s_at_risk

    if ev_idx.size > 0:
        z_ev = np.clip(alpha[ev_bins] + eta[ev_idx], -30.0, 30.0)
        u_ev = np.exp(z_ev)
        nll_sum += float(np.sum(_neg_log1mexp(u_ev)))
        w_ev = _hazard_ratio_w(u_ev)
        g_eta[ev_idx] -= w_ev
        grad_alpha -= np.bincount(ev_bins, weights=w_ev, minlength=n_bins)

    reg_loss = 0.5 * float(l2_lambda) * float(np.dot(beta, beta))
    grad_beta = _fast_rmatvec(X, g_eta) + float(l2_lambda) * beta
    return float((nll_sum + reg_loss) / n), np.concatenate((grad_alpha, grad_beta)) / n


def fit_cause_specific_cloglog(
    Xs_tr: np.ndarray,
    first_hit_tr: np.ndarray,
    tf_tr: np.ndarray,
    cause_code: int,
    checkpoints: tuple[int, ...],
    l2_lambda: float = 10.0,
    init_theta: np.ndarray | None = None,
    max_iter: int = 80,
) -> CloglogSurvivalFit:
    """Fit cause-specific discrete-time cloglog hazard model via L-BFGS-B."""
    m = len(checkpoints)
    p = int(Xs_tr.shape[1])
    surv_count, ev_idx, ev_bins = encode_competing_risk_outcomes(first_hit_tr, tf_tr, cause_code, checkpoints)

    if init_theta is not None and init_theta.size == m + p:
        x0 = init_theta.astype(np.float64, copy=True)
    else:
        x0 = np.zeros(m + p, dtype=np.float64)
        x0[:m] = _init_alpha_empirical(surv_count, ev_bins, m)

    if ev_idx.size == 0:
        return CloglogSurvivalFit(
            alpha=x0[:m], beta=np.zeros(p, dtype=np.float64),
            checkpoints=checkpoints, l2_lambda=l2_lambda, converged=True, n_iter=0,
        )

    bounds = [(-22.0, 8.0)] * m + [(-10.0, 10.0)] * p
    res = minimize(
        _cause_cloglog_nll_grad,
        x0,
        args=(Xs_tr, surv_count, ev_idx, ev_bins, m, float(l2_lambda)),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": int(max_iter), "ftol": 1e-7, "gtol": 1e-4},
    )
    theta_hat = np.asarray(res.x, dtype=np.float64)
    return CloglogSurvivalFit(
        alpha=theta_hat[:m].copy(),
        beta=theta_hat[m:].copy(),
        checkpoints=checkpoints,
        l2_lambda=float(l2_lambda),
        converged=bool(res.success),
        n_iter=int(getattr(res, "nit", 0)),
    )


def predict_competing_risks_cif(
    fit_up: CloglogSurvivalFit,
    fit_dn: CloglogSurvivalFit,
    Xs: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact Cumulative Incidence Functions ``(CIF_+, CIF_-, S_both, P_up_first|exit)``.

    Uses exact continuous-time grouped competing hazards ``Lambda_{+,m}`` and ``Lambda_{-,m}``
    so ``CIF_+(T) + CIF_-(T) = 1 - S_both(T)`` holds identically with zero probability overflow.
    """
    eta_u = np.clip(_fast_matvec(Xs, fit_up.beta), -20.0, 20.0)
    eta_d = np.clip(_fast_matvec(Xs, fit_dn.beta), -20.0, 20.0)
    lam_u = np.exp(eta_u)[:, None] * np.exp(np.clip(fit_up.alpha, -25.0, 12.0))[None, :]
    lam_d = np.exp(eta_d)[:, None] * np.exp(np.clip(fit_dn.alpha, -25.0, 12.0))[None, :]
    lam_tot = lam_u + lam_d

    cum_u = np.cumsum(lam_u, axis=1)
    cum_d = np.cumsum(lam_d, axis=1)
    surv_both = np.minimum.accumulate(np.clip(np.exp(-(cum_u + cum_d)), 0.0, 1.0), axis=1)

    s_prev = np.concatenate((np.ones((Xs.shape[0], 1), dtype=np.float64), surv_both[:, :-1]), axis=1)
    d_exit = np.maximum(s_prev - surv_both, 0.0)
    share_u = np.where(lam_tot > 1e-18, lam_u / np.maximum(lam_tot, 1e-18), 0.5)
    share_d = 1.0 - share_u

    cif_up_curve = np.cumsum(d_exit * share_u, axis=1)
    cif_dn_curve = np.cumsum(d_exit * share_d, axis=1)
    cif_up = np.clip(cif_up_curve[:, -1], 0.0, 1.0)
    cif_dn = np.clip(cif_dn_curve[:, -1], 0.0, 1.0)
    p_any = np.clip(1.0 - surv_both[:, -1], 0.0, 1.0)

    # Marginal cause-specific touch probabilities 1 - S_+(T) >= CIF_+(T)
    p_up_touch = np.clip(-np.expm1(-cum_u[:, -1]), 0.0, 1.0)
    p_dn_touch = np.clip(-np.expm1(-cum_d[:, -1]), 0.0, 1.0)

    tot_cif = cif_up + cif_dn
    # Fallback ratio using total integrated hazards if tot_cif underflows
    haz_ratio = cum_u[:, -1] / np.maximum(cum_u[:, -1] + cum_d[:, -1], 1e-18)
    p_up_cond = np.where(tot_cif > 1e-12, cif_up / np.maximum(tot_cif, 1e-12), haz_ratio)

    return {
        "surv_both": surv_both,
        "p_any": p_any,
        "cif_up": cif_up,
        "cif_dn": cif_dn,
        "p_up_touch": p_up_touch,
        "p_dn_touch": p_dn_touch,
        "p_up_before_down": np.clip(p_up_cond, 0.0, 1.0),
        "eta_up": eta_u,
        "eta_dn": eta_d,
    }


def _tune_competing_risks_l2(
    X_itr_s: np.ndarray,
    fh_itr: np.ndarray,
    tf_itr: np.ndarray,
    X_iva_s: np.ndarray,
    ev_iva: np.ndarray,
    fh_iva: np.ndarray,
    tf_iva: np.ndarray,
    hu_iva: np.ndarray,
    hd_iva: np.ndarray,
    checkpoints: tuple[int, ...],
    l2_grid: tuple[float, ...] = CR_L2_GRID,
) -> tuple[float, np.ndarray | None, np.ndarray | None, float]:
    """Select competing-risks ``l2_lambda`` strictly on purged inner-val IBS + barrier Brier."""
    ordered = sorted((float(v) for v in l2_grid), reverse=True)
    best_l2 = ordered[0]
    best_score = float("inf")
    best_th5 = float("nan")
    best_u = best_d = warm_u = warm_d = None

    for lam in ordered:
        fu = fit_cause_specific_cloglog(X_itr_s, fh_itr, tf_itr, 1, checkpoints, l2_lambda=lam, init_theta=warm_u)
        fd = fit_cause_specific_cloglog(X_itr_s, fh_itr, tf_itr, -1, checkpoints, l2_lambda=lam, init_theta=warm_d)
        warm_u = np.concatenate((fu.alpha, fu.beta))
        warm_d = np.concatenate((fd.alpha, fd.beta))

        pr = predict_competing_risks_cif(fu, fd, X_iva_s)
        ibs_va = integrated_brier_score(ev_iva, tf_iva, pr["surv_both"], checkpoints)
        score = ibs_va + 0.5 * (brier_score(hu_iva, pr["p_up_touch"]) + brier_score(hd_iva, pr["p_dn_touch"]))
        if score < best_score:
            best_score = score
            best_l2 = lam
            best_u = warm_u.copy()
            best_d = warm_d.copy()
            best_th5 = float(np.quantile(pr["p_any"], 0.95))
    return best_l2, best_u, best_d, best_th5


def run_competing_risks_track_version_horizon(
    matrix: Phase4ModelMatrix,
    lbl_cols: dict[str, np.ndarray],
    lbl_to_master: np.ndarray,
    horizon_name: str,
    horizon_min: int,
    feature_set: str,
    folds_spec: tuple[tuple[str, str, str], ...],
    min_train_ms: int | None = None,
    row_mask: np.ndarray | None = None,
    track_label: str = "track1",
    l2_grid: tuple[float, ...] = CR_L2_GRID,
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run Core Model 4 Variant B (Competing-Risks Cloglog Hazards & CIF) across all folds."""
    t0 = time.perf_counter()
    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)
    checkpoints = survival_checkpoints(horizon_min)

    oof_ts, oof_fold = [], []
    oof_ev_k, oof_hu_k, oof_hd_k, oof_fh_k, oof_tf_k, oof_reg, oof_ext = [], [], [], [], [], [], []
    oof_pk, oof_phu, oof_phd, oof_cif_u, oof_cif_d, oof_puf, oof_surv = [], [], [], [], [], [], []
    oof_eta_u, oof_eta_d, oof_th2x, oof_th5 = [], [], [], []
    fold_reports: list[dict[str, Any]] = []

    for f_i, fold in enumerate(folds, 1):
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue

        X_tr_raw, X_te_raw, _ = matrix.extract_fold_matrices(cfd, lbl_to_master, feature_set, dtype=np.float32)
        tr, te = cfd.train_labels, cfd.test_labels

        in_tr_m, in_va_m = purged_inner_val_split(tr["open_time_ms"], horizon_min=horizon_min)
        if int(np.count_nonzero(in_tr_m)) >= 100 and int(np.count_nonzero(in_va_m)) >= 50:
            X_itr_s, X_iva_s = fit_transform_median_scale(X_tr_raw[in_tr_m], X_tr_raw[in_va_m], out_dtype=np.float32)
            best_l2, wu, wd, th5_val = _tune_competing_risks_l2(
                X_itr_s, tr["first_hit_k"][in_tr_m], tr["time_to_first_k_min"][in_tr_m],
                X_iva_s, tr["event_any_k"][in_va_m], tr["first_hit_k"][in_va_m], tr["time_to_first_k_min"][in_va_m],
                tr["hit_up_k"][in_va_m], tr["hit_down_k"][in_va_m], checkpoints, l2_grid=l2_grid,
            )
            del X_itr_s, X_iva_s
        else:
            best_l2, wu, wd, th5_val = 10.0, None, None, float("nan")

        Xs_tr, Xs_te = fit_transform_median_scale(X_tr_raw, X_te_raw, out_dtype=np.float32)
        del X_tr_raw, X_te_raw

        fu = fit_cause_specific_cloglog(Xs_tr, tr["first_hit_k"], tr["time_to_first_k_min"], 1, checkpoints, l2_lambda=best_l2, init_theta=wu)
        fd = fit_cause_specific_cloglog(Xs_tr, tr["first_hit_k"], tr["time_to_first_k_min"], -1, checkpoints, l2_lambda=best_l2, init_theta=wd)
        pr = predict_competing_risks_cif(fu, fd, Xs_te)

        if not np.isfinite(th5_val):
            th5_val = float(np.quantile(predict_competing_risks_cif(fu, fd, Xs_tr)["p_any"], 0.95))
        del Xs_tr, Xs_te

        tr_prev = float(np.mean(tr["event_any_k"]))
        oof_th2x.append(np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64))
        oof_th5.append(np.full(cfd.test_idx.size, th5_val, dtype=np.float64))

        f_ibs = integrated_brier_score(te["event_any_k"], te["time_to_first_k_min"], pr["surv_both"], checkpoints)
        te_dir_m = (te["first_hit_k"] == 1) | (te["first_hit_k"] == -1)
        f_dir_br = (
            round(brier_score((te["first_hit_k"][te_dir_m] == 1).astype(np.float64), pr["p_up_before_down"][te_dir_m]), 6)
            if int(np.count_nonzero(te_dir_m)) >= 10
            else None
        )
        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "k_fold": cfd.k_fold,
                "l2_lambda": best_l2,
                "n_iter_up": fu.n_iter,
                "n_iter_dn": fd.n_iter,
                "n_train": int(cfd.train_idx.size),
                "n_test": int(cfd.test_idx.size),
                "events_k": int(np.count_nonzero(te["event_any_k"])),
                "brier": round(brier_score(te["event_any_k"], pr["p_any"]), 6),
                "log_loss": round(log_loss_binary(te["event_any_k"], pr["p_any"]), 6),
                "ibs": round(f_ibs, 6),
                "fp_up_touch_brier": round(brier_score(te["hit_up_k"], pr["p_up_touch"]), 6),
                "fp_down_touch_brier": round(brier_score(te["hit_down_k"], pr["p_dn_touch"]), 6),
                "fp_up_before_down_brier": f_dir_br,
            }
        )

        oof_ts.append(te["open_time_ms"])
        oof_fold.append(np.full(cfd.test_idx.size, fold.fold_id, dtype=object))
        oof_ev_k.append(te["event_any_k"])
        oof_hu_k.append(te["hit_up_k"])
        oof_hd_k.append(te["hit_down_k"])
        oof_fh_k.append(te["first_hit_k"])
        oof_tf_k.append(te["time_to_first_k_min"])
        oof_reg.append(te["vol_regime"])
        oof_ext.append(te["vol_extreme"])
        oof_pk.append(pr["p_any"])
        oof_phu.append(pr["p_up_touch"])
        oof_phd.append(pr["p_dn_touch"])
        oof_cif_u.append(pr["cif_up"])
        oof_cif_d.append(pr["cif_dn"])
        oof_puf.append(pr["p_up_before_down"])
        oof_surv.append(pr["surv_both"])
        oof_eta_u.append(pr["eta_up"])
        oof_eta_d.append(pr["eta_dn"])

        if verbose and (f_i % 4 == 0 or f_i == len(folds)):
            print(
                f"  [fp_cr {track_label} {feature_set} {horizon_name}] fold {f_i}/{len(folds)} "
                f"l2={best_l2:.0f} it={fu.n_iter}/{fd.n_iter} Br={fold_reports[-1]['brier']:.5f} "
                f"IBS={f_ibs:.5f} dirBr={f_dir_br} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not oof_ts:
        raise ValueError(f"No valid folds produced for fp_competing_risks {track_label} {feature_set} {horizon_name}")

    p_k = np.concatenate(oof_pk)
    p_hu = np.concatenate(oof_phu)
    p_hd = np.concatenate(oof_phd)
    p_uf = np.concatenate(oof_puf)
    surv_all = np.vstack(oof_surv)

    summary = assemble_horizon_summary(
        model_name="core_4b_fp_competing_risks",
        track_label=track_label,
        feature_set=feature_set,
        horizon_name=horizon_name,
        horizon_min=horizon_min,
        elapsed_sec=time.perf_counter() - t0,
        fold_reports=fold_reports,
        y_k=np.concatenate(oof_ev_k),
        p_k=p_k,
        tf_k=np.concatenate(oof_tf_k),
        reg=np.concatenate(oof_reg),
        ext=np.concatenate(oof_ext),
        th_2x=np.concatenate(oof_th2x),
        th_top5=np.concatenate(oof_th5),
        y_hu=np.concatenate(oof_hu_k),
        p_hu=p_hu,
        y_hd=np.concatenate(oof_hd_k),
        p_hd=p_hd,
        y_fh=np.concatenate(oof_fh_k),
        p_uf=p_uf,
        surv_probs=surv_all,
        checkpoints=checkpoints,
        extra_meta={"checkpoints_min": list(checkpoints)},
    )

    oof_tbl = pa.table(
        {
            "open_time_ms": np.concatenate(oof_ts),
            "fold_id": np.concatenate(oof_fold).tolist(),
            "p_event_k": p_k.astype(np.float32),
            "p_hit_up_k": p_hu.astype(np.float32),
            "p_hit_down_k": p_hd.astype(np.float32),
            "cif_up": np.concatenate(oof_cif_u).astype(np.float32),
            "cif_down": np.concatenate(oof_cif_d).astype(np.float32),
            "p_up_before_down": p_uf.astype(np.float32),
            "eta_up": np.concatenate(oof_eta_u).astype(np.float32),
            "eta_down": np.concatenate(oof_eta_d).astype(np.float32),
        }
    )
    return summary, oof_tbl


# ---------------------------------------------------------------------------
# End-to-end orchestrator & scoreboard
# ---------------------------------------------------------------------------


def run_all_core_first_passage(
    data_dir: Path,
    symbol: str = "SOL",
    horizons: tuple[str, ...] = ("5m", "15m", "1h", "4h"),
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    track1_folds: tuple[tuple[str, str, str], ...] = TRACK1_FOLDS_SPEC,
    track2_folds: tuple[tuple[str, str, str], ...] = TRACK2_FOLDS_SPEC,
    track2_min_train_iso: str = TRACK2_MIN_TRAIN_ISO,
    variants: tuple[str, ...] = ("drift_diffusion", "competing_risks"),
    tracks: tuple[str, ...] = ("track1", "track2"),
    cr_l2_grid: tuple[float, ...] = CR_L2_GRID,
    prepared_bundle_dir: Path | None = None,
    out_dir: Path | None = None,
    min_free_gb: float = 5.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Core Model 4 (Drift-Diffusion Physics + Competing-Risks Cloglog) on Track 1 & 2."""
    t0 = time.perf_counter()
    target_dir = out_dir or data_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    check_disk_headroom(target_dir, min_free_gb=min_free_gb)

    if prepared_bundle_dir is not None:
        matrix, labels_by_h, spec, base_sb, _ = load_prepared_bundle(
            prepared_bundle_dir, symbol=symbol, horizons=horizons, verify_hashes=False, verbose=verbose
        )
    else:
        spec, base_sb = verify_and_load_baseline(data_dir)
        matrix, labels_by_h = build_master_feature_matrix(
            data_dir=data_dir, symbol=symbol, horizons=horizons,
            start_ms=start_ms, end_ms=end_ms, start_ym=start_ym, end_ym=end_ym, verbose=verbose,
        )

    mod_dir = target_dir / "research" / "phase4" / "models"
    oof_dir = mod_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    t2_min_ms = _iso_date_to_ms(track2_min_train_iso)
    oof_bytes = 0

    variant_blocks: dict[str, Any] = {}
    for var_name in variants:
        t1_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}}
        t2_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}, "version_b2": {}}

        for h_name in horizons:
            if h_name not in labels_by_h:
                continue
            h_min, lbl_cols = HORIZONS_MIN[h_name], labels_by_h[h_name]
            l2m = matrix.align_to_timestamps(lbl_cols["open_time_ms"])
            live_h = matrix.track2_live_mask[l2m]

            if "track1" in tracks:
                for fset in ("version_a", "version_b1"):
                    if verbose:
                        print(f"[Step 9D] {var_name} Track 1 {fset} ({h_name})...", flush=True)
                    if var_name == "drift_diffusion":
                        s1, oof1 = run_drift_diffusion_track_version_horizon(
                            matrix, lbl_cols, l2m, h_name, h_min, fset, track1_folds, track_label="track1", verbose=verbose
                        )
                    else:
                        s1, oof1 = run_competing_risks_track_version_horizon(
                            matrix, lbl_cols, l2m, h_name, h_min, fset, track1_folds,
                            track_label="track1", l2_grid=cr_l2_grid, verbose=verbose,
                        )
                    oof_bytes += write_parquet_atomic(oof1, oof_dir / f"fp_{var_name}_t1_{fset}_{h_name}.parquet")
                    t1_res[fset][h_name] = s1

            if "track2" in tracks and int(np.count_nonzero(live_h)) >= 200:
                for fset in ("version_a", "version_b1", "version_b2"):
                    if verbose:
                        print(f"[Step 9D] {var_name} Track 2 {fset} ({h_name}, live book_depth)...", flush=True)
                    try:
                        if var_name == "drift_diffusion":
                            s2, oof2 = run_drift_diffusion_track_version_horizon(
                                matrix, lbl_cols, l2m, h_name, h_min, fset, track2_folds,
                                min_train_ms=t2_min_ms, row_mask=live_h, track_label="track2", verbose=verbose,
                            )
                        else:
                            s2, oof2 = run_competing_risks_track_version_horizon(
                                matrix, lbl_cols, l2m, h_name, h_min, fset, track2_folds,
                                min_train_ms=t2_min_ms, row_mask=live_h, track_label="track2",
                                l2_grid=cr_l2_grid, verbose=verbose,
                            )
                        oof_bytes += write_parquet_atomic(oof2, oof_dir / f"fp_{var_name}_t2_{fset}_{h_name}.parquet")
                        t2_res[fset][h_name] = s2
                    except ValueError:
                        pass
            gc.collect()

        variant_blocks[var_name] = {
            "track1_results": t1_res,
            "track1_pairwise_gates": compute_track_pairwise_gates(
                t1_res, base_sb.get("track1_trade_flow_12fold", {}), "track1", horizons
            ),
            "track2_results": t2_res,
            "track2_pairwise_gates": compute_track_pairwise_gates(
                t2_res, base_sb.get("track2_live_depth_8fold", {}), "track2", horizons
            ),
        }

    scoreboard = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "core_4_first_passage",
        "spec_version": spec["spec_version"],
        "spec_sha256": spec["spec_sha256"],
        "symbol": symbol,
        "documented_approximation_note": APPROXIMATION_NOTE,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "oof_parquet_total_mb": round(oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(target_dir, min_free_gb=min_free_gb),
        "variants": variant_blocks,
    }
    tmp = (mod_dir / "core_first_passage_scoreboard.json").with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8")
    tmp.replace(mod_dir / "core_first_passage_scoreboard.json")
    return scoreboard


def format_first_passage_scoreboard(sb: dict[str, Any]) -> str:
    """Format crisp side-by-side scoreboard for Drift-Diffusion Physics & Competing-Risks Hazards."""
    lines = [
        "=" * 116,
        "PHASE 4 STEP 9D — CORE MODEL 4: FIRST-PASSAGE BARRIER MODELS (DRIFT-DIFFUSION PHYSICS & COMPETING RISKS)",
        f"Spec: {sb['spec_version']} ({sb['spec_sha256'][:12]}) | Built in {sb['elapsed_sec']:.1f}s | "
        f"OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        f"Note: {sb.get('documented_approximation_note', APPROXIMATION_NOTE)}",
        "=" * 116,
    ]
    var_titles = {
        "drift_diffusion": "VARIANT A — EXACT LOG-SPACE DRIFT-DIFFUSION BARRIER PHYSICS (n=-8..8 METHOD OF IMAGES)",
        "competing_risks": "VARIANT B — COMPETING-RISKS CLOGLOG HAZARDS (EXACT CIF_+, CIF_-, CIF_+ / TOTAL)",
    }
    for v_key, v_blk in sb.get("variants", {}).items():
        lines.append(f"\n### {var_titles.get(v_key, v_key)}")
        for t_label, res_k, gate_k, versions in (
            ("TRACK 1 (12-Fold Trade Flow)", "track1_results", "track1_pairwise_gates", ("version_a", "version_b1")),
            ("TRACK 2 (8-Fold Live Depth)", "track2_results", "track2_pairwise_gates", ("version_a", "version_b1", "version_b2")),
        ):
            res, gates = v_blk.get(res_k, {}), v_blk.get(gate_k, {})
            has_rows = any(res.get(v, {}).get(h) for v in versions for h in ("5m", "15m", "1h", "4h"))
            if not has_rows:
                continue
            lines += [
                f"  {t_label}",
                f"  {'Hor':<4} {'Ver':<10} | {'Brier':>8} | {'LogLoss':>8} | {'IBS':>8} | {'ECE':>7} | {'FP UpBr':>7} | {'FP DnBr':>7} | {'FP DirBr':>8} | {'FP Dir%':>7}",
                "  " + "-" * 108,
            ]
            for h_name in ("5m", "15m", "1h", "4h"):
                for ver in versions:
                    d = res.get(ver, {}).get(h_name)
                    if not d:
                        continue
                    o = d["overall"]
                    ece = d["regimes"]["overall"]["ece"]
                    acc = f"{o['fp_up_before_down_acc_pct']:6.1f}%" if o.get("fp_up_before_down_acc_pct") is not None else "    n/a"
                    dbr = f"{o['fp_up_before_down_brier']:8.5f}" if o.get("fp_up_before_down_brier") is not None else "     n/a"
                    lines.append(
                        f"  {h_name:<4} {ver:<10} | {o['brier']:8.6f} | {o['log_loss']:8.6f} | {o['ibs']:8.6f} | "
                        f"{ece:7.5f} | {o['fp_up_touch_brier']:7.5f} | {o['fp_down_touch_brier']:7.5f} | {dbr} | {acc}"
                    )
            lines.append("  -- Pairwise A/B Gates (Ev: >=+5% Br, >=+3% LL, Cal | Timing: >=+3% IBS | First-Passage Up/Dn/Dir) --")
            for h_name in ("5m", "15m", "1h", "4h"):
                for cid, g in gates.get(h_name, {}).items():
                    ep, ib, fp = g["event_prob"], g["timing_ibs"], g["first_passage"]
                    d_br = 100.0 * (ep["brier_rel_improvement"] or 0.0)
                    d_ll = 100.0 * (ep["log_loss_rel_improvement"] or 0.0)
                    d_ibs = 100.0 * (ib["rel_improvement"] or 0.0)
                    d_up = 100.0 * (fp["up_touch_brier_rel"] or 0.0)
                    d_dn = 100.0 * (fp["down_touch_brier_rel"] or 0.0)
                    d_dir = 100.0 * (fp["up_before_down_brier_rel"] or 0.0)
                    lines.append(
                        f"    {h_name:<3} {cid:<15} | dBr={d_br:+6.2f}% dLL={d_ll:+6.2f}% Cal={'OK' if ep['calibration_pass'] else 'NO'} "
                        f"[{'PASS' if ep['pass'] else 'FAIL'}] | dIBS={d_ibs:+6.2f}% [{'PASS' if ib['pass'] else 'FAIL'}] | "
                        f"FP(u={d_up:+5.2f}% d={d_dn:+5.2f}% dir={d_dir:+6.2f}%)"
                    )
    lines.append("=" * 116)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Step 9D: Core Model 4 (First-Passage Barrier Models).")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="5m,15m,1h,4h")
    parser.add_argument("--tracks", default="both", choices=("track1", "track2", "both"))
    parser.add_argument("--variants", default="both", choices=("drift_diffusion", "competing_risks", "both"))
    parser.add_argument("--prepared-bundle", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    args = parser.parse_args(argv)

    if args.out_dir is None and args.prepared_bundle is None:
        from orb.core.config import get_settings

        data_dir = get_settings().orb_data_dir
    else:
        data_dir = args.out_dir or Path("./data")

    horizons = tuple(h.strip() for h in args.horizons.split(",") if h.strip())
    tracks = ("track1", "track2") if args.tracks == "both" else (args.tracks,)
    variants = ("drift_diffusion", "competing_risks") if args.variants == "both" else (args.variants,)

    sb = run_all_core_first_passage(
        data_dir=data_dir,
        symbol=args.symbol,
        horizons=horizons,
        variants=variants,
        tracks=tracks,
        prepared_bundle_dir=args.prepared_bundle,
        out_dir=args.out_dir,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(format_first_passage_scoreboard(sb))
    print(f"\nSaved scoreboard -> {(args.out_dir or data_dir) / 'research' / 'phase4' / 'models' / 'core_first_passage_scoreboard.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())