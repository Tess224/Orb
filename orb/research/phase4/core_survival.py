"""Step 9C (Phase 4 — Core Model 3): Discrete-Time Complementary Log-Log (Cloglog) Survival Analysis.

Implements the frozen ``SURVIVAL_SPEC`` under ``phase4_v1.0_frozen``:
    log(-log(1 - h_m(X))) = alpha_m + beta^T X
    S(t_m | X) = prod_{j <= m} (1 - h_j(X)) = exp(-exp(beta^T X) * sum_{j <= m} exp(alpha_j))

Key mathematical & engineering properties:
- Strictly convex negative log-likelihood solved by ``scipy.optimize.minimize(L-BFGS-B)``
  with an exact analytic gradient and ZERO person-period ``(M * N, P)`` memory expansion
  (exploits the exact cloglog factorization ``exp(alpha_m + eta_i) = exp(alpha_m) * exp(eta_i)``).
- Chunked float64 matvecs over float32 matrices keep peak RAM safely < 1 GB on Lightsail
  while preserving full 64-bit precision for L-BFGS-B convergence.
- Per-fold train-only median imputation + z-score scaling and purged inner chronological
  tuning of ``l2_lambda in [1.0, 10.0, 100.0]`` minimizing purged inner Integrated Brier Score (IBS).
- Evaluates BOTH Track 1 (12 folds: A, B1 vs Baseline) and Track 2 (8 folds, live book_depth:
  A, B1, B2 vs Baseline) on Timing IBS (``>= +3%``, ``>= 70%`` folds) and implied Event
  Probability ``1 - S(H | X)``, saving compact float32 OOF survival & hazard curves for Step 11.

Run detached on Lightsail (V1 untouched, ~10-20 min using already-built Dev bundle):
    sudo docker run -d --rm --name orb-step9c \
        -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \
        orb-predictor nice -n 10 python -m orb.research.phase4.core_survival \
        --prepared-bundle /app/data/research/phase4/kaggle_dataset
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

from orb.research.phase4.causal_folds import compute_causal_fold_labels, purged_inner_val_split
from orb.research.phase4.core_common import (
    Phase4ModelMatrix,
    assemble_horizon_summary,
    build_master_feature_matrix,
    compute_track_pairwise_gates,
    fit_transform_median_scale,
    verify_and_load_baseline,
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
    SURVIVAL_SPEC,
    TRACK1_FOLDS_SPEC,
    TRACK2_FOLDS_SPEC,
    TRACK2_MIN_TRAIN_ISO,
)
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic
from orb.research.phase4.kaggle_bundle import load_prepared_bundle

L2_GRID: tuple[float, ...] = tuple(float(v) for v in SURVIVAL_SPEC["l2_lambda_grid"])
_LOG2 = float(np.log(2.0))
_MATVEC_CHUNK = 65_536


@dataclass(slots=True)
class CloglogSurvivalFit:
    """Fitted discrete-time cloglog survival parameters."""

    alpha: np.ndarray  # shape (M,), unpenalized baseline log-hazards
    beta: np.ndarray   # shape (P,), L2-regularized feature coefficients
    checkpoints: tuple[int, ...]
    l2_lambda: float
    converged: bool
    n_iter: int


def _matvec_f64(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute ``X @ v`` in float64 chunks without duplicating float32 ``X`` in RAM."""
    n = int(X.shape[0])
    out = np.empty(n, dtype=np.float64)
    for s in range(0, n, _MATVEC_CHUNK):
        e = min(s + _MATVEC_CHUNK, n)
        out[s:e] = np.asarray(X[s:e], dtype=np.float64) @ v
    return out


def _rmatvec_f64(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Compute ``X.T @ g`` in float64 chunks without duplicating float32 ``X`` in RAM."""
    n, p = int(X.shape[0]), int(X.shape[1])
    out = np.zeros(p, dtype=np.float64)
    for s in range(0, n, _MATVEC_CHUNK):
        e = min(s + _MATVEC_CHUNK, n)
        out += np.asarray(X[s:e], dtype=np.float64).T @ g[s:e]
    return out


def _neg_log1mexp(u: np.ndarray) -> np.ndarray:
    """Exact ``-log(1 - exp(-u))`` for ``u > 0`` accurate to full float64 precision."""
    u_safe = np.maximum(u, 1e-300)
    small = u_safe <= _LOG2
    out = np.empty_like(u_safe)
    if bool(np.any(small)):
        out[small] = -np.log(np.maximum(-np.expm1(-u_safe[small]), 1e-300))
    big = ~small
    if bool(np.any(big)):
        out[big] = -np.log1p(-np.exp(-u_safe[big]))
    return out


def _hazard_ratio_w(u: np.ndarray) -> np.ndarray:
    """Exact ``w(u) = u / expm1(u) = u * exp(-u) / (1 - exp(-u))`` for ``u > 0``."""
    out = np.empty_like(u, dtype=np.float64)
    tiny = u < 1e-10
    mid = (~tiny) & (u <= 1.0)
    hi = (u > 1.0) & (u <= 500.0)
    huge = u > 500.0
    if bool(np.any(tiny)):
        out[tiny] = 1.0 - 0.5 * u[tiny]
    if bool(np.any(mid)):
        out[mid] = u[mid] / np.expm1(u[mid])
    if bool(np.any(hi)):
        uh = u[hi]
        out[hi] = uh * np.exp(-uh) / (-np.expm1(-uh))
    if bool(np.any(huge)):
        out[huge] = 0.0
    return out


def _encode_interval_outcomes(
    ev: np.ndarray,
    tf_min: np.ndarray,
    checkpoints: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map ``(event_any, time_to_first_min)`` into discrete checkpoint bin indices.

    Returns:
        ``surv_count``: number of intervals strictly survived (``M`` if censored,
            ``b_i`` if failed in bin ``b_i``).
        ``ev_idx``: row indices of event observations.
        ``ev_bins``: failure interval index ``b_i in [0, M-1]`` for ``ev_idx``.
    """
    ev_b = np.asarray(ev, dtype=bool)
    tf = np.asarray(tf_min, dtype=np.float64)
    cp = np.asarray(checkpoints, dtype=np.float64)
    m = cp.size

    surv_count = np.full(ev_b.size, m, dtype=np.int32)
    ev_idx = np.flatnonzero(ev_b)
    if ev_idx.size == 0:
        return surv_count, ev_idx, np.empty(0, dtype=np.int32)

    ev_bins = np.clip(np.searchsorted(cp, tf[ev_idx], side="left"), 0, m - 1).astype(np.int32)
    surv_count[ev_idx] = ev_bins
    return surv_count, ev_idx, ev_bins


def cloglog_nll_and_grad(
    theta: np.ndarray,
    X: np.ndarray,
    surv_count: np.ndarray,
    ev_idx: np.ndarray,
    ev_bins: np.ndarray,
    n_bins: int,
    l2_lambda: float,
) -> tuple[float, np.ndarray]:
    """Exact factorized discrete-time cloglog mean NLL + L2 penalty and analytic gradient."""
    n = float(X.shape[0])
    alpha = theta[:n_bins]
    beta = theta[n_bins:]

    eta = np.clip(_matvec_f64(X, beta), -20.0, 20.0)
    exp_eta = np.exp(eta)
    exp_alpha = np.exp(np.clip(alpha, -25.0, 12.0))

    # Prefix sums A[k] = sum_{j < k} exp(alpha_j), A[0] = 0
    A = np.empty(n_bins + 1, dtype=np.float64)
    A[0] = 0.0
    np.cumsum(exp_alpha, out=A[1:])

    surv_term = exp_eta * A[surv_count]
    nll_sum = float(np.sum(surv_term))
    g_eta = surv_term.copy()

    # Exact gradient wrt alpha_m: exp(alpha_m) * sum_{i: surv_count[i] > m} exp(eta_i) - sum_{i in E_m} w(u_i)
    r_by_k = np.bincount(surv_count, weights=exp_eta, minlength=n_bins + 1)
    # S_m = sum_{k = m + 1}^{M} r_by_k[k]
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
    grad_beta = _rmatvec_f64(X, g_eta) + float(l2_lambda) * beta

    loss = (nll_sum + reg_loss) / n
    grad = np.concatenate((grad_alpha, grad_beta)) / n
    return float(loss), grad


def _init_alpha_empirical(
    surv_count: np.ndarray,
    ev_bins: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """Initialize baseline cloglog intercepts from empirical unconditional discrete hazards."""
    counts_k = np.bincount(surv_count, minlength=n_bins + 1).astype(np.float64)
    ev_m = np.bincount(ev_bins, minlength=n_bins).astype(np.float64)
    # Observations at risk during interval m: surv_count >= m
    at_risk = np.cumsum(counts_k[::-1])[::-1][:n_bins]
    h_emp = np.clip((ev_m + 0.5) / np.maximum(at_risk + 1.0, 1.0), 1e-6, 1.0 - 1e-6)
    return np.log(-np.log1p(-h_emp))


def fit_cloglog_survival(
    Xs_tr: np.ndarray,
    ev_tr: np.ndarray,
    tf_tr: np.ndarray,
    checkpoints: tuple[int, ...],
    l2_lambda: float = 10.0,
    init_theta: np.ndarray | None = None,
    max_iter: int = 200,
) -> CloglogSurvivalFit:
    """Fit exact L2-penalized discrete-time cloglog survival model via L-BFGS-B."""
    m = len(checkpoints)
    p = int(Xs_tr.shape[1])
    surv_count, ev_idx, ev_bins = _encode_interval_outcomes(ev_tr, tf_tr, checkpoints)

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
        cloglog_nll_and_grad,
        x0,
        args=(Xs_tr, surv_count, ev_idx, ev_bins, m, float(l2_lambda)),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": int(max_iter), "ftol": 1e-9, "gtol": 1e-6},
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


def predict_cloglog_survival(
    fit: CloglogSurvivalFit,
    Xs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict ``(surv_probs, hazards, eta, expected_lead_frac)`` on scaled features ``Xs``."""
    eta = np.clip(_matvec_f64(Xs, fit.beta), -20.0, 20.0)
    exp_eta = np.exp(eta)
    exp_alpha = np.exp(np.clip(fit.alpha, -25.0, 12.0))
    cum_a = np.cumsum(exp_alpha)  # shape (M,)

    # Exact survival S(c_m | X) = exp(-exp(eta) * cum_a[m]), guaranteed monotonic in (0, 1]
    surv = np.exp(-exp_eta[:, None] * cum_a[None, :])
    surv = np.minimum.accumulate(np.clip(surv, 0.0, 1.0), axis=1)
    haz = np.clip(-np.expm1(-exp_eta[:, None] * exp_alpha[None, :]), 0.0, 1.0)

    # Conditional expected hit-time fraction E[T / H | T <= H, X] from discrete interval PMF
    s_prev = np.concatenate((np.ones((Xs.shape[0], 1), dtype=np.float64), surv[:, :-1]), axis=1)
    pmf = np.maximum(s_prev - surv, 0.0)
    p_hit = np.sum(pmf, axis=1)
    cp = np.asarray(fit.checkpoints, dtype=np.float64)
    c_prev = np.concatenate(([0.0], cp[:-1]))
    mid_frac = (0.5 * (c_prev + cp)) / float(cp[-1])
    exp_lead = np.where(p_hit > 1e-9, (pmf @ mid_frac) / np.maximum(p_hit, 1e-9), 0.5)
    return surv, haz, eta, np.clip(exp_lead, 0.0, 1.0)


def _tune_l2_by_ibs(
    X_itr_s: np.ndarray,
    ev_itr: np.ndarray,
    tf_itr: np.ndarray,
    X_iva_s: np.ndarray,
    ev_iva: np.ndarray,
    tf_iva: np.ndarray,
    checkpoints: tuple[int, ...],
    l2_grid: tuple[float, ...] = L2_GRID,
) -> tuple[float, np.ndarray | None, float]:
    """Select ``l2_lambda`` strictly on purged inner chronological IBS via warm-started path."""
    ordered = sorted((float(v) for v in l2_grid), reverse=True)
    best_l2 = ordered[0]
    best_ibs = float("inf")
    best_th5 = float("nan")
    best_theta: np.ndarray | None = None
    warm: np.ndarray | None = None

    for lam in ordered:
        fit = fit_cloglog_survival(X_itr_s, ev_itr, tf_itr, checkpoints, l2_lambda=lam, init_theta=warm)
        warm = np.concatenate((fit.alpha, fit.beta))
        surv_va, _, _, _ = predict_cloglog_survival(fit, X_iva_s)
        ibs_va = integrated_brier_score(ev_iva, tf_iva, surv_va, checkpoints)
        if ibs_va < best_ibs:
            best_ibs = ibs_va
            best_l2 = lam
            best_theta = warm.copy()
            p_va_ev = np.clip(1.0 - surv_va[:, -1], 0.0, 1.0)
            best_th5 = float(np.quantile(p_va_ev, 0.95))
    return best_l2, best_theta, best_th5


def run_survival_track_version_horizon(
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
    l2_grid: tuple[float, ...] = L2_GRID,
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run Core Model 3 (Discrete-Time Cloglog Survival) across all folds."""
    t0 = time.perf_counter()
    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)
    checkpoints = survival_checkpoints(horizon_min)

    oof_ts, oof_fold = [], []
    oof_ev_k, oof_tf_k, oof_reg, oof_ext = [], [], [], []
    oof_pk, oof_surv, oof_haz, oof_eta, oof_lead = [], [], [], [], []
    oof_th2x, oof_th5 = [], []
    fold_reports: list[dict[str, Any]] = []
    last_top_coefs: list[dict[str, Any]] = []

    for f_i, fold in enumerate(folds, 1):
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue

        X_tr_raw, X_te_raw, feat_names = matrix.extract_fold_matrices(cfd, lbl_to_master, feature_set, dtype=np.float32)
        tr, te = cfd.train_labels, cfd.test_labels

        in_tr_m, in_va_m = purged_inner_val_split(tr["open_time_ms"], horizon_min=horizon_min)
        if int(np.count_nonzero(in_tr_m)) >= 100 and int(np.count_nonzero(in_va_m)) >= 50:
            X_itr_s, X_iva_s = fit_transform_median_scale(X_tr_raw[in_tr_m], X_tr_raw[in_va_m], out_dtype=np.float32)
            best_l2, warm_theta, th5_val = _tune_l2_by_ibs(
                X_itr_s, tr["event_any_k"][in_tr_m], tr["time_to_first_k_min"][in_tr_m],
                X_iva_s, tr["event_any_k"][in_va_m], tr["time_to_first_k_min"][in_va_m],
                checkpoints, l2_grid=l2_grid,
            )
            del X_itr_s, X_iva_s
        else:
            best_l2, warm_theta, th5_val = 10.0, None, float("nan")

        Xs_tr, Xs_te = fit_transform_median_scale(X_tr_raw, X_te_raw, out_dtype=np.float32)
        del X_tr_raw, X_te_raw

        fit = fit_cloglog_survival(
            Xs_tr, tr["event_any_k"], tr["time_to_first_k_min"],
            checkpoints, l2_lambda=best_l2, init_theta=warm_theta,
        )
        surv_te, haz_te, eta_te, lead_te = predict_cloglog_survival(fit, Xs_te)
        p_te_k = np.clip(1.0 - surv_te[:, -1], 0.0, 1.0)

        if not np.isfinite(th5_val):
            surv_tr, _, _, _ = predict_cloglog_survival(fit, Xs_tr)
            th5_val = float(np.quantile(np.clip(1.0 - surv_tr[:, -1], 0.0, 1.0), 0.95))
        del Xs_tr, Xs_te

        top_i = np.argsort(np.abs(fit.beta))[::-1][:10]
        last_top_coefs = [{"feature": feat_names[int(j)], "beta": round(float(fit.beta[int(j)]), 5)} for j in top_i]

        tr_prev = float(np.mean(tr["event_any_k"]))
        oof_th2x.append(np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64))
        oof_th5.append(np.full(cfd.test_idx.size, th5_val, dtype=np.float64))

        f_ibs = integrated_brier_score(te["event_any_k"], te["time_to_first_k_min"], surv_te, checkpoints)
        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "k_fold": cfd.k_fold,
                "l2_lambda": best_l2,
                "converged": fit.converged,
                "n_iter": fit.n_iter,
                "n_train": int(cfd.train_idx.size),
                "n_test": int(cfd.test_idx.size),
                "events_k": int(np.count_nonzero(te["event_any_k"])),
                "brier": round(brier_score(te["event_any_k"], p_te_k), 6),
                "log_loss": round(log_loss_binary(te["event_any_k"], p_te_k), 6),
                "ibs": round(f_ibs, 6),
            }
        )

        oof_ts.append(te["open_time_ms"])
        oof_fold.append(np.full(cfd.test_idx.size, fold.fold_id, dtype=object))
        oof_ev_k.append(te["event_any_k"])
        oof_tf_k.append(te["time_to_first_k_min"])
        oof_reg.append(te["vol_regime"])
        oof_ext.append(te["vol_extreme"])
        oof_pk.append(p_te_k)
        oof_surv.append(surv_te)
        oof_haz.append(haz_te)
        oof_eta.append(eta_te)
        oof_lead.append(lead_te)

        if verbose and (f_i % 3 == 0 or f_i == len(folds)):
            print(
                f"  [survival {track_label} {feature_set} {horizon_name}] fold {f_i}/{len(folds)} "
                f"l2={best_l2:.0f} it={fit.n_iter} IBS={f_ibs:.5f} Br={fold_reports[-1]['brier']:.5f} "
                f"LL={fold_reports[-1]['log_loss']:.5f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not oof_ts:
        raise ValueError(f"No valid folds produced for survival {track_label} {feature_set} {horizon_name}")

    p_k = np.concatenate(oof_pk)
    surv_all = np.vstack(oof_surv)
    haz_all = np.vstack(oof_haz)
    eta_all = np.concatenate(oof_eta)
    lead_all = np.concatenate(oof_lead)

    summary = assemble_horizon_summary(
        model_name="core_3_survival_cloglog",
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
        surv_probs=surv_all,
        checkpoints=checkpoints,
        extra_meta={"checkpoints_min": list(checkpoints), "last_fold_top10_hazard_betas": last_top_coefs},
    )

    cols: dict[str, Any] = {
        "open_time_ms": np.concatenate(oof_ts),
        "fold_id": np.concatenate(oof_fold).tolist(),
        "p_event_k": p_k.astype(np.float32),
        "eta_hazard": eta_all.astype(np.float32),
        "expected_lead_frac": lead_all.astype(np.float32),
    }
    for j, t_min in enumerate(checkpoints):
        cols[f"surv_t{t_min}m"] = surv_all[:, j].astype(np.float32)
        cols[f"haz_t{t_min}m"] = haz_all[:, j].astype(np.float32)
    return summary, pa.table(cols)


def run_all_core_survival(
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
    l2_grid: tuple[float, ...] = L2_GRID,
    prepared_bundle_dir: Path | None = None,
    out_dir: Path | None = None,
    tracks: tuple[str, ...] = ("track1", "track2"),
    min_free_gb: float = 20.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Core Model 3 (Discrete-Time Cloglog Survival) across Track 1 and Track 2."""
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

    t1_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}}
    t2_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}, "version_b2": {}}
    oof_bytes = 0

    for h_name in horizons:
        if h_name not in labels_by_h:
            continue
        h_min, lbl_cols = HORIZONS_MIN[h_name], labels_by_h[h_name]
        l2m = matrix.align_to_timestamps(lbl_cols["open_time_ms"])
        live_h = matrix.track2_live_mask[l2m]

        if "track1" in tracks:
            for fset in ("version_a", "version_b1"):
                if verbose:
                    print(f"[Step 9C] Track 1 Cloglog Survival {fset} ({h_name})...", flush=True)
                s1, oof1 = run_survival_track_version_horizon(
                    matrix, lbl_cols, l2m, h_name, h_min, fset, track1_folds,
                    track_label="track1", l2_grid=l2_grid, verbose=verbose,
                )
                oof_bytes += write_parquet_atomic(oof1, oof_dir / f"survival_t1_{fset}_{h_name}.parquet")
                t1_res[fset][h_name] = s1

        if "track2" in tracks and int(np.count_nonzero(live_h)) >= 200:
            for fset in ("version_a", "version_b1", "version_b2"):
                if verbose:
                    print(f"[Step 9C] Track 2 Cloglog Survival {fset} ({h_name}, live book_depth)...", flush=True)
                try:
                    s2, oof2 = run_survival_track_version_horizon(
                        matrix, lbl_cols, l2m, h_name, h_min, fset, track2_folds,
                        min_train_ms=t2_min_ms, row_mask=live_h, track_label="track2",
                        l2_grid=l2_grid, verbose=verbose,
                    )
                    oof_bytes += write_parquet_atomic(oof2, oof_dir / f"survival_t2_{fset}_{h_name}.parquet")
                    t2_res[fset][h_name] = s2
                except ValueError:
                    pass
        gc.collect()

    t1_gates = compute_track_pairwise_gates(t1_res, base_sb.get("track1_trade_flow_12fold", {}), "track1", horizons)
    t2_gates = compute_track_pairwise_gates(t2_res, base_sb.get("track2_live_depth_8fold", {}), "track2", horizons)

    scoreboard = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "core_3_survival_cloglog",
        "spec_version": spec["spec_version"],
        "spec_sha256": spec["spec_sha256"],
        "symbol": symbol,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "oof_parquet_total_mb": round(oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(target_dir, min_free_gb=min_free_gb),
        "track1_results": t1_res,
        "track1_pairwise_gates": t1_gates,
        "track2_results": t2_res,
        "track2_pairwise_gates": t2_gates,
    }
    tmp = (mod_dir / "core_survival_scoreboard.json").with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8")
    tmp.replace(mod_dir / "core_survival_scoreboard.json")
    return scoreboard


def format_survival_scoreboard(sb: dict[str, Any]) -> str:
    """Format crisp terminal scoreboard + explicit Timing IBS & Event pairwise A/B gates."""
    lines = [
        "=" * 108,
        "PHASE 4 STEP 9C — CORE MODEL 3: DISCRETE-TIME CLOGLOG SURVIVAL (TIMING IBS & 1-S(H|X))",
        f"Spec: {sb['spec_version']} ({sb['spec_sha256'][:12]}) | Built in {sb['elapsed_sec']:.1f}s | "
        f"OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        "=" * 108,
    ]
    for title, res_k, gate_k, versions in (
        ("1. TRACK 1 — 12-FOLD TRADE-FLOW COMPARISON (2022 Q3 -> 2025 Q2)", "track1_results", "track1_pairwise_gates", ("version_a", "version_b1")),
        ("2. TRACK 2 — 8-FOLD LIVE-DEPTH COMPARISON (2023 Q3 -> 2025 Q2)", "track2_results", "track2_pairwise_gates", ("version_a", "version_b1", "version_b2")),
    ):
        res, gates = sb.get(res_k, {}), sb.get(gate_k, {})
        lines += [
            f"\n{title}",
            f"  {'Hor':<4} {'Ver':<10} | {'IBS':>8} | {'Brier':>8} | {'LogLoss':>8} | {'ECE':>7} | {'Warn2x':<11} | {'Top Hazard Beta'}",
            "  " + "-" * 104,
        ]
        for h_name in ("5m", "15m", "1h", "4h"):
            for ver in versions:
                d = res.get(ver, {}).get(h_name)
                if not d:
                    continue
                o = d["overall"]
                ece = d["regimes"]["overall"]["ece"]
                w2 = d["warning_2x_prevalence"]["all_windows"]
                ws = f"{w2['precision_lift']:.2f}x/{100*(w2['median_lead_frac'] or 0):.0f}%" if w2.get("precision_lift") else "n/a"
                top_b = d.get("last_fold_top10_hazard_betas", [])
                tb_s = f"{top_b[0]['feature']}({top_b[0]['beta']:+.3f})" if top_b else "-"
                lines.append(
                    f"  {h_name:<4} {ver:<10} | {o['ibs']:8.6f} | {o['brier']:8.6f} | {o['log_loss']:8.6f} | "
                    f"{ece:7.5f} | {ws:<11} | {tb_s}"
                )
        lines.append("  -- Explicit Pairwise A/B Gates (Timing: >=+3% IBS, >=70% folds | Ev: >=+5% Br, >=+3% LL, Calib) --")
        for h_name in ("5m", "15m", "1h", "4h"):
            for cid, g in gates.get(h_name, {}).items():
                ib, ep = g["timing_ibs"], g["event_prob"]
                d_ibs = 100.0 * (ib["rel_improvement"] or 0.0)
                d_br = 100.0 * (ep["brier_rel_improvement"] or 0.0)
                d_ll = 100.0 * (ep["log_loss_rel_improvement"] or 0.0)
                lines.append(
                    f"    {h_name:<3} {cid:<15} | dIBS={d_ibs:+6.2f}% ({ib['fold_wins']}) [{'PASS' if ib['pass'] else 'FAIL'}] | "
                    f"dBr={d_br:+6.2f}% ({ep['brier_fold_wins']}) | dLL={d_ll:+6.2f}% ({ep['log_loss_fold_wins']}) | "
                    f"Cal={'OK' if ep['calibration_pass'] else 'NO'}"
                )
    lines.append("=" * 108)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Step 9C: Core Model 3 (Discrete-Time Cloglog Survival).")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="5m,15m,1h,4h")
    parser.add_argument("--tracks", default="both", choices=("track1", "track2", "both"))
    parser.add_argument("--prepared-bundle", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--min-free-gb", type=float, default=10.0)
    args = parser.parse_args(argv)

    if args.out_dir is None and args.prepared_bundle is None:
        from orb.core.config import get_settings

        data_dir = get_settings().orb_data_dir
    else:
        data_dir = args.out_dir or Path("./data")

    horizons = tuple(h.strip() for h in args.horizons.split(",") if h.strip())
    tracks = ("track1", "track2") if args.tracks == "both" else (args.tracks,)

    sb = run_all_core_survival(
        data_dir=data_dir,
        symbol=args.symbol,
        horizons=horizons,
        prepared_bundle_dir=args.prepared_bundle,
        out_dir=args.out_dir,
        tracks=tracks,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(format_survival_scoreboard(sb))
    print(f"\nSaved scoreboard -> {(args.out_dir or data_dir) / 'research' / 'phase4' / 'models' / 'core_survival_scoreboard.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())