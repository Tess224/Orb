"""Step 10A (Phase 4 — Challenger 1): Multivariate Marked Hawkes Processes.

Implements the frozen ``HAWKES_SPEC`` under ``phase4_v1.0_frozen``:
    lambda_i(t) = mu_i + sum_j sum_k alpha_{i,j,k} * R_{j,k}(t),
    R_{j,k}(t)  = rho_k * R_{j,k}(t - 1) + (1 - rho_k) * m_norm_{j, t - 1},
    rho_k       = 2^(-1 / half_life_k),   half_lives = [5, 20, 90] minutes.

Key mathematical & engineering properties:
- **Strictly causal 1-minute event & mark extraction** using trailing 24h rolling
  baselines only (zero contemporaneous or future lookahead):
  - Track 1 (4 channels): ``ch0_buy_surge``, ``ch1_sell_surge``, ``ch2_sol_jump``, ``ch3_btc_shock``.
  - Track 2 (5 channels): adds ``ch4_depth_drop`` (live non-frozen ``book_depth`` 5m drops < -15%).
- **Exact O(N) C-accelerated recursive basis** via ``scipy.signal.lfilter`` (< 0.1s for 2.5M minutes).
- **Exact full-history penalized point-process MLE** per fold (``alpha >= 0``, strictly convex):
  exploits the exact sufficiency identity ``sum_t lambda_i(t) = T * mu_i + phi_sum @ alpha_i``
  so each L-BFGS-B evaluation touches ONLY the ~1-3% event rows (< 0.3s per fold, zero subsampling).
- **Guaranteed stability**: enforces Perron-Frobenius spectral radius ``rho(G) < 0.99`` on every fold.
- **Reusable across Steps 10 & 11**:
  - Exports compact secret-free ``step10_1m_streams_dev.parquet`` (~35 MB, Dev-only) reused by Step 10B.
  - Exposes ``fit_and_transform_hawkes_fold(...)`` so Step 11 (``lgbm_plus_hawkes``,
    ``logistic_plus_hawkes``, ``combined_all_useful``) builds exact leakage-free per-fold features.
  - Evaluates standalone ``hawkes_pure`` (Hawkes features only) and ``baseline_plus_hawkes``
    (Step 8 Volatility Baseline + Hawkes features) against Step 8 on Track 1 & Track 2.

Run on Lightsail (~5-8 min, V1 untouched) or export streams for Kaggle:
    sudo docker run -d --rm --name orb-step10a \
        -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \
        orb-predictor nice -n 10 python -m orb.research.phase4.challenger_hawkes \
        --prepared-bundle /app/data/research/phase4/kaggle_dataset \
        --export-streams --out-dir /app/data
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
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.signal import lfilter

from orb.research.phase4.causal_folds import compute_causal_fold_labels, purged_inner_val_split
from orb.research.phase4.core_common import (
    Phase4ModelMatrix,
    assemble_horizon_summary,
    build_master_feature_matrix,
    fit_transform_median_scale,
    verify_and_load_baseline,
)
from orb.research.phase4.core_first_passage import (
    _fast_matvec,
    _fast_rmatvec,
)
from orb.research.phase4.core_logistic import (
    C_GRID,
    _fit_predict_binary_scaled,
    _fit_predict_multi_scaled,
    _tune_c_binary,
    _tune_c_multi,
)
from orb.research.phase4.core_survival import (
    _encode_interval_outcomes,
    _hazard_ratio_w,
    _init_alpha_empirical,
    _neg_log1mexp,
    predict_cloglog_survival,
    CloglogSurvivalFit,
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
from orb.research.phase4.event_labels import HORIZONS_MIN, RV_LOOKBACK_MIN, RV_MIN_VALID_RETURNS, compute_causal_rv_1m
from orb.research.phase4.experiment_spec import (
    HAWKES_SPEC,
    TRACK1_FOLDS_SPEC,
    TRACK2_FOLDS_SPEC,
    TRACK2_MIN_TRAIN_ISO,
)
from orb.research.phase4.feature_builder import _load_1m_columns
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic
from orb.research.phase4.kaggle_bundle import load_prepared_bundle

HALF_LIVES_MIN: tuple[float, ...] = tuple(float(h) for h in HAWKES_SPEC["kernel_half_lives_min"])
RHOS: tuple[float, ...] = tuple(float(2.0 ** (-1.0 / h)) for h in HALF_LIVES_MIN)
TRACK1_CHANNELS: tuple[str, ...] = tuple(str(c["id"]) for c in HAWKES_SPEC["channels_track1"])
TRACK2_CHANNELS: tuple[str, ...] = (*TRACK1_CHANNELS, str(HAWKES_SPEC["additional_channel_track2_live_depth"]["id"]))
MAX_SPECTRAL_RADIUS: float = 0.99
TARGET_PROJECTION_RADIUS: float = 0.985
HAWKES_L2_PENALTY: float = 10.0


@dataclass(slots=True)
class HawkesEventStreams:
    """Strictly causal 1-minute event flags, raw marks, and O(N) recursive kernel states."""

    open_time_ms: np.ndarray  # shape (N_1m,), int64
    channel_names: tuple[str, ...]
    events: np.ndarray        # shape (N_1m, C), bool
    marks: np.ndarray         # shape (N_1m, C), float32 (>= 0; 0 where ~event)
    raw_basis: np.ndarray     # shape (N_1m, C, K), float32; causal R_{j,k}[t] from bars <= t-1
    valid_mask: np.ndarray    # shape (N_1m,), bool (after 24h causal warmup)


@dataclass(slots=True)
class HawkesMLEFit:
    """Fitted multivariate marked Hawkes parameters for one fold."""

    channel_names: tuple[str, ...]
    half_lives_min: tuple[float, ...]
    mu: np.ndarray               # shape (C,), baseline intensities (> 0)
    alpha: np.ndarray            # shape (C, C, K), non-negative excitation kernels
    mean_marks: np.ndarray       # shape (C,), strictly train-only mean positive mark per channel
    branching_matrix: np.ndarray # shape (C, C), G_{i,j} = sum_k alpha_{i,j,k}
    spectral_radius: float       # Perron-Frobenius rho(G) < 0.99
    left_eigvec: np.ndarray      # shape (C,), non-negative normalized dominant left eigenvector of G
    projected: bool              # True if spectral-radius projection was invoked
    n_train_minutes: int
    event_counts: tuple[int, ...]


# ---------------------------------------------------------------------------
# 1-minute stream exporter / loader (shared with Step 10B Path Signatures)
# ---------------------------------------------------------------------------


def export_step10_1m_streams(
    data_dir: Path,
    out_path: Path,
    symbol: str = "SOL",
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    verbose: bool = True,
) -> Path:
    """Export compact Dev-only 1m streams (~35 MB) shared by Steps 10A (Hawkes) & 10B (Path Sigs)."""
    t0 = time.perf_counter()
    hist_dir = data_dir / "historical" / "binance"
    end_open_ms = (int(end_ms) // 60_000) * 60_000
    n_slots = int((end_open_ms - int(start_ms)) // 60_000) + 1
    ts = int(start_ms) + np.arange(n_slots, dtype=np.int64) * 60_000
    if int(ts[-1]) > int(end_ms):
        raise RuntimeError(f"Holdout leakage guard triggered: max_ts={int(ts[-1])} > end_ms={int(end_ms)}")

    agg = _load_1m_columns(
        hist_dir, "aggtrades_1m", symbol, ("buy_quote", "sell_quote", "agg_trade_count"),
        start_ms, n_slots, start_ym, end_ym,
    )
    btc = _load_1m_columns(hist_dir, "klines_1m", "BTC", ("close",), start_ms, n_slots, start_ym, end_ym)

    tbl = pa.table(
        {
            "open_time_ms": ts,
            "buy_quote": agg["buy_quote"].astype(np.float32),
            "sell_quote": agg["sell_quote"].astype(np.float32),
            "agg_trade_count": agg["agg_trade_count"].astype(np.float32),
            "btc_close": btc["close"].astype(np.float32),
        }
    )
    n_bytes = write_parquet_atomic(tbl, out_path)
    if verbose:
        print(
            f"[step10_streams] Exported {n_slots:,} 1m rows ({n_bytes / (1024**2):.1f} MB) -> {out_path} "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return out_path


def load_step10_1m_streams(
    *,
    streams_path: Path | None = None,
    data_dir: Path | None = None,
    symbol: str = "SOL",
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
) -> dict[str, np.ndarray]:
    """Load 1m streams from pre-exported Parquet or directly from Binance historical Parquets."""
    if streams_path is not None and streams_path.exists():
        tbl = pq.read_table(streams_path)
        ts = tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        keep = ts <= int(end_ms)
        return {
            "open_time_ms": ts[keep],
            "buy_quote": tbl["buy_quote"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[keep],
            "sell_quote": tbl["sell_quote"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[keep],
            "agg_trade_count": tbl["agg_trade_count"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[keep],
            "btc_close": tbl["btc_close"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[keep],
        }

    if data_dir is None:
        raise FileNotFoundError("Either an existing streams_path or data_dir with historical/binance is required.")
    hist_dir = data_dir / "historical" / "binance"
    end_open_ms = (int(end_ms) // 60_000) * 60_000
    n_slots = int((end_open_ms - int(start_ms)) // 60_000) + 1
    ts = int(start_ms) + np.arange(n_slots, dtype=np.int64) * 60_000
    agg = _load_1m_columns(
        hist_dir, "aggtrades_1m", symbol, ("buy_quote", "sell_quote", "agg_trade_count"),
        start_ms, n_slots, start_ym, end_ym,
    )
    btc = _load_1m_columns(hist_dir, "klines_1m", "BTC", ("close",), start_ms, n_slots, start_ym, end_ym)
    return {
        "open_time_ms": ts,
        "buy_quote": agg["buy_quote"],
        "sell_quote": agg["sell_quote"],
        "agg_trade_count": agg["agg_trade_count"],
        "btc_close": btc["close"],
    }


# ---------------------------------------------------------------------------
# Strictly causal event/mark extraction & exact O(N) recursive basis
# ---------------------------------------------------------------------------


def _trailing_24h_sum(arr: np.ndarray, lookback: int = 1440, min_valid: int = 1296) -> np.ndarray:
    """Strictly causal sum over ``[t - lookback .. t - 1]`` (never reads bar ``t``)."""
    n = int(arr.size)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= lookback:
        return out
    fin = np.isfinite(arr) & (arr >= 0.0)
    clean = np.where(fin, arr, 0.0)
    cs_v = np.concatenate(([0.0], np.cumsum(clean, dtype=np.float64)))
    cs_c = np.concatenate(([0], np.cumsum(fin.astype(np.int64))))
    s = cs_v[lookback:n] - cs_v[0 : n - lookback]
    c = cs_c[lookback:n] - cs_c[0 : n - lookback]
    ok = c >= min_valid
    sl = np.full(n - lookback, np.nan, dtype=np.float64)
    sl[ok] = s[ok]
    out[lookback:n] = sl
    return out


def compute_recursive_kernel_basis(
    marks: np.ndarray,
    rhos: tuple[float, ...] = RHOS,
) -> np.ndarray:
    """Compute exact strictly causal pre-event exponential kernel states ``R[t, j, k]``.

    At index ``t``, ``R[t, j, k] = sum_{d >= 1} (1 - rho_k) * rho_k^(d-1) * marks[t - d, j]``,
    reading strictly bars ``<= t - 1`` via C-accelerated ``scipy.signal.lfilter``.
    """
    n, c = int(marks.shape[0]), int(marks.shape[1])
    k_cnt = len(rhos)
    basis = np.empty((n, c, k_cnt), dtype=np.float32)
    shifted = np.zeros(n, dtype=np.float64)
    for j in range(c):
        shifted[0] = 0.0
        shifted[1:] = np.asarray(marks[:-1, j], dtype=np.float64)
        for k_i, rho in enumerate(rhos):
            r = lfilter([1.0 - float(rho)], [1.0, -float(rho)], shifted)
            basis[:, j, k_i] = np.maximum(r, 0.0).astype(np.float32)
    return basis


def extract_hawkes_events(
    open_time_ms: np.ndarray,
    sol_mark_close: np.ndarray,
    buy_quote: np.ndarray,
    sell_quote: np.ndarray,
    btc_close: np.ndarray,
    *,
    dec_open_time_ms: np.ndarray | None = None,
    dec_tot_depth_chg_5m: np.ndarray | None = None,
    dec_live_depth_mask: np.ndarray | None = None,
    include_depth_channel: bool = False,
) -> HawkesEventStreams:
    """Extract strictly causal 1-minute Hawkes events, marks, and O(N) recursive basis."""
    ts = np.asarray(open_time_ms, dtype=np.int64)
    n = int(ts.size)
    sol_c = np.asarray(sol_mark_close, dtype=np.float64)
    btc_c = np.asarray(btc_close, dtype=np.float64)
    bq = np.asarray(buy_quote, dtype=np.float64)
    sq = np.asarray(sell_quote, dtype=np.float64)
    tq = bq + sq

    # Strictly causal 24h rolling baselines (bars [t - 1440 .. t - 1] ONLY)
    tot24 = _trailing_24h_sum(tq, lookback=RV_LOOKBACK_MIN, min_valid=RV_MIN_VALID_RETURNS)
    half_mean = tot24 / 2880.0
    sig_sol = compute_causal_rv_1m(sol_c, lookback_min=RV_LOOKBACK_MIN, min_valid_returns=RV_MIN_VALID_RETURNS)
    sig_btc = compute_causal_rv_1m(btc_c, lookback_min=RV_LOOKBACK_MIN, min_valid_returns=RV_MIN_VALID_RETURNS)

    # 1m returns r[t] = log(close[t] / close[t - 1])
    ret_sol = np.full(n, np.nan, dtype=np.float64)
    ok_s = (sol_c[1:] > 0.0) & (sol_c[:-1] > 0.0) & np.isfinite(sol_c[1:]) & np.isfinite(sol_c[:-1])
    ret_sol[1:][ok_s] = np.log(sol_c[1:][ok_s] / sol_c[:-1][ok_s])

    ret_btc = np.full(n, np.nan, dtype=np.float64)
    ok_b = (btc_c[1:] > 0.0) & (btc_c[:-1] > 0.0) & np.isfinite(btc_c[1:]) & np.isfinite(btc_c[:-1])
    ret_btc[1:][ok_b] = np.log(btc_c[1:][ok_b] / btc_c[:-1][ok_b])

    ofi = np.full(n, np.nan, dtype=np.float64)
    ok_q = np.isfinite(bq) & np.isfinite(sq) & (tq > 1e-9)
    ofi[ok_q] = (bq[ok_q] - sq[ok_q]) / tq[ok_q]

    hm_ok = np.isfinite(half_mean) & (half_mean > 1e-9)
    ev0 = ok_q & hm_ok & (bq > 3.0 * half_mean) & (ofi > 0.25)
    m0 = np.zeros(n, dtype=np.float32)
    m0[ev0] = np.clip(np.log1p(bq[ev0] / half_mean[ev0]), 0.0, 10.0).astype(np.float32)

    ev1 = ok_q & hm_ok & (sq > 3.0 * half_mean) & (ofi < -0.25)
    m1 = np.zeros(n, dtype=np.float32)
    m1[ev1] = np.clip(np.log1p(sq[ev1] / half_mean[ev1]), 0.0, 10.0).astype(np.float32)

    sol_ok = np.isfinite(ret_sol) & np.isfinite(sig_sol) & (sig_sol > 1e-9)
    sol_z = np.zeros(n, dtype=np.float64)
    sol_z[sol_ok] = np.abs(ret_sol[sol_ok]) / sig_sol[sol_ok]
    ev2 = sol_ok & (sol_z > 2.5)
    m2 = np.zeros(n, dtype=np.float32)
    m2[ev2] = np.clip(sol_z[ev2], 0.0, 15.0).astype(np.float32)

    btc_ok = np.isfinite(ret_btc) & np.isfinite(sig_btc) & (sig_btc > 1e-9)
    btc_z = np.zeros(n, dtype=np.float64)
    btc_z[btc_ok] = np.abs(ret_btc[btc_ok]) / sig_btc[btc_ok]
    ev3 = btc_ok & (btc_z > 2.5)
    m3 = np.zeros(n, dtype=np.float32)
    m3[ev3] = np.clip(btc_z[ev3], 0.0, 15.0).astype(np.float32)

    valid_mask = hm_ok & np.isfinite(sig_sol) & np.isfinite(sig_btc)

    if include_depth_channel:
        ev4 = np.zeros(n, dtype=bool)
        m4 = np.zeros(n, dtype=np.float32)
        if dec_open_time_ms is not None and dec_tot_depth_chg_5m is not None and dec_live_depth_mask is not None:
            d_ts = np.asarray(dec_open_time_ms, dtype=np.int64)
            d_chg = np.asarray(dec_tot_depth_chg_5m, dtype=np.float64)
            d_live = np.asarray(dec_live_depth_mask, dtype=bool)
            # Place strictly causal (< dec_ts) 5m depth-drop event at bar (dec_idx - 1) so
            # R[dec_idx] includes it with zero lookahead into dec_ts or future bars.
            start_ms = int(ts[0])
            pos = ((d_ts - start_ms) // 60_000).astype(np.intp) - 1
            hit = d_live & np.isfinite(d_chg) & (d_chg < -0.15) & (pos >= 0) & (pos < n)
            if bool(np.any(hit)):
                ev4[pos[hit]] = True
                m4[pos[hit]] = np.clip(np.abs(d_chg[hit]) / 0.15, 0.0, 10.0).astype(np.float32)
        events = np.column_stack((ev0, ev1, ev2, ev3, ev4))
        marks = np.column_stack((m0, m1, m2, m3, m4))
        ch_names = TRACK2_CHANNELS
    else:
        events = np.column_stack((ev0, ev1, ev2, ev3))
        marks = np.column_stack((m0, m1, m2, m3))
        ch_names = TRACK1_CHANNELS

    raw_basis = compute_recursive_kernel_basis(marks, rhos=RHOS)
    return HawkesEventStreams(
        open_time_ms=ts,
        channel_names=ch_names,
        events=events,
        marks=marks,
        raw_basis=raw_basis,
        valid_mask=valid_mask,
    )


# ---------------------------------------------------------------------------
# Exact full-history penalized point-process MLE & spectral-radius projection
# ---------------------------------------------------------------------------


def hawkes_channel_nll_and_grad(
    params: np.ndarray,
    phi_ev: np.ndarray,
    phi_sum: np.ndarray,
    n_minutes: float,
    l2_penalty: float = HAWKES_L2_PENALTY,
) -> tuple[float, np.ndarray]:
    """Exact strictly convex point-process mean NLL + L2 penalty & analytic gradient for 1 channel.

    Uses the exact identity ``sum_t lambda(t) = T * mu + phi_sum @ alpha``, so each evaluation
    only iterates over the sparse event matrix ``phi_ev`` (``N_ev << T``).
    """
    mu = max(float(params[0]), 1e-8)
    alpha = params[1:]
    integral_term = n_minutes * mu + float(np.dot(phi_sum, alpha))

    grad = np.empty_like(params, dtype=np.float64)
    grad[0] = n_minutes
    grad[1:] = phi_sum + float(l2_penalty) * alpha

    log_term = 0.0
    if phi_ev.shape[0] > 0:
        lam_ev = np.maximum(mu + phi_ev @ alpha, 1e-12)
        log_term = float(np.sum(np.log(lam_ev)))
        inv_lam = 1.0 / lam_ev
        grad[0] -= float(np.sum(inv_lam))
        grad[1:] -= phi_ev.T @ inv_lam

    reg = 0.5 * float(l2_penalty) * float(np.dot(alpha, alpha))
    loss = (integral_term - log_term + reg) / n_minutes
    return float(loss), grad / n_minutes


def _spectral_radius_and_left_eigvec(G: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute Perron-Frobenius spectral radius and non-negative normalized left eigenvector."""
    c = G.shape[0]
    if float(np.max(np.abs(G))) < 1e-12:
        return 0.0, np.full(c, 1.0 / c, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eig(G.T)
    idx = int(np.argmax(np.abs(eigvals)))
    rho = float(np.abs(eigvals[idx]))
    v = np.real(eigvecs[:, idx])
    if float(np.sum(v)) < 0.0:
        v = -v
    v = np.maximum(v, 0.0)
    s = float(np.sum(v))
    if s <= 1e-12:
        v = np.full(c, 1.0 / c, dtype=np.float64)
    else:
        v = v / s
    return rho, v


def fit_hawkes_mle(
    streams: HawkesEventStreams,
    train_mask_1m: np.ndarray,
    l2_penalty: float = HAWKES_L2_PENALTY,
) -> HawkesMLEFit:
    """Fit exact penalized multivariate marked Hawkes MLE strictly on ``train_mask_1m``."""
    m_tr = np.asarray(train_mask_1m, dtype=bool) & streams.valid_mask
    n_tr = int(np.count_nonzero(m_tr))
    c = len(streams.channel_names)
    k_cnt = len(HALF_LIVES_MIN)
    if n_tr < 200:
        raise ValueError(f"Insufficient valid 1m training rows for Hawkes MLE: {n_tr}")

    # Strictly train-only mean positive mark per channel -> normalized marks have E[m_norm | ev] = 1
    mean_marks = np.ones(c, dtype=np.float64)
    ev_counts: list[int] = []
    ev_sub_by_ch: list[np.ndarray] = []
    for j in range(c):
        ev_j = streams.events[:, j] & m_tr
        cnt_j = int(np.count_nonzero(ev_j))
        ev_counts.append(cnt_j)
        ev_sub_by_ch.append(ev_j)
        if cnt_j > 0:
            mm = float(np.mean(streams.marks[ev_j, j], dtype=np.float64))
            mean_marks[j] = max(mm, 1e-6)

    # Compute exact training column sums of normalized basis without copying full (N, C*K)
    inv_mm = (1.0 / mean_marks).astype(np.float64)
    phi_sum = np.empty(c * k_cnt, dtype=np.float64)
    for j in range(c):
        for k_i in range(k_cnt):
            phi_sum[j * k_cnt + k_i] = float(np.sum(streams.raw_basis[m_tr, j, k_i], dtype=np.float64)) * inv_mm[j]

    mu_hat = np.empty(c, dtype=np.float64)
    alpha_hat = np.zeros((c, c, k_cnt), dtype=np.float64)
    n_tr_f = float(n_tr)
    bounds = [(1e-6, 1.0)] + [(0.0, 2.0)] * (c * k_cnt)

    for i in range(c):
        cnt_i = ev_counts[i]
        if cnt_i < 5:
            mu_hat[i] = max(cnt_i / n_tr_f, 1e-5)
            continue

        phi_ev = np.asarray(streams.raw_basis[ev_sub_by_ch[i]], dtype=np.float64) * inv_mm[None, :, None]
        phi_ev_2d = phi_ev.reshape(cnt_i, c * k_cnt)

        x0 = np.full(1 + c * k_cnt, 0.01, dtype=np.float64)
        x0[0] = max(0.5 * (cnt_i / n_tr_f), 1e-5)
        res = minimize(
            hawkes_channel_nll_and_grad,
            x0,
            args=(phi_ev_2d, phi_sum, n_tr_f, float(l2_penalty)),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 150, "ftol": 1e-10, "gtol": 1e-6},
        )
        mu_hat[i] = max(float(res.x[0]), 1e-6)
        alpha_hat[i] = np.maximum(res.x[1:], 0.0).reshape(c, k_cnt)

    # Enforce strict stationarity constraint: spectral radius rho(G) < 0.99
    G = np.sum(alpha_hat, axis=2)
    rho, left_v = _spectral_radius_and_left_eigvec(G)
    projected = False
    if rho >= MAX_SPECTRAL_RADIUS:
        projected = True
        scale = TARGET_PROJECTION_RADIUS / rho
        alpha_hat *= scale
        G = np.sum(alpha_hat, axis=2)
        rho, left_v = _spectral_radius_and_left_eigvec(G)
        # Re-balance baseline intercepts mu_i to preserve empirical training event rates
        for i in range(c):
            exc_mean = float(np.dot(phi_sum, alpha_hat[i].ravel())) / n_tr_f
            mu_hat[i] = max((ev_counts[i] / n_tr_f) - exc_mean, 1e-6)

    return HawkesMLEFit(
        channel_names=streams.channel_names,
        half_lives_min=HALF_LIVES_MIN,
        mu=mu_hat,
        alpha=alpha_hat,
        mean_marks=mean_marks,
        branching_matrix=G,
        spectral_radius=rho,
        left_eigvec=left_v,
        projected=projected,
        n_train_minutes=n_tr,
        event_counts=tuple(ev_counts),
    )


def hawkes_feature_names(channel_names: tuple[str, ...]) -> tuple[str, ...]:
    """Return canonical derived Hawkes feature names matching ``HAWKES_SPEC``."""
    names: list[str] = []
    for ch in channel_names:
        names.extend(
            [
                f"hawkes_log_lam_{ch}",
                f"hawkes_lam_ratio_{ch}",
                f"hawkes_fast_share_{ch}",
                f"hawkes_self_share_{ch}",
            ]
        )
    names.extend(
        [
            "hawkes_btc_to_sol_share",
            "hawkes_buy_sell_imb",
            "hawkes_buy_sell_log_ratio",
            "hawkes_buy_sell_fast_imb",
            "hawkes_log_tot_intensity",
            "hawkes_tot_excess_intensity",
            "hawkes_effective_endogeneity",
            "hawkes_weighted_mode_log_ratio",
        ]
    )
    if len(channel_names) >= 5:
        names.append("hawkes_depth_to_jump_share")
    return tuple(names)


def transform_hawkes_features(
    fit: HawkesMLEFit,
    streams: HawkesEventStreams,
    slot_idx_1m: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Evaluate strictly causal derived Hawkes features at 1m slots ``slot_idx_1m``."""
    idx = np.asarray(slot_idx_1m, dtype=np.intp)
    n = int(idx.size)
    c = len(fit.channel_names)
    k_cnt = len(fit.half_lives_min)
    eps = 1e-9

    # R_norm shape (n, C, K), float64
    r_norm = np.asarray(streams.raw_basis[idx], dtype=np.float64) / fit.mean_marks[None, :, None]
    r_flat = r_norm.reshape(n, c * k_cnt)
    a_flat = fit.alpha.reshape(c, c * k_cnt)

    # Total excitation & intensity per channel: exc (n, C), lam (n, C)
    exc = np.maximum(r_flat @ a_flat.T, 0.0)
    lam = fit.mu[None, :] + exc

    # Fast (5m, k=0) excitation per channel
    fast_exc = np.maximum(r_norm[:, :, 0] @ fit.alpha[:, :, 0].T, 0.0)

    # Self-excitation per channel: sum_k alpha[i, i, k] * r_norm[:, i, k]
    self_exc = np.empty((n, c), dtype=np.float64)
    for i in range(c):
        self_exc[:, i] = np.maximum(r_norm[:, i, :] @ fit.alpha[i, i, :], 0.0)

    cols: list[np.ndarray] = []
    for i in range(c):
        rat = np.clip(lam[:, i] / max(fit.mu[i], eps), 1.0, 200.0)
        cols.append(np.log(rat))
        cols.append(rat)
        cols.append(np.clip(fast_exc[:, i] / (exc[:, i] + eps), 0.0, 1.0))
        cols.append(np.clip(self_exc[:, i] / (exc[:, i] + eps), 0.0, 1.0))

    # Cross-asset BTC shock -> SOL jump share (j=3 -> i=2)
    btc_to_sol = np.maximum(r_norm[:, 3, :] @ fit.alpha[2, 3, :], 0.0)
    cols.append(np.clip(btc_to_sol / (exc[:, 2] + eps), 0.0, 1.0))

    # Buy/sell intensity imbalance (ch0 vs ch1)
    lam_b, lam_s = lam[:, 0], lam[:, 1]
    cols.append(np.clip((lam_b - lam_s) / (lam_b + lam_s + eps), -1.0, 1.0))
    cols.append(np.clip(np.log((lam_b + eps) / (lam_s + eps)), -6.0, 6.0))
    fb, fs = fast_exc[:, 0], fast_exc[:, 1]
    cols.append(np.clip((fb - fs) / (fb + fs + eps), -1.0, 1.0))

    # Total intensity, endogeneity & Perron-Frobenius dominant mode projection
    tot_lam = np.sum(lam, axis=1)
    tot_mu = float(np.sum(fit.mu))
    tot_exc = np.sum(exc, axis=1)
    cols.append(np.clip(np.log(np.maximum(tot_lam / max(tot_mu, eps), 1.0)), 0.0, 6.0))
    cols.append(np.clip(tot_exc, 0.0, 50.0))
    cols.append(np.clip(tot_exc / (tot_lam + eps), 0.0, 1.0))

    w_lam = lam @ fit.left_eigvec
    w_mu = max(float(np.dot(fit.mu, fit.left_eigvec)), eps)
    cols.append(np.clip(np.log(np.maximum(w_lam / w_mu, 1.0)), 0.0, 6.0))

    if c >= 5:
        depth_to_jump = np.maximum(r_norm[:, 4, :] @ fit.alpha[2, 4, :], 0.0)
        cols.append(np.clip(depth_to_jump / (exc[:, 2] + eps), 0.0, 1.0))

    X_out = np.column_stack(cols).astype(np.float32)
    return X_out, hawkes_feature_names(fit.channel_names)


def fit_and_transform_hawkes_fold(
    streams: HawkesEventStreams,
    train_open_time_ms: np.ndarray,
    test_open_time_ms: np.ndarray,
    *,
    min_train_ms: int | None = None,
    l2_penalty: float = HAWKES_L2_PENALTY,
) -> tuple[HawkesMLEFit, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Leakage-free per-fold helper (reused by Step 10A & Step 11 hybrids).

    Fits Hawkes MLE strictly on 1m bars inside ``[train_start_ms, train_end_ms - 60_000]``
    and transforms both ``train_open_time_ms`` and ``test_open_time_ms`` into causal features.
    """
    ts_1m = streams.open_time_ms
    tr_start = int(train_open_time_ms[0])
    if min_train_ms is not None:
        tr_start = max(tr_start, int(min_train_ms))
    # Strictly past bars only (< last training decision open_time_ms)
    tr_end_excl = int(train_open_time_ms[-1])
    train_mask_1m = (ts_1m >= tr_start) & (ts_1m < tr_end_excl)

    fit = fit_hawkes_mle(streams, train_mask_1m, l2_penalty=l2_penalty)
    start_ms = int(ts_1m[0])
    tr_slots = ((train_open_time_ms - start_ms) // 60_000).astype(np.intp)
    te_slots = ((test_open_time_ms - start_ms) // 60_000).astype(np.intp)
    X_tr, fnames = transform_hawkes_features(fit, streams, tr_slots)
    X_te, _ = transform_hawkes_features(fit, streams, te_slots)
    return fit, X_tr, X_te, fnames


# ---------------------------------------------------------------------------
# Fast cloglog survival readout for Hawkes Timing IBS
# ---------------------------------------------------------------------------


def _fit_fast_cloglog(
    Xs_tr: np.ndarray,
    ev_tr: np.ndarray,
    tf_tr: np.ndarray,
    checkpoints: tuple[int, ...],
    l2_lambda: float = 10.0,
) -> CloglogSurvivalFit:
    m = len(checkpoints)
    p = int(Xs_tr.shape[1])
    sc, ev_idx, ev_bins = _encode_interval_outcomes(ev_tr, tf_tr, checkpoints)
    x0 = np.zeros(m + p, dtype=np.float64)
    x0[:m] = _init_alpha_empirical(sc, ev_bins, m)
    if ev_idx.size == 0:
        return CloglogSurvivalFit(x0[:m], np.zeros(p), checkpoints, l2_lambda, True, 0)

    n = float(Xs_tr.shape[0])

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = theta[:m], theta[m:]
        eta = np.clip(_fast_matvec(Xs_tr, b), -20.0, 20.0)
        ee = np.exp(eta)
        ea = np.exp(np.clip(a, -25.0, 12.0))
        A = np.empty(m + 1, dtype=np.float64)
        A[0] = 0.0
        np.cumsum(ea, out=A[1:])
        st = ee * A[sc]
        nll = float(np.sum(st))
        ge = st.copy()
        r = np.bincount(sc, weights=ee, minlength=m + 1)
        ga = ea * np.cumsum(r[:0:-1])[::-1]
        z = np.clip(a[ev_bins] + eta[ev_idx], -30.0, 30.0)
        u = np.exp(z)
        nll += float(np.sum(_neg_log1mexp(u)))
        w = _hazard_ratio_w(u)
        ge[ev_idx] -= w
        ga -= np.bincount(ev_bins, weights=w, minlength=m)
        gb = _fast_rmatvec(Xs_tr, ge) + float(l2_lambda) * b
        return float((nll + 0.5 * float(l2_lambda) * float(np.dot(b, b))) / n), np.concatenate((ga, gb)) / n

    res = minimize(
        _obj, x0, method="L-BFGS-B", jac=True,
        bounds=[(-22.0, 8.0)] * m + [(-10.0, 10.0)] * p,
        options={"maxiter": 80, "ftol": 1e-7, "gtol": 1e-4},
    )
    th = np.asarray(res.x, dtype=np.float64)
    return CloglogSurvivalFit(th[:m].copy(), th[m:].copy(), checkpoints, l2_lambda, bool(res.success), int(res.nit))


# ---------------------------------------------------------------------------
# Walk-forward runner for Challenger 1 (hawkes_pure & baseline_plus_hawkes)
# ---------------------------------------------------------------------------


def run_hawkes_track_mode_horizon(
    matrix: Phase4ModelMatrix,
    streams: HawkesEventStreams,
    lbl_cols: dict[str, np.ndarray],
    lbl_to_master: np.ndarray,
    horizon_name: str,
    horizon_min: int,
    mode: str,  # "hawkes_pure" or "baseline_plus_hawkes"
    folds_spec: tuple[tuple[str, str, str], ...],
    min_train_ms: int | None = None,
    row_mask: np.ndarray | None = None,
    track_label: str = "track1",
    c_grid: tuple[float, ...] = C_GRID,
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table, pa.Table, list[dict[str, Any]]]:
    """Run Challenger 1 (Multivariate Marked Hawkes) across all folds for one mode & horizon."""
    t0 = time.perf_counter()
    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)
    checkpoints = survival_checkpoints(horizon_min)

    oof_ts, oof_fold = [], []
    oof_ev_k, oof_ev_3, oof_cls_k, oof_hu_k, oof_hd_k, oof_fh_k, oof_tf_k = [], [], [], [], [], [], []
    oof_reg, oof_ext = [], []
    oof_pk, oof_p3, oof_pcls, oof_phu, oof_phd, oof_puf, oof_surv = [], [], [], [], [], [], []
    oof_th2x, oof_th5 = [], []
    oof_hk_feats: list[np.ndarray] = []
    hk_fnames_ref: tuple[str, ...] = ()
    fold_reports: list[dict[str, Any]] = []
    hawkes_fold_meta: list[dict[str, Any]] = []

    for f_i, fold in enumerate(folds, 1):
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue

        tr, te = cfd.train_labels, cfd.test_labels
        hk_fit, X_hk_tr, X_hk_te, hk_fnames = fit_and_transform_hawkes_fold(
            streams, tr["open_time_ms"], te["open_time_ms"], min_train_ms=min_train_ms
        )
        hk_fnames_ref = hk_fnames
        oof_hk_feats.append(X_hk_te)

        if mode == "baseline_plus_hawkes":
            X_b_tr, X_b_te, _ = matrix.extract_fold_matrices(cfd, lbl_to_master, "baseline", dtype=np.float32)
            X_tr_raw = np.hstack((X_b_tr, X_hk_tr))
            X_te_raw = np.hstack((X_b_te, X_hk_te))
            del X_b_tr, X_b_te
        else:
            X_tr_raw, X_te_raw = X_hk_tr, X_hk_te

        tr_dir_m = (tr["first_hit_k"] == 1) | (tr["first_hit_k"] == -1)
        in_tr_m, in_va_m = purged_inner_val_split(tr["open_time_ms"], horizon_min=horizon_min)
        if int(np.count_nonzero(in_tr_m)) >= 100 and int(np.count_nonzero(in_va_m)) >= 50:
            X_itr_s, X_iva_s = fit_transform_median_scale(X_tr_raw[in_tr_m], X_tr_raw[in_va_m], out_dtype=np.float32)
            c_ev = _tune_c_binary(X_itr_s, tr["event_any_k"][in_tr_m], X_iva_s, tr["event_any_k"][in_va_m], c_grid)
            c_mc = _tune_c_multi(X_itr_s, tr["event_class_k"][in_tr_m], X_iva_s, tr["event_class_k"][in_va_m], c_grid)
            dir_itr, dir_iva = tr_dir_m[in_tr_m], tr_dir_m[in_va_m]
            if int(np.count_nonzero(dir_itr)) >= 30 and int(np.count_nonzero(dir_iva)) >= 15:
                c_dir = _tune_c_binary(
                    X_itr_s[dir_itr], tr["first_hit_k"][in_tr_m][dir_itr] == 1,
                    X_iva_s[dir_iva], tr["first_hit_k"][in_va_m][dir_iva] == 1, c_grid,
                )
            else:
                c_dir = c_ev
            _, p_va_ev, _ = _fit_predict_binary_scaled(X_itr_s, tr["event_any_k"][in_tr_m], X_iva_s, c_reg=c_ev)
            th5_val = float(np.quantile(p_va_ev, 0.95))
            del X_itr_s, X_iva_s
        else:
            c_ev = c_mc = c_dir = 0.25
            th5_val = float("nan")

        Xs_tr, Xs_te = fit_transform_median_scale(X_tr_raw, X_te_raw, out_dtype=np.float32)
        del X_tr_raw, X_te_raw

        p_tr_k, p_te_k, _ = _fit_predict_binary_scaled(Xs_tr, tr["event_any_k"], Xs_te, c_reg=c_ev)
        _, p_te_3, _ = _fit_predict_binary_scaled(Xs_tr, tr["event_any_3pct"], Xs_te, c_reg=c_ev)
        p_cls_te = _fit_predict_multi_scaled(Xs_tr, tr["event_class_k"], Xs_te, c_reg=c_mc, n_classes=4)
        _, p_hu_te, _ = _fit_predict_binary_scaled(Xs_tr, tr["hit_up_k"], Xs_te, c_reg=c_ev)
        _, p_hd_te, _ = _fit_predict_binary_scaled(Xs_tr, tr["hit_down_k"], Xs_te, c_reg=c_ev)
        if int(np.count_nonzero(tr_dir_m)) >= 30:
            _, p_uf_te, _ = _fit_predict_binary_scaled(
                Xs_tr[tr_dir_m], tr["first_hit_k"][tr_dir_m] == 1, Xs_te, c_reg=c_dir
            )
        else:
            p_uf_te = np.full(cfd.test_idx.size, 0.5, dtype=np.float64)

        surv_fit = _fit_fast_cloglog(Xs_tr, tr["event_any_k"], tr["time_to_first_k_min"], checkpoints, l2_lambda=10.0)
        surv_te, _, _, _ = predict_cloglog_survival(surv_fit, Xs_te)
        if not np.isfinite(th5_val):
            th5_val = float(np.quantile(p_tr_k, 0.95))
        del Xs_tr, Xs_te

        tr_prev = float(np.mean(tr["event_any_k"]))
        oof_th2x.append(np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64))
        oof_th5.append(np.full(cfd.test_idx.size, th5_val, dtype=np.float64))

        f_ibs = integrated_brier_score(te["event_any_k"], te["time_to_first_k_min"], surv_te, checkpoints)
        te_dir_m = (te["first_hit_k"] == 1) | (te["first_hit_k"] == -1)
        f_dir_br = (
            round(brier_score((te["first_hit_k"][te_dir_m] == 1).astype(np.float64), p_uf_te[te_dir_m]), 6)
            if int(np.count_nonzero(te_dir_m)) >= 10
            else None
        )
        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "k_fold": cfd.k_fold,
                "c_event": c_ev,
                "spectral_radius": round(hk_fit.spectral_radius, 4),
                "projected": hk_fit.projected,
                "n_train": int(cfd.train_idx.size),
                "n_test": int(cfd.test_idx.size),
                "events_k": int(np.count_nonzero(te["event_any_k"])),
                "brier": round(brier_score(te["event_any_k"], p_te_k), 6),
                "log_loss": round(log_loss_binary(te["event_any_k"], p_te_k), 6),
                "ibs": round(f_ibs, 6),
                "fp_up_before_down_brier": f_dir_br,
            }
        )
        hawkes_fold_meta.append(
            {
                "fold_id": fold.fold_id,
                "spectral_radius": round(hk_fit.spectral_radius, 5),
                "projected": hk_fit.projected,
                "mu": [round(float(v), 6) for v in hk_fit.mu],
                "branching_matrix": [[round(float(x), 4) for x in row] for row in hk_fit.branching_matrix],
                "event_counts": list(hk_fit.event_counts),
            }
        )

        oof_ts.append(te["open_time_ms"])
        oof_fold.append(np.full(cfd.test_idx.size, fold.fold_id, dtype=object))
        oof_ev_k.append(te["event_any_k"])
        oof_ev_3.append(te["event_any_3pct"])
        oof_cls_k.append(te["event_class_k"])
        oof_hu_k.append(te["hit_up_k"])
        oof_hd_k.append(te["hit_down_k"])
        oof_fh_k.append(te["first_hit_k"])
        oof_tf_k.append(te["time_to_first_k_min"])
        oof_reg.append(te["vol_regime"])
        oof_ext.append(te["vol_extreme"])
        oof_pk.append(p_te_k)
        oof_p3.append(p_te_3)
        oof_pcls.append(p_cls_te)
        oof_phu.append(p_hu_te)
        oof_phd.append(p_hd_te)
        oof_puf.append(p_uf_te)
        oof_surv.append(surv_te)

        if verbose and (f_i % 4 == 0 or f_i == len(folds)):
            print(
                f"  [hawkes {track_label} {mode} {horizon_name}] fold {f_i}/{len(folds)} "
                f"rho={hk_fit.spectral_radius:.3f} Br={fold_reports[-1]['brier']:.5f} "
                f"LL={fold_reports[-1]['log_loss']:.5f} IBS={f_ibs:.5f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not oof_ts:
        raise ValueError(f"No valid folds produced for hawkes {track_label} {mode} {horizon_name}")

    ts_all = np.concatenate(oof_ts)
    fold_all = np.concatenate(oof_fold).tolist()
    p_k = np.concatenate(oof_pk)
    p_3 = np.concatenate(oof_p3)
    p_cls = np.vstack(oof_pcls)
    p_hu = np.concatenate(oof_phu)
    p_hd = np.concatenate(oof_phd)
    p_uf = np.concatenate(oof_puf)
    surv_all = np.vstack(oof_surv)

    summary = assemble_horizon_summary(
        model_name=f"challenger_1_{mode}",
        track_label=track_label,
        feature_set=mode,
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
        y_3=np.concatenate(oof_ev_3),
        p_3=p_3,
        y_cls=np.concatenate(oof_cls_k),
        p_cls=p_cls,
        y_hu=np.concatenate(oof_hu_k),
        p_hu=p_hu,
        y_hd=np.concatenate(oof_hd_k),
        p_hd=p_hd,
        y_fh=np.concatenate(oof_fh_k),
        p_uf=p_uf,
        surv_probs=surv_all,
        checkpoints=checkpoints,
        extra_meta={
            "channels": list(streams.channel_names),
            "half_lives_min": list(HALF_LIVES_MIN),
            "mean_spectral_radius": round(float(np.mean([f["spectral_radius"] for f in hawkes_fold_meta])), 4),
            "last_fold_branching_matrix": hawkes_fold_meta[-1]["branching_matrix"],
        },
    )

    oof_tbl = pa.table(
        {
            "open_time_ms": ts_all,
            "fold_id": fold_all,
            "p_event_k": p_k.astype(np.float32),
            "p_event_3pct": p_3.astype(np.float32),
            "p_cls_none": p_cls[:, 0].astype(np.float32),
            "p_cls_up": p_cls[:, 1].astype(np.float32),
            "p_cls_down": p_cls[:, 2].astype(np.float32),
            "p_cls_both": p_cls[:, 3].astype(np.float32),
            "p_hit_up_k": p_hu.astype(np.float32),
            "p_hit_down_k": p_hd.astype(np.float32),
            "p_up_before_down": p_uf.astype(np.float32),
        }
    )

    hk_mat = np.vstack(oof_hk_feats)
    hk_cols: dict[str, Any] = {"open_time_ms": ts_all, "fold_id": fold_all}
    for j, fn in enumerate(hk_fnames_ref):
        hk_cols[fn] = hk_mat[:, j].astype(np.float32)
    return summary, oof_tbl, pa.table(hk_cols), hawkes_fold_meta


def run_all_challenger_hawkes(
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
    tracks: tuple[str, ...] = ("track1", "track2"),
    c_grid: tuple[float, ...] = C_GRID,
    prepared_bundle_dir: Path | None = None,
    streams_path: Path | None = None,
    out_dir: Path | None = None,
    min_free_gb: float = 5.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Challenger 1 (Multivariate Marked Hawkes) across Track 1 and Track 2."""
    from orb.research.phase4.causal_folds import evaluate_pairwise_comparison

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

    eff_streams_path = streams_path
    if eff_streams_path is None and prepared_bundle_dir is not None:
        cand = prepared_bundle_dir / "step10_1m_streams_dev.parquet"
        if cand.exists():
            eff_streams_path = cand
    raw_1m = load_step10_1m_streams(
        streams_path=eff_streams_path, data_dir=data_dir, symbol=symbol,
        start_ms=int(matrix.mark_grid["open_time_ms"][0]),
        end_ms=int(matrix.mark_grid["open_time_ms"][-1]),
        start_ym=start_ym, end_ym=end_ym,
    )

    # Align raw 1m streams 1-to-1 with matrix.mark_grid
    mg_ts = matrix.mark_grid["open_time_ms"]
    if raw_1m["open_time_ms"].size != mg_ts.size or not bool(np.array_equal(raw_1m["open_time_ms"], mg_ts)):
        pos = np.searchsorted(raw_1m["open_time_ms"], mg_ts)
        if np.any(pos >= raw_1m["open_time_ms"].size) or not bool(np.array_equal(raw_1m["open_time_ms"][pos], mg_ts)):
            raise ValueError("1m streams timestamps do not align with mark_grid timestamps")
        for k in ("buy_quote", "sell_quote", "agg_trade_count", "btc_close"):
            raw_1m[k] = raw_1m[k][pos]

    if verbose:
        print(f"[Step 10A] Extracting strictly causal 1m Hawkes events & O(N) basis ({mg_ts.size:,} mins)...", flush=True)
    streams_t1 = extract_hawkes_events(
        mg_ts, matrix.mark_grid["close"], raw_1m["buy_quote"], raw_1m["sell_quote"], raw_1m["btc_close"],
        include_depth_channel=False,
    )
    depth_chg_col = matrix.X[:, matrix.name_to_col["tot_depth_chg_5m"]]
    streams_t2 = extract_hawkes_events(
        mg_ts, matrix.mark_grid["close"], raw_1m["buy_quote"], raw_1m["sell_quote"], raw_1m["btc_close"],
        dec_open_time_ms=matrix.open_time_ms,
        dec_tot_depth_chg_5m=depth_chg_col,
        dec_live_depth_mask=matrix.track2_live_mask,
        include_depth_channel=True,
    )
    del raw_1m
    gc.collect()

    mod_dir = target_dir / "research" / "phase4" / "models"
    oof_dir = mod_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    t2_min_ms = _iso_date_to_ms(track2_min_train_iso)

    modes = ("hawkes_pure", "baseline_plus_hawkes")
    t1_res: dict[str, dict[str, Any]] = {m: {} for m in modes}
    t2_res: dict[str, dict[str, Any]] = {m: {} for m in modes}
    t1_gates: dict[str, dict[str, Any]] = {}
    t2_gates: dict[str, dict[str, Any]] = {}
    params_diag: dict[str, Any] = {"track1": {}, "track2": {}}
    oof_bytes = 0

    base_t1 = base_sb.get("track1_trade_flow_12fold", {})
    base_t2 = base_sb.get("track2_live_depth_8fold", {})

    for h_name in horizons:
        if h_name not in labels_by_h:
            continue
        h_min, lbl_cols = HORIZONS_MIN[h_name], labels_by_h[h_name]
        l2m = matrix.align_to_timestamps(lbl_cols["open_time_ms"])
        live_h = matrix.track2_live_mask[l2m]

        if "track1" in tracks:
            t1_gates[h_name] = {}
            for mode in modes:
                if verbose:
                    print(f"[Step 10A] Track 1 Hawkes {mode} ({h_name})...", flush=True)
                s1, oof1, feat1, meta1 = run_hawkes_track_mode_horizon(
                    matrix, streams_t1, lbl_cols, l2m, h_name, h_min, mode, track1_folds,
                    track_label="track1", c_grid=c_grid, verbose=verbose,
                )
                oof_bytes += write_parquet_atomic(oof1, oof_dir / f"hawkes_t1_{mode}_{h_name}.parquet")
                if mode == "hawkes_pure":
                    oof_bytes += write_parquet_atomic(feat1, oof_dir / f"hawkes_features_t1_{h_name}.parquet")
                    params_diag["track1"][h_name] = meta1
                t1_res[mode][h_name] = s1
                if h_name in base_t1:
                    cid = f"{mode}_vs_Baseline"
                    t1_gates[h_name][cid] = evaluate_pairwise_comparison(s1, base_t1[h_name], comparison_id=cid)

        if "track2" in tracks and int(np.count_nonzero(live_h)) >= 200:
            t2_gates[h_name] = {}
            for mode in modes:
                if verbose:
                    print(f"[Step 10A] Track 2 Hawkes (+ch4 depth drop) {mode} ({h_name})...", flush=True)
                try:
                    s2, oof2, feat2, meta2 = run_hawkes_track_mode_horizon(
                        matrix, streams_t2, lbl_cols, l2m, h_name, h_min, mode, track2_folds,
                        min_train_ms=t2_min_ms, row_mask=live_h, track_label="track2", c_grid=c_grid, verbose=verbose,
                    )
                    oof_bytes += write_parquet_atomic(oof2, oof_dir / f"hawkes_t2_{mode}_{h_name}.parquet")
                    if mode == "hawkes_pure":
                        oof_bytes += write_parquet_atomic(feat2, oof_dir / f"hawkes_features_t2_{h_name}.parquet")
                        params_diag["track2"][h_name] = meta2
                    t2_res[mode][h_name] = s2
                    if h_name in base_t2:
                        cid = f"{mode}_vs_Baseline"
                        t2_gates[h_name][cid] = evaluate_pairwise_comparison(s2, base_t2[h_name], comparison_id=cid)
                except ValueError:
                    pass
        gc.collect()

    scoreboard = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "challenger_1_multivariate_marked_hawkes",
        "spec_version": spec["spec_version"],
        "spec_sha256": spec["spec_sha256"],
        "symbol": symbol,
        "half_lives_min": list(HALF_LIVES_MIN),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "oof_parquet_total_mb": round(oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(target_dir, min_free_gb=min_free_gb),
        "track1_results": t1_res,
        "track1_pairwise_gates": t1_gates,
        "track2_results": t2_res,
        "track2_pairwise_gates": t2_gates,
    }
    tmp = (mod_dir / "challenger_hawkes_scoreboard.json").with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8")
    tmp.replace(mod_dir / "challenger_hawkes_scoreboard.json")

    ptmp = (mod_dir / "hawkes_params_by_fold.json").with_suffix(".json.tmp")
    ptmp.write_text(json.dumps(params_diag, indent=2) + "\n", encoding="utf-8")
    ptmp.replace(mod_dir / "hawkes_params_by_fold.json")
    return scoreboard


def format_hawkes_scoreboard(sb: dict[str, Any]) -> str:
    """Format crisp terminal scoreboard + Hawkes branching diagnostics & acceptance gates."""
    lines = [
        "=" * 116,
        "PHASE 4 STEP 10A — CHALLENGER 1: MULTIVARIATE MARKED HAWKES PROCESSES (5m/20m/90m EXPONENTIAL KERNELS)",
        f"Spec: {sb['spec_version']} ({sb['spec_sha256'][:12]}) | Built in {sb['elapsed_sec']:.1f}s | "
        f"OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        "=" * 116,
    ]
    for title, res_k, gate_k in (
        ("1. TRACK 1 — 12-FOLD 4-CHANNEL HAWKES (buy_surge, sell_surge, sol_jump, btc_shock)", "track1_results", "track1_pairwise_gates"),
        ("2. TRACK 2 — 8-FOLD 5-CHANNEL HAWKES (+ ch4_depth_drop, LIVE BOOK_DEPTH)", "track2_results", "track2_pairwise_gates"),
    ):
        res, gates = sb.get(res_k, {}), sb.get(gate_k, {})
        lines += [
            f"\n{title}",
            f"  {'Hor':<4} {'Mode':<21} | {'Brier':>8} | {'LogLoss':>8} | {'IBS':>8} | {'ECE':>7} | {'FP Dir%':>7} | {'rho(G)':>6} | {'Warn2x'}",
            "  " + "-" * 108,
        ]
        for h_name in ("5m", "15m", "1h", "4h"):
            for mode in ("hawkes_pure", "baseline_plus_hawkes"):
                d = res.get(mode, {}).get(h_name)
                if not d:
                    continue
                o = d["overall"]
                ece = d["regimes"]["overall"]["ece"]
                acc = f"{o['fp_up_before_down_acc_pct']:6.1f}%" if o.get("fp_up_before_down_acc_pct") is not None else "    n/a"
                w2 = d["warning_2x_prevalence"]["all_windows"]
                ws = f"{w2['precision_lift']:.2f}x/{100*(w2['median_lead_frac'] or 0):.0f}%" if w2.get("precision_lift") else "n/a"
                lines.append(
                    f"  {h_name:<4} {mode:<21} | {o['brier']:8.6f} | {o['log_loss']:8.6f} | {o['ibs']:8.6f} | "
                    f"{ece:7.5f} | {acc} | {d.get('mean_spectral_radius', 0.0):6.3f} | {ws}"
                )
        lines.append("  -- Gates vs Step 8 Causal Volatility Baseline (Ev: >=+5% Br, >=+3% LL, Cal | Timing: >=+3% IBS) --")
        for h_name in ("5m", "15m", "1h", "4h"):
            for cid, g in gates.get(h_name, {}).items():
                ep, ib, fp = g["event_prob"], g["timing_ibs"], g["first_passage"]
                d_br = 100.0 * (ep["brier_rel_improvement"] or 0.0)
                d_ll = 100.0 * (ep["log_loss_rel_improvement"] or 0.0)
                d_ibs = 100.0 * (ib["rel_improvement"] or 0.0)
                d_dir = 100.0 * (fp["up_before_down_brier_rel"] or 0.0)
                lines.append(
                    f"    {h_name:<3} {cid:<30} | dBr={d_br:+6.2f}% ({ep['brier_fold_wins']}) | "
                    f"dLL={d_ll:+6.2f}% ({ep['log_loss_fold_wins']}) Cal={'OK' if ep['calibration_pass'] else 'NO'} [{'PASS' if ep['pass'] else 'FAIL'}] | "
                    f"dIBS={d_ibs:+6.2f}% | FPdir={d_dir:+6.2f}%"
                )
    lines.append("=" * 116)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Step 10A: Challenger 1 (Multivariate Marked Hawkes).")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="5m,15m,1h,4h")
    parser.add_argument("--tracks", default="both", choices=("track1", "track2", "both"))
    parser.add_argument("--prepared-bundle", type=Path, default=None)
    parser.add_argument("--streams-parquet", type=Path, default=None)
    parser.add_argument("--export-streams", action="store_true", help="Export compact Dev 1m streams for Steps 10A & 10B.")
    parser.add_argument("--export-streams-only", action="store_true", help="Only export Dev 1m streams and exit.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    args = parser.parse_args(argv)

    if args.out_dir is None and args.prepared_bundle is None:
        from orb.core.config import get_settings

        data_dir = get_settings().orb_data_dir
    else:
        data_dir = args.out_dir or Path("./data")

    streams_path = args.streams_parquet
    if args.export_streams or args.export_streams_only:
        dest = streams_path or (data_dir / "research" / "phase4" / "kaggle_dataset" / "step10_1m_streams_dev.parquet")
        export_step10_1m_streams(data_dir=data_dir, out_path=dest, symbol=args.symbol, verbose=True)
        streams_path = dest
        if args.export_streams_only:
            return 0

    horizons = tuple(h.strip() for h in args.horizons.split(",") if h.strip())
    tracks = ("track1", "track2") if args.tracks == "both" else (args.tracks,)

    sb = run_all_challenger_hawkes(
        data_dir=data_dir,
        symbol=args.symbol,
        horizons=horizons,
        tracks=tracks,
        prepared_bundle_dir=args.prepared_bundle,
        streams_path=streams_path,
        out_dir=args.out_dir,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(format_hawkes_scoreboard(sb))
    print(f"\nSaved scoreboard -> {(args.out_dir or data_dir) / 'research' / 'phase4' / 'models' / 'challenger_hawkes_scoreboard.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())