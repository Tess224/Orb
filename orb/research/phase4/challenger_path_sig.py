"""Step 10B (Phase 4 — Challenger 2): Truncated Depth-2 Path Signatures.

Implements the frozen ``PATH_SIGNATURE_SPEC`` under ``phase4_v1.0_frozen``:
- Truncation depth 2 on piecewise-linear multi-channel market trajectories:
  - Level-1 increments: ``S^i = sum_s Delta_s^i`` (``d`` terms)
  - Level-2 upper-triangular iterated integrals: ``S^{i,j}`` for ``i <= j`` (``d(d+1)/2`` terms)
  - Level-2 Levy signed areas: ``A^{i,j} = 0.5 * (S^{i,j} - S^{j,i})`` for ``i < j`` (``d(d-1)/2`` terms)
  Total per window = ``d + d(d+1)/2 + d(d-1)/2 = d(d+1)`` — an exact invertible linear
  bijection with the complete depth-2 tensor signature ``(S^i, S^{i,j})`` that directly
  exposes antisymmetric lead-lag Levy areas to both linear and axis-aligned tree heads.
- Exact per-window midpoint integration (``H = P + 0.5 * Delta``) in ``float64`` chunks:
  zero global-prefix catastrophic cancellation, exact Chen's & shuffle identities to ~1e-15.
- Strictly causal normalization using trailing 24h denominators (bars ``<= t - 1`` ONLY)
  and increment winsorization at ``+-10.0``:
  - Track 1 (1m sampling, windows ``[15, 60]``, ``d=5``): ``30 * 2 = 60`` features.
  - Track 2 (5m sampling, windows ``[30, 60]``, ``d=6`` adding live-masked 5m log depth
    changes): ``42 * 2 = 84`` features (strictly NaN on frozen/missing depth days).
- Evaluates both frozen predictive heads (``l2_logistic_regression`` + fast Cloglog IBS,
  and ``regularized_lightgbm`` with exact ``phase4_v1.0_frozen`` 19-quantile CRPS &
  per-fold checkpointing) on ``path_sig_pure`` and ``baseline_plus_path_sig`` against
  Step 8's causal Volatility-Only Baseline.
- Exposes ``build_path_signature_features(...)`` for direct zero-discrepancy reuse in
  Step 11 hybrids (``lgbm_plus_path_sig``, ``hawkes_plus_path_sig``, ``combined_all_useful``).

Run fast L2 Logistic + Survival head on Lightsail (~5-8 min, V1 untouched):
    sudo docker run -d --rm --name orb-step10b \
        -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \
        orb-predictor nice -n 10 python -m orb.research.phase4.challenger_path_sig \
        --prepared-bundle /app/data/research/phase4/kaggle_dataset \
        --heads logistic --out-dir /app/data
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pyarrow as pa

from orb.research.phase4.causal_folds import (
    compute_causal_fold_labels,
    evaluate_pairwise_comparison,
    purged_inner_val_split,
)
from orb.research.phase4.challenger_hawkes import (
    _fit_fast_cloglog,
    _trailing_24h_sum,
    load_step10_1m_streams,
)
from orb.research.phase4.core_common import (
    Phase4ModelMatrix,
    assemble_horizon_summary,
    build_master_feature_matrix,
    fit_transform_median_scale,
    verify_and_load_baseline,
)
from orb.research.phase4.core_lgbm import (
    FROZEN_LGBM_GRID,
    MIN_BOOST_ROUNDS,
    QUANTILE_LEVELS,
    _dataset_params,
    _find_binary_best_iter,
    _find_multiclass_best_iter,
    _find_quantile_anchor_iters,
    _fit_predict_19_quantiles_full,
    _fit_predict_binary_full,
    _fit_predict_cond_direction,
    _fit_predict_multiclass_full,
    _load_fold_checkpoint,
    _peak_rss_mb,
    _sanitize_infs_inplace,
    _save_fold_checkpoint,
    _tune_binary_event,
)
from orb.research.phase4.core_logistic import (
    C_GRID,
    _fit_predict_binary_scaled,
    _fit_predict_multi_scaled,
    _tune_c_binary,
    _tune_c_multi,
)
from orb.research.phase4.core_survival import predict_cloglog_survival
from orb.research.phase4.coverage_audit import DEV_END_MS, DEV_END_YM, DEV_SOL_START_MS
from orb.research.phase4.evaluation import (
    _iso_date_to_ms,
    brier_score,
    build_walk_forward_folds,
    crps_from_quantiles,
    integrated_brier_score,
    log_loss_binary,
    multiclass_log_loss,
    survival_checkpoints,
)
from orb.research.phase4.event_labels import (
    HORIZONS_MIN,
    RV_LOOKBACK_MIN,
    RV_MIN_VALID_RETURNS,
    compute_causal_rv_1m,
)
from orb.research.phase4.experiment_spec import (
    LIGHTGBM_SPEC,
    PATH_SIGNATURE_SPEC,
    TRACK1_FOLDS_SPEC,
    TRACK2_FOLDS_SPEC,
    TRACK2_MIN_TRAIN_ISO,
)
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic
from orb.research.phase4.kaggle_bundle import load_prepared_bundle

INCREMENT_CLIP: float = float(PATH_SIGNATURE_SPEC["increment_winsorize_clip"])
TRACK1_WINDOWS_MIN: tuple[int, ...] = tuple(int(w) for w in PATH_SIGNATURE_SPEC["track1_path"]["lookback_windows_min"])
TRACK2_WINDOWS_MIN: tuple[int, ...] = tuple(
    int(w) for w in PATH_SIGNATURE_SPEC["track2_live_depth_path"]["lookback_windows_min"]
)
TRACK1_COORDS: tuple[str, ...] = ("t", "ret", "buy", "sell", "cnt")
TRACK2_COORDS: tuple[str, ...] = ("t", "ret", "buy", "sell", "cnt", "depth")
_LGBM_FIXED = LIGHTGBM_SPEC["fixed_params"]


@dataclass(slots=True)
class PathSignatureFrame:
    """Strictly causal depth-2 path signature feature matrices aligned to the decision clock."""

    open_time_ms: np.ndarray        # shape (N_dec,), int64
    track1_names: tuple[str, ...]   # 60 features (d=5, windows 15m/60m)
    X_track1: np.ndarray            # shape (N_dec, 60), float32
    track2_names: tuple[str, ...]   # 84 features (d=6, windows 30m/60m)
    X_track2: np.ndarray            # shape (N_dec, 84), float32
    build_sec: float


# ---------------------------------------------------------------------------
# Exact piecewise-linear truncated depth-2 path signature primitives
# ---------------------------------------------------------------------------


def path_signature_feature_names(
    coord_names: tuple[str, ...],
    windows_min: tuple[int, ...],
) -> tuple[str, ...]:
    """Return canonical depth-2 path signature feature names (``d*(d+1)`` per window).

    Per window ``W``:
    - Level-1 increments ``S1_{i}`` (``d`` terms)
    - Level-2 upper-triangular iterated integrals ``S2_{i}_{j}`` for ``i <= j`` (``d(d+1)/2`` terms)
    - Level-2 Levy signed areas ``A2_{i}_{j} = 0.5*(S^{i,j} - S^{j,i})`` for ``i < j`` (``d(d-1)/2`` terms)
    """
    d = len(coord_names)
    names: list[str] = []
    for w in windows_min:
        for i in range(d):
            names.append(f"psig_w{w}_S1_{coord_names[i]}")
        for i in range(d):
            for j in range(i, d):
                names.append(f"psig_w{w}_S2_{coord_names[i]}_{coord_names[j]}")
        for i in range(d):
            for j in range(i + 1, d):
                names.append(f"psig_w{w}_A2_{coord_names[i]}_{coord_names[j]}")
    return tuple(names)


TRACK1_PSIG_NAMES: tuple[str, ...] = path_signature_feature_names(TRACK1_COORDS, TRACK1_WINDOWS_MIN)
TRACK2_PSIG_NAMES: tuple[str, ...] = path_signature_feature_names(TRACK2_COORDS, TRACK2_WINDOWS_MIN)

if len(TRACK1_PSIG_NAMES) != int(PATH_SIGNATURE_SPEC["track1_path"]["feature_count"]):
    raise AssertionError("Track 1 path signature count mismatch vs frozen PATH_SIGNATURE_SPEC")
if len(TRACK2_PSIG_NAMES) != int(PATH_SIGNATURE_SPEC["track2_live_depth_path"]["feature_count"]):
    raise AssertionError("Track 2 path signature count mismatch vs frozen PATH_SIGNATURE_SPEC")


def compute_depth2_signature_batch(
    deltas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact piecewise-linear depth-2 signatures ``(S1, S2, A2)`` for a batch of paths.

    Parameters
    ----------
    deltas : np.ndarray
        Increment tensor of shape ``(B, M, d)`` representing ``B`` trajectories each with
        ``M`` piecewise-linear segments in ``R^d``.

    Returns
    -------
    S1 : np.ndarray, shape ``(B, d)``
        Level-1 displacement ``sum_s Delta_s``.
    S2 : np.ndarray, shape ``(B, d, d)``
        Exact Level-2 iterated integrals ``int_0^1 (X_u^i - X_0^i) dX_u^j``, satisfying
        the exact shuffle identity ``S2[:, i, j] + S2[:, j, i] == S1[:, i] * S1[:, j]``.
    A2 : np.ndarray, shape ``(B, d, d)``
        Antisymmetric Levy signed areas ``0.5 * (S2 - S2^T)``.
    """
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D increment tensor (B, M, d), got shape {arr.shape}")
    s1 = np.sum(arr, axis=1)
    # Strictly pre-step cumulative path P[:, s, :] = sum_{u < s} Delta[:, u, :]
    # Exact segment midpoint H[:, s, :] = P[:, s, :] + 0.5 * Delta[:, s, :]
    h_mid = np.cumsum(arr, axis=1) - 0.5 * arr
    s2 = np.einsum("bmi,bmj->bij", h_mid, arr)
    a2 = 0.5 * (s2 - np.swapaxes(s2, 1, 2))
    return s1, s2, a2


def pack_depth2_signature_features(
    s1: np.ndarray,
    s2: np.ndarray,
    a2: np.ndarray,
    out_dtype: Any = np.float32,
) -> np.ndarray:
    """Pack ``(S1, S2, A2)`` into ``(B, d*(d+1))`` matching ``path_signature_feature_names``."""
    b, d = int(s1.shape[0]), int(s1.shape[1])
    ui, uj = np.triu_indices(d, k=0)
    ai, aj = np.triu_indices(d, k=1)
    out = np.empty((b, d * (d + 1)), dtype=out_dtype)
    c1 = d
    c2 = c1 + ui.size
    out[:, :c1] = s1.astype(out_dtype, copy=False)
    out[:, c1:c2] = s2[:, ui, uj].astype(out_dtype, copy=False)
    out[:, c2:] = a2[:, ai, aj].astype(out_dtype, copy=False)
    return out


# ---------------------------------------------------------------------------
# Strictly causal Track 1 (1m, d=5) & Track 2 (5m, d=6) signature builder
# ---------------------------------------------------------------------------


def build_path_signature_features(
    open_time_ms_1m: np.ndarray,
    sol_mark_close: np.ndarray,
    buy_quote: np.ndarray,
    sell_quote: np.ndarray,
    agg_trade_count: np.ndarray,
    dec_open_time_ms: np.ndarray,
    *,
    dec_tot_depth_chg_5m: np.ndarray | None = None,
    dec_live_depth_mask: np.ndarray | None = None,
    clip_inc: float = INCREMENT_CLIP,
    chunk_size: int = 25_000,
    verbose: bool = False,
) -> PathSignatureFrame:
    """Build strictly causal Track 1 (60) and Track 2 (84) depth-2 path signature matrices.

    Causality invariant:
    - At decision timestamp ``t0`` (1m index ``i``), every 1m return/flow/count increment
      and every 24h normalizing denominator reads ONLY completed bars ``<= i - 1``.
    - Track 2 depth steps read strictly causal live-masked ``tot_depth_chg_5m`` at exact
      5-minute timestamps ``t0 - (M - 1 - s) * 300_000 <= t0`` (built from snapshots ``< t_s``).
    """
    t0 = time.perf_counter()
    ts_1m = np.asarray(open_time_ms_1m, dtype=np.int64)
    n_1m = int(ts_1m.size)
    dec_ts = np.asarray(dec_open_time_ms, dtype=np.int64)
    n_dec = int(dec_ts.size)

    start_ms = int(ts_1m[0])
    dec_idx = ((dec_ts - start_ms) // 60_000).astype(np.intp)
    if np.any(dec_idx < 0) or np.any(dec_idx >= n_1m) or not bool(np.array_equal(ts_1m[dec_idx], dec_ts)):
        raise ValueError("Decision timestamps must align exactly with the 1-minute grid")

    sol_c = np.asarray(sol_mark_close, dtype=np.float64)
    bq = np.asarray(buy_quote, dtype=np.float64)
    sq = np.asarray(sell_quote, dtype=np.float64)
    acnt = np.asarray(agg_trade_count, dtype=np.float64)

    # Strictly causal 24h denominators at each 1m index (bars [i - 1440 .. i - 1] ONLY)
    sig_1m = compute_causal_rv_1m(sol_c, lookback_min=RV_LOOKBACK_MIN, min_valid_returns=RV_MIN_VALID_RETURNS)
    tq = np.where(np.isfinite(bq) & np.isfinite(sq) & (bq >= 0.0) & (sq >= 0.0), bq + sq, np.nan)
    tot_q_24 = _trailing_24h_sum(tq, lookback=RV_LOOKBACK_MIN, min_valid=RV_MIN_VALID_RETURNS)
    cnt_24 = _trailing_24h_sum(
        np.where(np.isfinite(acnt) & (acnt >= 0.0), acnt, np.nan),
        lookback=RV_LOOKBACK_MIN,
        min_valid=RV_MIN_VALID_RETURNS,
    )

    sig_dec = sig_1m[dec_idx]
    tq24_dec = tot_q_24[dec_idx]
    cnt24_dec = cnt_24[dec_idx]
    den_ok_dec = (
        np.isfinite(sig_dec)
        & (sig_dec > 1e-12)
        & np.isfinite(tq24_dec)
        & (tq24_dec > 1e-9)
        & np.isfinite(cnt24_dec)
        & (cnt24_dec > 1e-9)
    )
    del sig_1m, tq, tot_q_24, cnt_24

    # 1m raw increments: ret_1m[b] = log(close[b] / close[b - 1])
    ret_1m = np.full(n_1m, np.nan, dtype=np.float64)
    ok_r = (sol_c[1:] > 0.0) & (sol_c[:-1] > 0.0) & np.isfinite(sol_c[1:]) & np.isfinite(sol_c[:-1])
    ret_1m[1:][ok_r] = np.log(sol_c[1:][ok_r] / sol_c[:-1][ok_r])

    bq_clean = np.where(np.isfinite(bq) & (bq >= 0.0), bq, np.nan)
    sq_clean = np.where(np.isfinite(sq) & (sq >= 0.0), sq, np.nan)
    cnt_clean = np.where(np.isfinite(acnt) & (acnt >= 0.0), acnt, np.nan)
    bar_ok_1m = np.isfinite(ret_1m) & np.isfinite(bq_clean) & np.isfinite(sq_clean) & np.isfinite(cnt_clean)

    ret_z = np.where(bar_ok_1m, ret_1m, 0.0)
    bq_z = np.where(bar_ok_1m, bq_clean, 0.0)
    sq_z = np.where(bar_ok_1m, sq_clean, 0.0)
    cnt_z = np.where(bar_ok_1m, cnt_clean, 0.0)
    del ret_1m, bq_clean, sq_clean, cnt_clean

    # --- Track 1: 1m sampling, W in (15, 60), d=5 -> 60 features ---
    n_t1 = len(TRACK1_PSIG_NAMES)
    x_t1 = np.full((n_dec, n_t1), np.nan, dtype=np.float32)
    per_w_t1 = len(TRACK1_COORDS) * (len(TRACK1_COORDS) + 1)  # 30

    for w_i, w in enumerate(TRACK1_WINDOWS_MIN):
        col0 = w_i * per_w_t1
        min_bars = int(math.ceil(0.90 * w))
        offsets = np.arange(-w, 0, dtype=np.intp)
        sqrt_w = math.sqrt(float(w))
        inv_w = 1.0 / float(w)
        q_scale = float(w) / 2880.0
        c_scale = float(w) / 1440.0

        for r0 in range(0, n_dec, chunk_size):
            r1 = min(r0 + chunk_size, n_dec)
            idx_c = dec_idx[r0:r1]
            cand = (idx_c >= w + 1) & den_ok_dec[r0:r1]
            if not bool(np.any(cand)):
                continue
            loc = np.flatnonzero(cand)
            idx_sub = idx_c[loc]
            b_idx = idx_sub[:, None] + offsets[None, :]
            v_cnt = np.sum(bar_ok_1m[b_idx], axis=1)
            ok2 = v_cnt >= min_bars
            if not bool(np.any(ok2)):
                continue

            loc_ok = loc[ok2]
            b_ok = b_idx[ok2]
            g_rows = r0 + loc_ok

            b_n = int(loc_ok.size)
            deltas = np.empty((b_n, w, 5), dtype=np.float64)
            deltas[:, :, 0] = inv_w

            inv_r = 1.0 / (sig_dec[g_rows] * sqrt_w)
            inv_q = 1.0 / (tq24_dec[g_rows] * q_scale)
            inv_c = 1.0 / (cnt24_dec[g_rows] * c_scale)

            np.clip(ret_z[b_ok] * inv_r[:, None], -clip_inc, clip_inc, out=deltas[:, :, 1])
            np.clip(bq_z[b_ok] * inv_q[:, None], -clip_inc, clip_inc, out=deltas[:, :, 2])
            np.clip(sq_z[b_ok] * inv_q[:, None], -clip_inc, clip_inc, out=deltas[:, :, 3])
            np.clip(cnt_z[b_ok] * inv_c[:, None], -clip_inc, clip_inc, out=deltas[:, :, 4])

            s1, s2, a2 = compute_depth2_signature_batch(deltas)
            x_t1[g_rows, col0 : col0 + per_w_t1] = pack_depth2_signature_features(s1, s2, a2, out_dtype=np.float32)

    # --- Track 2: 5m sampling, W in (30, 60), d=6 -> 84 features ---
    n_t2 = len(TRACK2_PSIG_NAMES)
    x_t2 = np.full((n_dec, n_t2), np.nan, dtype=np.float32)
    per_w_t2 = len(TRACK2_COORDS) * (len(TRACK2_COORDS) + 1)  # 42

    if dec_tot_depth_chg_5m is not None and dec_live_depth_mask is not None:
        d_chg = np.asarray(dec_tot_depth_chg_5m, dtype=np.float64)
        d_live = np.asarray(dec_live_depth_mask, dtype=bool)
        if d_chg.size != n_dec or d_live.size != n_dec:
            raise ValueError("Track 2 depth arrays must align 1-to-1 with dec_open_time_ms")

        # 1D prefix sums for O(1) exact 5-minute block aggregation
        cs_ret = np.concatenate(([0.0], np.cumsum(ret_z, dtype=np.float64)))
        cs_bq = np.concatenate(([0.0], np.cumsum(bq_z, dtype=np.float64)))
        cs_sq = np.concatenate(([0.0], np.cumsum(sq_z, dtype=np.float64)))
        cs_cnt = np.concatenate(([0.0], np.cumsum(cnt_z, dtype=np.float64)))
        cs_ok = np.concatenate(([0], np.cumsum(bar_ok_1m.astype(np.int32))))

        for w_i, w in enumerate(TRACK2_WINDOWS_MIN):
            if w % 5 != 0:
                raise ValueError(f"Track 2 window {w} must be a multiple of 5 minutes")
            m_steps = w // 5
            min_steps = int(math.ceil(0.90 * m_steps))
            col0 = w_i * per_w_t2
            sqrt_w = math.sqrt(float(w))
            inv_m = 1.0 / float(m_steps)
            q_scale = float(w) / 2880.0
            c_scale = float(w) / 1440.0
            blk_starts_off = np.arange(-w, 0, 5, dtype=np.intp)
            ts_back_ms = (np.arange(m_steps - 1, -1, -1, dtype=np.int64)) * 300_000

            for r0 in range(0, n_dec, chunk_size):
                r1 = min(r0 + chunk_size, n_dec)
                idx_c = dec_idx[r0:r1]
                cand = (idx_c >= w + 1) & den_ok_dec[r0:r1] & d_live[r0:r1]
                if not bool(np.any(cand)):
                    continue

                loc = np.flatnonzero(cand)
                g_cand = r0 + loc
                idx_sub = idx_c[loc]
                ts_sub = dec_ts[g_cand]

                a_mat = idx_sub[:, None] + blk_starts_off[None, :]
                e_mat = a_mat + 5
                bar5_cnt = cs_ok[e_mat] - cs_ok[a_mat]

                t_steps = ts_sub[:, None] - ts_back_ms[None, :]
                pos = np.searchsorted(dec_ts, t_steps)
                pos_safe = np.minimum(pos, n_dec - 1)
                d_step_ok = (
                    (pos < n_dec)
                    & (dec_ts[pos_safe] == t_steps)
                    & d_live[pos_safe]
                    & np.isfinite(d_chg[pos_safe])
                )
                step_ok = (bar5_cnt >= 4) & d_step_ok
                row_ok = np.sum(step_ok, axis=1) >= min_steps
                if not bool(np.any(row_ok)):
                    continue

                g_rows = g_cand[row_ok]
                a_ok = a_mat[row_ok]
                e_ok = e_mat[row_ok]
                pos_ok = pos_safe[row_ok]
                st_ok = step_ok[row_ok]

                b_n = int(g_rows.size)
                deltas = np.empty((b_n, m_steps, 6), dtype=np.float64)
                deltas[:, :, 0] = inv_m

                inv_r = 1.0 / (sig_dec[g_rows] * sqrt_w)
                inv_q = 1.0 / (tq24_dec[g_rows] * q_scale)
                inv_c = 1.0 / (cnt24_dec[g_rows] * c_scale)

                r5 = np.where(st_ok, cs_ret[e_ok] - cs_ret[a_ok], 0.0)
                b5 = np.where(st_ok, cs_bq[e_ok] - cs_bq[a_ok], 0.0)
                s5 = np.where(st_ok, cs_sq[e_ok] - cs_sq[a_ok], 0.0)
                c5 = np.where(st_ok, cs_cnt[e_ok] - cs_cnt[a_ok], 0.0)
                dp5 = np.where(st_ok, d_chg[pos_ok], 0.0)

                np.clip(r5 * inv_r[:, None], -clip_inc, clip_inc, out=deltas[:, :, 1])
                np.clip(b5 * inv_q[:, None], -clip_inc, clip_inc, out=deltas[:, :, 2])
                np.clip(s5 * inv_q[:, None], -clip_inc, clip_inc, out=deltas[:, :, 3])
                np.clip(c5 * inv_c[:, None], -clip_inc, clip_inc, out=deltas[:, :, 4])
                np.clip(dp5, -clip_inc, clip_inc, out=deltas[:, :, 5])

                s1, s2, a2 = compute_depth2_signature_batch(deltas)
                x_t2[g_rows, col0 : col0 + per_w_t2] = pack_depth2_signature_features(s1, s2, a2, out_dtype=np.float32)

    elapsed = round(time.perf_counter() - t0, 2)
    if verbose:
        v1 = int(np.count_nonzero(np.isfinite(x_t1[:, 0])))
        v2 = int(np.count_nonzero(np.isfinite(x_t2[:, 0])))
        print(
            f"[Step 10B] Path signatures built in {elapsed:.1f}s | "
            f"Track 1: {x_t1.shape} (valid={v1:,}) | Track 2: {x_t2.shape} (valid={v2:,})",
            flush=True,
        )
    return PathSignatureFrame(
        open_time_ms=dec_ts.copy(),
        track1_names=TRACK1_PSIG_NAMES,
        X_track1=x_t1,
        track2_names=TRACK2_PSIG_NAMES,
        X_track2=x_t2,
        build_sec=elapsed,
    )


def _slice_psig_fold_matrices(
    matrix: Phase4ModelMatrix,
    psig_mat: np.ndarray,
    psig_names: tuple[str, ...],
    cfd: Any,
    lbl_to_master: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    tr_m = lbl_to_master[cfd.train_idx]
    te_m = lbl_to_master[cfd.test_idx]
    x_p_tr = psig_mat[tr_m].astype(np.float32, copy=True)
    x_p_te = psig_mat[te_m].astype(np.float32, copy=True)
    if mode == "baseline_plus_path_sig":
        x_b_tr, x_b_te, b_names = matrix.extract_fold_matrices(cfd, lbl_to_master, "baseline", dtype=np.float32)
        x_tr = np.hstack((x_b_tr, x_p_tr))
        x_te = np.hstack((x_b_te, x_p_te))
        return x_tr, x_te, (*b_names, *psig_names)
    if mode == "path_sig_pure":
        return x_p_tr, x_p_te, psig_names
    raise ValueError(f"Unknown path signature mode: {mode}")


# ---------------------------------------------------------------------------
# Head 1: L2 Logistic Regression + Fast Cloglog Survival
# ---------------------------------------------------------------------------


def run_path_sig_logistic_track_mode_horizon(
    matrix: Phase4ModelMatrix,
    psig_mat: np.ndarray,
    psig_names: tuple[str, ...],
    lbl_cols: dict[str, np.ndarray],
    lbl_to_master: np.ndarray,
    horizon_name: str,
    horizon_min: int,
    mode: str,
    folds_spec: tuple[tuple[str, str, str], ...],
    min_train_ms: int | None = None,
    row_mask: np.ndarray | None = None,
    track_label: str = "track1",
    c_grid: tuple[float, ...] = C_GRID,
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run Challenger 2 L2 Logistic + Cloglog Survival head across walk-forward folds."""
    t0 = time.perf_counter()
    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)
    checkpoints = survival_checkpoints(horizon_min)

    oof_ts, oof_fold = [], []
    oof_ev_k, oof_ev_3, oof_cls_k, oof_hu_k, oof_hd_k, oof_fh_k, oof_tf_k = [], [], [], [], [], [], []
    oof_reg, oof_ext = [], []
    oof_pk, oof_p3, oof_pcls, oof_phu, oof_phd, oof_puf, oof_surv = [], [], [], [], [], [], []
    oof_th2x, oof_th5 = [], []
    fold_reports: list[dict[str, Any]] = []
    coef_accum: np.ndarray | None = None
    coef_folds = 0
    feat_names_final: tuple[str, ...] = ()

    for f_i, fold in enumerate(folds, 1):
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue

        tr, te = cfd.train_labels, cfd.test_labels
        X_tr_raw, X_te_raw, feat_names_final = _slice_psig_fold_matrices(
            matrix, psig_mat, psig_names, cfd, lbl_to_master, mode
        )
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

        p_tr_k, p_te_k, coef_ev = _fit_predict_binary_scaled(Xs_tr, tr["event_any_k"], Xs_te, c_reg=c_ev)
        if coef_ev is not None and coef_ev.size == len(feat_names_final):
            abs_c = np.abs(coef_ev.astype(np.float64))
            coef_accum = abs_c if coef_accum is None else (coef_accum + abs_c)
            coef_folds += 1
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
                "n_train": int(cfd.train_idx.size),
                "n_test": int(cfd.test_idx.size),
                "events_k": int(np.count_nonzero(te["event_any_k"])),
                "brier": round(brier_score(te["event_any_k"], p_te_k), 6),
                "log_loss": round(log_loss_binary(te["event_any_k"], p_te_k), 6),
                "ibs": round(f_ibs, 6),
                "fp_up_before_down_brier": f_dir_br,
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
                f"  [psig-logit {track_label} {mode} {horizon_name}] fold {f_i}/{len(folds)} "
                f"c={c_ev} Br={fold_reports[-1]['brier']:.5f} LL={fold_reports[-1]['log_loss']:.5f} "
                f"IBS={f_ibs:.5f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not oof_ts:
        raise ValueError(f"No valid folds produced for psig-logit {track_label} {mode} {horizon_name}")

    top_feats: list[dict[str, Any]] = []
    if coef_accum is not None and coef_folds > 0:
        mean_abs = coef_accum / float(coef_folds)
        order = np.argsort(mean_abs)[::-1][:10]
        top_feats = [
            {"feature": feat_names_final[int(idx)], "mean_abs_coef": round(float(mean_abs[int(idx)]), 4)}
            for idx in order
        ]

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
        model_name=f"challenger_2_logistic_{mode}",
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
        extra_meta={"n_features": len(feat_names_final), "top_abs_coef_features": top_feats},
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
    return summary, oof_tbl


# ---------------------------------------------------------------------------
# Head 2: Regularized LightGBM (exact phase4_v1.0_frozen grid + 19 quantiles)
# ---------------------------------------------------------------------------


def run_path_sig_lgbm_track_mode_horizon(
    matrix: Phase4ModelMatrix,
    psig_mat: np.ndarray,
    psig_names: tuple[str, ...],
    lbl_cols: dict[str, np.ndarray],
    lbl_to_master: np.ndarray,
    horizon_name: str,
    horizon_min: int,
    mode: str,
    folds_spec: tuple[tuple[str, str, str], ...],
    min_train_ms: int | None = None,
    row_mask: np.ndarray | None = None,
    track_label: str = "track1",
    search_grid: tuple[dict[str, Any], ...] = FROZEN_LGBM_GRID,
    n_estimators_max: int = int(_LGBM_FIXED["n_estimators_max"]),
    early_stopping_rounds: int = int(_LGBM_FIXED["early_stopping_rounds"]),
    num_threads: int = 2,
    fold_out_dir: Path | None = None,
    fold_search_dirs: tuple[Path, ...] = (),
    spec_sha256: str = "",
    resume_folds: bool = True,
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run Challenger 2 Regularized LightGBM head with per-fold atomic checkpointing."""
    t0 = time.perf_counter()
    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)
    ds_params = _dataset_params(num_threads)
    search_chain = tuple(dict.fromkeys(([fold_out_dir] if fold_out_dir is not None else []) + list(fold_search_dirs)))

    oof_ts, oof_fold = [], []
    oof_ev_k, oof_ev_3, oof_cls_k, oof_hu_k, oof_hd_k, oof_fh_k, oof_tf_k, oof_exc = [], [], [], [], [], [], [], []
    oof_reg, oof_ext = [], []
    oof_pk, oof_p3, oof_pcls, oof_phu, oof_phd, oof_puf, oof_q = [], [], [], [], [], [], []
    oof_th2x, oof_th5 = [], []
    fold_reports: list[dict[str, Any]] = []
    gain_accum: np.ndarray | None = None
    gain_folds = 0
    feat_names_final: tuple[str, ...] = ()

    for f_i, fold in enumerate(folds, 1):
        ft0 = time.perf_counter()
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue
        tr, te = cfd.train_labels, cfd.test_labels
        X_tr, X_te, feat_names_final = _slice_psig_fold_matrices(
            matrix, psig_mat, psig_names, cfd, lbl_to_master, mode
        )
        loaded = (
            _load_fold_checkpoint(search_chain, fold_out_dir, f_i, fold.fold_id, spec_sha256, cfd.test_idx.size)
            if (resume_folds and search_chain and spec_sha256)
            else None
        )
        if loaded is not None:
            del X_tr, X_te
            f_rep, arr = loaded
            p_te_k, p_te_3, p_cls_te = arr["p_te_k"], arr["p_te_3"], arr["p_cls_te"]
            p_hu_te, p_hd_te, p_uf_te, q_te = arr["p_hu_te"], arr["p_hd_te"], arr["p_uf_te"], arr["q_te"]
            th_2x_arr, th_5_arr = arr["th_2x"], arr["th_5"]
            norm_g = arr["gain_norm"] if arr["gain_norm"].size == len(feat_names_final) else None
            if norm_g is not None:
                gain_accum = norm_g.copy() if gain_accum is None else (gain_accum + norm_g)
                gain_folds += 1
            fold_reports.append(f_rep)
            if verbose:
                print(
                    f"  [psig-lgbm {track_label} {mode} {horizon_name}] fold {f_i}/{len(folds)} RESUMED "
                    f"Br={f_rep['brier']:.5f} LL={f_rep['log_loss']:.5f} CRPS={f_rep['crps_z']:.5f}",
                    flush=True,
                )
        else:
            _sanitize_infs_inplace(X_tr)
            _sanitize_infs_inplace(X_te)
            in_tr_m, in_va_m = purged_inner_val_split(tr["open_time_ms"], horizon_min=horizon_min)
            use_inner = int(np.count_nonzero(in_tr_m)) >= 100 and int(np.count_nonzero(in_va_m)) >= 50

            if use_inner:
                X_itr, X_iva = X_tr[in_tr_m], X_tr[in_va_m]
                dtr_in = lgb.Dataset(X_itr, params=ds_params, free_raw_data=False).construct()
                dva_in = lgb.Dataset(X_iva, reference=dtr_in, params=ds_params, free_raw_data=False).construct()

                cfg, it_ev, p_iva_ev = _tune_binary_event(
                    dtr_in, dva_in, X_iva, tr["event_any_k"][in_tr_m], tr["event_any_k"][in_va_m],
                    search_grid, n_estimators_max, early_stopping_rounds, num_threads,
                )
                th5_val = float(np.quantile(p_iva_ev, 0.95))
                it_3 = _find_binary_best_iter(
                    dtr_in, dva_in, tr["event_any_3pct"][in_tr_m], tr["event_any_3pct"][in_va_m],
                    cfg, n_estimators_max, early_stopping_rounds, num_threads, it_ev,
                )
                it_mc = _find_multiclass_best_iter(
                    dtr_in, dva_in, tr["event_class_k"][in_tr_m], tr["event_class_k"][in_va_m],
                    cfg, n_estimators_max, early_stopping_rounds, num_threads, it_ev,
                )
                it_hu = _find_binary_best_iter(
                    dtr_in, dva_in, tr["hit_up_k"][in_tr_m], tr["hit_up_k"][in_va_m],
                    cfg, n_estimators_max, early_stopping_rounds, num_threads, it_ev,
                )
                it_hd = _find_binary_best_iter(
                    dtr_in, dva_in, tr["hit_down_k"][in_tr_m], tr["hit_down_k"][in_va_m],
                    cfg, n_estimators_max, early_stopping_rounds, num_threads, it_ev,
                )
                z_itr = np.log1p(np.maximum(tr["max_excursion_z"][in_tr_m], 0.0))
                z_iva = np.log1p(np.maximum(tr["max_excursion_z"][in_va_m], 0.0))
                q_iters = _find_quantile_anchor_iters(
                    dtr_in, dva_in, z_itr, z_iva, cfg, n_estimators_max, early_stopping_rounds, num_threads, it_ev
                )
                del dtr_in, dva_in, X_itr, X_iva
            else:
                cfg = dict(search_grid[0])
                it_ev = it_3 = it_mc = it_hu = it_hd = min(100, n_estimators_max)
                q_iters = {0.10: it_ev, 0.50: it_ev, 0.90: it_ev}
                th5_val = float("nan")

            dtr_full = lgb.Dataset(X_tr, params=ds_params, free_raw_data=False).construct()
            p_te_k, gain = _fit_predict_binary_full(
                dtr_full, tr["event_any_k"], X_te, cfg, it_ev, num_threads, return_gain=True
            )
            norm_g = np.zeros(len(feat_names_final), dtype=np.float64)
            if gain is not None and float(np.sum(gain)) > 0.0:
                norm_g = gain / float(np.sum(gain))
                gain_accum = norm_g.copy() if gain_accum is None else (gain_accum + norm_g)
                gain_folds += 1
            p_te_3, _ = _fit_predict_binary_full(dtr_full, tr["event_any_3pct"], X_te, cfg, it_3, num_threads)
            p_cls_te = _fit_predict_multiclass_full(dtr_full, tr["event_class_k"], X_te, cfg, it_mc, num_threads)
            p_hu_te, _ = _fit_predict_binary_full(dtr_full, tr["hit_up_k"], X_te, cfg, it_hu, num_threads)
            p_hd_te, _ = _fit_predict_binary_full(dtr_full, tr["hit_down_k"], X_te, cfg, it_hd, num_threads)
            q_te = _fit_predict_19_quantiles_full(dtr_full, tr["max_excursion_z"], X_te, cfg, q_iters, num_threads)
            del dtr_full

            p_uf_te = _fit_predict_cond_direction(
                X_tr, tr["first_hit_k"], in_tr_m, in_va_m, X_te, n_estimators_max, early_stopping_rounds, num_threads
            )
            del X_tr, X_te
            gc.collect()

            if not np.isfinite(th5_val):
                th5_val = float(np.quantile(p_te_k, 0.95))
            tr_prev = float(np.mean(tr["event_any_k"]))
            th_2x_arr = np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64)
            th_5_arr = np.full(cfd.test_idx.size, th5_val, dtype=np.float64)

            f_crps = crps_from_quantiles(te["max_excursion_z"], q_te, QUANTILE_LEVELS)
            te_dir_m = (te["first_hit_k"] == 1) | (te["first_hit_k"] == -1)
            f_dir_br = (
                round(brier_score((te["first_hit_k"][te_dir_m] == 1).astype(np.float64), p_uf_te[te_dir_m]), 6)
                if int(np.count_nonzero(te_dir_m)) >= 10
                else None
            )
            f_rep = {
                "fold_id": fold.fold_id,
                "k_fold": cfd.k_fold,
                "best_cfg": cfg,
                "iters": {"ev": it_ev, "mc": it_mc, "q50": q_iters[0.50]},
                "n_train": int(cfd.train_idx.size),
                "n_test": int(cfd.test_idx.size),
                "events_k": int(np.count_nonzero(te["event_any_k"])),
                "brier": round(brier_score(te["event_any_k"], p_te_k), 6),
                "log_loss": round(log_loss_binary(te["event_any_k"], p_te_k), 6),
                "brier_3pct": round(brier_score(te["event_any_3pct"], p_te_3), 6),
                "multiclass_log_loss": round(multiclass_log_loss(te["event_class_k"], p_cls_te), 6),
                "fp_up_touch_brier": round(brier_score(te["hit_up_k"], p_hu_te), 6),
                "fp_down_touch_brier": round(brier_score(te["hit_down_k"], p_hd_te), 6),
                "fp_up_before_down_brier": f_dir_br,
                "crps_z": round(f_crps, 6),
                "fold_elapsed_sec": round(time.perf_counter() - ft0, 2),
                "peak_rss_mb": _peak_rss_mb(),
            }
            fold_reports.append(f_rep)

            if fold_out_dir is not None and spec_sha256:
                _save_fold_checkpoint(
                    fold_out_dir, f_i, fold.fold_id, spec_sha256, f_rep,
                    {
                        "p_te_k": p_te_k.astype(np.float32),
                        "p_te_3": p_te_3.astype(np.float32),
                        "p_cls_te": p_cls_te.astype(np.float32),
                        "p_hu_te": p_hu_te.astype(np.float32),
                        "p_hd_te": p_hd_te.astype(np.float32),
                        "p_uf_te": p_uf_te.astype(np.float32),
                        "q_te": q_te.astype(np.float32),
                        "th_2x": th_2x_arr.astype(np.float32),
                        "th_5": th_5_arr.astype(np.float32),
                        "gain_norm": norm_g.astype(np.float64),
                    },
                )
            if verbose:
                print(
                    f"  [psig-lgbm {track_label} {mode} {horizon_name}] fold {f_i}/{len(folds)} "
                    f"d={cfg['max_depth']}/l={cfg['num_leaves']} it={it_ev}/{q_iters[0.50]} "
                    f"Br={f_rep['brier']:.5f} LL={f_rep['log_loss']:.5f} CRPS={f_crps:.5f} "
                    f"({time.perf_counter() - t0:.1f}s, RSS={f_rep['peak_rss_mb']:.0f}MB)",
                    flush=True,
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
        oof_exc.append(te["max_excursion_z"])
        oof_reg.append(te["vol_regime"])
        oof_ext.append(te["vol_extreme"])
        oof_pk.append(p_te_k.astype(np.float64, copy=False))
        oof_p3.append(p_te_3.astype(np.float64, copy=False))
        oof_pcls.append(p_cls_te.astype(np.float64, copy=False))
        oof_phu.append(p_hu_te.astype(np.float64, copy=False))
        oof_phd.append(p_hd_te.astype(np.float64, copy=False))
        oof_puf.append(p_uf_te.astype(np.float64, copy=False))
        oof_q.append(q_te.astype(np.float64, copy=False))
        oof_th2x.append(th_2x_arr.astype(np.float64, copy=False))
        oof_th5.append(th_5_arr.astype(np.float64, copy=False))

    if not oof_ts:
        raise ValueError(f"No valid folds produced for psig-lgbm {track_label} {mode} {horizon_name}")

    top_feats: list[dict[str, Any]] = []
    if gain_accum is not None and gain_folds > 0:
        mean_g = gain_accum / float(gain_folds)
        order = np.argsort(mean_g)[::-1][:10]
        top_feats = [
            {"feature": feat_names_final[int(idx)], "gain_share_pct": round(100.0 * float(mean_g[int(idx)]), 3)}
            for idx in order
        ]

    ts_all = np.concatenate(oof_ts)
    fold_all = np.concatenate(oof_fold).tolist()
    p_k = np.concatenate(oof_pk)
    p_3 = np.concatenate(oof_p3)
    p_cls = np.vstack(oof_pcls)
    p_hu = np.concatenate(oof_phu)
    p_hd = np.concatenate(oof_phd)
    p_uf = np.concatenate(oof_puf)
    q_all = np.vstack(oof_q)

    summary = assemble_horizon_summary(
        model_name=f"challenger_2_lgbm_{mode}",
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
        exc_z=np.concatenate(oof_exc),
        q_preds=q_all,
        extra_meta={"n_features": len(feat_names_final), "top_gain_features": top_feats},
    )

    cols: dict[str, Any] = {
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
    for qi, tau in enumerate(QUANTILE_LEVELS):
        cols[f"q{int(round(tau * 100)):02d}"] = q_all[:, qi].astype(np.float32)
    return summary, pa.table(cols)


# ---------------------------------------------------------------------------
# End-to-end orchestrator & scoreboard formatter
# ---------------------------------------------------------------------------


def run_all_challenger_path_sig(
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
    heads: tuple[str, ...] = ("logistic",),
    modes: tuple[str, ...] = ("path_sig_pure", "baseline_plus_path_sig"),
    c_grid: tuple[float, ...] = C_GRID,
    lgbm_search_grid: tuple[dict[str, Any], ...] = FROZEN_LGBM_GRID,
    n_estimators_max: int = int(_LGBM_FIXED["n_estimators_max"]),
    early_stopping_rounds: int = int(_LGBM_FIXED["early_stopping_rounds"]),
    num_threads: int = 2,
    prepared_bundle_dir: Path | None = None,
    streams_path: Path | None = None,
    checkpoint_in_dirs: tuple[Path, ...] = (),
    out_dir: Path | None = None,
    min_free_gb: float = 5.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Challenger 2 (Truncated Depth-2 Path Signatures) across selected heads/tracks/horizons."""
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
    mg_ts = matrix.mark_grid["open_time_ms"]
    if raw_1m["open_time_ms"].size != mg_ts.size or not bool(np.array_equal(raw_1m["open_time_ms"], mg_ts)):
        pos = np.searchsorted(raw_1m["open_time_ms"], mg_ts)
        if np.any(pos >= raw_1m["open_time_ms"].size) or not bool(np.array_equal(raw_1m["open_time_ms"][pos], mg_ts)):
            raise ValueError("1m streams timestamps do not align with mark_grid timestamps")
        for k in ("buy_quote", "sell_quote", "agg_trade_count"):
            raw_1m[k] = raw_1m[k][pos]

    depth_chg_col = matrix.X[:, matrix.name_to_col["tot_depth_chg_5m"]]
    psig = build_path_signature_features(
        mg_ts,
        matrix.mark_grid["close"],
        raw_1m["buy_quote"],
        raw_1m["sell_quote"],
        raw_1m["agg_trade_count"],
        matrix.open_time_ms,
        dec_tot_depth_chg_5m=depth_chg_col if "track2" in tracks else None,
        dec_live_depth_mask=matrix.track2_live_mask if "track2" in tracks else None,
        verbose=verbose,
    )
    del raw_1m
    gc.collect()

    mod_dir = target_dir / "research" / "phase4" / "models"
    oof_dir = mod_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    fold_cache_root = mod_dir / "psig_lgbm_folds"
    t2_min_ms = _iso_date_to_ms(track2_min_train_iso)
    spec_sha = str(spec["spec_sha256"])

    base_t1 = base_sb.get("track1_trade_flow_12fold", {})
    base_t2 = base_sb.get("track2_live_depth_8fold", {})

    results_by_head: dict[str, dict[str, Any]] = {}
    oof_bytes = 0

    for head in heads:
        t1_res: dict[str, dict[str, Any]] = {m: {} for m in modes}
        t2_res: dict[str, dict[str, Any]] = {m: {} for m in modes}
        t1_gates: dict[str, dict[str, Any]] = {}
        t2_gates: dict[str, dict[str, Any]] = {}

        for h_name in horizons:
            if h_name not in labels_by_h:
                continue
            h_min, lbl_cols = HORIZONS_MIN[h_name], labels_by_h[h_name]
            l2m = matrix.align_to_timestamps(lbl_cols["open_time_ms"])
            live_h = matrix.track2_live_mask[l2m]

            for trk, trk_short, p_mat, p_names, f_spec, min_ms, r_mask, base_ref, res_d, gate_d in (
                ("track1", "t1", psig.X_track1, psig.track1_names, track1_folds, None, None, base_t1, t1_res, t1_gates),
                ("track2", "t2", psig.X_track2, psig.track2_names, track2_folds, t2_min_ms, live_h, base_t2, t2_res, t2_gates),
            ):
                if trk not in tracks:
                    continue
                if trk == "track2" and int(np.count_nonzero(live_h)) < 200:
                    continue
                gate_d[h_name] = {}
                for mode in modes:
                    if verbose:
                        print(f"[Step 10B] {trk} PathSig ({head}) {mode} ({h_name})...", flush=True)
                    try:
                        if head == "logistic":
                            s, oof = run_path_sig_logistic_track_mode_horizon(
                                matrix, p_mat, p_names, lbl_cols, l2m, h_name, h_min, mode, f_spec,
                                min_train_ms=min_ms, row_mask=r_mask, track_label=trk, c_grid=c_grid, verbose=verbose,
                            )
                        elif head == "lgbm":
                            key = f"psig_lgbm_{trk_short}_{mode}_{h_name}"
                            f_out = fold_cache_root / key
                            f_in = tuple(d / key for d in checkpoint_in_dirs if (d / key).exists())
                            s, oof = run_path_sig_lgbm_track_mode_horizon(
                                matrix, p_mat, p_names, lbl_cols, l2m, h_name, h_min, mode, f_spec,
                                min_train_ms=min_ms, row_mask=r_mask, track_label=trk,
                                search_grid=lgbm_search_grid, n_estimators_max=n_estimators_max,
                                early_stopping_rounds=early_stopping_rounds, num_threads=num_threads,
                                fold_out_dir=f_out, fold_search_dirs=f_in, spec_sha256=spec_sha, verbose=verbose,
                            )
                        else:
                            raise ValueError(f"Unsupported head: {head}")
                    except ValueError:
                        continue
                    oof_bytes += write_parquet_atomic(oof, oof_dir / f"path_sig_{head}_{trk_short}_{mode}_{h_name}.parquet")
                    res_d[mode][h_name] = s
                    if h_name in base_ref:
                        cid = f"{mode}_vs_Baseline"
                        gate_d[h_name][cid] = evaluate_pairwise_comparison(s, base_ref[h_name], comparison_id=cid)
            gc.collect()

        results_by_head[head] = {
            "track1_results": t1_res,
            "track1_pairwise_gates": t1_gates,
            "track2_results": t2_res,
            "track2_pairwise_gates": t2_gates,
        }

    scoreboard: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "challenger_2_truncated_depth2_path_signatures",
        "spec_version": spec["spec_version"],
        "spec_sha256": spec_sha,
        "symbol": symbol,
        "truncation_depth": 2,
        "increment_winsorize_clip": INCREMENT_CLIP,
        "track1_feature_count": len(TRACK1_PSIG_NAMES),
        "track2_feature_count": len(TRACK2_PSIG_NAMES),
        "feature_build_sec": psig.build_sec,
        "heads_run": list(heads),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "oof_parquet_total_mb": round(oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(target_dir, min_free_gb=min_free_gb),
        "heads": results_by_head,
    }
    sb_path = mod_dir / "challenger_path_sig_scoreboard.json"
    tmp = sb_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8")
    tmp.replace(sb_path)
    return scoreboard


def format_path_sig_scoreboard(sb: dict[str, Any]) -> str:
    """Format crisp terminal scoreboard for Step 10B Truncated Depth-2 Path Signatures."""
    lines = [
        "=" * 116,
        "PHASE 4 STEP 10B — CHALLENGER 2: TRUNCATED DEPTH-2 PATH SIGNATURES (LEVEL-1, ITERATED INTEGRALS & LEVY AREAS)",
        f"Spec: {sb['spec_version']} ({sb['spec_sha256'][:12]}) | Built in {sb['elapsed_sec']:.1f}s "
        f"(feat={sb['feature_build_sec']:.1f}s) | Peak RSS: {sb['peak_rss_mb']:.0f} MB | "
        f"OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        "=" * 116,
    ]
    for head, h_blob in sb.get("heads", {}).items():
        lines.append(f"\n### PREDICTIVE HEAD: {head.upper()}")
        is_lgbm = head == "lgbm"
        aux_hdr = "CRPS_z" if is_lgbm else "IBS"
        for title, res_k, gate_k in (
            ("  TRACK 1 — 12-FOLD 5D 1m PATH SIGNATURES (W=15m/60m, 60 features)", "track1_results", "track1_pairwise_gates"),
            ("  TRACK 2 — 8-FOLD 6D 5m LIVE-DEPTH PATH SIGNATURES (W=30m/60m, 84 features)", "track2_results", "track2_pairwise_gates"),
        ):
            res, gates = h_blob.get(res_k, {}), h_blob.get(gate_k, {})
            lines += [
                title,
                f"  {'Hor':<4} {'Mode':<23} | {'Brier':>8} | {'LogLoss':>8} | {aux_hdr:>8} | {'ECE':>7} | {'FP Dir%':>7} | {'Warn2x'}",
                "  " + "-" * 104,
            ]
            for h_name in ("5m", "15m", "1h", "4h"):
                for mode in ("path_sig_pure", "baseline_plus_path_sig"):
                    d = res.get(mode, {}).get(h_name)
                    if not d:
                        continue
                    o = d["overall"]
                    ece = d["regimes"]["overall"]["ece"]
                    aux_v = o.get("crps_z") if is_lgbm else o.get("ibs")
                    aux_s = f"{aux_v:8.5f}" if aux_v is not None else "     n/a"
                    acc = f"{o['fp_up_before_down_acc_pct']:6.1f}%" if o.get("fp_up_before_down_acc_pct") is not None else "    n/a"
                    w2 = d["warning_2x_prevalence"]["all_windows"]
                    ws = f"{w2['precision_lift']:.2f}x/{100*(w2['median_lead_frac'] or 0):.0f}%" if w2.get("precision_lift") else "n/a"
                    lines.append(
                        f"  {h_name:<4} {mode:<23} | {o['brier']:8.6f} | {o['log_loss']:8.6f} | {aux_s} | "
                        f"{ece:7.5f} | {acc} | {ws}"
                    )
            lines.append("  -- Gates vs Step 8 Causal Volatility Baseline (Ev: >=+5% Br, >=+3% LL, Cal | Aux: >=+3%) --")
            for h_name in ("5m", "15m", "1h", "4h"):
                for cid, g in gates.get(h_name, {}).items():
                    ep, fp = g["event_prob"], g["first_passage"]
                    aux_g = g["magnitude_crps"] if is_lgbm else g["timing_ibs"]
                    aux_lbl = "dCRPS" if is_lgbm else "dIBS"
                    d_br = 100.0 * (ep["brier_rel_improvement"] or 0.0)
                    d_ll = 100.0 * (ep["log_loss_rel_improvement"] or 0.0)
                    d_ax = 100.0 * (aux_g["rel_improvement"] or 0.0)
                    d_dir = 100.0 * (fp["up_before_down_brier_rel"] or 0.0)
                    lines.append(
                        f"    {h_name:<3} {cid:<31} | dBr={d_br:+6.2f}% ({ep['brier_fold_wins']}) | "
                        f"dLL={d_ll:+6.2f}% ({ep['log_loss_fold_wins']}) Cal={'OK' if ep['calibration_pass'] else 'NO'} "
                        f"[{'PASS' if ep['pass'] else 'FAIL'}] | {aux_lbl}={d_ax:+6.2f}% | FPdir={d_dir:+6.2f}%"
                    )
            # Show top path-signature features on 5m & 1h baseline_plus_path_sig
            for h_show in ("5m", "1h"):
                d_show = res.get("path_sig_pure", {}).get(h_show)
                if not d_show:
                    continue
                tf = d_show.get("top_gain_features") or d_show.get("top_abs_coef_features") or []
                if tf:
                    lbl_k = "gain_share_pct" if "gain_share_pct" in tf[0] else "mean_abs_coef"
                    suf = "%" if lbl_k == "gain_share_pct" else ""
                    s_top = ", ".join(f"{x['feature']}({x[lbl_k]:.2f}{suf})" for x in tf[:5])
                    lines.append(f"  Top pure {h_show}: {s_top}")
    lines.append("=" * 116)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Step 10B: Challenger 2 (Truncated Depth-2 Path Signatures).")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="5m,15m,1h,4h")
    parser.add_argument("--tracks", default="both", choices=("track1", "track2", "both"))
    parser.add_argument("--heads", default="logistic", help="Comma-separated: logistic,lgbm")
    parser.add_argument("--modes", default="path_sig_pure,baseline_plus_path_sig")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--prepared-bundle", type=Path, default=None)
    parser.add_argument("--streams-parquet", type=Path, default=None)
    parser.add_argument("--checkpoint-in", type=Path, action="append", default=[])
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
    heads = tuple(h.strip() for h in args.heads.split(",") if h.strip())
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())

    sb = run_all_challenger_path_sig(
        data_dir=data_dir,
        symbol=args.symbol,
        horizons=horizons,
        tracks=tracks,
        heads=heads,
        modes=modes,
        num_threads=args.threads,
        prepared_bundle_dir=args.prepared_bundle,
        streams_path=args.streams_parquet,
        checkpoint_in_dirs=tuple(args.checkpoint_in),
        out_dir=args.out_dir,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(format_path_sig_scoreboard(sb))
    print(
        f"\nSaved scoreboard -> "
        f"{(args.out_dir or data_dir) / 'research' / 'phase4' / 'models' / 'challenger_path_sig_scoreboard.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())