"""Step 8+ (Phase 4): Strictly causal per-fold k_H label engine, pairwise A/B referee & causal Baseline.

Implements the anti-leakage Step 8 rules shared across Steps 8, 9, 10, and 11:
1. Inside each walk-forward fold ``f``, estimates ``k_{H,fold}`` (95th percentile
   of ``max_excursion_z``) and calm/normal/wild volatility cutoffs (``p33/p67/p90``)
   STRICTLY from that fold's training set, then freezes them before evaluating
   the fold's test quarter.
2. Re-scans 1-minute ``mark_klines_1m`` bars ONLY on positive rows (~5%) to produce
   100% exact 1-minute crossing times (``time_to_up_k_min``, ``time_to_down_k_min``,
   ``time_to_first_k_min``) and honest ``first_hit_k`` (including same-minute ties).
3. Recomputes ``hist_event_rate_7d`` strictly from each fold's ``k_{H,fold}`` so
   zero global ``k_{H,dev}`` information leaks through any feature.
4. Provides ``load_track2_live_depth_mask`` (SOL & BTC live non-frozen depth days),
   ``purged_inner_val_split`` (for leakage-free per-fold hyperparameter tuning),
   and ``evaluate_pairwise_comparison`` (explicit ``A vs Baseline``, ``B1 vs A``,
   ``B2 vs B1``, ``B1/B2 vs Baseline``, and Step 11 ablation gates).
5. Re-runs the Step 6 Volatility-Only Baseline on BOTH Track 1 (12 folds) and
   Track 2 (8 folds, live depth rows) under causal per-fold ``k_{H,fold}``, adding
   First-Passage baseline benchmarks so every Step 9-11 model competes on identical ground.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.causal_folds
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from orb.core.config import get_settings
from orb.research.phase4.coverage_audit import DEV_END_MS, DEV_END_YM, DEV_SOL_START_MS
from orb.research.phase4.evaluation import (
    MIN_BRIER_IMPROVEMENT,
    MIN_CRPS_IMPROVEMENT,
    MIN_FOLD_WIN_RATE,
    MIN_IBS_IMPROVEMENT,
    MIN_LOGLOSS_IMPROVEMENT,
    QUANTILE_GRID,
    WalkForwardFold,
    _iso_date_to_ms,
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
    HORIZONS_MIN,
    TARGET_EVENT_RATE,
    _classify_first_hit,
    load_mark_price_grid,
)
from orb.research.phase4.experiment_spec import (
    INNER_VAL_FRAC,
    TRACK1_FOLDS_SPEC,
    TRACK2_FOLDS_SPEC,
    TRACK2_MIN_TRAIN_ISO,
    save_frozen_experiment_spec,
)
from orb.research.phase4.feature_builder import _extract_book_depth_symbol
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic
from orb.research.phase4.vol_baseline import (
    VOL_BASELINE_FEATURES,
    _fit_predict_magnitude_quantiles,
    build_vol_only_features,
    compute_causal_hist_event_rate,
)

HIST_RATE_COL_IDX = VOL_BASELINE_FEATURES.index("hist_event_rate_7d")


@dataclass(slots=True)
class CausalFoldData:
    """Strictly causal per-fold labels and regime assignments for one walk-forward fold."""

    fold_id: str
    test_start_iso: str
    test_end_iso: str
    k_fold: float
    vol_cutoffs_fold: dict[str, float]
    train_idx: np.ndarray
    test_idx: np.ndarray
    # Per-subset label dictionaries (train & test)
    train_labels: dict[str, np.ndarray]
    test_labels: dict[str, np.ndarray]
    # Causal 7-day rolling event rate under k_fold aligned to train_idx & test_idx
    train_hist_rate_7d: np.ndarray
    test_hist_rate_7d: np.ndarray


def purged_inner_val_split(
    train_open_time_ms: np.ndarray,
    horizon_min: int,
    val_frac: float = INNER_VAL_FRAC,
    embargo_min: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological inner train/val split inside a fold's training set with strict purge+embargo."""
    n = int(train_open_time_ms.size)
    if n < 50:
        raise ValueError("Training set too small for chronological inner validation split")
    val_start_pos = max(1, min(n - 1, int(round(n * (1.0 - float(val_frac))))))
    val_start_ms = int(train_open_time_ms[val_start_pos])
    emb = max(int(horizon_min), 240) if embargo_min is None else int(embargo_min)
    gap_ms = (int(horizon_min) + emb) * 60_000
    inner_tr = train_open_time_ms <= (val_start_ms - gap_ms)
    inner_va = train_open_time_ms >= val_start_ms
    return inner_tr, inner_va


def load_track2_live_depth_mask(
    hist_dir: Path,
    dec_ts: np.ndarray,
    coverage_report_path: Path | None = None,
    end_ms: int = DEV_END_MS,
    end_ym: str = DEV_END_YM,
) -> np.ndarray:
    """Return canonical Track 2 boolean mask (SOL & BTC live non-frozen ``book_depth`` slots)."""
    sol_live = _extract_book_depth_symbol(hist_dir, "SOL", dec_ts, end_ms, end_ym, coverage_report_path)["live"]
    btc_live = _extract_book_depth_symbol(hist_dir, "BTC", dec_ts, end_ms, end_ym, coverage_report_path)["live"]
    return sol_live & btc_live


def _scan_exact_barrier_hits(
    mark_grid: dict[str, np.ndarray],
    open_time_ms: np.ndarray,
    p0: np.ndarray,
    sigma_h: np.ndarray,
    k_val: float,
    horizon_min: int,
    hit_up: np.ndarray,
    hit_down: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scan 1-minute mark price bars ONLY on positive (~5%) rows for exact crossing times."""
    n = int(open_time_ms.size)
    t_up = np.full(n, -1, dtype=np.int16)
    t_dn = np.full(n, -1, dtype=np.int16)

    ev = hit_up | hit_down
    ev_pos = np.flatnonzero(ev)
    if ev_pos.size == 0:
        fh, tf = _classify_first_hit(hit_up, hit_down, t_up, t_dn)
        return t_up, t_dn, fh, tf

    grid_start_ms = int(mark_grid["open_time_ms"][0])
    hi_v = np.lib.stride_tricks.sliding_window_view(mark_grid["high"], horizon_min)
    lo_v = np.lib.stride_tricks.sliding_window_view(mark_grid["low"], horizon_min)

    slot_idx = ((open_time_ms[ev_pos] - grid_start_ms) // 60_000).astype(np.intp)
    p0_e = p0[ev_pos]
    th_e = float(k_val) * sigma_h[ev_pos]
    hu_e = hit_up[ev_pos]
    hd_e = hit_down[ev_pos]

    chunk = 10_000
    for s in range(0, ev_pos.size, chunk):
        e = min(s + chunk, ev_pos.size)
        g_idx = slot_idx[s:e]
        p_c = p0_e[s:e, None]
        th_c = th_e[s:e, None]
        hi_w = hi_v[g_idx]
        lo_w = lo_v[g_idx]

        # Guard 1-ULP rounding on exact boundary hits by falling back to argmax/argmin
        up_m = hi_w >= p_c * (1.0 + th_c)
        up_any = up_m.any(axis=1)
        tu_raw = np.where(up_any, np.argmax(up_m, axis=1) + 1, np.argmax(hi_w, axis=1) + 1)
        t_up[ev_pos[s:e]] = np.where(hu_e[s:e], tu_raw, -1).astype(np.int16)

        dn_m = lo_w <= p_c * (1.0 - th_c)
        dn_any = dn_m.any(axis=1)
        td_raw = np.where(dn_any, np.argmax(dn_m, axis=1) + 1, np.argmin(lo_w, axis=1) + 1)
        t_dn[ev_pos[s:e]] = np.where(hd_e[s:e], td_raw, -1).astype(np.int16)

    first_hit, t_first = _classify_first_hit(hit_up, hit_down, t_up, t_dn)
    return t_up, t_dn, first_hit, t_first


def compute_causal_fold_labels(
    mark_grid: dict[str, np.ndarray],
    label_cols: dict[str, np.ndarray],
    fold: WalkForwardFold,
    horizon_min: int,
    min_train_ms: int | None = None,
    row_mask: np.ndarray | None = None,
    target_event_rate: float = TARGET_EVENT_RATE,
) -> CausalFoldData | None:
    """Compute strictly causal per-fold ``k_fold``, regime cutoffs, and exact crossing labels."""
    ts = label_cols["open_time_ms"]
    tr_m, te_m = fold_masks(ts, fold, min_train_ms=min_train_ms)
    if row_mask is not None:
        rm = np.asarray(row_mask, dtype=bool)
        tr_m = tr_m & rm
        te_m = te_m & rm

    tr_idx = np.flatnonzero(tr_m)
    te_idx = np.flatnonzero(te_m)
    if tr_idx.size < 100 or te_idx.size == 0:
        return None

    # Strictly causal estimation from train_idx ONLY
    exc_z_all = label_cols["max_excursion_z"]
    sig_all = label_cols["sigma_1m_24h"]
    k_fold = round(float(np.quantile(exc_z_all[tr_idx], 1.0 - float(target_event_rate))), 6)
    vol_cutoffs = {
        "p33": round(float(np.quantile(sig_all[tr_idx], 1.0 / 3.0)), 8),
        "p67": round(float(np.quantile(sig_all[tr_idx], 2.0 / 3.0)), 8),
        "p90": round(float(np.quantile(sig_all[tr_idx], 0.90)), 8),
    }

    def _build_subset(idx: np.ndarray) -> dict[str, np.ndarray]:
        mu_z = label_cols["max_up_z"][idx]
        md_z = label_cols["max_down_z"][idx]
        sig_s = sig_all[idx]
        hit_up = mu_z >= k_fold
        hit_dn = md_z >= k_fold
        ev_any = hit_up | hit_dn
        ev_cls = np.where(hit_up & hit_dn, 3, np.where(hit_up, 1, np.where(hit_dn, 2, 0))).astype(np.int8)
        t_up, t_dn, fh, tf = _scan_exact_barrier_hits(
            mark_grid,
            ts[idx],
            label_cols["p0"][idx],
            label_cols["sigma_h"][idx],
            k_fold,
            horizon_min,
            hit_up,
            hit_dn,
        )
        reg = np.where(
            sig_s < vol_cutoffs["p33"], 0, np.where(sig_s < vol_cutoffs["p67"], 1, 2)
        ).astype(np.int8)
        ext = sig_s >= vol_cutoffs["p90"]
        return {
            "open_time_ms": ts[idx],
            "p0": label_cols["p0"][idx],
            "sigma_1m_24h": sig_s,
            "sigma_h": label_cols["sigma_h"][idx],
            "max_excursion_z": exc_z_all[idx],
            "vol_regime": reg,
            "vol_extreme": ext,
            "hit_up_k": hit_up,
            "hit_down_k": hit_dn,
            "event_any_k": ev_any,
            "event_class_k": ev_cls,
            "first_hit_k": fh,
            "time_to_up_k_min": t_up,
            "time_to_down_k_min": t_dn,
            "time_to_first_k_min": tf,
            "event_any_3pct": label_cols["event_any_3pct"][idx],
        }

    # Recompute causal trailing 7d event rate under k_fold across full timeline <= fold.test_end_ms
    # (compute_causal_hist_event_rate strictly reads only completed windows t_prev <= t0 - H)
    ev_global_kfold = exc_z_all >= k_fold
    hist_rate_all = compute_causal_hist_event_rate(ts, ev_global_kfold, horizon_min=horizon_min, lookback_days=7)

    return CausalFoldData(
        fold_id=fold.fold_id,
        test_start_iso=fold.test_start_iso,
        test_end_iso=fold.test_end_iso,
        k_fold=k_fold,
        vol_cutoffs_fold=vol_cutoffs,
        train_idx=tr_idx,
        test_idx=te_idx,
        train_labels=_build_subset(tr_idx),
        test_labels=_build_subset(te_idx),
        train_hist_rate_7d=hist_rate_all[tr_idx],
        test_hist_rate_7d=hist_rate_all[te_idx],
    )


def evaluate_pairwise_comparison(
    cand_summary: dict[str, Any],
    ref_summary: dict[str, Any],
    comparison_id: str = "cand_vs_ref",
) -> dict[str, Any]:
    """Evaluate explicit pairwise A/B acceptance gates on identical folds & timestamps."""
    c_folds = cand_summary.get("folds", [])
    r_folds = ref_summary.get("folds", [])
    if not c_folds or len(c_folds) != len(r_folds):
        raise ValueError(f"{comparison_id}: candidate and reference fold lists must match in length")
    for cf, rf in zip(c_folds, r_folds, strict=True):
        if cf["fold_id"] != rf["fold_id"] or cf["n_test"] != rf["n_test"]:
            raise ValueError(
                f"{comparison_id}: fold mismatch ({cf['fold_id']}/{cf['n_test']} vs {rf['fold_id']}/{rf['n_test']})"
            )

    n_f = len(c_folds)
    co, ro = cand_summary["overall"], ref_summary["overall"]

    def _rel(ref_v: float | None, cand_v: float | None) -> float | None:
        if ref_v is None or cand_v is None or ref_v <= 1e-12:
            return None
        return (ref_v - cand_v) / ref_v

    brier_rel = _rel(ro.get("brier"), co.get("brier"))
    ll_rel = _rel(ro.get("log_loss"), co.get("log_loss"))
    brier_wins = sum(1 for cf, rf in zip(c_folds, r_folds) if cf["brier"] < rf["brier"])
    ll_wins = sum(1 for cf, rf in zip(c_folds, r_folds) if cf["log_loss"] < rf["log_loss"])
    ev_win_rate = min(brier_wins, ll_wins) / n_f

    reg = cand_summary.get("regimes", {})
    cal_checks = {
        "count_overall": reg.get("overall", {}).get("count_within_25pct"),
        "count_calm": reg.get("calm", {}).get("count_within_25pct"),
        "count_wild": reg.get("wild", {}).get("count_within_25pct"),
        "ece_calm": reg.get("calm", {}).get("ece_pass"),
        "ece_wild": reg.get("wild", {}).get("ece_pass"),
    }
    cal_pass = all(v is True for v in cal_checks.values())
    warn_pass = bool(cand_summary.get("warning_2x_prevalence", {}).get("all_windows", {}).get("passes_warning_gate", False))

    ev_pass = (
        brier_rel is not None
        and ll_rel is not None
        and brier_rel >= MIN_BRIER_IMPROVEMENT
        and ll_rel >= MIN_LOGLOSS_IMPROVEMENT
        and ev_win_rate >= MIN_FOLD_WIN_RATE
        and cal_pass
    )

    crps_rel = _rel(ro.get("crps_z"), co.get("crps_z"))
    crps_wins = (
        sum(1 for cf, rf in zip(c_folds, r_folds) if cf.get("crps_z") is not None and rf.get("crps_z") is not None and cf["crps_z"] < rf["crps_z"])
        if crps_rel is not None
        else None
    )
    crps_pass = (
        bool(crps_rel >= MIN_CRPS_IMPROVEMENT and (crps_wins / n_f) >= MIN_FOLD_WIN_RATE)
        if (crps_rel is not None and crps_wins is not None)
        else None
    )

    ibs_rel = _rel(ro.get("ibs"), co.get("ibs"))
    ibs_wins = (
        sum(1 for cf, rf in zip(c_folds, r_folds) if cf.get("ibs") is not None and rf.get("ibs") is not None and cf["ibs"] < rf["ibs"])
        if ibs_rel is not None
        else None
    )
    ibs_pass = (
        bool(ibs_rel >= MIN_IBS_IMPROVEMENT and (ibs_wins / n_f) >= MIN_FOLD_WIN_RATE)
        if (ibs_rel is not None and ibs_wins is not None)
        else None
    )

    fp_up_rel = _rel(ro.get("fp_up_touch_brier"), co.get("fp_up_touch_brier"))
    fp_dn_rel = _rel(ro.get("fp_down_touch_brier"), co.get("fp_down_touch_brier"))
    fp_dir_rel = _rel(ro.get("fp_up_before_down_brier"), co.get("fp_up_before_down_brier"))

    return {
        "comparison": comparison_id,
        "n_folds": n_f,
        "n_oof_windows": cand_summary.get("n_oof_windows"),
        "event_prob": {
            "brier_rel_improvement": round(brier_rel, 5) if brier_rel is not None else None,
            "log_loss_rel_improvement": round(ll_rel, 5) if ll_rel is not None else None,
            "brier_fold_wins": f"{brier_wins}/{n_f}",
            "log_loss_fold_wins": f"{ll_wins}/{n_f}",
            "fold_win_rate": round(ev_win_rate, 4),
            "calibration_checks": cal_checks,
            "calibration_pass": cal_pass,
            "pass": bool(ev_pass),
        },
        "warning_usefulness": {"pass": warn_pass},
        "magnitude_crps": {
            "rel_improvement": round(crps_rel, 5) if crps_rel is not None else None,
            "fold_wins": f"{crps_wins}/{n_f}" if crps_wins is not None else None,
            "pass": crps_pass,
        },
        "timing_ibs": {
            "rel_improvement": round(ibs_rel, 5) if ibs_rel is not None else None,
            "fold_wins": f"{ibs_wins}/{n_f}" if ibs_wins is not None else None,
            "pass": ibs_pass,
        },
        "first_passage": {
            "up_touch_brier_rel": round(fp_up_rel, 5) if fp_up_rel is not None else None,
            "down_touch_brier_rel": round(fp_dn_rel, 5) if fp_dn_rel is not None else None,
            "up_before_down_brier_rel": round(fp_dir_rel, 5) if fp_dir_rel is not None else None,
        },
    }


def _make_fast_logit(c_reg: float = 0.5, max_iter: int = 300, tol: float = 1e-3) -> LogisticRegression:
    """Create LogisticRegression compatible with sklearn <1.10 and >=1.10 (zero warnings)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / float(c_reg), max_iter=max_iter, tol=tol)
    return LogisticRegression(C=c_reg, max_iter=max_iter, tol=tol)


def _fit_bin_logit(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, c_reg: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    y_i = y_tr.astype(np.int32)
    if np.unique(y_i).size < 2:
        c = float(np.mean(y_i))
        return np.full(X_tr.shape[0], c), np.full(X_te.shape[0], c)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", _make_fast_logit(c_reg=c_reg))])
    pipe.fit(X_tr, y_i)
    return pipe.predict_proba(X_tr)[:, 1], pipe.predict_proba(X_te)[:, 1]


def _fit_multi_logit(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_classes: int = 4, c_reg: float = 0.5) -> np.ndarray:
    y_i = y_tr.astype(np.int32)
    present = np.unique(y_i)
    probs = np.zeros((X_te.shape[0], n_classes), dtype=np.float64)
    if present.size < 2:
        probs[:, int(present[0])] = 1.0
        return probs
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", _make_fast_logit(c_reg=c_reg))])
    pipe.fit(X_tr, y_i)
    raw = pipe.predict_proba(X_te)
    for ci, cls_id in enumerate(pipe.named_steps["clf"].classes_):
        probs[:, int(cls_id)] = raw[:, ci]
    return probs


def _fit_surv_baseline(
    X_tr: np.ndarray,
    ev_tr: np.ndarray,
    tf_tr: np.ndarray,
    X_te: np.ndarray,
    checkpoints: tuple[int, ...],
) -> np.ndarray:
    surv = np.empty((X_te.shape[0], len(checkpoints)), dtype=np.float64)
    for j, t_val in enumerate(checkpoints):
        y_s = (~ev_tr) | (tf_tr > t_val)
        _, p_s = _fit_bin_logit(X_tr, y_s, X_te)
        surv[:, j] = p_s
    return np.minimum.accumulate(np.clip(surv, 0.0, 1.0), axis=1)


def run_causal_vol_baseline_horizon(
    mark_grid: dict[str, np.ndarray],
    label_table: pa.Table,
    horizon_name: str,
    horizon_min: int,
    folds_spec: tuple[tuple[str, str, str], ...],
    min_train_ms: int | None = None,
    row_mask: np.ndarray | None = None,
    track_label: str = "track1",
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run the 24-feature Volatility-Only Baseline under strictly causal per-fold ``k_{H,fold}``."""
    t0 = time.perf_counter()
    X_base = build_vol_only_features(mark_grid, label_table, horizon_min=horizon_min)

    needed = (
        "open_time_ms", "p0", "sigma_1m_24h", "sigma_h",
        "max_up_z", "max_down_z", "max_excursion_z", "event_any_3pct",
    )
    lbl_cols = {c: label_table[c].to_numpy(zero_copy_only=False) for c in needed}

    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)
    checkpoints = survival_checkpoints(horizon_min)

    oof_ts, oof_fold, oof_k = [], [], []
    oof_ev_k, oof_ev_3, oof_cls_k, oof_hu_k, oof_hd_k, oof_fh_k, oof_tf_k = [], [], [], [], [], [], []
    oof_exc_z, oof_reg, oof_ext = [], [], []
    oof_pk, oof_p3, oof_pcls, oof_phu, oof_phd, oof_puf = [], [], [], [], [], []
    oof_q_all, oof_surv_all = [], []
    oof_th2x, oof_th5 = [], []
    fold_reports: list[dict[str, Any]] = []

    for f_i, fold in enumerate(folds, 1):
        cfd = compute_causal_fold_labels(
            mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue

        X_tr = X_base[cfd.train_idx].copy()
        X_te = X_base[cfd.test_idx].copy()
        # Replace hist_event_rate_7d strictly with this fold's causal k_fold rate!
        X_tr[:, HIST_RATE_COL_IDX] = cfd.train_hist_rate_7d
        X_te[:, HIST_RATE_COL_IDX] = cfd.test_hist_rate_7d

        tr, te = cfd.train_labels, cfd.test_labels

        # 1. Event probability (causal k_fold + fixed 3%)
        p_tr_k, p_te_k = _fit_bin_logit(X_tr, tr["event_any_k"], X_te)
        _, p_te_3 = _fit_bin_logit(X_tr, tr["event_any_3pct"], X_te)
        tr_prev = float(np.mean(tr["event_any_k"]))
        oof_th2x.append(np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64))
        oof_th5.append(np.full(cfd.test_idx.size, float(np.quantile(p_tr_k, 0.95)), dtype=np.float64))

        # 2. 4-class direction
        p_cls_te = _fit_multi_logit(X_tr, tr["event_class_k"], X_te, n_classes=4)

        # 3. First-Passage baseline touches & conditional up-before-down
        _, p_hu_te = _fit_bin_logit(X_tr, tr["hit_up_k"], X_te)
        _, p_hd_te = _fit_bin_logit(X_tr, tr["hit_down_k"], X_te)
        tr_dir_m = (tr["first_hit_k"] == 1) | (tr["first_hit_k"] == -1)
        if int(np.count_nonzero(tr_dir_m)) >= 30:
            _, p_uf_te = _fit_bin_logit(X_tr[tr_dir_m], tr["first_hit_k"][tr_dir_m] == 1, X_te)
        else:
            p_uf_te = np.full(cfd.test_idx.size, 0.5, dtype=np.float64)

        # 4. Magnitude CRPS (19 quantiles) & Survival IBS
        q_te = _fit_predict_magnitude_quantiles(X_tr, tr["max_excursion_z"], X_te)
        f_crps = crps_from_quantiles(te["max_excursion_z"], q_te)
        surv_te = _fit_surv_baseline(X_tr, tr["event_any_k"], tr["time_to_first_k_min"], X_te, checkpoints)
        f_ibs = integrated_brier_score(te["event_any_k"], te["time_to_first_k_min"], surv_te, checkpoints)

        te_dir_m = (te["first_hit_k"] == 1) | (te["first_hit_k"] == -1)
        f_fp_dir_brier = (
            round(brier_score((te["first_hit_k"][te_dir_m] == 1).astype(np.float64), p_uf_te[te_dir_m]), 6)
            if int(np.count_nonzero(te_dir_m)) >= 10
            else None
        )

        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "test_start": fold.test_start_iso,
                "test_end": fold.test_end_iso,
                "k_fold": cfd.k_fold,
                "n_train": int(cfd.train_idx.size),
                "n_test": int(cfd.test_idx.size),
                "events_k": int(np.count_nonzero(te["event_any_k"])),
                "brier": round(brier_score(te["event_any_k"], p_te_k), 6),
                "log_loss": round(log_loss_binary(te["event_any_k"], p_te_k), 6),
                "brier_3pct": round(brier_score(te["event_any_3pct"], p_te_3), 6),
                "multiclass_log_loss": round(multiclass_log_loss(te["event_class_k"], p_cls_te), 6),
                "fp_up_touch_brier": round(brier_score(te["hit_up_k"], p_hu_te), 6),
                "fp_down_touch_brier": round(brier_score(te["hit_down_k"], p_hd_te), 6),
                "fp_up_before_down_brier": f_fp_dir_brier,
                "crps_z": round(f_crps, 6),
                "ibs": round(f_ibs, 6),
            }
        )

        oof_ts.append(te["open_time_ms"])
        oof_fold.append(np.full(cfd.test_idx.size, fold.fold_id, dtype=object))
        oof_k.append(np.full(cfd.test_idx.size, cfd.k_fold, dtype=np.float32))
        oof_ev_k.append(te["event_any_k"])
        oof_ev_3.append(te["event_any_3pct"])
        oof_cls_k.append(te["event_class_k"])
        oof_hu_k.append(te["hit_up_k"])
        oof_hd_k.append(te["hit_down_k"])
        oof_fh_k.append(te["first_hit_k"])
        oof_tf_k.append(te["time_to_first_k_min"])
        oof_exc_z.append(te["max_excursion_z"])
        oof_reg.append(te["vol_regime"])
        oof_ext.append(te["vol_extreme"])
        oof_pk.append(p_te_k)
        oof_p3.append(p_te_3)
        oof_pcls.append(p_cls_te)
        oof_phu.append(p_hu_te)
        oof_phd.append(p_hd_te)
        oof_puf.append(p_uf_te)
        oof_q_all.append(q_te)
        oof_surv_all.append(surv_te)

        if verbose and (f_i % 4 == 0 or f_i == len(folds)):
            print(
                f"  [{track_label} {horizon_name}] fold {f_i}/{len(folds)} ({fold.fold_id}) "
                f"k={cfd.k_fold:.4f} Brier={fold_reports[-1]['brier']:.5f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not oof_ts:
        raise ValueError(f"No valid walk-forward folds produced for {track_label} {horizon_name}")

    ts_a = np.concatenate(oof_ts)
    y_k = np.concatenate(oof_ev_k)
    y_3 = np.concatenate(oof_ev_3)
    y_cls = np.concatenate(oof_cls_k)
    y_hu = np.concatenate(oof_hu_k)
    y_hd = np.concatenate(oof_hd_k)
    y_fh = np.concatenate(oof_fh_k)
    tf_a = np.concatenate(oof_tf_k)
    exc_a = np.concatenate(oof_exc_z)
    reg_a = np.concatenate(oof_reg)
    ext_a = np.concatenate(oof_ext)
    p_k = np.concatenate(oof_pk)
    p_3 = np.concatenate(oof_p3)
    p_cls = np.vstack(oof_pcls)
    p_hu = np.concatenate(oof_phu)
    p_hd = np.concatenate(oof_phd)
    p_uf = np.concatenate(oof_puf)
    q_all = np.vstack(oof_q_all)
    surv_all = np.vstack(oof_surv_all)

    clim = float(np.mean(y_k))
    c_br = brier_score(y_k, np.full_like(p_k, clim))
    c_ll = log_loss_binary(y_k, np.full_like(p_k, clim))
    o_br = brier_score(y_k, p_k)
    o_ll = log_loss_binary(y_k, p_k)

    dir_m = (y_fh == 1) | (y_fh == -1)
    if int(np.count_nonzero(dir_m)) >= 20:
        y_up_d = (y_fh[dir_m] == 1).astype(np.float64)
        fp_dir_br = round(brier_score(y_up_d, p_uf[dir_m]), 6)
        fp_dir_acc = round(100.0 * float(np.mean((p_uf[dir_m] >= 0.5) == (y_up_d > 0.5))), 2)
    else:
        fp_dir_br = fp_dir_acc = None

    summary: dict[str, Any] = {
        "track": track_label,
        "horizon": horizon_name,
        "horizon_min": horizon_min,
        "causal_per_fold_k": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_folds": len(fold_reports),
        "n_oof_windows": int(ts_a.size),
        "k_fold_range": [
            min(f["k_fold"] for f in fold_reports),
            max(f["k_fold"] for f in fold_reports),
        ],
        "overall": {
            "event_rate_pct": round(100.0 * clim, 3),
            "brier": round(o_br, 6),
            "log_loss": round(o_ll, 6),
            "brier_skill_vs_const_pct": round(100.0 * (c_br - o_br) / max(c_br, 1e-12), 2),
            "log_loss_skill_vs_const_pct": round(100.0 * (c_ll - o_ll) / max(c_ll, 1e-12), 2),
            "brier_3pct": round(brier_score(y_3, p_3), 6),
            "multiclass_log_loss": round(multiclass_log_loss(y_cls, p_cls), 6),
            "multiclass_brier": round(multiclass_brier(y_cls, p_cls), 6),
            "fp_up_touch_brier": round(brier_score(y_hu, p_hu), 6),
            "fp_down_touch_brier": round(brier_score(y_hd, p_hd), 6),
            "fp_up_before_down_brier": fp_dir_br,
            "fp_up_before_down_acc_pct": fp_dir_acc,
            "crps_z": round(crps_from_quantiles(exc_a, q_all), 6),
            "ibs": round(integrated_brier_score(y_k, tf_a, surv_all, checkpoints), 6),
        },
        "regimes": regime_calibration_report(y_k, p_k, reg_a, ext_a),
        "warning_2x_prevalence": warning_usefulness_metrics(
            y_k, p_k, tf_a, horizon_min, np.concatenate(oof_th2x)
        ),
        "warning_top5pct_budget": warning_usefulness_metrics(
            y_k, p_k, tf_a, horizon_min, np.concatenate(oof_th5)
        ),
        "folds": fold_reports,
    }

    oof_table = pa.table(
        {
            "open_time_ms": ts_a,
            "fold_id": np.concatenate(oof_fold).tolist(),
            "k_fold": np.concatenate(oof_k),
            "event_any_k": y_k,
            "first_hit_k": y_fh,
            "p_event_k": p_k.astype(np.float32),
            "p_event_3pct": p_3.astype(np.float32),
            "p_cls_none": p_cls[:, 0].astype(np.float32),
            "p_cls_up": p_cls[:, 1].astype(np.float32),
            "p_cls_down": p_cls[:, 2].astype(np.float32),
            "p_cls_both": p_cls[:, 3].astype(np.float32),
            "p_hit_up_k": p_hu.astype(np.float32),
            "p_hit_down_k": p_hd.astype(np.float32),
            "p_up_before_down": p_uf.astype(np.float32),
            "q50_exc_z": q_all[:, QUANTILE_GRID.index(0.50)].astype(np.float32),
            "q90_exc_z": q_all[:, QUANTILE_GRID.index(0.90)].astype(np.float32),
            "surv_end": surv_all[:, -1].astype(np.float32),
        }
    )
    return summary, oof_table


def run_step8_freeze_and_causal_baseline(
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
    min_free_gb: float = 20.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Freeze ``frozen_experiment_spec.json`` and build causal Track 1 & Track 2 Baselines."""
    t0 = time.perf_counter()
    check_disk_headroom(data_dir, min_free_gb=min_free_gb)
    hist_dir = data_dir / "historical" / "binance"
    p4_dir = data_dir / "research" / "phase4"
    label_dir = p4_dir / "labels"
    base_dir = p4_dir / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)
    cov_path = p4_dir / "coverage_report.json"

    spec = save_frozen_experiment_spec(p4_dir / "frozen_experiment_spec.json")
    if verbose:
        print(f"[Step 8] Froze experiment spec -> sha256={spec['spec_sha256'][:16]}...", flush=True)

    mark_grid = load_mark_price_grid(
        hist_dir, symbol=symbol, start_ms=start_ms, end_ms=end_ms, start_ym=start_ym, end_ym=end_ym
    )
    t2_min_ms = _iso_date_to_ms(track2_min_train_iso)

    t1_results: dict[str, Any] = {}
    t2_results: dict[str, Any] = {}
    oof_bytes = 0

    live_mask_cache: tuple[np.ndarray, np.ndarray] | None = None

    for h_name in horizons:
        h_min = HORIZONS_MIN[h_name]
        lbl_tbl = pq.read_table(label_dir / f"{symbol.lower()}_labels_{h_name}.parquet")
        ts_h = lbl_tbl["open_time_ms"].to_numpy(zero_copy_only=False)

        if verbose:
            print(f"[Step 8] Running Track 1 (12-fold causal k_H) Baseline for {h_name}...", flush=True)
        s1, oof1 = run_causal_vol_baseline_horizon(
            mark_grid, lbl_tbl, h_name, h_min, track1_folds, track_label="track1", verbose=verbose
        )
        oof_bytes += write_parquet_atomic(oof1, base_dir / f"causal_vol_baseline_t1_{h_name}.parquet")
        t1_results[h_name] = s1

        if live_mask_cache is None:
            lm = load_track2_live_depth_mask(
                hist_dir, ts_h, cov_path if cov_path.exists() else None, end_ms=end_ms, end_ym=end_ym
            )
            live_mask_cache = (ts_h, lm)
            live_h = lm
        else:
            ref_ts, ref_lm = live_mask_cache
            pos = np.searchsorted(ref_ts, ts_h)
            valid_p = (pos < ref_ts.size) & (ref_ts[np.minimum(pos, ref_ts.size - 1)] == ts_h)
            live_h = np.zeros(ts_h.size, dtype=bool)
            live_h[valid_p] = ref_lm[pos[valid_p]]

        if int(np.count_nonzero(live_h)) >= 200:
            if verbose:
                print(f"[Step 8] Running Track 2 (8-fold live-depth causal k_H) Baseline for {h_name}...", flush=True)
            try:
                s2, oof2 = run_causal_vol_baseline_horizon(
                    mark_grid, lbl_tbl, h_name, h_min, track2_folds,
                    min_train_ms=t2_min_ms, row_mask=live_h, track_label="track2", verbose=verbose,
                )
                oof_bytes += write_parquet_atomic(oof2, base_dir / f"causal_vol_baseline_t2_{h_name}.parquet")
                t2_results[h_name] = s2
            except ValueError:
                pass

    scoreboard = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spec_version": spec["spec_version"],
        "spec_sha256": spec["spec_sha256"],
        "symbol": symbol,
        "causal_per_fold_k": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "oof_parquet_total_mb": round(oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(data_dir, min_free_gb=min_free_gb),
        "track1_trade_flow_12fold": t1_results,
        "track2_live_depth_8fold": t2_results,
    }
    (base_dir / "causal_vol_baseline_scoreboard.json").write_text(
        json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8"
    )
    return scoreboard


def format_step8_scoreboard(sb: dict[str, Any]) -> str:
    """Format the Step 8 frozen spec confirmation and causal per-fold Baseline scoreboard."""
    lines = [
        "=" * 104,
        "PHASE 4 STEP 8 — FROZEN EXPERIMENT SPEC & CAUSAL PER-FOLD VOLATILITY-ONLY BASELINE",
        f"Spec: {sb['spec_version']} (sha256={sb['spec_sha256'][:16]}) | Built in {sb['elapsed_sec']:.1f}s | "
        f"OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        "=" * 104,
    ]
    for title, key in (
        ("1. TRACK 1 — 12-FOLD CAUSAL k_H BASELINE (2022 Q3 -> 2025 Q2, FULL HISTORY)", "track1_trade_flow_12fold"),
        ("2. TRACK 2 — 8-FOLD LIVE-DEPTH CAUSAL k_H BASELINE (2023 Q3 -> 2025 Q2, LIVE BOOK_DEPTH ONLY)", "track2_live_depth_8fold"),
    ):
        block = sb.get(key, {})
        if not block:
            continue
        lines += [
            f"\n{title}",
            f"  {'Hor':<4} | {'k_fold rng':<13} | {'Ev%':>5} | {'Brier':>8} | {'LogLoss':>8} | {'ECE':>7} | "
            f"{'CRPS_z':>7} | {'IBS':>7} | {'FP UpBr':>7} | {'FP DnBr':>7} | {'FP Dir%':>7}",
            "  " + "-" * 102,
        ]
        for h_name in ("5m", "15m", "1h", "4h"):
            if h_name not in block:
                continue
            h = block[h_name]
            o = h["overall"]
            kr = f"{h['k_fold_range'][0]:.2f}..{h['k_fold_range'][1]:.2f}"
            ece = h["regimes"]["overall"]["ece"]
            dir_s = f"{o['fp_up_before_down_acc_pct']:6.1f}%" if o["fp_up_before_down_acc_pct"] is not None else "    n/a"
            lines.append(
                f"  {h_name:<4} | {kr:<13} | {o['event_rate_pct']:4.2f}% | {o['brier']:8.6f} | "
                f"{o['log_loss']:8.6f} | {ece:7.5f} | {o['crps_z']:7.5f} | {o['ibs']:7.5f} | "
                f"{o['fp_up_touch_brier']:7.5f} | {o['fp_down_touch_brier']:7.5f} | {dir_s}"
            )
    lines.append("=" * 104)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 8: Freeze spec & run causal per-fold Baseline.")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args(argv)

    sb = run_step8_freeze_and_causal_baseline(
        data_dir=settings.orb_data_dir,
        symbol=args.symbol,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(format_step8_scoreboard(sb))
    print(f"\nFrozen spec -> {settings.orb_data_dir / 'research' / 'phase4' / 'frozen_experiment_spec.json'}")
    print(f"Scoreboard  -> {settings.orb_data_dir / 'research' / 'phase4' / 'baseline' / 'causal_vol_baseline_scoreboard.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())