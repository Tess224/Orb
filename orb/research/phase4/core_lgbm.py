"""Step 9B (Phase 4 — Core Model 2): Regularized LightGBM (Events, Direction, Barriers & 19-Quantile CRPS).

Evaluates Core Model 2 against Step 8's strictly causal Volatility-Only Baseline
under identical per-fold ``k_{H,fold}`` labels, purge/embargo folds, and frozen
``phase4_v1.0_frozen`` acceptance gates (100% v1.0 settings preserved):
- Track 1 (12 folds, 2022Q3 -> 2025Q2): Version A (43) vs Version B1 (142) vs Baseline (24).
- Track 2 (8 folds, 2023Q3 -> 2025Q2, live book_depth only): Version A vs B1 vs B2 (168) vs Baseline.
- Native float32 NaN handling, pre-binned ``lgb.Dataset`` reuse, purged inner grid
  tuning over ``LIGHTGBM_SPEC``, and 19 non-crossing quantiles on ``log1p(max_excursion_z)``.
- Per-fold atomic checkpointing + multi-session ``--checkpoint-in`` resume +
  ``--prepared-bundle`` support for Kaggle sessions, single-fold validation, and
  Phase 3 Lightsail parity checks.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pyarrow as pa

from orb.research.phase4.causal_folds import compute_causal_fold_labels, purged_inner_val_split
from orb.research.phase4.core_common import (
    FEATURE_SET_MAP,
    Phase4ModelMatrix,
    assemble_horizon_summary,
    build_master_feature_matrix,
    compute_track_pairwise_gates,
    verify_and_load_baseline,
)
from orb.research.phase4.coverage_audit import DEV_END_MS, DEV_END_YM, DEV_SOL_START_MS
from orb.research.phase4.evaluation import (
    _iso_date_to_ms,
    brier_score,
    build_walk_forward_folds,
    crps_from_quantiles,
    log_loss_binary,
    multiclass_log_loss,
)
from orb.research.phase4.event_labels import HORIZONS_MIN
from orb.research.phase4.experiment_spec import (
    LIGHTGBM_SPEC,
    TRACK1_FOLDS_SPEC,
    TRACK2_FOLDS_SPEC,
    TRACK2_MIN_TRAIN_ISO,
)
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic
from orb.research.phase4.kaggle_bundle import compare_fold_against_reference, load_prepared_bundle

_FIXED = LIGHTGBM_SPEC["fixed_params"]
_GRID = LIGHTGBM_SPEC["search_grid"]
QUANTILE_LEVELS: tuple[float, ...] = tuple(float(q) for q in LIGHTGBM_SPEC["magnitude_quantile_levels"])
QUANTILE_ANCHORS: tuple[float, ...] = (0.10, 0.50, 0.90)
MIN_BOOST_ROUNDS = 20


def build_frozen_lgbm_grid() -> tuple[dict[str, Any], ...]:
    """Build valid paired ``(max_depth, num_leaves, min_child_samples, reg_lambda)`` configs."""
    pairs = list(zip((int(d) for d in _GRID["max_depth"]), (int(lv) for lv in _GRID["num_leaves"]), strict=True))
    return tuple(
        {"max_depth": d, "num_leaves": lv, "min_child_samples": int(mcs), "reg_lambda": float(rl)}
        for d, lv in pairs
        for mcs in _GRID["min_child_samples"]
        for rl in _GRID["reg_lambda"]
    )


FROZEN_LGBM_GRID: tuple[dict[str, Any], ...] = build_frozen_lgbm_grid()


def _peak_rss_mb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return round(rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0, 1)


def _sanitize_infs_inplace(X: np.ndarray) -> np.ndarray:
    bad = np.isinf(X)
    if bool(np.any(bad)):
        X[bad] = np.nan
    return X


def _make_lgb_params(cfg: dict[str, Any], n_rows: int, num_threads: int, extra: dict[str, Any]) -> dict[str, Any]:
    eff_mcs = max(10, min(int(cfg["min_child_samples"]), max(10, n_rows // 10)))
    seed = int(_FIXED["random_state"])
    params: dict[str, Any] = {
        "learning_rate": float(_FIXED["learning_rate"]),
        "max_depth": int(cfg["max_depth"]),
        "num_leaves": int(cfg["num_leaves"]),
        "min_child_samples": eff_mcs,
        "lambda_l2": float(cfg["reg_lambda"]),
        "feature_fraction": float(_FIXED["colsample_bytree"]),
        "bagging_fraction": float(_FIXED["subsample"]),
        "bagging_freq": int(_FIXED["subsample_freq"]),
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "feature_pre_filter": False,
        "num_threads": int(num_threads),
        "force_col_wise": True,
        "verbosity": -1,
    }
    params.update(extra)
    return params


def _dataset_params(num_threads: int) -> dict[str, Any]:
    return {"max_bin": 255, "feature_pre_filter": False, "num_threads": int(num_threads), "force_col_wise": True, "verbosity": -1}


def _tune_binary_event(
    dtr_in: lgb.Dataset, dva_in: lgb.Dataset, X_iva: np.ndarray, y_itr: np.ndarray, y_iva: np.ndarray,
    search_grid: tuple[dict[str, Any], ...], n_max: int, early_stop: int, num_threads: int,
) -> tuple[dict[str, Any], int, np.ndarray]:
    """Select best LightGBM config + early-stopped iteration strictly on purged inner val."""
    y_tr_f, y_va_f = y_itr.astype(np.float32), y_iva.astype(np.float32)
    if np.unique(y_tr_f).size < 2 or np.unique(y_va_f).size < 2:
        return dict(search_grid[0]), MIN_BOOST_ROUNDS, np.full(y_va_f.size, float(np.mean(y_tr_f)), dtype=np.float64)

    dtr_in.set_label(y_tr_f)
    dva_in.set_label(y_va_f)
    best_cfg, best_iter, best_ll = dict(search_grid[0]), MIN_BOOST_ROUNDS, float("inf")
    best_p_iva = np.full(y_va_f.size, float(np.mean(y_tr_f)), dtype=np.float64)

    for cfg in search_grid:
        params = _make_lgb_params(cfg, y_tr_f.size, num_threads, {"objective": "binary", "metric": "binary_logloss"})
        booster = lgb.train(
            params, dtr_in, num_boost_round=n_max, valid_sets=[dva_in],
            callbacks=[lgb.early_stopping(early_stop, verbose=False)],
        )
        p_va = np.asarray(booster.predict(X_iva, num_iteration=booster.best_iteration), dtype=np.float64)
        ll = log_loss_binary(y_iva, p_va)
        if ll < best_ll:
            best_ll, best_cfg, best_p_iva = ll, dict(cfg), p_va
            best_iter = min(n_max, max(MIN_BOOST_ROUNDS, int(booster.best_iteration or n_max)))
    return best_cfg, best_iter, best_p_iva


def _find_binary_best_iter(
    dtr_in: lgb.Dataset, dva_in: lgb.Dataset, y_itr: np.ndarray, y_iva: np.ndarray,
    cfg: dict[str, Any], n_max: int, early_stop: int, num_threads: int, fallback_iter: int,
) -> int:
    y_tr_f, y_va_f = y_itr.astype(np.float32), y_iva.astype(np.float32)
    if np.unique(y_tr_f).size < 2 or np.unique(y_va_f).size < 2:
        return fallback_iter
    dtr_in.set_label(y_tr_f)
    dva_in.set_label(y_va_f)
    params = _make_lgb_params(cfg, y_tr_f.size, num_threads, {"objective": "binary", "metric": "binary_logloss"})
    booster = lgb.train(
        params, dtr_in, num_boost_round=n_max, valid_sets=[dva_in],
        callbacks=[lgb.early_stopping(early_stop, verbose=False)],
    )
    return min(n_max, max(MIN_BOOST_ROUNDS, int(booster.best_iteration or fallback_iter)))


def _fit_predict_binary_full(
    dtr_full: lgb.Dataset, y_tr: np.ndarray, X_te: np.ndarray,
    cfg: dict[str, Any], n_iter: int, num_threads: int, return_gain: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    y_f = y_tr.astype(np.float32)
    if np.unique(y_f).size < 2:
        return np.full(X_te.shape[0], float(np.mean(y_f)), dtype=np.float64), None
    dtr_full.set_label(y_f)
    params = _make_lgb_params(cfg, y_f.size, num_threads, {"objective": "binary"})
    booster = lgb.train(params, dtr_full, num_boost_round=max(MIN_BOOST_ROUNDS, int(n_iter)))
    preds = np.clip(np.asarray(booster.predict(X_te), dtype=np.float64), 0.0, 1.0)
    gain = booster.feature_importance(importance_type="gain").astype(np.float64) if return_gain else None
    return preds, gain


def _find_multiclass_best_iter(
    dtr_in: lgb.Dataset, dva_in: lgb.Dataset, y_itr: np.ndarray, y_iva: np.ndarray,
    cfg: dict[str, Any], n_max: int, early_stop: int, num_threads: int, fallback_iter: int,
) -> int:
    y_tr_i, y_va_i = y_itr.astype(np.int32), y_iva.astype(np.int32)
    present = np.unique(y_tr_i)
    if present.size < 2 or not bool(np.all(np.isin(np.unique(y_va_i), present))):
        return fallback_iter
    dtr_in.set_label(np.searchsorted(present, y_tr_i).astype(np.float32))
    dva_in.set_label(np.searchsorted(present, y_va_i).astype(np.float32))
    extra: dict[str, Any] = (
        {"objective": "binary", "metric": "binary_logloss"}
        if present.size == 2
        else {"objective": "multiclass", "num_class": int(present.size), "metric": "multi_logloss"}
    )
    booster = lgb.train(
        _make_lgb_params(cfg, y_tr_i.size, num_threads, extra),
        dtr_in, num_boost_round=n_max, valid_sets=[dva_in],
        callbacks=[lgb.early_stopping(early_stop, verbose=False)],
    )
    return min(n_max, max(MIN_BOOST_ROUNDS, int(booster.best_iteration or fallback_iter)))


def _fit_predict_multiclass_full(
    dtr_full: lgb.Dataset, y_tr: np.ndarray, X_te: np.ndarray,
    cfg: dict[str, Any], n_iter: int, num_threads: int, n_classes: int = 4,
) -> np.ndarray:
    y_i = y_tr.astype(np.int32)
    present = np.unique(y_i)
    probs = np.zeros((X_te.shape[0], n_classes), dtype=np.float64)
    if present.size < 2:
        probs[:, int(present[0])] = 1.0
        return probs
    dtr_full.set_label(np.searchsorted(present, y_i).astype(np.float32))
    extra: dict[str, Any] = (
        {"objective": "binary"} if present.size == 2 else {"objective": "multiclass", "num_class": int(present.size)}
    )
    booster = lgb.train(_make_lgb_params(cfg, y_i.size, num_threads, extra), dtr_full, num_boost_round=max(MIN_BOOST_ROUNDS, int(n_iter)))
    raw = np.asarray(booster.predict(X_te), dtype=np.float64)
    if present.size == 2:
        p1 = np.clip(raw, 0.0, 1.0)
        probs[:, int(present[0])] = 1.0 - p1
        probs[:, int(present[1])] = p1
    else:
        for ci, cls_id in enumerate(present):
            probs[:, int(cls_id)] = np.clip(raw[:, ci], 0.0, 1.0)
        row_s = np.sum(probs, axis=1, keepdims=True)
        probs = np.where(row_s > 0.0, probs / np.maximum(row_s, 1e-12), 1.0 / n_classes)
    return probs


def _find_quantile_anchor_iters(
    dtr_in: lgb.Dataset, dva_in: lgb.Dataset, z_itr: np.ndarray, z_iva: np.ndarray,
    cfg: dict[str, Any], n_max: int, early_stop: int, num_threads: int, fallback_iter: int,
) -> dict[float, int]:
    """Find early-stopped boosting rounds for lower/median/upper anchor quantiles."""
    dtr_in.set_label(z_itr.astype(np.float32))
    dva_in.set_label(z_iva.astype(np.float32))
    iters: dict[float, int] = {}
    for tau in QUANTILE_ANCHORS:
        params = _make_lgb_params(cfg, z_itr.size, num_threads, {"objective": "quantile", "alpha": float(tau), "metric": "quantile"})
        booster = lgb.train(
            params, dtr_in, num_boost_round=n_max, valid_sets=[dva_in],
            callbacks=[lgb.early_stopping(early_stop, verbose=False)],
        )
        iters[tau] = min(n_max, max(MIN_BOOST_ROUNDS, int(booster.best_iteration or fallback_iter)))
    return iters


def _fit_predict_19_quantiles_full(
    dtr_full: lgb.Dataset, y_exc_tr: np.ndarray, X_te: np.ndarray,
    cfg: dict[str, Any], anchor_iters: dict[float, int], num_threads: int,
    quantiles: tuple[float, ...] = QUANTILE_LEVELS,
) -> np.ndarray:
    """Fit all 19 quantiles on ``log1p(max_excursion_z)``, invert, and enforce non-crossing sort."""
    z_tr = np.log1p(np.maximum(y_exc_tr, 0.0)).astype(np.float32)
    dtr_full.set_label(z_tr)
    q_mat = np.empty((X_te.shape[0], len(quantiles)), dtype=np.float64)
    for qi, tau in enumerate(quantiles):
        n_it = anchor_iters[0.10] if tau <= 0.25 else (anchor_iters[0.90] if tau >= 0.75 else anchor_iters[0.50])
        params = _make_lgb_params(cfg, z_tr.size, num_threads, {"objective": "quantile", "alpha": float(tau)})
        booster = lgb.train(params, dtr_full, num_boost_round=max(MIN_BOOST_ROUNDS, int(n_it)))
        z_pred = np.asarray(booster.predict(X_te), dtype=np.float64)
        q_mat[:, qi] = np.maximum(np.expm1(np.clip(z_pred, -5.0, 6.0)), 0.0)
    return np.sort(q_mat, axis=1)


def _fit_predict_cond_direction(
    X_tr: np.ndarray, tr_first_hit: np.ndarray, in_tr_m: np.ndarray, in_va_m: np.ndarray,
    X_te: np.ndarray, n_max: int, early_stop: int, num_threads: int,
) -> np.ndarray:
    """Fit heavily regularized shallow LightGBM for conditional ``P(up_before_down | event)``."""
    dir_all = (tr_first_hit == 1) | (tr_first_hit == -1)
    if int(np.count_nonzero(dir_all)) < 30:
        return np.full(X_te.shape[0], 0.5, dtype=np.float64)
    y_all = (tr_first_hit[dir_all] == 1).astype(np.float32)
    if np.unique(y_all).size < 2:
        return np.full(X_te.shape[0], float(np.mean(y_all)), dtype=np.float64)

    dir_cfg = {"max_depth": 3, "num_leaves": 7, "min_child_samples": 200, "reg_lambda": 20.0}
    n_it = 60
    itr_m, iva_m = dir_all & in_tr_m, dir_all & in_va_m
    if int(np.count_nonzero(itr_m)) >= 30 and int(np.count_nonzero(iva_m)) >= 15:
        y_itr, y_iva = (tr_first_hit[itr_m] == 1).astype(np.float32), (tr_first_hit[iva_m] == 1).astype(np.float32)
        if np.unique(y_itr).size >= 2 and np.unique(y_iva).size >= 2:
            ds_p = _dataset_params(num_threads)
            d_i = lgb.Dataset(X_tr[itr_m], label=y_itr, params=ds_p, free_raw_data=True).construct()
            d_v = lgb.Dataset(X_tr[iva_m], label=y_iva, reference=d_i, params=ds_p, free_raw_data=True).construct()
            b_in = lgb.train(
                _make_lgb_params(dir_cfg, y_itr.size, num_threads, {"objective": "binary", "metric": "binary_logloss"}),
                d_i, num_boost_round=n_max, valid_sets=[d_v], callbacks=[lgb.early_stopping(early_stop, verbose=False)],
            )
            n_it = min(n_max, max(MIN_BOOST_ROUNDS, int(b_in.best_iteration or 60)))

    d_full = lgb.Dataset(X_tr[dir_all], label=y_all, params=_dataset_params(num_threads), free_raw_data=True).construct()
    b_full = lgb.train(_make_lgb_params(dir_cfg, y_all.size, num_threads, {"objective": "binary"}), d_full, num_boost_round=n_it)
    return np.clip(np.asarray(b_full.predict(X_te), dtype=np.float64), 0.0, 1.0)


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _resolve_cache_dir(root: Path) -> Path:
    sub = root / "research" / "phase4" / "models" / "lgbm_cache"
    if sub.exists():
        return sub
    alt = root / "lgbm_cache"
    return alt if alt.exists() else root


def _save_fold_checkpoint(
    fold_dir: Path,
    f_i: int,
    fold_id: str,
    spec_sha256: str,
    fold_report: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> None:
    """Persist one completed fold atomically so any future Kaggle session can resume cleanly."""
    fold_dir.mkdir(parents=True, exist_ok=True)
    stem = f"fold_{f_i:02d}_{fold_id}"
    npz_p = fold_dir / f"{stem}.npz"
    tmp_npz = fold_dir / f"{stem}.tmp"
    with tmp_npz.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp_npz.replace(npz_p)
    _write_json_atomic(
        {"spec_sha256": spec_sha256, "fold_index": f_i, "fold_id": fold_id, "fold_report": fold_report},
        fold_dir / f"{stem}.json",
    )


def _load_fold_checkpoint(
    search_dirs: tuple[Path, ...],
    out_fold_dir: Path | None,
    f_i: int,
    fold_id: str,
    spec_sha256: str,
    expected_n_test: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Load a verified fold checkpoint from output or read-only prior session dirs."""
    stem = f"fold_{f_i:02d}_{fold_id}"
    for d in search_dirs:
        jp, npzp = d / f"{stem}.json", d / f"{stem}.npz"
        if not (jp.exists() and npzp.exists()):
            continue
        meta = json.loads(jp.read_text(encoding="utf-8"))
        if meta.get("spec_sha256") != spec_sha256:
            continue
        rep = meta.get("fold_report", {})
        if int(rep.get("n_test", -1)) != int(expected_n_test):
            continue
        with np.load(npzp) as z:
            arrays = {k: z[k].copy() for k in z.files}
        # Mirror read-only input fold into current out_fold_dir so next session stays self-contained
        if out_fold_dir is not None and d.resolve() != out_fold_dir.resolve():
            out_fold_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(npzp, out_fold_dir / npzp.name)
            shutil.copy2(jp, out_fold_dir / jp.name)
        return rep, arrays
    return None


def run_lgbm_track_version_horizon(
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
    search_grid: tuple[dict[str, Any], ...] = FROZEN_LGBM_GRID,
    n_estimators_max: int = int(_FIXED["n_estimators_max"]),
    early_stopping_rounds: int = int(_FIXED["early_stopping_rounds"]),
    num_threads: int = 2,
    fold_out_dir: Path | None = None,
    fold_search_dirs: tuple[Path, ...] = (),
    spec_sha256: str = "",
    resume_folds: bool = True,
    fold_indices: set[int] | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run Core Model 2 (LightGBM) across folds with atomic per-fold checkpointing."""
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
        if fold_indices is not None and f_i not in fold_indices:
            continue
        ft0 = time.perf_counter()
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue
        tr, te = cfd.train_labels, cfd.test_labels
        feat_names_final = FEATURE_SET_MAP[feature_set]

        loaded = (
            _load_fold_checkpoint(search_chain, fold_out_dir, f_i, fold.fold_id, spec_sha256, cfd.test_idx.size)
            if (resume_folds and search_chain and spec_sha256)
            else None
        )

        if loaded is not None:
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
                    f"  [lgbm {track_label} {feature_set} {horizon_name}] fold {f_i}/{len(folds)} RESUMED "
                    f"Br={f_rep['brier']:.5f} LL={f_rep['log_loss']:.5f} CRPS={f_rep['crps_z']:.5f}",
                    flush=True,
                )
        else:
            X_tr, X_te, feat_names_final = matrix.extract_fold_matrices(cfd, lbl_to_master, feature_set, dtype=np.float32)
            _sanitize_infs_inplace(X_tr)
            _sanitize_infs_inplace(X_te)

            in_tr_m, in_va_m = purged_inner_val_split(tr["open_time_ms"], horizon_min=horizon_min)
            use_inner = int(np.count_nonzero(in_tr_m)) >= 100 and int(np.count_nonzero(in_va_m)) >= 50

            if use_inner:
                X_itr, X_iva = X_tr[in_tr_m], X_tr[in_va_m]
                dtr_in = lgb.Dataset(X_itr, label=tr["event_any_k"][in_tr_m].astype(np.float32), params=ds_params, free_raw_data=False).construct()
                dva_in = lgb.Dataset(X_iva, label=tr["event_any_k"][in_va_m].astype(np.float32), reference=dtr_in, params=ds_params, free_raw_data=False).construct()

                best_cfg, iter_ev, p_iva_k = _tune_binary_event(
                    dtr_in, dva_in, X_iva, tr["event_any_k"][in_tr_m], tr["event_any_k"][in_va_m],
                    search_grid, n_estimators_max, early_stopping_rounds, num_threads,
                )
                iter_3 = _find_binary_best_iter(
                    dtr_in, dva_in, tr["event_any_3pct"][in_tr_m], tr["event_any_3pct"][in_va_m],
                    best_cfg, n_estimators_max, early_stopping_rounds, num_threads, iter_ev,
                )
                iter_mc = _find_multiclass_best_iter(
                    dtr_in, dva_in, tr["event_class_k"][in_tr_m], tr["event_class_k"][in_va_m],
                    best_cfg, n_estimators_max, early_stopping_rounds, num_threads, iter_ev,
                )
                iter_hu = _find_binary_best_iter(
                    dtr_in, dva_in, tr["hit_up_k"][in_tr_m], tr["hit_up_k"][in_va_m],
                    best_cfg, n_estimators_max, early_stopping_rounds, num_threads, iter_ev,
                )
                iter_hd = _find_binary_best_iter(
                    dtr_in, dva_in, tr["hit_down_k"][in_tr_m], tr["hit_down_k"][in_va_m],
                    best_cfg, n_estimators_max, early_stopping_rounds, num_threads, iter_ev,
                )
                q_anchor_iters = _find_quantile_anchor_iters(
                    dtr_in, dva_in,
                    np.log1p(np.maximum(tr["max_excursion_z"][in_tr_m], 0.0)),
                    np.log1p(np.maximum(tr["max_excursion_z"][in_va_m], 0.0)),
                    best_cfg, n_estimators_max, early_stopping_rounds, num_threads, iter_ev,
                )
                th_top5_val = float(np.quantile(p_iva_k, 0.95))
                del dtr_in, dva_in, X_itr, X_iva
            else:
                best_cfg = dict(search_grid[0])
                iter_ev = iter_3 = iter_mc = iter_hu = iter_hd = 80
                q_anchor_iters = {tau: 80 for tau in QUANTILE_ANCHORS}
                th_top5_val = float("nan")

            dtr_full = lgb.Dataset(X_tr, label=tr["event_any_k"].astype(np.float32), params=ds_params, free_raw_data=False).construct()
            p_te_k, gain_ev = _fit_predict_binary_full(dtr_full, tr["event_any_k"], X_te, best_cfg, iter_ev, num_threads, return_gain=True)
            p_te_3, _ = _fit_predict_binary_full(dtr_full, tr["event_any_3pct"], X_te, best_cfg, iter_3, num_threads)
            p_cls_te = _fit_predict_multiclass_full(dtr_full, tr["event_class_k"], X_te, best_cfg, iter_mc, num_threads, n_classes=4)
            p_hu_te, _ = _fit_predict_binary_full(dtr_full, tr["hit_up_k"], X_te, best_cfg, iter_hu, num_threads)
            p_hd_te, _ = _fit_predict_binary_full(dtr_full, tr["hit_down_k"], X_te, best_cfg, iter_hd, num_threads)
            q_te = _fit_predict_19_quantiles_full(dtr_full, tr["max_excursion_z"], X_te, best_cfg, q_anchor_iters, num_threads)
            del dtr_full

            p_uf_te = _fit_predict_cond_direction(
                X_tr, tr["first_hit_k"], in_tr_m, in_va_m, X_te, n_estimators_max, early_stopping_rounds, num_threads
            )
            del X_tr, X_te

            norm_g = np.array([], dtype=np.float64)
            if gain_ev is not None:
                tot_g = float(np.sum(gain_ev))
                norm_g = (gain_ev / tot_g) if tot_g > 0.0 else gain_ev
                gain_accum = norm_g.copy() if gain_accum is None else (gain_accum + norm_g)
                gain_folds += 1

            tr_prev = float(np.mean(tr["event_any_k"]))
            th_2x_arr = np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64)
            th_5_arr = np.full(cfd.test_idx.size, th_top5_val if np.isfinite(th_top5_val) else 3.0 * tr_prev, dtype=np.float64)

            f_crps = crps_from_quantiles(te["max_excursion_z"], q_te)
            te_dir_m = (te["first_hit_k"] == 1) | (te["first_hit_k"] == -1)
            f_fp_dir_brier = (
                round(brier_score((te["first_hit_k"][te_dir_m] == 1).astype(np.float64), p_uf_te[te_dir_m]), 6)
                if int(np.count_nonzero(te_dir_m)) >= 10
                else None
            )
            f_elapsed = round(time.perf_counter() - ft0, 2)
            rss_mb = _peak_rss_mb()

            f_rep = {
                "fold_id": fold.fold_id,
                "k_fold": cfd.k_fold,
                "best_cfg": best_cfg,
                "iters": {"ev": iter_ev, "mc": iter_mc, "q50": q_anchor_iters[0.50]},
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
                "elapsed_sec": f_elapsed,
                "peak_rss_mb": rss_mb,
            }
            fold_reports.append(f_rep)

            if fold_out_dir is not None and spec_sha256:
                _save_fold_checkpoint(
                    fold_out_dir,
                    f_i,
                    fold.fold_id,
                    spec_sha256,
                    f_rep,
                    {
                        "p_te_k": p_te_k,
                        "p_te_3": p_te_3,
                        "p_cls_te": p_cls_te,
                        "p_hu_te": p_hu_te,
                        "p_hd_te": p_hd_te,
                        "p_uf_te": p_uf_te,
                        "q_te": q_te,
                        "th_2x": th_2x_arr,
                        "th_5": th_5_arr,
                        "gain_norm": norm_g,
                    },
                )
            if verbose:
                print(
                    f"  [lgbm {track_label} {feature_set} {horizon_name}] fold {f_i}/{len(folds)} "
                    f"d={best_cfg['max_depth']}/l={best_cfg['num_leaves']}/m={best_cfg['min_child_samples']}/r={best_cfg['reg_lambda']:.0f} "
                    f"it={iter_ev}/{q_anchor_iters[0.50]} Br={f_rep['brier']:.5f} "
                    f"LL={f_rep['log_loss']:.5f} CRPS={f_crps:.5f} ({f_elapsed:.1f}s, RSS={rss_mb:.0f}MB)",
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
        oof_pk.append(p_te_k)
        oof_p3.append(p_te_3)
        oof_pcls.append(p_cls_te)
        oof_phu.append(p_hu_te)
        oof_phd.append(p_hd_te)
        oof_puf.append(p_uf_te)
        oof_q.append(q_te)
        oof_th2x.append(th_2x_arr)
        oof_th5.append(th_5_arr)

    if not oof_ts:
        raise ValueError(f"No valid folds produced for lgbm {track_label} {feature_set} {horizon_name}")

    p_k, p_3 = np.concatenate(oof_pk), np.concatenate(oof_p3)
    p_cls, q_all = np.vstack(oof_pcls), np.vstack(oof_q)
    p_hu, p_hd, p_uf = np.concatenate(oof_phu), np.concatenate(oof_phd), np.concatenate(oof_puf)

    top_feats: list[dict[str, Any]] = []
    if gain_accum is not None and gain_folds > 0:
        avg_g = gain_accum / float(gain_folds)
        top_feats = [
            {"feature": feat_names_final[int(j)], "gain_share_pct": round(100.0 * float(avg_g[int(j)]), 3)}
            for j in np.argsort(avg_g)[::-1][:15]
        ]

    extra_meta: dict[str, Any] = {"top15_event_gain_features": top_feats}
    if fold_indices is not None:
        extra_meta["partial_folds_only"] = True
        extra_meta["requested_fold_indices"] = sorted(fold_indices)

    summary = assemble_horizon_summary(
        model_name="core_2_lightgbm",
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
        extra_meta=extra_meta,
    )

    cols: dict[str, Any] = {
        "open_time_ms": np.concatenate(oof_ts),
        "fold_id": np.concatenate(oof_fold).tolist(),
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
        cols[f"q{int(round(100 * tau)):02d}_exc_z"] = q_all[:, qi].astype(np.float32)
    return summary, pa.table(cols)


def run_all_core_lgbm(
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
    search_grid: tuple[dict[str, Any], ...] = FROZEN_LGBM_GRID,
    n_estimators_max: int = int(_FIXED["n_estimators_max"]),
    early_stopping_rounds: int = int(_FIXED["early_stopping_rounds"]),
    num_threads: int | None = None,
    resume: bool = True,
    min_free_gb: float = 20.0,
    prepared_bundle_dir: Path | None = None,
    out_dir: Path | None = None,
    checkpoint_in_dirs: tuple[Path, ...] = (),
    tracks: tuple[str, ...] = ("track1", "track2"),
    versions: tuple[str, ...] | None = None,
    fold_indices: set[int] | None = None,
    verify_hashes: bool = False,
    compare_ref_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Core Model 2 (LightGBM) across Track 1 (A, B1) and Track 2 (A, B1, B2)."""
    t0 = time.perf_counter()
    target_dir = out_dir or data_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    check_disk_headroom(target_dir, min_free_gb=min_free_gb)
    n_thr = int(num_threads) if num_threads is not None else max(1, min(os.cpu_count() or 2, 4))

    if prepared_bundle_dir is not None:
        matrix, labels_by_h, spec, base_sb, _ = load_prepared_bundle(
            prepared_bundle_dir, symbol=symbol, horizons=horizons, verify_hashes=verify_hashes, verbose=verbose
        )
    else:
        spec, base_sb = verify_and_load_baseline(data_dir)
        matrix, labels_by_h = build_master_feature_matrix(
            data_dir=data_dir, symbol=symbol, horizons=horizons,
            start_ms=start_ms, end_ms=end_ms, start_ym=start_ym, end_ym=end_ym, verbose=verbose,
        )

    mod_dir = target_dir / "research" / "phase4" / "models"
    oof_dir, cache_dir = mod_dir / "oof", mod_dir / "lgbm_cache"
    oof_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    extra_cache_dirs = tuple(_resolve_cache_dir(p) for p in checkpoint_in_dirs)
    t2_min_ms = _iso_date_to_ms(track2_min_train_iso)

    t1_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}}
    t2_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}, "version_b2": {}}
    oof_bytes = 0
    parity_reports: list[dict[str, Any]] = []
    partial_mode = fold_indices is not None

    def _run_or_load(
        tag: str, t_lbl: str, fset: str, h_name: str, h_min: int, lbl_cols: dict[str, np.ndarray],
        l2m: np.ndarray, f_spec: tuple[tuple[str, str, str], ...], min_tr: int | None, r_mask: np.ndarray | None,
    ) -> tuple[dict[str, Any], int]:
        key = f"lgbm_{tag}_{fset}_{h_name}"
        oof_p = oof_dir / f"{key}.parquet"
        sum_p = cache_dir / f"{key}.json"

        # Fast-path: complete (track, version, horizon) summary already exists in output or checkpoint_in
        if resume and not partial_mode:
            for c_dir in (cache_dir, *extra_cache_dirs):
                c_sum = c_dir / f"{key}.json"
                c_oof = c_dir.parent / "oof" / f"{key}.parquet"
                if c_sum.exists() and c_oof.exists():
                    cached = json.loads(c_sum.read_text(encoding="utf-8"))
                    if cached.get("spec_sha256") == spec["spec_sha256"]:
                        if c_dir.resolve() != cache_dir.resolve():
                            shutil.copy2(c_sum, sum_p)
                            shutil.copy2(c_oof, oof_p)
                        if verbose:
                            print(f"[Step 9B] Resumed complete {t_lbl} LightGBM {fset} ({h_name})", flush=True)
                        return cached["summary"], int(oof_p.stat().st_size)

        fold_out = cache_dir / "folds" / key
        fold_search = tuple(c / "folds" / key for c in extra_cache_dirs)
        if verbose:
            f_tag = f" folds={sorted(fold_indices)}" if partial_mode else ""
            print(f"[Step 9B] Running {t_lbl} LightGBM {fset} ({h_name}, threads={n_thr}{f_tag})...", flush=True)
        summary, oof_tbl = run_lgbm_track_version_horizon(
            matrix, lbl_cols, l2m, h_name, h_min, fset, f_spec, min_train_ms=min_tr, row_mask=r_mask,
            track_label=t_lbl, search_grid=search_grid, n_estimators_max=n_estimators_max,
            early_stopping_rounds=early_stopping_rounds, num_threads=n_thr,
            fold_out_dir=fold_out, fold_search_dirs=fold_search, spec_sha256=spec["spec_sha256"],
            resume_folds=resume, fold_indices=fold_indices, verbose=verbose,
        )
        if compare_ref_path is not None and compare_ref_path.exists():
            for fr in summary["folds"]:
                pr = compare_fold_against_reference(fr, compare_ref_path)
                parity_reports.append(pr)
                if verbose:
                    print(
                        f"  [Phase 3 Parity {pr['fold_id']}] cfg_match={pr['cfg_match']} "
                        f"max_abs_diff={pr['max_metric_abs_diff']:.6f} -> [{'PASS' if pr['parity_pass'] else 'DRIFT'}]",
                        flush=True,
                    )
        if partial_mode:
            return summary, 0
        nb = write_parquet_atomic(oof_tbl, oof_p)
        _write_json_atomic({"spec_sha256": spec["spec_sha256"], "summary": summary}, sum_p)
        return summary, nb

    t1_vers = tuple(v for v in ("version_a", "version_b1") if versions is None or v in versions)
    t2_vers = tuple(v for v in ("version_a", "version_b1", "version_b2") if versions is None or v in versions)

    for h_name in horizons:
        if h_name not in labels_by_h:
            continue
        h_min, lbl_cols = HORIZONS_MIN[h_name], labels_by_h[h_name]
        l2m = matrix.align_to_timestamps(lbl_cols["open_time_ms"])
        live_h = matrix.track2_live_mask[l2m]

        if "track1" in tracks:
            for fset in t1_vers:
                s1, nb = _run_or_load("t1", "track1", fset, h_name, h_min, lbl_cols, l2m, track1_folds, None, None)
                oof_bytes += nb
                t1_res[fset][h_name] = s1

        if "track2" in tracks and int(np.count_nonzero(live_h)) >= 200:
            for fset in t2_vers:
                try:
                    s2, nb = _run_or_load("t2", "track2", fset, h_name, h_min, lbl_cols, l2m, track2_folds, t2_min_ms, live_h)
                    oof_bytes += nb
                    t2_res[fset][h_name] = s2
                except ValueError:
                    pass
        gc.collect()

    t1_gates = {} if partial_mode else compute_track_pairwise_gates(t1_res, base_sb.get("track1_trade_flow_12fold", {}), "track1", horizons)
    t2_gates = {} if partial_mode else compute_track_pairwise_gates(t2_res, base_sb.get("track2_live_depth_8fold", {}), "track2", horizons)

    scoreboard: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "core_2_lightgbm",
        "spec_version": spec["spec_version"],
        "spec_sha256": spec["spec_sha256"],
        "symbol": symbol,
        "partial_folds_only": partial_mode,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "oof_parquet_total_mb": round(oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(target_dir, min_free_gb=min_free_gb),
        "track1_results": t1_res,
        "track1_pairwise_gates": t1_gates,
        "track2_results": t2_res,
        "track2_pairwise_gates": t2_gates,
    }
    if parity_reports:
        scoreboard["phase3_parity_checks"] = parity_reports
    if not partial_mode:
        _write_json_atomic(scoreboard, mod_dir / "core_lgbm_scoreboard.json")
    return scoreboard


def format_lgbm_scoreboard(sb: dict[str, Any]) -> str:
    """Format crisp terminal scoreboard + pairwise Event/CRPS A/B gates + top gain features."""
    lines = [
        "=" * 116,
        "PHASE 4 STEP 9B — CORE MODEL 2: REGULARIZED LIGHTGBM (EVENTS, DIRECTION, BARRIERS & 19-QUANTILE CRPS)",
        f"Spec: {sb['spec_version']} ({sb['spec_sha256'][:12]}) | Built in {sb['elapsed_sec']:.1f}s | "
        f"Peak RSS: {sb.get('peak_rss_mb', 0):.0f} MB | OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        "=" * 116,
    ]
    for title, res_k, gate_k, versions in (
        ("1. TRACK 1 — 12-FOLD TRADE-FLOW COMPARISON (2022 Q3 -> 2025 Q2)", "track1_results", "track1_pairwise_gates", ("version_a", "version_b1")),
        ("2. TRACK 2 — 8-FOLD LIVE-DEPTH COMPARISON (2023 Q3 -> 2025 Q2)", "track2_results", "track2_pairwise_gates", ("version_a", "version_b1", "version_b2")),
    ):
        res, gates = sb.get(res_k, {}), sb.get(gate_k, {})
        lines += [
            f"\n{title}",
            f"  {'Hor':<4} {'Ver':<10} | {'Brier':>8} | {'LogLoss':>8} | {'ECE':>7} | {'MC-LL':>7} | {'CRPS_z':>7} | {'FP UpBr':>7} | {'FP DnBr':>7} | {'FP Dir%':>7} | {'Warn2x'}",
            "  " + "-" * 112,
        ]
        for h_name in ("5m", "15m", "1h", "4h"):
            for ver in versions:
                d = res.get(ver, {}).get(h_name)
                if not d:
                    continue
                o = d["overall"]
                ece = d["regimes"]["overall"]["ece"]
                dir_s = f"{o['fp_up_before_down_acc_pct']:6.1f}%" if o["fp_up_before_down_acc_pct"] is not None else "    n/a"
                crps_s = f"{o['crps_z']:7.5f}" if o["crps_z"] is not None else "    n/a"
                w2 = d["warning_2x_prevalence"]["all_windows"]
                ws = f"{w2['precision_lift']:.2f}x/{100*(w2['median_lead_frac'] or 0):.0f}%" if w2.get("precision_lift") else "n/a"
                lines.append(
                    f"  {h_name:<4} {ver:<10} | {o['brier']:8.6f} | {o['log_loss']:8.6f} | {ece:7.5f} | "
                    f"{o['multiclass_log_loss']:7.5f} | {crps_s} | {o['fp_up_touch_brier']:7.5f} | "
                    f"{o['fp_down_touch_brier']:7.5f} | {dir_s} | {ws}"
                )
        if gates:
            lines.append("  -- Explicit Pairwise A/B Gates (Ev: >=+5% Br, >=+3% LL, >=70% folds, Calib | Mag: >=+3% CRPS, >=70% folds) --")
            for h_name in ("5m", "15m", "1h", "4h"):
                for cid, g in gates.get(h_name, {}).items():
                    ep, cr = g["event_prob"], g["magnitude_crps"]
                    br, ll = 100.0 * (ep["brier_rel_improvement"] or 0.0), 100.0 * (ep["log_loss_rel_improvement"] or 0.0)
                    cr_r = 100.0 * (cr["rel_improvement"] or 0.0)
                    fp_d = 100.0 * (g["first_passage"]["up_before_down_brier_rel"] or 0.0)
                    lines.append(
                        f"    {h_name:<3} {cid:<15} | dBr={br:+6.2f}% ({ep['brier_fold_wins']}) | "
                        f"dLL={ll:+6.2f}% ({ep['log_loss_fold_wins']}) | Cal={'OK' if ep['calibration_pass'] else 'NO'} [{'PASS' if ep['pass'] else 'FAIL'}] | "
                        f"dCRPS={cr_r:+6.2f}% ({cr['fold_wins']}) [{'PASS' if cr['pass'] else 'FAIL'}] | FPdir={fp_d:+5.2f}%"
                    )

    if sb.get("phase3_parity_checks"):
        lines.append("\n3. PHASE 3 ENVIRONMENT PARITY VS LIGHTSAIL REFERENCE")
        for pr in sb["phase3_parity_checks"]:
            lines.append(
                f"  {pr['fold_id']} | cfg_match={pr['cfg_match']} | max_abs_diff={pr['max_metric_abs_diff']:.6f} "
                f"| iters K={pr['kaggle_iters']} vs L={pr['lightsail_iters']} | [{'PASS' if pr['parity_pass'] else 'DRIFT'}]"
            )
            for mk, mv in pr["metrics"].items():
                lines.append(f"    {mk:<24}: Kaggle={mv['kaggle']:.6f} | Lightsail={mv['lightsail']:.6f} | diff={mv['abs_diff']:.6f}")

    lines.append("\n4. TOP EVENT-DETECTION FEATURES BY MEAN FOLD GAIN SHARE")
    for res_k, ver, tag in (("track1_results", "version_b1", "T1 B1"), ("track2_results", "version_b2", "T2 B2")):
        for h_name in ("5m", "15m", "1h", "4h"):
            d = sb.get(res_k, {}).get(ver, {}).get(h_name)
            if d and d.get("top15_event_gain_features"):
                top6 = ", ".join(f"{x['feature']}({x['gain_share_pct']:.1f}%)" for x in d["top15_event_gain_features"][:6])
                lines.append(f"  {tag} {h_name:<3}: {top6}")
    lines.append("=" * 116)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Step 9B: Core Model 2 (Regularized LightGBM).")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="5m,15m,1h,4h")
    parser.add_argument("--tracks", default="both", choices=("track1", "track2", "both"))
    parser.add_argument("--versions", default=None, help="Comma-separated filter e.g. version_a,version_b1")
    parser.add_argument("--folds", default=None, help="1-indexed fold filter e.g. 1 or 1,2,3")
    parser.add_argument("--prepared-bundle", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-in", default="", help="Comma-separated prior output dirs to resume from")
    parser.add_argument("--compare-ref", type=Path, default=None, help="Lightsail reference JSON for Phase 3 parity")
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    args = parser.parse_args(argv)

    if args.out_dir is None and args.prepared_bundle is None:
        from orb.core.config import get_settings

        data_dir = get_settings().orb_data_dir
    else:
        data_dir = args.out_dir or Path("./data")

    horizons = tuple(h.strip() for h in args.horizons.split(",") if h.strip())
    tracks = ("track1", "track2") if args.tracks == "both" else (args.tracks,)
    versions = tuple(v.strip() for v in args.versions.split(",") if v.strip()) if args.versions else None
    fold_indices = {int(x.strip()) for x in args.folds.split(",") if x.strip()} if args.folds else None
    ckpt_ins = tuple(Path(p.strip()) for p in args.checkpoint_in.split(",") if p.strip())

    sb = run_all_core_lgbm(
        data_dir=data_dir,
        symbol=args.symbol,
        horizons=horizons,
        num_threads=args.threads,
        resume=not args.no_resume,
        min_free_gb=args.min_free_gb,
        prepared_bundle_dir=args.prepared_bundle,
        out_dir=args.out_dir,
        checkpoint_in_dirs=ckpt_ins,
        tracks=tracks,
        versions=versions,
        fold_indices=fold_indices,
        verify_hashes=args.verify_hashes,
        compare_ref_path=args.compare_ref,
        verbose=True,
    )
    print(format_lgbm_scoreboard(sb))
    if not sb.get("partial_folds_only"):
        print(f"\nSaved scoreboard -> {(args.out_dir or data_dir) / 'research' / 'phase4' / 'models' / 'core_lgbm_scoreboard.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())