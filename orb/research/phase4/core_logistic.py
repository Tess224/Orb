"""Step 9A (Phase 4 — Core Model 1): L2-Regularized Binary & Multinomial Logistic Regression.

Evaluates Core Model 1 against Step 8's strictly causal Volatility-Only Baseline
under identical per-fold ``k_{H,fold}`` labels, purge/embargo folds, and frozen
``phase4_v1.0_frozen`` acceptance gates:
- Track 1 (12 folds, 2022Q3 -> 2025Q2): Version A (43) vs Version B1 (142) vs Baseline (24).
- Track 2 (8 folds, 2023Q3 -> 2025Q2, live book_depth only): Version A vs B1 vs B2 (168) vs Baseline.
- Per-fold median imputation, z-score scaling, and purged inner chronological
  tuning of L2 regularization ``C in [0.01, 0.05, 0.25, 1.0]`` (zero leakage).
- Saves compact float32 OOF predictions for Step 11 ensembles & stacked generalization.

Run detached on Lightsail (V1 untouched, ~10-15 min):
    sudo docker run -d --rm --name orb-step9a \
        -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \
        orb-predictor python -m orb.research.phase4.core_logistic
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from orb.core.config import get_settings
from orb.research.phase4.causal_folds import (
    _make_fast_logit,
    compute_causal_fold_labels,
    purged_inner_val_split,
)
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
    log_loss_binary,
    multiclass_log_loss,
)
from orb.research.phase4.event_labels import HORIZONS_MIN
from orb.research.phase4.experiment_spec import (
    LOGISTIC_SPEC,
    TRACK1_FOLDS_SPEC,
    TRACK2_FOLDS_SPEC,
    TRACK2_MIN_TRAIN_ISO,
)
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic

C_GRID: tuple[float, ...] = tuple(float(c) for c in LOGISTIC_SPEC["c_grid"])


def _fit_predict_binary_scaled(
    Xs_tr: np.ndarray,
    y_tr: np.ndarray,
    Xs_te: np.ndarray,
    c_reg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    y_i = y_tr.astype(np.int32)
    if np.unique(y_i).size < 2:
        c = float(np.mean(y_i))
        return np.full(Xs_tr.shape[0], c), np.full(Xs_te.shape[0], c), None
    clf = _make_fast_logit(c_reg=c_reg, max_iter=300, tol=1e-3)
    clf.fit(Xs_tr, y_i)
    return clf.predict_proba(Xs_tr)[:, 1], clf.predict_proba(Xs_te)[:, 1], clf.coef_[0].copy()


def _fit_predict_multi_scaled(
    Xs_tr: np.ndarray,
    y_tr: np.ndarray,
    Xs_te: np.ndarray,
    c_reg: float,
    n_classes: int = 4,
) -> np.ndarray:
    y_i = y_tr.astype(np.int32)
    present = np.unique(y_i)
    probs = np.zeros((Xs_te.shape[0], n_classes), dtype=np.float64)
    if present.size < 2:
        probs[:, int(present[0])] = 1.0
        return probs
    clf = _make_fast_logit(c_reg=c_reg, max_iter=300, tol=1e-3)
    clf.fit(Xs_tr, y_i)
    raw = clf.predict_proba(Xs_te)
    for ci, cls_id in enumerate(clf.classes_):
        probs[:, int(cls_id)] = raw[:, ci]
    return probs


def _set_logit_c(clf: Any, c_reg: float) -> None:
    if "alpha" in clf.get_params():
        clf.set_params(alpha=1.0 / float(c_reg))
    else:
        clf.set_params(C=float(c_reg))


def _tune_c_binary(
    X_in_tr: np.ndarray,
    y_in_tr: np.ndarray,
    X_in_va: np.ndarray,
    y_in_va: np.ndarray,
    c_grid: tuple[float, ...] = C_GRID,
) -> float:
    y_tr_i = y_in_tr.astype(np.int32)
    y_va_i = y_in_va.astype(np.int32)
    if np.unique(y_tr_i).size < 2 or np.unique(y_va_i).size < 2:
        return 0.25
    ordered = sorted(float(c) for c in c_grid)
    clf = _make_fast_logit(c_reg=ordered[0], max_iter=300, tol=1e-3)
    clf.set_params(warm_start=True)
    best_c, best_ll = ordered[0], float("inf")
    for c_val in ordered:
        _set_logit_c(clf, c_val)
        clf.fit(X_in_tr, y_tr_i)
        p_va = clf.predict_proba(X_in_va)[:, 1]
        ll = log_loss_binary(y_va_i, p_va)
        if ll < best_ll:
            best_ll, best_c = ll, c_val
    return best_c


def _tune_c_multi(
    X_in_tr: np.ndarray,
    y_in_tr: np.ndarray,
    X_in_va: np.ndarray,
    y_in_va: np.ndarray,
    c_grid: tuple[float, ...] = C_GRID,
) -> float:
    y_tr_i = y_in_tr.astype(np.int32)
    if np.unique(y_tr_i).size < 2:
        return 0.25
    ordered = sorted(float(c) for c in c_grid)
    clf = _make_fast_logit(c_reg=ordered[0], max_iter=300, tol=1e-3)
    clf.set_params(warm_start=True)
    best_c, best_ll = ordered[0], float("inf")
    for c_val in ordered:
        _set_logit_c(clf, c_val)
        clf.fit(X_in_tr, y_tr_i)
        raw = clf.predict_proba(X_in_va)
        probs = np.zeros((X_in_va.shape[0], 4), dtype=np.float64)
        for ci, cls_id in enumerate(clf.classes_):
            probs[:, int(cls_id)] = raw[:, ci]
        ll = multiclass_log_loss(y_in_va, probs)
        if ll < best_ll:
            best_ll, best_c = ll, c_val
    return best_c


def run_logistic_track_version_horizon(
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
    c_grid: tuple[float, ...] = C_GRID,
    verbose: bool = True,
) -> tuple[dict[str, Any], pa.Table]:
    """Run L2 Logistic Regression (binary + multinomial + barrier touches) across all folds."""
    t0 = time.perf_counter()
    folds = build_walk_forward_folds(horizon_min=horizon_min, folds_spec=folds_spec)

    oof_ts, oof_fold = [], []
    oof_ev_k, oof_ev_3, oof_cls_k, oof_hu_k, oof_hd_k, oof_fh_k, oof_tf_k = [], [], [], [], [], [], []
    oof_reg, oof_ext = [], []
    oof_pk, oof_p3, oof_pcls, oof_phu, oof_phd, oof_puf = [], [], [], [], [], []
    oof_th2x, oof_th5 = [], []
    fold_reports: list[dict[str, Any]] = []
    last_top_coefs: list[dict[str, Any]] = []

    for f_i, fold in enumerate(folds, 1):
        cfd = compute_causal_fold_labels(
            matrix.mark_grid, lbl_cols, fold, horizon_min, min_train_ms=min_train_ms, row_mask=row_mask
        )
        if cfd is None:
            continue

        X_tr_raw, X_te_raw, feat_names = matrix.extract_fold_matrices(
            cfd, lbl_to_master, feature_set, dtype=np.float32
        )
        tr, te = cfd.train_labels, cfd.test_labels
        tr_dir_m = (tr["first_hit_k"] == 1) | (tr["first_hit_k"] == -1)

        # Strictly purged inner chronological validation split for C selection
        in_tr_m, in_va_m = purged_inner_val_split(tr["open_time_ms"], horizon_min=horizon_min)
        if int(np.count_nonzero(in_tr_m)) >= 100 and int(np.count_nonzero(in_va_m)) >= 50:
            X_itr_s, X_iva_s = fit_transform_median_scale(X_tr_raw[in_tr_m], X_tr_raw[in_va_m], out_dtype=np.float32)
            c_ev = _tune_c_binary(X_itr_s, tr["event_any_k"][in_tr_m], X_iva_s, tr["event_any_k"][in_va_m], c_grid)
            c_mc = _tune_c_multi(X_itr_s, tr["event_class_k"][in_tr_m], X_iva_s, tr["event_class_k"][in_va_m], c_grid)
            dir_itr = tr_dir_m[in_tr_m]
            dir_iva = tr_dir_m[in_va_m]
            if int(np.count_nonzero(dir_itr)) >= 30 and int(np.count_nonzero(dir_iva)) >= 15:
                c_dir = _tune_c_binary(
                    X_itr_s[dir_itr],
                    tr["first_hit_k"][in_tr_m][dir_itr] == 1,
                    X_iva_s[dir_iva],
                    tr["first_hit_k"][in_va_m][dir_iva] == 1,
                    c_grid,
                )
            else:
                c_dir = c_ev
            del X_itr_s, X_iva_s
        else:
            c_ev = c_mc = c_dir = 0.25

        # Fit final fold models strictly on full fold training set using train-only median/std
        Xs_tr, Xs_te = fit_transform_median_scale(X_tr_raw, X_te_raw, out_dtype=np.float32)
        del X_tr_raw, X_te_raw

        p_tr_k, p_te_k, coef_ev = _fit_predict_binary_scaled(Xs_tr, tr["event_any_k"], Xs_te, c_reg=c_ev)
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

        if coef_ev is not None:
            top_i = np.argsort(np.abs(coef_ev))[::-1][:10]
            last_top_coefs = [{"feature": feat_names[int(j)], "coef": round(float(coef_ev[int(j)]), 5)} for j in top_i]

        tr_prev = float(np.mean(tr["event_any_k"]))
        oof_th2x.append(np.full(cfd.test_idx.size, 2.0 * tr_prev, dtype=np.float64))
        oof_th5.append(np.full(cfd.test_idx.size, float(np.quantile(p_tr_k, 0.95)), dtype=np.float64))

        te_dir_m = (te["first_hit_k"] == 1) | (te["first_hit_k"] == -1)
        f_fp_dir_brier = (
            round(brier_score((te["first_hit_k"][te_dir_m] == 1).astype(np.float64), p_uf_te[te_dir_m]), 6)
            if int(np.count_nonzero(te_dir_m)) >= 10
            else None
        )

        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "k_fold": cfd.k_fold,
                "c_event": c_ev,
                "c_multi": c_mc,
                "c_dir": c_dir,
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

        del Xs_tr, Xs_te
        if verbose and (f_i % 2 == 0 or f_i == len(folds)):
            print(
                f"  [logistic {track_label} {feature_set} {horizon_name}] fold {f_i}/{len(folds)} "
                f"C={c_ev}/{c_mc}/{c_dir} Brier={fold_reports[-1]['brier']:.5f} LL={fold_reports[-1]['log_loss']:.5f} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if not oof_ts:
        raise ValueError(f"No valid folds produced for logistic {track_label} {feature_set} {horizon_name}")

    p_k = np.concatenate(oof_pk)
    p_3 = np.concatenate(oof_p3)
    p_cls = np.vstack(oof_pcls)
    p_hu = np.concatenate(oof_phu)
    p_hd = np.concatenate(oof_phd)
    p_uf = np.concatenate(oof_puf)

    summary = assemble_horizon_summary(
        model_name="core_1_logistic",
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
        extra_meta={"last_fold_top10_event_coefs": last_top_coefs},
    )

    oof_table = pa.table(
        {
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
    )
    return summary, oof_table


def run_all_core_logistic(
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
    c_grid: tuple[float, ...] = C_GRID,
    min_free_gb: float = 20.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Core Model 1 (Logistic Regression) across Track 1 (A, B1) and Track 2 (A, B1, B2)."""
    t0 = time.perf_counter()
    check_disk_headroom(data_dir, min_free_gb=min_free_gb)
    spec, base_sb = verify_and_load_baseline(data_dir)

    p4_dir = data_dir / "research" / "phase4"
    mod_dir = p4_dir / "models"
    oof_dir = mod_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)

    matrix, labels_by_h = build_master_feature_matrix(
        data_dir=data_dir,
        symbol=symbol,
        horizons=horizons,
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym=start_ym,
        end_ym=end_ym,
        verbose=verbose,
    )
    t2_min_ms = _iso_date_to_ms(track2_min_train_iso)

    t1_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}}
    t2_res: dict[str, dict[str, Any]] = {"version_a": {}, "version_b1": {}, "version_b2": {}}
    oof_bytes = 0

    for h_name in horizons:
        if h_name not in labels_by_h:
            continue
        h_min = HORIZONS_MIN[h_name]
        lbl_cols = labels_by_h[h_name]
        l2m = matrix.align_to_timestamps(lbl_cols["open_time_ms"])
        live_h = matrix.track2_live_mask[l2m]

        for fset in ("version_a", "version_b1"):
            if verbose:
                print(f"[Step 9A] Track 1 Logistic {fset} ({h_name})...", flush=True)
            s1, oof1 = run_logistic_track_version_horizon(
                matrix, lbl_cols, l2m, h_name, h_min, fset, track1_folds,
                track_label="track1", c_grid=c_grid, verbose=verbose,
            )
            oof_bytes += write_parquet_atomic(oof1, oof_dir / f"logistic_t1_{fset}_{h_name}.parquet")
            t1_res[fset][h_name] = s1

        if int(np.count_nonzero(live_h)) >= 200:
            for fset in ("version_a", "version_b1", "version_b2"):
                if verbose:
                    print(f"[Step 9A] Track 2 Logistic {fset} ({h_name}, live book_depth)...", flush=True)
                try:
                    s2, oof2 = run_logistic_track_version_horizon(
                        matrix, lbl_cols, l2m, h_name, h_min, fset, track2_folds,
                        min_train_ms=t2_min_ms, row_mask=live_h, track_label="track2",
                        c_grid=c_grid, verbose=verbose,
                    )
                    oof_bytes += write_parquet_atomic(oof2, oof_dir / f"logistic_t2_{fset}_{h_name}.parquet")
                    t2_res[fset][h_name] = s2
                except ValueError:
                    pass
        gc.collect()

    t1_gates = compute_track_pairwise_gates(
        t1_res, base_sb.get("track1_trade_flow_12fold", {}), "track1", horizons
    )
    t2_gates = compute_track_pairwise_gates(
        t2_res, base_sb.get("track2_live_depth_8fold", {}), "track2", horizons
    )

    scoreboard = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "core_1_logistic",
        "spec_version": spec["spec_version"],
        "spec_sha256": spec["spec_sha256"],
        "symbol": symbol,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "oof_parquet_total_mb": round(oof_bytes / (1024.0**2), 2),
        "disk_free_gb": check_disk_headroom(data_dir, min_free_gb=min_free_gb),
        "track1_results": t1_res,
        "track1_pairwise_gates": t1_gates,
        "track2_results": t2_res,
        "track2_pairwise_gates": t2_gates,
    }
    (mod_dir / "core_logistic_scoreboard.json").write_text(
        json.dumps(scoreboard, indent=2) + "\n", encoding="utf-8"
    )
    return scoreboard


def format_logistic_scoreboard(sb: dict[str, Any]) -> str:
    """Format crisp terminal scoreboard + explicit pairwise A/B acceptance gates."""
    lines = [
        "=" * 106,
        "PHASE 4 STEP 9A — CORE MODEL 1: L2 LOGISTIC REGRESSION (CAUSAL PER-FOLD k_H)",
        f"Spec: {sb['spec_version']} ({sb['spec_sha256'][:12]}) | Built in {sb['elapsed_sec']:.1f}s | "
        f"OOF Disk: {sb['oof_parquet_total_mb']:.1f} MB | Free: {sb['disk_free_gb']:.1f} GB",
        "=" * 106,
    ]
    for title, res_k, gate_k, versions in (
        ("1. TRACK 1 — 12-FOLD TRADE-FLOW COMPARISON (2022 Q3 -> 2025 Q2)", "track1_results", "track1_pairwise_gates", ("version_a", "version_b1")),
        ("2. TRACK 2 — 8-FOLD LIVE-DEPTH COMPARISON (2023 Q3 -> 2025 Q2)", "track2_results", "track2_pairwise_gates", ("version_a", "version_b1", "version_b2")),
    ):
        res = sb.get(res_k, {})
        gates = sb.get(gate_k, {})
        lines += [
            f"\n{title}",
            f"  {'Hor':<4} {'Ver':<10} | {'Brier':>8} | {'LogLoss':>8} | {'ECE':>7} | {'MC-LL':>7} | {'FP UpBr':>7} | {'FP DnBr':>7} | {'FP Dir%':>7} | {'Warn2x'}",
            "  " + "-" * 102,
        ]
        for h_name in ("5m", "15m", "1h", "4h"):
            for ver in versions:
                d = res.get(ver, {}).get(h_name)
                if not d:
                    continue
                o = d["overall"]
                ece = d["regimes"]["overall"]["ece"]
                dir_s = f"{o['fp_up_before_down_acc_pct']:6.1f}%" if o["fp_up_before_down_acc_pct"] is not None else "    n/a"
                w2 = d["warning_2x_prevalence"]["all_windows"]
                ws = f"{w2['precision_lift']:.2f}x/{100*(w2['median_lead_frac'] or 0):.0f}%" if w2.get("precision_lift") else "n/a"
                lines.append(
                    f"  {h_name:<4} {ver:<10} | {o['brier']:8.6f} | {o['log_loss']:8.6f} | {ece:7.5f} | "
                    f"{o['multiclass_log_loss']:7.5f} | {o['fp_up_touch_brier']:7.5f} | {o['fp_down_touch_brier']:7.5f} | "
                    f"{dir_s} | {ws}"
                )
        lines.append("  -- Explicit Pairwise A/B Gates (Req: >=+5% Brier, >=+3% LL, >=70% folds, Calib PASS) --")
        for h_name in ("5m", "15m", "1h", "4h"):
            hg = gates.get(h_name, {})
            for cid, g in hg.items():
                ep = g["event_prob"]
                br = 100.0 * (ep["brier_rel_improvement"] or 0.0)
                ll = 100.0 * (ep["log_loss_rel_improvement"] or 0.0)
                fp_d = 100.0 * (g["first_passage"]["up_before_down_brier_rel"] or 0.0)
                verdict = "PASS" if ep["pass"] else "FAIL"
                lines.append(
                    f"    {h_name:<3} {cid:<15} | dBrier={br:+6.2f}% ({ep['brier_fold_wins']}) | "
                    f"dLL={ll:+6.2f}% ({ep['log_loss_fold_wins']}) | Cal={'OK' if ep['calibration_pass'] else 'NO'} | "
                    f"FPdir={fp_d:+5.2f}% | [{verdict}]"
                )
    lines.append("=" * 106)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 9A: Core Model 1 (L2 Logistic Regression).")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="5m,15m,1h,4h")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args(argv)
    horizons = tuple(h.strip() for h in args.horizons.split(",") if h.strip())

    sb = run_all_core_logistic(
        data_dir=settings.orb_data_dir,
        symbol=args.symbol,
        horizons=horizons,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(format_logistic_scoreboard(sb))
    print(f"\nSaved scoreboard -> {settings.orb_data_dir / 'research' / 'phase4' / 'models' / 'core_logistic_scoreboard.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())