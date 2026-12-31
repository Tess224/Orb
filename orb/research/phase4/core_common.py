"""Step 9+ (Phase 4): Shared causal feature matrix, imputation/scaling, and OOF evaluation helpers.

Used across all Core Models (Step 9), Challengers (Step 10), and Hybrid/Stacking
Architectures (Step 11) so every model sees byte-identical causal per-fold labels,
exact feature-set slices (Baseline / A / B1 / B2), exact Track 2 live-depth masks,
and identical acceptance-gate calculations against Step 8's locked specification.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orb.research.phase4.causal_folds import (
    CausalFoldData,
    evaluate_pairwise_comparison,
)
from orb.research.phase4.coverage_audit import DEV_END_MS, DEV_END_YM, DEV_SOL_START_MS
from orb.research.phase4.evaluation import (
    brier_score,
    crps_from_quantiles,
    integrated_brier_score,
    log_loss_binary,
    multiclass_brier,
    multiclass_log_loss,
    regime_calibration_report,
    warning_usefulness_metrics,
)
from orb.research.phase4.event_labels import HORIZONS_MIN, load_mark_price_grid
from orb.research.phase4.experiment_spec import (
    BASELINE_FEATURES,
    VERSION_A_FEATURES,
    VERSION_B1_FEATURES,
    VERSION_B2_FEATURES,
    build_frozen_experiment_spec,
)
from orb.research.phase4.feature_builder import build_phase4_features
from orb.research.phase4.vol_baseline import VOL_BASELINE_FEATURES, build_vol_only_features

FEATURE_SET_MAP: dict[str, tuple[str, ...]] = {
    "baseline": BASELINE_FEATURES,
    "version_a": VERSION_A_FEATURES,
    "version_b1": VERSION_B1_FEATURES,
    "version_b2": VERSION_B2_FEATURES,
}

REQUIRED_LABEL_COLS: tuple[str, ...] = (
    "open_time_ms",
    "p0",
    "sigma_1m_24h",
    "sigma_h",
    "max_up_z",
    "max_down_z",
    "max_excursion_z",
    "event_any_3pct",
)


@dataclass(slots=True)
class Phase4ModelMatrix:
    """Compact float32 master feature store (168 columns) + mark price grid + Track 2 mask."""

    open_time_ms: np.ndarray
    feature_names: tuple[str, ...]
    name_to_col: dict[str, int]
    X: np.ndarray  # shape (N_master, 168), float32; hist_event_rate_7d overwritten per fold!
    track2_live_mask: np.ndarray  # SOL & BTC live non-frozen book_depth mask
    mark_grid: dict[str, np.ndarray]
    build_sec: float

    def align_to_timestamps(self, target_ts: np.ndarray) -> np.ndarray:
        """Map label-table timestamps into master row indices."""
        pos = np.searchsorted(self.open_time_ms, target_ts)
        if np.any(pos >= self.open_time_ms.size) or not bool(
            np.array_equal(self.open_time_ms[pos], target_ts)
        ):
            raise ValueError("Label timestamps are not a subset of master feature matrix timestamps")
        return pos.astype(np.intp)

    def extract_fold_matrices(
        self,
        cfd: CausalFoldData,
        lbl_to_master: np.ndarray,
        feature_set: str,
        dtype: Any = np.float32,
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        """Slice ``(X_tr, X_te, feat_names)`` with strictly causal per-fold ``hist_event_rate_7d``."""
        feat_names = FEATURE_SET_MAP[feature_set]
        col_idx = [self.name_to_col[n] for n in feat_names]
        tr_m_idx = lbl_to_master[cfd.train_idx]
        te_m_idx = lbl_to_master[cfd.test_idx]

        n_cols = len(col_idx)
        X_tr = np.empty((tr_m_idx.size, n_cols), dtype=dtype)
        X_te = np.empty((te_m_idx.size, n_cols), dtype=dtype)
        for j, ci in enumerate(col_idx):
            X_tr[:, j] = self.X[tr_m_idx, ci]
            X_te[:, j] = self.X[te_m_idx, ci]

        if "hist_event_rate_7d" in feat_names:
            h_col = feat_names.index("hist_event_rate_7d")
            X_tr[:, h_col] = cfd.train_hist_rate_7d.astype(dtype, copy=False)
            X_te[:, h_col] = cfd.test_hist_rate_7d.astype(dtype, copy=False)
        return X_tr, X_te, feat_names


def build_master_feature_matrix(
    data_dir: Path,
    symbol: str = "SOL",
    horizons: tuple[str, ...] = ("5m", "15m", "1h", "4h"),
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    verbose: bool = True,
) -> tuple[Phase4ModelMatrix, dict[str, dict[str, np.ndarray]]]:
    """Load mark price grid, horizon label tables, and the 168-column master feature matrix ONCE."""
    t0 = time.perf_counter()
    hist_dir = data_dir / "historical" / "binance"
    p4_dir = data_dir / "research" / "phase4"
    label_dir = p4_dir / "labels"
    cov_path = p4_dir / "coverage_report.json"

    mark_grid = load_mark_price_grid(
        hist_dir, symbol=symbol, start_ms=start_ms, end_ms=end_ms, start_ym=start_ym, end_ym=end_ym
    )

    labels_by_h: dict[str, dict[str, np.ndarray]] = {}
    master_tbl: pa.Table | None = None
    master_h_min: int = 5
    for h_name in ("5m", "15m", "1h", "4h"):
        if h_name not in horizons:
            continue
        p = label_dir / f"{symbol.lower()}_labels_{h_name}.parquet"
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=[*REQUIRED_LABEL_COLS, "event_any_k"])
        ts = tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        keep = ts <= int(end_ms)
        labels_by_h[h_name] = {c: tbl[c].to_numpy(zero_copy_only=False)[keep] for c in REQUIRED_LABEL_COLS}
        if master_tbl is None or int(np.count_nonzero(keep)) > master_tbl.num_rows:
            master_tbl = tbl.filter(pa.array(keep))
            master_h_min = HORIZONS_MIN[h_name]

    if master_tbl is None or master_tbl.num_rows == 0:
        raise FileNotFoundError(f"No Phase 4 label Parquet files found in {label_dir}")

    master_ts = master_tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)

    # 1. Build 24 Step-6 volatility/clock columns (23 static; hist_event_rate_7d overwritten per fold)
    vol_mat = build_vol_only_features(mark_grid, master_tbl, horizon_min=master_h_min)

    # 2. Build 144 multi-window microstructure/flow/cross-asset/depth columns
    frame = build_phase4_features(
        hist_dir=hist_dir,
        decision_open_time_ms=master_ts,
        symbol=symbol,
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym=start_ym,
        end_ym=end_ym,
        coverage_report_path=cov_path if cov_path.exists() else None,
        verbose=verbose,
    )

    # 3. Assemble contiguous float32 (N_master, 168) matrix matching VERSION_B2_FEATURES order
    all_names = VERSION_B2_FEATURES
    name_to_col = {n: i for i, n in enumerate(all_names)}
    X = np.empty((master_ts.size, len(all_names)), dtype=np.float32)

    vol_idx_map = {n: i for i, n in enumerate(VOL_BASELINE_FEATURES)}
    for col_i, fname in enumerate(all_names):
        if fname in vol_idx_map:
            if fname == "hist_event_rate_7d":
                X[:, col_i] = np.float32(0.05)  # placeholder; ALWAYS overwritten per fold!
            else:
                X[:, col_i] = vol_mat[:, vol_idx_map[fname]].astype(np.float32, copy=False)
        else:
            X[:, col_i] = frame.get(fname)

    live_mask = (frame.depth_is_live & frame.btc_depth_is_live).copy()
    del vol_mat, frame, master_tbl
    gc.collect()
    elapsed = round(time.perf_counter() - t0, 2)
    if verbose:
        print(
            f"[core_common] Master matrix ready: {X.shape[0]:,} x {X.shape[1]} float32 "
            f"({X.nbytes / (1024**2):.1f} MB) | Track 2 live rows: {int(np.count_nonzero(live_mask)):,} ({elapsed:.1f}s)",
            flush=True,
        )
    return (
        Phase4ModelMatrix(
            open_time_ms=master_ts,
            feature_names=all_names,
            name_to_col=name_to_col,
            X=X,
            track2_live_mask=live_mask,
            mark_grid=mark_grid,
            build_sec=elapsed,
        ),
        labels_by_h,
    )


def fit_transform_median_scale(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    clip_z: float = 10.0,
    out_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly train-fit per-column median imputation + z-score scaling (64-bit stats, compact output)."""
    n_cols = int(X_tr.shape[1])
    tr_out = np.empty((X_tr.shape[0], n_cols), dtype=out_dtype)
    te_out = np.empty((X_te.shape[0], n_cols), dtype=out_dtype)

    for j in range(n_cols):
        col_tr = np.asarray(X_tr[:, j], dtype=np.float64)
        fin = np.isfinite(col_tr)
        m_val = float(np.median(col_tr[fin])) if bool(np.any(fin)) else 0.0
        filled_tr = np.where(fin, col_tr, m_val)
        mu = float(np.mean(filled_tr))
        sd = float(np.std(filled_tr))
        if not np.isfinite(sd) or sd < 1e-8:
            sd = 1.0

        tr_out[:, j] = np.clip((filled_tr - mu) / sd, -clip_z, clip_z).astype(out_dtype, copy=False)
        col_te = np.asarray(X_te[:, j], dtype=np.float64)
        filled_te = np.where(np.isfinite(col_te), col_te, m_val)
        te_out[:, j] = np.clip((filled_te - mu) / sd, -clip_z, clip_z).astype(out_dtype, copy=False)

    return tr_out, te_out


def verify_and_load_baseline(data_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify Step 8 frozen spec hash and load Step 8 causal Volatility-Only Baseline scoreboard."""
    p4_dir = data_dir / "research" / "phase4"
    spec_path = p4_dir / "frozen_experiment_spec.json"
    base_path = p4_dir / "baseline" / "causal_vol_baseline_scoreboard.json"

    expected = build_frozen_experiment_spec()
    if spec_path.exists():
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if spec.get("spec_sha256") != expected["spec_sha256"]:
            raise RuntimeError(
                f"Frozen spec SHA-256 mismatch: disk={spec.get('spec_sha256')} vs code={expected['spec_sha256']}"
            )
    else:
        spec = expected

    baseline_sb = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
    return spec, baseline_sb


def assemble_horizon_summary(
    *,
    model_name: str,
    track_label: str,
    feature_set: str,
    horizon_name: str,
    horizon_min: int,
    elapsed_sec: float,
    fold_reports: list[dict[str, Any]],
    y_k: np.ndarray,
    p_k: np.ndarray,
    tf_k: np.ndarray,
    reg: np.ndarray,
    ext: np.ndarray,
    th_2x: np.ndarray,
    th_top5: np.ndarray,
    y_3: np.ndarray | None = None,
    p_3: np.ndarray | None = None,
    y_cls: np.ndarray | None = None,
    p_cls: np.ndarray | None = None,
    y_hu: np.ndarray | None = None,
    p_hu: np.ndarray | None = None,
    y_hd: np.ndarray | None = None,
    p_hd: np.ndarray | None = None,
    y_fh: np.ndarray | None = None,
    p_uf: np.ndarray | None = None,
    exc_z: np.ndarray | None = None,
    q_preds: np.ndarray | None = None,
    surv_probs: np.ndarray | None = None,
    checkpoints: tuple[int, ...] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble standardized Phase 4 evaluation summary identical across all models."""
    clim = float(np.mean(y_k))
    c_br = brier_score(y_k, np.full_like(p_k, clim))
    c_ll = log_loss_binary(y_k, np.full_like(p_k, clim))
    o_br = brier_score(y_k, p_k)
    o_ll = log_loss_binary(y_k, p_k)

    fp_dir_br = fp_dir_acc = None
    if y_fh is not None and p_uf is not None:
        dm = (y_fh == 1) | (y_fh == -1)
        if int(np.count_nonzero(dm)) >= 20:
            y_up = (y_fh[dm] == 1).astype(np.float64)
            fp_dir_br = round(brier_score(y_up, p_uf[dm]), 6)
            fp_dir_acc = round(100.0 * float(np.mean((p_uf[dm] >= 0.5) == (y_up > 0.5))), 2)

    overall: dict[str, Any] = {
        "event_rate_pct": round(100.0 * clim, 3),
        "brier": round(o_br, 6),
        "log_loss": round(o_ll, 6),
        "brier_skill_vs_const_pct": round(100.0 * (c_br - o_br) / max(c_br, 1e-12), 2),
        "log_loss_skill_vs_const_pct": round(100.0 * (c_ll - o_ll) / max(c_ll, 1e-12), 2),
        "brier_3pct": round(brier_score(y_3, p_3), 6) if (y_3 is not None and p_3 is not None) else None,
        "multiclass_log_loss": round(multiclass_log_loss(y_cls, p_cls), 6) if (y_cls is not None and p_cls is not None) else None,
        "multiclass_brier": round(multiclass_brier(y_cls, p_cls), 6) if (y_cls is not None and p_cls is not None) else None,
        "fp_up_touch_brier": round(brier_score(y_hu, p_hu), 6) if (y_hu is not None and p_hu is not None) else None,
        "fp_down_touch_brier": round(brier_score(y_hd, p_hd), 6) if (y_hd is not None and p_hd is not None) else None,
        "fp_up_before_down_brier": fp_dir_br,
        "fp_up_before_down_acc_pct": fp_dir_acc,
        "crps_z": round(crps_from_quantiles(exc_z, q_preds), 6) if (exc_z is not None and q_preds is not None) else None,
        "ibs": round(integrated_brier_score(y_k, tf_k, surv_probs, checkpoints), 6) if (surv_probs is not None and checkpoints is not None) else None,
    }

    summary: dict[str, Any] = {
        "model": model_name,
        "track": track_label,
        "feature_set": feature_set,
        "n_features": len(FEATURE_SET_MAP[feature_set]) if feature_set in FEATURE_SET_MAP else None,
        "horizon": horizon_name,
        "horizon_min": horizon_min,
        "causal_per_fold_k": True,
        "elapsed_sec": round(elapsed_sec, 2),
        "n_folds": len(fold_reports),
        "n_oof_windows": int(y_k.size),
        "overall": overall,
        "regimes": regime_calibration_report(y_k, p_k, reg, ext),
        "warning_2x_prevalence": warning_usefulness_metrics(y_k, p_k, tf_k, horizon_min, th_2x),
        "warning_top5pct_budget": warning_usefulness_metrics(y_k, p_k, tf_k, horizon_min, th_top5),
        "folds": fold_reports,
    }
    if extra_meta:
        summary.update(extra_meta)
    return summary


def compute_track_pairwise_gates(
    results_by_version: dict[str, dict[str, Any]],
    baseline_by_h: dict[str, Any],
    track_key: str,
    horizons: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Run all frozen pairwise A/B comparisons (A vs Base, B1 vs A, B2 vs B1, B1/B2 vs Base)."""
    pairs = (
        [("A_vs_Baseline", "version_a", "baseline"), ("B1_vs_A", "version_b1", "version_a"), ("B1_vs_Baseline", "version_b1", "baseline")]
        if track_key == "track1"
        else [
            ("A_vs_Baseline", "version_a", "baseline"),
            ("B1_vs_A", "version_b1", "version_a"),
            ("B2_vs_B1", "version_b2", "version_b1"),
            ("B2_vs_Baseline", "version_b2", "baseline"),
        ]
    )
    out: dict[str, dict[str, Any]] = {}
    for h_name in horizons:
        h_gates: dict[str, Any] = {}
        for comp_id, cand_k, ref_k in pairs:
            cand_s = results_by_version.get(cand_k, {}).get(h_name)
            ref_s = baseline_by_h.get(h_name) if ref_k == "baseline" else results_by_version.get(ref_k, {}).get(h_name)
            if cand_s is not None and ref_s is not None:
                h_gates[comp_id] = evaluate_pairwise_comparison(cand_s, ref_s, comparison_id=comp_id)
        out[h_name] = h_gates
    return out