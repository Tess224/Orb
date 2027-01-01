"""Step 9B / Kaggle Phase 2: Secret-free prepared Dev bundle exporter, loader & Phase 3 parity checker.

Packages ONLY development-period (<= 2025-06-30) prepared Phase 4 research data
for private Kaggle upload (~380-420 MB vs ~2.8 GB raw Binance archives):
- ``master_matrix_dev.parquet`` (168 float32 causal features + Track 2 live-depth mask)
- ``sol_mark_grid_dev.parquet`` (1-minute SOL mark price high/low/close grid)
- ``sol_labels_{5m,15m,1h,4h}.parquet`` (strictly Dev-filtered minimal label columns)
- ``frozen_experiment_spec.json`` (SHA-256 locked v1.0 spec)
- ``causal_vol_baseline_scoreboard.json`` (Step 8 Track 1 & Track 2 benchmarks)
- ``lightsail_ref_lgbm_t1_version_a_5m.json`` (if present, for Phase 3 parity checks)
- ``bundle_manifest.json`` (file SHA-256 checksums + exact server Python/library versions)

Strictly excludes ``.env``, API keys, passwords, database dumps, and Holdout data.

Run on Lightsail (V1 untouched, ~3 min):
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \
        orb-predictor python -m orb.research.phase4.kaggle_bundle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn

from orb.research.phase4.core_common import (
    REQUIRED_LABEL_COLS,
    Phase4ModelMatrix,
    build_master_feature_matrix,
    verify_and_load_baseline,
)
from orb.research.phase4.coverage_audit import DEV_END_MS, DEV_END_YM, DEV_SOL_START_MS
from orb.research.phase4.experiment_spec import VERSION_B2_FEATURES, build_frozen_experiment_spec
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic

BUNDLE_VERSION = "phase4_kaggle_bundle_v1"
PARITY_METRICS: tuple[str, ...] = (
    "brier",
    "log_loss",
    "brier_3pct",
    "multiclass_log_loss",
    "fp_up_touch_brier",
    "fp_down_touch_brier",
    "fp_up_before_down_brier",
    "crps_z",
)


def current_runtime_versions() -> dict[str, str]:
    """Capture exact Python and scientific library versions for reproducibility."""
    return {
        "python": sys.version.split()[0],
        "lightgbm": str(lgb.__version__),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "scikit_learn": str(sklearn.__version__),
        "pyarrow": str(pa.__version__),
        "pandas": str(pd.__version__),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(payload: dict[str, Any], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    text = json.dumps(payload, indent=2) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return int(path.stat().st_size)


def export_kaggle_bundle(
    data_dir: Path,
    out_dir: Path | None = None,
    symbol: str = "SOL",
    horizons: tuple[str, ...] = ("5m", "15m", "1h", "4h"),
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    min_free_gb: float = 20.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Export a clean, secret-free, Dev-only prepared dataset bundle for Kaggle."""
    t0 = time.perf_counter()
    check_disk_headroom(data_dir, min_free_gb=min_free_gb)
    spec, base_sb = verify_and_load_baseline(data_dir)
    if not base_sb:
        raise FileNotFoundError(
            f"Missing Step 8 causal baseline scoreboard under {data_dir / 'research' / 'phase4' / 'baseline'}"
        )

    bundle_dir = out_dir or (data_dir / "research" / "phase4" / "kaggle_dataset")
    bundle_dir.mkdir(parents=True, exist_ok=True)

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

    # Hard anti-holdout guard: zero timestamps beyond end_ms allowed in bundle
    max_ts = max(
        int(np.max(matrix.open_time_ms)),
        int(np.max(matrix.mark_grid["open_time_ms"])),
        *(int(np.max(cols["open_time_ms"])) for cols in labels_by_h.values()),
    )
    if max_ts > int(end_ms):
        raise RuntimeError(f"Holdout leakage guard triggered: max_ts={max_ts} > end_ms={end_ms}")

    written: list[Path] = []

    # 1. Master 168-col float32 feature matrix + Track 2 live-depth mask
    mat_cols: dict[str, Any] = {
        "open_time_ms": matrix.open_time_ms.astype(np.int64, copy=False),
        "track2_live_mask": matrix.track2_live_mask.astype(bool, copy=False),
    }
    for j, fname in enumerate(matrix.feature_names):
        mat_cols[fname] = matrix.X[:, j]
    p_mat = bundle_dir / "master_matrix_dev.parquet"
    write_parquet_atomic(pa.table(mat_cols), p_mat)
    written.append(p_mat)

    # 2. 1-minute mark price grid (required for exact per-fold barrier crossing times)
    p_grid = bundle_dir / f"{symbol.lower()}_mark_grid_dev.parquet"
    write_parquet_atomic(
        pa.table(
            {
                "open_time_ms": matrix.mark_grid["open_time_ms"].astype(np.int64, copy=False),
                "high": matrix.mark_grid["high"].astype(np.float64, copy=False),
                "low": matrix.mark_grid["low"].astype(np.float64, copy=False),
                "close": matrix.mark_grid["close"].astype(np.float64, copy=False),
            }
        ),
        p_grid,
    )
    written.append(p_grid)

    # 3. Minimal Dev-filtered label tables per horizon
    for h_name, cols in labels_by_h.items():
        p_lbl = bundle_dir / f"{symbol.lower()}_labels_{h_name}.parquet"
        write_parquet_atomic(pa.table({c: cols[c] for c in REQUIRED_LABEL_COLS}), p_lbl)
        written.append(p_lbl)

    # 4. Frozen Step 8 spec + causal baseline scoreboard
    p_spec = bundle_dir / "frozen_experiment_spec.json"
    _write_json_atomic(spec, p_spec)
    written.append(p_spec)

    p_base = bundle_dir / "causal_vol_baseline_scoreboard.json"
    _write_json_atomic(base_sb, p_base)
    written.append(p_base)

    # 5. Optional Lightsail reference checkpoint for Phase 3 parity validation
    ref_src = data_dir / "research" / "phase4" / "models" / "lgbm_cache" / "lgbm_t1_version_a_5m.json"
    if ref_src.exists():
        p_ref = bundle_dir / "lightsail_ref_lgbm_t1_version_a_5m.json"
        shutil.copy2(ref_src, p_ref)
        written.append(p_ref)

    file_meta: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for p in written:
        sz = int(p.stat().st_size)
        total_bytes += sz
        file_meta[p.name] = {"bytes": sz, "sha256": _sha256_file(p)}

    manifest: dict[str, Any] = {
        "bundle_version": BUNDLE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spec_version": spec["spec_version"],
        "spec_sha256": spec["spec_sha256"],
        "symbol": symbol,
        "horizons": list(labels_by_h.keys()),
        "n_master_rows": int(matrix.open_time_ms.size),
        "n_features": int(len(matrix.feature_names)),
        "n_track2_live_rows": int(np.count_nonzero(matrix.track2_live_mask)),
        "dev_end_ms": int(end_ms),
        "max_timestamp_ms": int(max_ts),
        "holdout_strictly_excluded": True,
        "secrets_excluded": True,
        "server_environment": current_runtime_versions(),
        "total_mb": round(total_bytes / (1024.0**2), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "files": file_meta,
    }
    _write_json_atomic(manifest, bundle_dir / "bundle_manifest.json")

    if verbose:
        print(
            f"[kaggle_bundle] Exported {len(written)} allowlisted files ({manifest['total_mb']:.1f} MB) "
            f"-> {bundle_dir} in {manifest['elapsed_sec']:.1f}s",
            flush=True,
        )
        print(f"[kaggle_bundle] Server env: {manifest['server_environment']}", flush=True)
    return manifest


def load_prepared_bundle(
    bundle_dir: Path,
    symbol: str = "SOL",
    horizons: tuple[str, ...] = ("5m", "15m", "1h", "4h"),
    verify_hashes: bool = False,
    verbose: bool = True,
) -> tuple[Phase4ModelMatrix, dict[str, dict[str, np.ndarray]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load pre-built Dev bundle bit-identically into ``Phase4ModelMatrix`` (<4s on Kaggle)."""
    t0 = time.perf_counter()
    manifest_p = bundle_dir / "bundle_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"bundle_manifest.json not found in {bundle_dir}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    expected_spec = build_frozen_experiment_spec()
    spec = json.loads((bundle_dir / "frozen_experiment_spec.json").read_text(encoding="utf-8"))
    if spec.get("spec_sha256") != expected_spec["spec_sha256"]:
        raise RuntimeError(
            f"Frozen spec SHA-256 mismatch: bundle={spec.get('spec_sha256')} vs code={expected_spec['spec_sha256']}"
        )

    if verify_hashes:
        for fname, info in manifest.get("files", {}).items():
            fp = bundle_dir / fname
            if not fp.exists():
                raise FileNotFoundError(f"Missing bundle file: {fp}")
            actual = _sha256_file(fp)
            if actual != info["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch on {fname}: {actual} != {info['sha256']}")

    # Warn cleanly if local runtime library versions differ from Lightsail server
    local_env = current_runtime_versions()
    srv_env = manifest.get("server_environment", {})
    diffs = {k: (srv_env.get(k), local_env.get(k)) for k in srv_env if srv_env.get(k) != local_env.get(k)}
    if verbose and diffs:
        print(f"[kaggle_bundle] NOTE runtime version diff (server -> local): {diffs}", flush=True)

    mat_tbl = pq.read_table(bundle_dir / "master_matrix_dev.parquet")
    master_ts = mat_tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    live_mask = mat_tbl["track2_live_mask"].to_numpy(zero_copy_only=False).astype(bool, copy=True)

    all_names = VERSION_B2_FEATURES
    X = np.empty((master_ts.size, len(all_names)), dtype=np.float32)
    for j, fname in enumerate(all_names):
        X[:, j] = mat_tbl[fname].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

    grid_tbl = pq.read_table(bundle_dir / f"{symbol.lower()}_mark_grid_dev.parquet")
    mark_grid = {
        "open_time_ms": grid_tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False),
        "high": grid_tbl["high"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
        "low": grid_tbl["low"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
        "close": grid_tbl["close"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False),
    }

    labels_by_h: dict[str, dict[str, np.ndarray]] = {}
    for h_name in horizons:
        lp = bundle_dir / f"{symbol.lower()}_labels_{h_name}.parquet"
        if lp.exists():
            lt = pq.read_table(lp, columns=list(REQUIRED_LABEL_COLS))
            labels_by_h[h_name] = {c: lt[c].to_numpy(zero_copy_only=False) for c in REQUIRED_LABEL_COLS}

    base_sb = json.loads((bundle_dir / "causal_vol_baseline_scoreboard.json").read_text(encoding="utf-8"))
    elapsed = round(time.perf_counter() - t0, 2)
    if verbose:
        print(
            f"[kaggle_bundle] Loaded prepared bundle: {X.shape[0]:,} x {X.shape[1]} float32 "
            f"({X.nbytes / (1024**2):.1f} MB) | Track 2 live: {int(np.count_nonzero(live_mask)):,} ({elapsed:.1f}s)",
            flush=True,
        )
    matrix = Phase4ModelMatrix(
        open_time_ms=master_ts,
        feature_names=all_names,
        name_to_col={n: i for i, n in enumerate(all_names)},
        X=X,
        track2_live_mask=live_mask,
        mark_grid=mark_grid,
        build_sec=elapsed,
    )
    return matrix, labels_by_h, spec, base_sb, manifest


def compare_fold_against_reference(
    cand_fold_report: dict[str, Any],
    ref_summary_path: Path,
    abs_tol: float = 5e-4,
) -> dict[str, Any]:
    """Compare one rerun Kaggle fold against a Lightsail reference summary checkpoint."""
    raw = json.loads(ref_summary_path.read_text(encoding="utf-8"))
    ref_summary = raw["summary"] if "summary" in raw else raw
    ref_folds = {f["fold_id"]: f for f in ref_summary.get("folds", [])}
    fid = cand_fold_report["fold_id"]
    if fid not in ref_folds:
        raise KeyError(f"Fold {fid} not found in reference file {ref_summary_path}")
    rf = ref_folds[fid]

    deltas: dict[str, dict[str, Any]] = {}
    max_abs = 0.0
    for m in PARITY_METRICS:
        cv, rv = cand_fold_report.get(m), rf.get(m)
        if cv is not None and rv is not None:
            ad = abs(float(cv) - float(rv))
            max_abs = max(max_abs, ad)
            deltas[m] = {"kaggle": cv, "lightsail": rv, "abs_diff": round(ad, 6)}

    return {
        "fold_id": fid,
        "cfg_match": cand_fold_report.get("best_cfg") == rf.get("best_cfg"),
        "kaggle_cfg": cand_fold_report.get("best_cfg"),
        "lightsail_cfg": rf.get("best_cfg"),
        "kaggle_iters": cand_fold_report.get("iters"),
        "lightsail_iters": rf.get("iters"),
        "max_metric_abs_diff": round(max_abs, 6),
        "abs_tol": abs_tol,
        "parity_pass": bool(max_abs <= abs_tol),
        "metrics": deltas,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export clean, secret-free Phase 4 Dev bundle for Kaggle.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--horizons", default="5m,15m,1h,4h")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args(argv)

    if args.data_dir is None:
        from orb.core.config import get_settings

        data_dir = get_settings().orb_data_dir
    else:
        data_dir = args.data_dir

    horizons = tuple(h.strip() for h in args.horizons.split(",") if h.strip())
    manifest = export_kaggle_bundle(
        data_dir=data_dir,
        out_dir=args.out_dir,
        symbol=args.symbol,
        horizons=horizons,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))
    print(f"Files packaged ({len(manifest['files'])}): {list(manifest['files'].keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())