"""Build and save strictly causal Phase 2 feature tables (hourly + touch-reversal).

Outputs (Zstd-compressed Parquet under data/research/):
- hourly_features.parquet          (BTC, ETH, SOL hourly clues across 2023-2026)
- touch_features_1h.parquet        (minute-level reversal clues for 1h touches)
- touch_features_4h.parquet        (minute-level reversal clues for 4h touches)
- touch_features_24h.parquet       (minute-level reversal clues for 24h touches)

Holdout blindness: prints feature health ONLY on development data (< 2026-07-01 UTC).

Run on AWS Lightsail:
    sudo docker compose run --rm --no-deps recorder python -m orb.research.build_features
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from orb.core.config import get_settings
from orb.research.features import (
    FEATURE_SETS,
    TOUCH_FEATURES,
    attach_cross_market_features,
    compute_hourly_features_from_frame,
    compute_touch_features_from_arrays,
    load_hourly_feature_inputs,
)

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (1, 4, 24)


def _write_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.name}.tmp"
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out_path)


def _load_1m_kline_and_5m_oi_arrays(
    hist_root: Path,
    symbol: str,
    end_before_utc: datetime,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    end_ms = int(end_before_utc.astimezone(timezone.utc).timestamp() * 1000)
    k_glob = hist_root / "klines_1m" / f"symbol={symbol}" / "*.parquet"
    o_glob = hist_root / "metrics_5m" / f"symbol={symbol}" / "*.parquet"

    con = duckdb.connect()
    try:
        dk = con.execute(
            f"""
            SELECT open_time_ms, open, high, low, close, volume_quote, taker_buy_quote
            FROM read_parquet('{k_glob}')
            WHERE open_time_ms < {end_ms} AND close > 0
            ORDER BY open_time_ms
            """
        ).df()
        do = con.execute(
            f"""
            SELECT time_ms, sum_open_interest_value AS oi_value
            FROM read_parquet('{o_glob}')
            WHERE time_ms <= {end_ms} AND sum_open_interest_value IS NOT NULL
            ORDER BY time_ms
            """
        ).df()
    finally:
        con.close()

    return (
        dk["open_time_ms"].to_numpy(dtype=np.int64),
        dk["open"].to_numpy(dtype=np.float64),
        dk["high"].to_numpy(dtype=np.float64),
        dk["low"].to_numpy(dtype=np.float64),
        dk["close"].to_numpy(dtype=np.float64),
        dk["volume_quote"].to_numpy(dtype=np.float64),
        dk["taker_buy_quote"].to_numpy(dtype=np.float64),
        do["time_ms"].to_numpy(dtype=np.int64),
        do["oi_value"].to_numpy(dtype=np.float64),
    )


def main() -> None:
    settings = get_settings()
    hist_root = settings.orb_data_dir / "historical" / "binance"
    out_dir = settings.orb_data_dir / "research"

    holdout_start_ms = int(settings.holdout_start_utc.timestamp() * 1000)
    end_before = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)

    print("=" * 76)
    print("ORB PHASE 2 — STEP 2.4A: BUILD CAUSAL HOURLY & TOUCH-REVERSAL FEATURES")
    print("Holdout (Jul-Dec 2026) : BLIND (features built causally; stats NOT printed)")
    print("=" * 76)

    # 1. Build hourly feature table per coin, then attach BTC cross-market context
    hourly_parts: list[pd.DataFrame] = []
    for sym in SYMBOLS:
        print(f"[1/2] Building hourly features for {sym}...")
        raw_df = load_hourly_feature_inputs(
            hist_root=hist_root,
            symbol=sym,
            end_before_utc=end_before,
            min_minutes_per_hour=settings.min_minutes_per_valid_hour,
        )
        hourly_parts.append(compute_hourly_features_from_frame(raw_df))

    hourly_all = attach_cross_market_features(pd.concat(hourly_parts, ignore_index=True))
    hourly_all = hourly_all.sort_values(["decision_time_ms", "symbol"]).reset_index(drop=True)
    _write_parquet_atomic(hourly_all, out_dir / "hourly_features.parquet")

    # Report completeness strictly on development rows (< 2026-07-01 UTC)
    dev_hourly = hourly_all[hourly_all["decision_time_ms"] < holdout_start_ms]
    print(f"\nSaved hourly_features.parquet ({len(FEATURE_SETS['model_e_full'])} features)")
    print(f"Development rows (< 2026-07-01 UTC): {len(dev_hourly):,d}\n")
    print(f"  {'Feature Bundle':<20} | {'Count':>5} | {'Avg Non-Null % (Dev)':>20}")
    print("  " + "-" * 52)
    for name, cols in FEATURE_SETS.items():
        non_null_pct = float(dev_hourly[list(cols)].notna().mean().mean()) * 100.0
        print(f"  {name:<20} | {len(cols):5d} | {non_null_pct:19.1f}%")

    # 2. Build minute-level touch-reversal features aligned with Step 2.3 touch_events
    touch_frames: dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        t_path = out_dir / f"touch_events_{h}h.parquet"
        if not t_path.exists():
            raise FileNotFoundError(
                f"Missing {t_path}. Run Step 2.3 (python -m orb.research.build_labels) first."
            )
        touch_frames[h] = pd.read_parquet(t_path)

    touch_out_by_h: dict[int, list[pd.DataFrame]] = {h: [] for h in HORIZONS}
    for sym in SYMBOLS:
        print(f"\n[2/2] Building minute-level touch features for {sym}...")
        arrays = _load_1m_kline_and_5m_oi_arrays(hist_root, sym, end_before)
        sym_ctx = hourly_all[hourly_all["symbol"] == sym]

        for h in HORIZONS:
            sub_t = touch_frames[h]
            sub_t = sub_t[sub_t["symbol"] == sym].reset_index(drop=True)
            tf = compute_touch_features_from_arrays(
                touches_df=sub_t,
                horizon_hours=h,
                k_ts=arrays[0],
                k_open=arrays[1],
                k_high=arrays[2],
                k_low=arrays[3],
                k_close=arrays[4],
                k_vol_quote=arrays[5],
                k_buy_quote=arrays[6],
                oi_ts=arrays[7],
                oi_val=arrays[8],
                hourly_ctx=sym_ctx,
            )
            touch_out_by_h[h].append(tf)

    print("\nTouch-Reversal Feature Completeness (Dev only, < 2026-07-01 UTC):")
    for h in HORIZONS:
        full_tf = pd.concat(touch_out_by_h[h], ignore_index=True).sort_values(
            ["decision_time_ms", "symbol"]
        )
        _write_parquet_atomic(full_tf, out_dir / f"touch_features_{h}h.parquet")
        dev_tf = full_tf[full_tf["decision_time_ms"] < holdout_start_ms]
        pct = float(dev_tf[list(TOUCH_FEATURES)].notna().mean().mean()) * 100.0
        print(
            f"  touch_features_{h}h.parquet : {len(dev_tf):7,d} dev touches | "
            f"{len(TOUCH_FEATURES)} features | {pct:.1f}% non-null"
        )

    print("\nStep 2.4A feature build complete!")


if __name__ == "__main__":
    main()