"""Step 5 (Phase 4): Causal volatility-scaled k-sigma event labels & excursions.

Implements the frozen Phase 4 event definitions independently for all 4 horizons
(5m, 15m, 1h, 4h) on Binance SOLUSDT 1-minute Mark Price (``mark_klines_1m``):
- Causal 24-hour realized volatility ruler strictly prior to decision time ``t0``.
- Solves ``k_H`` independently per horizon on the Development period
  (``2020-09-14 -> 2025-06-30``) so ~5.0% of windows qualify, then freezes ``k_H``
  and calm/normal/wild volatility cutoffs in ``frozen_event_thresholds.json``.
- Records directional excursions, 4-class outcomes, first-hit side (marking
  same-minute ties honestly as ambiguous), exact 1-minute time-to-hit (for
  Survival Analysis), reversal flags, and fixed 1%/2%/3%/5% secondary targets.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.event_labels
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orb.core.config import get_settings
from orb.research.phase4.coverage_audit import (
    DEV_END_MS,
    DEV_END_YM,
    DEV_SOL_START_MS,
    list_monthly_parquets,
)
from orb.research.phase4.historical_parsers import check_disk_headroom, write_parquet_atomic

HORIZONS_MIN: dict[str, int] = {
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "4h": 240,
}

TARGET_EVENT_RATE = 0.05
DECISION_STEP_MIN = 5
RV_LOOKBACK_MIN = 1440       # 24-hour strictly causal realized volatility ruler
RV_MIN_VALID_RETURNS = 1380  # >= 95.8% of trailing 24h 1m returns required
WARMUP_MIN = 7 * 1440        # 7 days warmup (aligns cleanly with Step 6 HAR-RV baseline)
SIGMA_FLOOR = 1e-6

# Event class codes: 0=none, 1=up_only, 2=down_only, 3=both
# First-hit codes  : 0=none, 1=up_first, -1=down_first, 2=same_minute_ambiguous
# Vol regime codes : 0=calm (<p33), 1=normal [p33,p67), 2=wild (>=p67)
PHASE4_LABEL_SCHEMA = pa.schema(
    [
        ("open_time_ms", pa.int64()),
        ("p0", pa.float64()),
        ("sigma_1m_24h", pa.float64()),
        ("sigma_h", pa.float64()),
        ("theta_k", pa.float64()),
        ("vol_regime", pa.int8()),
        ("vol_extreme", pa.bool_()),
        ("max_up", pa.float64()),
        ("max_down", pa.float64()),
        ("max_excursion", pa.float64()),
        ("max_up_z", pa.float64()),
        ("max_down_z", pa.float64()),
        ("max_excursion_z", pa.float64()),
        ("terminal_ret", pa.float64()),
        ("time_to_max_up_min", pa.int16()),
        ("time_to_max_down_min", pa.int16()),
        ("hit_up_k", pa.bool_()),
        ("hit_down_k", pa.bool_()),
        ("event_any_k", pa.bool_()),
        ("event_class_k", pa.int8()),
        ("first_hit_k", pa.int8()),
        ("time_to_up_k_min", pa.int16()),
        ("time_to_down_k_min", pa.int16()),
        ("time_to_first_k_min", pa.int16()),
        ("reversed_k", pa.bool_()),
        ("hit_up_3pct", pa.bool_()),
        ("hit_down_3pct", pa.bool_()),
        ("event_any_3pct", pa.bool_()),
        ("first_hit_3pct", pa.int8()),
        ("time_to_first_3pct_min", pa.int16()),
        ("event_any_1pct", pa.bool_()),
        ("event_any_2pct", pa.bool_()),
        ("event_any_5pct", pa.bool_()),
    ]
)


def load_mark_price_grid(
    hist_dir: Path,
    symbol: str = "SOL",
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
) -> dict[str, np.ndarray]:
    """Load 1-minute Binance Mark Price onto a contiguous minute grid with NaN gaps."""
    files = list_monthly_parquets(hist_dir, "mark_klines_1m", symbol, start_ym=start_ym, end_ym=end_ym)
    if not files:
        raise FileNotFoundError(f"No mark_klines_1m Parquet files found for {symbol} in {hist_dir}")

    # Align end_ms down to exact minute open timestamp
    end_open_ms = (end_ms // 60_000) * 60_000
    n_slots = int((end_open_ms - start_ms) // 60_000) + 1
    if n_slots <= 0:
        raise ValueError("Invalid grid start_ms/end_ms range")

    ts_grid = start_ms + np.arange(n_slots, dtype=np.int64) * 60_000
    high = np.full(n_slots, np.nan, dtype=np.float64)
    low = np.full(n_slots, np.nan, dtype=np.float64)
    close = np.full(n_slots, np.nan, dtype=np.float64)

    for p in files:
        tbl = pq.read_table(p, columns=["open_time_ms", "high", "low", "close"])
        if tbl.num_rows == 0:
            continue
        ts = tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        mask = (ts >= start_ms) & (ts <= end_open_ms)
        if not bool(np.any(mask)):
            continue
        idx = ((ts[mask] - start_ms) // 60_000).astype(np.intp)
        high[idx] = tbl["high"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[mask]
        low[idx] = tbl["low"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[mask]
        close[idx] = tbl["close"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[mask]

    return {"open_time_ms": ts_grid, "high": high, "low": low, "close": close}


def compute_causal_rv_1m(
    close: np.ndarray,
    lookback_min: int = RV_LOOKBACK_MIN,
    min_valid_returns: int = RV_MIN_VALID_RETURNS,
) -> np.ndarray:
    """Compute strictly causal trailing 24h per-minute RV known at each bar open ``i``.

    Uses ONLY completed 1m log returns ``r[i - lookback_min .. i - 1]`` where
    ``r[t] = log(close[t] / close[t - 1])``, so nothing at or after ``i`` is touched.
    """
    n = int(close.size)
    sigma = np.full(n, np.nan, dtype=np.float64)
    if n <= lookback_min:
        return sigma

    pos_valid = np.isfinite(close) & (close > 0.0)
    ret_valid = np.zeros(n, dtype=np.int64)
    ret_sq = np.zeros(n, dtype=np.float64)

    pair_ok = pos_valid[1:] & pos_valid[:-1]
    idx_ok = np.flatnonzero(pair_ok) + 1
    if idx_ok.size > 0:
        lr = np.log(close[idx_ok] / close[idx_ok - 1])
        ret_sq[idx_ok] = lr * lr
        ret_valid[idx_ok] = 1

    cs_sq = np.concatenate(([0.0], np.cumsum(ret_sq)))
    cs_cnt = np.concatenate(([0], np.cumsum(ret_valid)))

    # At decision slot i, strictly past returns are indices [i - lookback_min .. i - 1]
    sum_sq = np.maximum(cs_sq[lookback_min:n] - cs_sq[0 : n - lookback_min], 0.0)
    cnt = cs_cnt[lookback_min:n] - cs_cnt[0 : n - lookback_min]
    ok = cnt >= min_valid_returns

    out_slice = np.full(n - lookback_min, np.nan, dtype=np.float64)
    out_slice[ok] = np.maximum(np.sqrt(sum_sq[ok] / cnt[ok]), SIGMA_FLOOR)
    sigma[lookback_min:n] = out_slice
    return sigma


def _classify_first_hit(
    hit_up: np.ndarray,
    hit_dn: np.ndarray,
    t_up: np.ndarray,
    t_dn: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(first_hit_code, time_to_first_min)`` with honest same-minute ties."""
    n = hit_up.size
    first_hit = np.zeros(n, dtype=np.int8)
    t_first = np.full(n, -1, dtype=np.int16)

    only_up = hit_up & (~hit_dn)
    only_dn = hit_dn & (~hit_up)
    both = hit_up & hit_dn

    first_hit[only_up] = 1
    t_first[only_up] = t_up[only_up]

    first_hit[only_dn] = -1
    t_first[only_dn] = t_dn[only_dn]

    if bool(np.any(both)):
        up_first = both & (t_up < t_dn)
        dn_first = both & (t_dn < t_up)
        tie = both & (t_up == t_dn)
        first_hit[up_first] = 1
        t_first[up_first] = t_up[up_first]
        first_hit[dn_first] = -1
        t_first[dn_first] = t_dn[dn_first]
        first_hit[tie] = 2
        t_first[tie] = t_up[tie]

    return first_hit, t_first


def compute_horizon_labels(
    grid: dict[str, np.ndarray],
    sigma_1m: np.ndarray,
    horizon_min: int,
    step_min: int = DECISION_STEP_MIN,
    warmup_min: int = WARMUP_MIN,
    target_event_rate: float = TARGET_EVENT_RATE,
    frozen_k: float | None = None,
    frozen_vol_cutoffs: dict[str, float] | None = None,
    chunk_size: int = 10_000,
) -> tuple[pa.Table, float, dict[str, float]]:
    """Build all Phase 4 excursion, timing, and event labels for one horizon."""
    ts = grid["open_time_ms"]
    high = grid["high"]
    low = grid["low"]
    close = grid["close"]
    n_grid = int(ts.size)

    # Candidate decision slots aligned to exact UTC multiples of step_min
    step_ms = step_min * 60_000
    all_idx = np.arange(max(warmup_min, 1), n_grid - horizon_min + 1, dtype=np.intp)
    aligned_idx = all_idx[(ts[all_idx] % step_ms) == 0]

    bar_valid = (
        np.isfinite(high) & np.isfinite(low) & np.isfinite(close)
        & (high > 0.0) & (low > 0.0) & (close > 0.0)
    )
    cs_valid = np.concatenate(([0], np.cumsum(bar_valid.astype(np.int64))))

    # Valid iff P0 (bar i-1) valid, causal sigma finite, and all H future bars valid
    fut_complete = (cs_valid[aligned_idx + horizon_min] - cs_valid[aligned_idx]) == horizon_min
    valid_mask = bar_valid[aligned_idx - 1] & np.isfinite(sigma_1m[aligned_idx]) & fut_complete
    dec_idx = aligned_idx[valid_mask]
    n_dec = int(dec_idx.size)
    if n_dec == 0:
        raise ValueError(f"No valid decision windows for horizon={horizon_min}m")

    open_time_ms = ts[dec_idx]
    p0 = close[dec_idx - 1]
    sig_1m_dec = sigma_1m[dec_idx]
    sigma_h = sig_1m_dec * math.sqrt(float(horizon_min))
    p_end = close[dec_idx + horizon_min - 1]
    terminal_ret = (p_end - p0) / p0

    # Pass 1: chunked zero-copy sliding windows for max_up, max_down, argmax/argmin
    hi_views = np.lib.stride_tricks.sliding_window_view(high, horizon_min)
    lo_views = np.lib.stride_tricks.sliding_window_view(low, horizon_min)

    max_up = np.empty(n_dec, dtype=np.float64)
    max_down = np.empty(n_dec, dtype=np.float64)
    t_max_up = np.empty(n_dec, dtype=np.int16)
    t_max_down = np.empty(n_dec, dtype=np.int16)

    for start in range(0, n_dec, chunk_size):
        end = min(start + chunk_size, n_dec)
        c_idx = dec_idx[start:end]
        p0_c = p0[start:end]
        hi_w = hi_views[c_idx]
        lo_w = lo_views[c_idx]

        arg_hi = np.argmax(hi_w, axis=1)
        arg_lo = np.argmin(lo_w, axis=1)
        row_arange = np.arange(end - start, dtype=np.intp)
        peak_hi = hi_w[row_arange, arg_hi]
        trough_lo = lo_w[row_arange, arg_lo]

        max_up[start:end] = np.maximum((peak_hi - p0_c) / p0_c, 0.0)
        max_down[start:end] = np.maximum((p0_c - trough_lo) / p0_c, 0.0)
        t_max_up[start:end] = (arg_hi + 1).astype(np.int16)
        t_max_down[start:end] = (arg_lo + 1).astype(np.int16)

    max_excursion = np.maximum(max_up, max_down)
    max_up_z = max_up / sigma_h
    max_down_z = max_down / sigma_h
    max_excursion_z = max_excursion / sigma_h

    # Solve or apply frozen k_H and volatility regime cutoffs
    k_val = (
        float(frozen_k)
        if frozen_k is not None
        else round(float(np.quantile(max_excursion_z, 1.0 - target_event_rate)), 6)
    )
    if frozen_vol_cutoffs is not None:
        vol_cutoffs = dict(frozen_vol_cutoffs)
    else:
        vol_cutoffs = {
            "p33": round(float(np.quantile(sig_1m_dec, 1.0 / 3.0)), 8),
            "p67": round(float(np.quantile(sig_1m_dec, 2.0 / 3.0)), 8),
            "p90": round(float(np.quantile(sig_1m_dec, 0.90)), 8),
        }

    theta_k = k_val * sigma_h
    vol_regime = np.where(
        sig_1m_dec < vol_cutoffs["p33"],
        0,
        np.where(sig_1m_dec < vol_cutoffs["p67"], 1, 2),
    ).astype(np.int8)
    vol_extreme = sig_1m_dec >= vol_cutoffs["p90"]

    # Pass 2: exact first-hit timing for dynamic theta_k and fixed 3% target
    hit_up_k = np.empty(n_dec, dtype=bool)
    hit_dn_k = np.empty(n_dec, dtype=bool)
    t_up_k = np.empty(n_dec, dtype=np.int16)
    t_dn_k = np.empty(n_dec, dtype=np.int16)

    hit_up_3 = np.empty(n_dec, dtype=bool)
    hit_dn_3 = np.empty(n_dec, dtype=bool)
    t_up_3 = np.empty(n_dec, dtype=np.int16)
    t_dn_3 = np.empty(n_dec, dtype=np.int16)

    for start in range(0, n_dec, chunk_size):
        end = min(start + chunk_size, n_dec)
        c_idx = dec_idx[start:end]
        p0_c = p0[start:end, None]
        th_c = theta_k[start:end, None]
        hi_w = hi_views[c_idx]
        lo_w = lo_views[c_idx]

        # Dynamic k-sigma barrier hits
        up_m = hi_w >= p0_c * (1.0 + th_c)
        dn_m = lo_w <= p0_c * (1.0 - th_c)
        hu = up_m.any(axis=1)
        hd = dn_m.any(axis=1)
        hit_up_k[start:end] = hu
        hit_dn_k[start:end] = hd
        t_up_k[start:end] = np.where(hu, np.argmax(up_m, axis=1) + 1, -1).astype(np.int16)
        t_dn_k[start:end] = np.where(hd, np.argmax(dn_m, axis=1) + 1, -1).astype(np.int16)

        # Fixed 3% secondary barrier hits
        up3_m = hi_w >= p0_c * 1.03
        dn3_m = lo_w <= p0_c * 0.97
        hu3 = up3_m.any(axis=1)
        hd3 = dn3_m.any(axis=1)
        hit_up_3[start:end] = hu3
        hit_dn_3[start:end] = hd3
        t_up_3[start:end] = np.where(hu3, np.argmax(up3_m, axis=1) + 1, -1).astype(np.int16)
        t_dn_3[start:end] = np.where(hd3, np.argmax(dn3_m, axis=1) + 1, -1).astype(np.int16)

    event_any_k = hit_up_k | hit_dn_k
    event_class_k = np.where(
        hit_up_k & hit_dn_k,
        3,
        np.where(hit_up_k, 1, np.where(hit_dn_k, 2, 0)),
    ).astype(np.int8)
    first_hit_k, t_first_k = _classify_first_hit(hit_up_k, hit_dn_k, t_up_k, t_dn_k)

    reversed_k = (
        (event_class_k == 3)
        | ((event_class_k == 1) & (terminal_ret < 0.5 * theta_k))
        | ((event_class_k == 2) & (terminal_ret > -0.5 * theta_k))
    )

    event_any_3 = hit_up_3 | hit_dn_3
    first_hit_3, t_first_3 = _classify_first_hit(hit_up_3, hit_dn_3, t_up_3, t_dn_3)

    table = pa.table(
        {
            "open_time_ms": open_time_ms,
            "p0": p0,
            "sigma_1m_24h": sig_1m_dec,
            "sigma_h": sigma_h,
            "theta_k": theta_k,
            "vol_regime": vol_regime,
            "vol_extreme": vol_extreme,
            "max_up": max_up,
            "max_down": max_down,
            "max_excursion": max_excursion,
            "max_up_z": max_up_z,
            "max_down_z": max_down_z,
            "max_excursion_z": max_excursion_z,
            "terminal_ret": terminal_ret,
            "time_to_max_up_min": t_max_up,
            "time_to_max_down_min": t_max_down,
            "hit_up_k": hit_up_k,
            "hit_down_k": hit_dn_k,
            "event_any_k": event_any_k,
            "event_class_k": event_class_k,
            "first_hit_k": first_hit_k,
            "time_to_up_k_min": t_up_k,
            "time_to_down_k_min": t_dn_k,
            "time_to_first_k_min": t_first_k,
            "reversed_k": reversed_k,
            "hit_up_3pct": hit_up_3,
            "hit_down_3pct": hit_dn_3,
            "event_any_3pct": event_any_3,
            "first_hit_3pct": first_hit_3,
            "time_to_first_3pct_min": t_first_3,
            "event_any_1pct": max_excursion >= 0.01,
            "event_any_2pct": max_excursion >= 0.02,
            "event_any_5pct": max_excursion >= 0.05,
        },
        schema=PHASE4_LABEL_SCHEMA,
    )
    return table, k_val, vol_cutoffs


def summarize_horizon_labels(
    table: pa.Table,
    horizon_name: str,
    horizon_min: int,
    k_val: float,
    parquet_bytes: int,
) -> dict[str, Any]:
    """Compute diagnostic distribution, regime balance, and yearly stability stats."""
    n = table.num_rows
    ev = table["event_any_k"].to_numpy(zero_copy_only=False)
    cls = table["event_class_k"].to_numpy(zero_copy_only=False)
    fh = table["first_hit_k"].to_numpy(zero_copy_only=False)
    tf = table["time_to_first_k_min"].to_numpy(zero_copy_only=False)
    rev = table["reversed_k"].to_numpy(zero_copy_only=False)
    th = table["theta_k"].to_numpy(zero_copy_only=False)
    reg = table["vol_regime"].to_numpy(zero_copy_only=False)
    ext = table["vol_extreme"].to_numpy(zero_copy_only=False)
    ev1 = table["event_any_1pct"].to_numpy(zero_copy_only=False)
    ev2 = table["event_any_2pct"].to_numpy(zero_copy_only=False)
    ev3 = table["event_any_3pct"].to_numpy(zero_copy_only=False)
    ev5 = table["event_any_5pct"].to_numpy(zero_copy_only=False)
    ts = table["open_time_ms"].to_numpy(zero_copy_only=False)

    n_ev = int(np.count_nonzero(ev))
    reg_names = {0: "calm", 1: "normal", 2: "wild"}
    by_regime: dict[str, dict[str, Any]] = {}
    for code, rname in reg_names.items():
        rm = reg == code
        cnt = int(np.count_nonzero(rm))
        ev_cnt = int(np.count_nonzero(ev & rm))
        ev3_cnt = int(np.count_nonzero(ev3 & rm))
        by_regime[rname] = {
            "windows": cnt,
            "events_k": ev_cnt,
            "rate_k_pct": round(100.0 * ev_cnt / max(cnt, 1), 2),
            "rate_3pct": round(100.0 * ev3_cnt / max(cnt, 1), 2),
        }
    ext_cnt = int(np.count_nonzero(ext))
    ext_ev = int(np.count_nonzero(ev & ext))
    by_regime["extreme_top10"] = {
        "windows": ext_cnt,
        "events_k": ext_ev,
        "rate_k_pct": round(100.0 * ext_ev / max(ext_cnt, 1), 2),
        "rate_3pct": round(100.0 * int(np.count_nonzero(ev3 & ext)) / max(ext_cnt, 1), 2),
    }

    # Yearly stability comparison (k-sigma vs fixed 3%)
    years = np.array([datetime.fromtimestamp(int(t) / 1000.0, tz=timezone.utc).year for t in ts], dtype=np.int32)
    by_year: dict[str, dict[str, Any]] = {}
    for yr in sorted(int(y) for y in np.unique(years)):
        ym = years == yr
        cnt = int(np.count_nonzero(ym))
        by_year[str(yr)] = {
            "windows": cnt,
            "rate_k_pct": round(100.0 * int(np.count_nonzero(ev & ym)) / max(cnt, 1), 2),
            "rate_3pct": round(100.0 * int(np.count_nonzero(ev3 & ym)) / max(cnt, 1), 2),
        }

    return {
        "horizon": horizon_name,
        "horizon_min": horizon_min,
        "frozen_k": k_val,
        "windows": n,
        "parquet_mb": round(parquet_bytes / (1024.0**2), 2),
        "theta_k_pct": {
            "p10": round(100.0 * float(np.percentile(th, 10)), 3),
            "median": round(100.0 * float(np.median(th)), 3),
            "p90": round(100.0 * float(np.percentile(th, 90)), 3),
        },
        "events_k": n_ev,
        "event_rate_k_pct": round(100.0 * n_ev / max(n, 1), 3),
        "classes_k_pct": {
            "none": round(100.0 * int(np.count_nonzero(cls == 0)) / max(n, 1), 3),
            "up_only": round(100.0 * int(np.count_nonzero(cls == 1)) / max(n, 1), 3),
            "down_only": round(100.0 * int(np.count_nonzero(cls == 2)) / max(n, 1), 3),
            "both": round(100.0 * int(np.count_nonzero(cls == 3)) / max(n, 1), 3),
        },
        "ambiguous_same_min_pct_of_events": round(
            100.0 * int(np.count_nonzero(fh == 2)) / max(n_ev, 1), 3
        ),
        "reversed_pct_of_events": round(100.0 * int(np.count_nonzero(rev & ev)) / max(n_ev, 1), 2),
        "median_time_to_hit_min": round(float(np.median(tf[ev])), 1) if n_ev > 0 else None,
        "fixed_pct_rates": {
            "1pct": round(100.0 * int(np.count_nonzero(ev1)) / max(n, 1), 2),
            "2pct": round(100.0 * int(np.count_nonzero(ev2)) / max(n, 1), 2),
            "3pct": round(100.0 * int(np.count_nonzero(ev3)) / max(n, 1), 2),
            "5pct": round(100.0 * int(np.count_nonzero(ev5)) / max(n, 1), 2),
        },
        "by_regime": by_regime,
        "by_year": by_year,
    }


def build_all_dev_labels(
    data_dir: Path,
    symbol: str = "SOL",
    min_free_gb: float = 20.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and freeze Development-period labels for all 4 Phase 4 horizons."""
    t0 = time.perf_counter()
    check_disk_headroom(data_dir, min_free_gb=min_free_gb)
    hist_dir = data_dir / "historical" / "binance"
    out_dir = data_dir / "research" / "phase4"
    label_dir = out_dir / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    grid = load_mark_price_grid(hist_dir, symbol=symbol)
    sigma_1m = compute_causal_rv_1m(grid["close"])

    # Freeze one common set of volatility regime cutoffs from the 4h decision grid
    frozen_cutoffs: dict[str, float] | None = None
    frozen_k_map: dict[str, float] = {}
    summaries: dict[str, Any] = {}

    # Process 4h first so its valid Dev vol cutoffs anchor all horizons consistently
    ordered_horizons = ("4h", "1h", "15m", "5m")
    for h_name in ordered_horizons:
        h_min = HORIZONS_MIN[h_name]
        tbl, k_val, cutoffs = compute_horizon_labels(
            grid,
            sigma_1m,
            horizon_min=h_min,
            frozen_k=None,
            frozen_vol_cutoffs=frozen_cutoffs,
        )
        if frozen_cutoffs is None:
            frozen_cutoffs = cutoffs
        frozen_k_map[h_name] = k_val
        pq_path = label_dir / f"{symbol.lower()}_labels_{h_name}.parquet"
        pq_bytes = write_parquet_atomic(tbl, pq_path)
        summaries[h_name] = summarize_horizon_labels(tbl, h_name, h_min, k_val, pq_bytes)

    frozen_spec = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": symbol,
        "reference_price": "binance_mark_klines_1m",
        "dev_window": {"start_utc": "2020-09-21T07:00:00Z", "end_utc": "2025-06-30T23:59:00Z"},
        "decision_step_min": DECISION_STEP_MIN,
        "rv_lookback_min": RV_LOOKBACK_MIN,
        "warmup_min": WARMUP_MIN,
        "target_event_rate": TARGET_EVENT_RATE,
        "k_by_horizon": {h: frozen_k_map[h] for h in ("5m", "15m", "1h", "4h")},
        "vol_1m_24h_cutoffs": frozen_cutoffs,
    }

    summary_report = {
        "generated_at_utc": frozen_spec["frozen_at_utc"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "disk_free_gb": check_disk_headroom(data_dir, min_free_gb=min_free_gb),
        "frozen_thresholds": frozen_spec,
        "horizons": {h: summaries[h] for h in ("5m", "15m", "1h", "4h")},
    }

    (out_dir / "frozen_event_thresholds.json").write_text(
        json.dumps(frozen_spec, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "label_summary.json").write_text(
        json.dumps(summary_report, indent=2) + "\n", encoding="utf-8"
    )
    return frozen_spec, summary_report


def format_label_report(summary: dict[str, Any]) -> str:
    """Render Step 5 frozen thresholds, regime balance, and yearly stability."""
    ft = summary["frozen_thresholds"]
    total_mb = sum(h["parquet_mb"] for h in summary["horizons"].values())
    lines = [
        "=" * 96,
        "PHASE 4 STEP 5 — FROZEN k-SIGMA EVENT LABELS & EXCURSIONS (DEV: 2020-09-21 -> 2025-06-30)",
        f"Built in {summary['elapsed_sec']:.1f}s | Labels Disk: {total_mb:.1f} MB | Free: {summary['disk_free_gb']:.1f} GB",
        "=" * 96,
        "\n1. FROZEN k_H THRESHOLDS & 4-CLASS OUTCOMES (TARGET = 5.0% SIGNIFICANT EVENTS)",
        f"  {'Hor':<4} | {'k_H':>7} | {'Med th%':>7} | {'Windows':>8} | {'Ev%':>6} | "
        f"{'Up%':>6} | {'Dn%':>6} | {'Both%':>6} | {'Rev|Ev':>6} | {'MedHit':>6} | {'3%Ev':>6}",
        "  " + "-" * 96,
    ]
    for h_name in ("5m", "15m", "1h", "4h"):
        h = summary["horizons"][h_name]
        c = h["classes_k_pct"]
        lines.append(
            f"  {h_name:<4} | {h['frozen_k']:7.4f} | {h['theta_k_pct']['median']:6.2f}% | "
            f"{h['windows']:8,d} | {h['event_rate_k_pct']:5.2f}% | "
            f"{c['up_only']:5.2f}% | {c['down_only']:5.2f}% | {c['both']:5.2f}% | "
            f"{h['reversed_pct_of_events']:5.1f}% | {h['median_time_to_hit_min']:5.1f}m | "
            f"{h['fixed_pct_rates']['3pct']:5.2f}%"
        )

    lines.append("\n2. REGIME STABILITY (k-SIGMA EVENT RATE % vs FIXED 3% RATE %)")
    vc = ft["vol_1m_24h_cutoffs"]
    lines.append(
        f"  Frozen 24h 1m-RV cutoffs: calm < {vc['p33']*100:.4f}%, "
        f"wild >= {vc['p67']*100:.4f}%, extreme(top10%) >= {vc['p90']*100:.4f}%"
    )
    for h_name in ("5m", "15m", "1h", "4h"):
        r = summary["horizons"][h_name]["by_regime"]
        lines.append(
            f"  {h_name:<4} | calm: {r['calm']['rate_k_pct']:4.2f}% ({r['calm']['events_k']:,}) [3%={r['calm']['rate_3pct']:4.2f}%] | "
            f"normal: {r['normal']['rate_k_pct']:4.2f}% ({r['normal']['events_k']:,}) [3%={r['normal']['rate_3pct']:4.2f}%] | "
            f"wild: {r['wild']['rate_k_pct']:4.2f}% ({r['wild']['events_k']:,}) [3%={r['wild']['rate_3pct']:4.2f}%]"
        )

    lines.append("\n3. PRIMARY 4H HORIZON YEAR-BY-YEAR STABILITY (k-SIGMA vs FIXED 3%)")
    for yr, yinfo in summary["horizons"]["4h"]["by_year"].items():
        lines.append(
            f"  {yr} | windows={yinfo['windows']:7,d} | k-sigma rate={yinfo['rate_k_pct']:5.2f}% | "
            f"fixed 3% rate={yinfo['rate_3pct']:5.2f}%"
        )

    lines.append("\n4. FIXED-THRESHOLD SENSITIVITY RATES (1% / 2% / 3% / 5%)")
    for h_name in ("5m", "15m", "1h", "4h"):
        f = summary["horizons"][h_name]["fixed_pct_rates"]
        lines.append(
            f"  {h_name:<4} | >=1%: {f['1pct']:5.2f}% | >=2%: {f['2pct']:5.2f}% | "
            f">=3%: {f['3pct']:5.2f}% | >=5%: {f['5pct']:5.2f}%"
        )

    lines.append("=" * 96)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 5: Build & freeze k-sigma event labels.")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args(argv)

    _, summary = build_all_dev_labels(
        data_dir=settings.orb_data_dir,
        symbol=args.symbol,
        min_free_gb=args.min_free_gb,
    )
    print(format_label_report(summary))
    print(f"\nFrozen thresholds -> {settings.orb_data_dir / 'research' / 'phase4' / 'frozen_event_thresholds.json'}")
    print(f"Summary JSON      -> {settings.orb_data_dir / 'research' / 'phase4' / 'label_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())