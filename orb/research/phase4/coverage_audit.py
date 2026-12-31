"""Step 4 (Phase 4): Development-period coverage, gap, and data-quality audit.

Strictly enforces holdout protection: only reads monthly Parquet files up to
``end_ym`` (default ``2025-06``) and trims timestamps to ``<= 2025-06-30 23:59:59.999 UTC``.

Audits:
- 1-minute bar continuity, missing minutes, longest gaps, and price/volume sanity.
- Full 58-month ``aggTrades_1m`` vs ``klines_1m`` buy/sell volume integrity check.
- 5-minute ``metrics_5m`` and 8-hour ``funding_rate`` coverage.
- Daily ``book_depth`` live vs frozen-feed outage detection (catches Binance stale
  depth-band days like 2025-05-15 so they are never fed as live liquidity).
"""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DEV_SOL_START_MS = int(datetime(2020, 9, 14, 7, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
DEV_END_MS = int(datetime(2025, 6, 30, 23, 59, 59, 999000, tzinfo=timezone.utc).timestamp() * 1000)
DEV_END_YM = "2025-06"
BOOK_DEPTH_START = date(2023, 1, 1)
DEV_END_DATE = date(2025, 6, 30)


def _ms_to_iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_monthly_parquets(
    hist_dir: Path,
    dataset: str,
    symbol: str,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
) -> list[Path]:
    """Return sorted ``YYYY-MM.parquet`` files strictly inside ``[start_ym, end_ym]``."""
    sym_dir = hist_dir / dataset / f"symbol={symbol}"
    if not sym_dir.exists():
        return []
    out: list[Path] = []
    for p in sorted(sym_dir.glob("*.parquet")):
        if not p.is_file() or p.name.startswith("."):
            continue
        stem = p.stem
        if len(stem) == 7 and stem[4] == "-" and start_ym <= stem <= end_ym:
            out.append(p)
    return out


def audit_1m_series(
    files: list[Path],
    time_col: str = "open_time_ms",
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    check_price_col: str | None = "close",
    check_vol_col: str | None = None,
) -> dict[str, Any]:
    """Audit minute-level continuity, gaps, duplicates, and basic sanity."""
    if not files:
        return {"present": False, "file_count": 0}

    cols = [time_col]
    if check_price_col:
        cols.append(check_price_col)
    if check_vol_col:
        cols.append(check_vol_col)

    ts_parts: list[np.ndarray] = []
    nan_price = 0
    non_pos_price = 0
    zero_vol = 0
    total_bytes = 0

    for p in files:
        total_bytes += p.stat().st_size
        tbl = pq.read_table(p, columns=cols)
        if tbl.num_rows == 0:
            continue
        ts = tbl[time_col].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        mask = (ts >= start_ms) & (ts <= end_ms)
        if not bool(np.any(mask)):
            continue
        ts_parts.append(ts[mask])

        if check_price_col:
            px = tbl[check_price_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[mask]
            nan_mask = np.isnan(px)
            nan_price += int(np.count_nonzero(nan_mask))
            non_pos_price += int(np.count_nonzero((~nan_mask) & (px <= 0.0)))
        if check_vol_col:
            vol = tbl[check_vol_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[mask]
            zero_vol += int(np.count_nonzero(np.isnan(vol) | (vol <= 0.0)))

    if not ts_parts:
        return {"present": False, "file_count": len(files)}

    all_ts = np.sort(np.concatenate(ts_parts))
    raw_rows = int(all_ts.size)
    uniq_ts = np.unique(all_ts)
    dup_rows = raw_rows - int(uniq_ts.size)

    first_ms = int(uniq_ts[0])
    last_ms = int(uniq_ts[-1])
    expected_from_start = int((end_ms - start_ms) // 60_000) + 1
    expected_span = int((last_ms - first_ms) // 60_000) + 1
    missing_vs_target = max(expected_from_start - int(uniq_ts.size), 0)
    missing_in_span = max(expected_span - int(uniq_ts.size), 0)
    cov_pct = round(100.0 * int(uniq_ts.size) / max(expected_from_start, 1), 4)

    gaps_gt_1m = gaps_gt_15m = gaps_gt_60m = 0
    longest_gap_min = 0
    top_gaps: list[dict[str, Any]] = []
    if uniq_ts.size > 1:
        diffs_min = (uniq_ts[1:] - uniq_ts[:-1]) // 60_000
        gap_idx = np.flatnonzero(diffs_min > 1)
        if gap_idx.size > 0:
            missing_mins = diffs_min[gap_idx] - 1
            gaps_gt_1m = int(gap_idx.size)
            gaps_gt_15m = int(np.count_nonzero(missing_mins >= 15))
            gaps_gt_60m = int(np.count_nonzero(missing_mins >= 60))
            longest_gap_min = int(missing_mins.max())
            top_order = np.argsort(missing_mins)[::-1][:5]
            for pos in top_order:
                gi = int(gap_idx[pos])
                top_gaps.append(
                    {
                        "missing_minutes": int(missing_mins[pos]),
                        "from_utc": _ms_to_iso(int(uniq_ts[gi])),
                        "to_utc": _ms_to_iso(int(uniq_ts[gi + 1])),
                    }
                )

    return {
        "present": True,
        "file_count": len(files),
        "size_mb": round(total_bytes / (1024.0**2), 2),
        "start_utc": _ms_to_iso(first_ms),
        "end_utc": _ms_to_iso(last_ms),
        "unique_minutes": int(uniq_ts.size),
        "expected_minutes": expected_from_start,
        "coverage_pct": cov_pct,
        "duplicate_rows": dup_rows,
        "missing_minutes": missing_vs_target,
        "missing_in_span": missing_in_span,
        "gaps_gt_1m": gaps_gt_1m,
        "gaps_gt_15m": gaps_gt_15m,
        "gaps_gt_60m": gaps_gt_60m,
        "longest_gap_min": longest_gap_min,
        "top_gaps": top_gaps,
        "nan_price_rows": nan_price,
        "non_pos_price_rows": non_pos_price,
        "zero_vol_rows": zero_vol,
    }


def audit_aggtrades_vs_klines_full(
    hist_dir: Path,
    symbol: str = "SOL",
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
) -> dict[str, Any]:
    """Cross-check all monthly ``aggtrades_1m`` vs ``klines_1m`` buy/sell volumes."""
    agg_files = {p.stem: p for p in list_monthly_parquets(hist_dir, "aggtrades_1m", symbol, start_ym, end_ym)}
    kl_files = {p.stem: p for p in list_monthly_parquets(hist_dir, "klines_1m", symbol, start_ym, end_ym)}
    common_yms = sorted(set(agg_files) & set(kl_files))
    if not common_yms:
        return {"months_checked": 0, "flagged_months": []}

    tot_agg = tot_kl = buy_agg = buy_kl = 0.0
    matched_minutes = 0
    flagged: list[dict[str, Any]] = []

    for ym in common_yms:
        ag = pq.read_table(agg_files[ym], columns=["open_time_ms", "buy_base", "sell_base"]).to_pandas()
        kl = pq.read_table(kl_files[ym], columns=["open_time_ms", "volume_base", "taker_buy_base"]).to_pandas()
        m = kl.merge(ag, on="open_time_ms", how="inner")
        if m.empty:
            flagged.append({"month": ym, "reason": "no_overlapping_minutes"})
            continue
        m_agg_tot = float((m["buy_base"] + m["sell_base"]).sum())
        m_kl_tot = float(m["volume_base"].sum())
        m_agg_buy = float(m["buy_base"].sum())
        m_kl_buy = float(m["taker_buy_base"].sum())

        tot_agg += m_agg_tot
        tot_kl += m_kl_tot
        buy_agg += m_agg_buy
        buy_kl += m_kl_buy
        matched_minutes += int(len(m))

        t_pct = 100.0 * m_agg_tot / max(m_kl_tot, 1e-12)
        b_pct = 100.0 * m_agg_buy / max(m_kl_buy, 1e-12)
        if abs(t_pct - 100.0) > 0.5 or abs(b_pct - 100.0) > 0.5:
            flagged.append(
                {
                    "month": ym,
                    "matched_minutes": int(len(m)),
                    "total_vol_ratio_pct": round(t_pct, 4),
                    "taker_buy_ratio_pct": round(b_pct, 4),
                }
            )

    return {
        "months_checked": len(common_yms),
        "matched_minutes": matched_minutes,
        "overall_total_vol_ratio_pct": round(100.0 * tot_agg / max(tot_kl, 1e-12), 4),
        "overall_taker_buy_ratio_pct": round(100.0 * buy_agg / max(buy_kl, 1e-12), 4),
        "flagged_months": flagged,
    }


def _collapse_date_ranges(sorted_iso_dates: list[str]) -> list[str]:
    """Compress consecutive ISO date strings into compact ``start..end`` ranges."""
    if not sorted_iso_dates:
        return []
    ranges: list[str] = []
    start = prev = date.fromisoformat(sorted_iso_dates[0])
    for s in sorted_iso_dates[1:]:
        cur = date.fromisoformat(s)
        if cur == prev + timedelta(days=1):
            prev = cur
        else:
            ranges.append(start.isoformat() if start == prev else f"{start.isoformat()}..{prev.isoformat()}")
            start = prev = cur
    ranges.append(start.isoformat() if start == prev else f"{start.isoformat()}..{prev.isoformat()}")
    return ranges


def audit_book_depth_quality(
    files: list[Path],
    start_date: date = BOOK_DEPTH_START,
    end_date: date = DEV_END_DATE,
    stale_threshold: float = 0.50,
    min_unique_bid1: int = 5,
) -> dict[str, Any]:
    """Audit daily ``book_depth`` coverage and detect Binance frozen-feed outages."""
    if not files:
        return {"present": False, "file_count": 0}

    start_ms = int(datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(
        datetime(end_date.year, end_date.month, end_date.day, 23, 59, 59, 999000, tzinfo=timezone.utc).timestamp() * 1000
    )

    cols = ["time_ms", "bid_notional_1pct", "ask_notional_1pct", "bid_notional_5pct", "ask_notional_5pct"]
    total_bytes = 0
    total_snapshots = 0
    day_stats: dict[str, dict[str, Any]] = {}

    for p in files:
        total_bytes += p.stat().st_size
        tbl = pq.read_table(p, columns=cols)
        if tbl.num_rows == 0:
            continue
        df = tbl.to_pandas()
        df = df[(df["time_ms"] >= start_ms) & (df["time_ms"] <= end_ms)]
        if df.empty:
            continue
        df = df.sort_values("time_ms")
        total_snapshots += len(df)
        day_epoch = (df["time_ms"].to_numpy(dtype=np.int64) // 86_400_000)
        df = df.assign(_day_epoch=day_epoch)

        for dep, grp in df.groupby("_day_epoch", sort=True):
            d_iso = datetime.fromtimestamp(int(dep) * 86400, tz=timezone.utc).strftime("%Y-%m-%d")
            n = len(grp)
            b1 = grp["bid_notional_1pct"].to_numpy(dtype=np.float64)
            a1 = grp["ask_notional_1pct"].to_numpy(dtype=np.float64)
            b5 = grp["bid_notional_5pct"].to_numpy(dtype=np.float64)
            a5 = grp["ask_notional_5pct"].to_numpy(dtype=np.float64)

            finite_b1 = b1[np.isfinite(b1)]
            uniq_b1 = int(np.unique(finite_b1).size)
            if n > 1:
                same_step = (
                    (b1[1:] == b1[:-1])
                    & (a1[1:] == a1[:-1])
                    & (b5[1:] == b5[:-1])
                    & (a5[1:] == a5[:-1])
                )
                stale_frac = float(np.mean(same_step))
            else:
                stale_frac = 1.0

            is_frozen = (stale_frac > stale_threshold) or (uniq_b1 <= min_unique_bid1)
            day_stats[d_iso] = {
                "status": "frozen" if is_frozen else "live",
                "snapshots": int(n),
                "unique_bid1": uniq_b1,
                "stale_frac": round(stale_frac, 4),
            }

    expected_days: list[str] = []
    cur = start_date
    while cur <= end_date:
        expected_days.append(cur.isoformat())
        cur += timedelta(days=1)

    live_dates: list[str] = []
    frozen_dates: list[str] = []
    missing_dates: list[str] = []
    for d_iso in expected_days:
        st = day_stats.get(d_iso)
        if st is None:
            missing_dates.append(d_iso)
        elif st["status"] == "frozen":
            frozen_dates.append(d_iso)
        else:
            live_dates.append(d_iso)

    return {
        "present": True,
        "file_count": len(files),
        "size_mb": round(total_bytes / (1024.0**2), 2),
        "window": f"{start_date.isoformat()}..{end_date.isoformat()}",
        "total_snapshots": total_snapshots,
        "expected_days": len(expected_days),
        "live_days": len(live_dates),
        "frozen_days": len(frozen_dates),
        "missing_days": len(missing_dates),
        "live_pct": round(100.0 * len(live_dates) / max(len(expected_days), 1), 2),
        "frozen_ranges": _collapse_date_ranges(frozen_dates),
        "missing_ranges": _collapse_date_ranges(missing_dates),
        "daily_mask": day_stats,
    }


def audit_sparse_series(
    files: list[Path],
    time_col: str,
    step_ms: int,
    end_ms: int = DEV_END_MS,
    value_cols: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Audit 5-minute metrics or 8-hour funding rate series."""
    if not files:
        return {"present": False, "file_count": 0}

    cols = [time_col, *value_cols]
    ts_parts: list[np.ndarray] = []
    nan_counts = {c: 0 for c in value_cols}
    total_rows_kept = 0
    total_bytes = 0

    for p in files:
        total_bytes += p.stat().st_size
        tbl = pq.read_table(p, columns=cols)
        if tbl.num_rows == 0:
            continue
        ts = tbl[time_col].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        mask = ts <= end_ms
        if not bool(np.any(mask)):
            continue
        ts_parts.append(ts[mask])
        total_rows_kept += int(np.count_nonzero(mask))
        for c in value_cols:
            vals = tbl[c].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[mask]
            nan_counts[c] += int(np.count_nonzero(np.isnan(vals)))

    if not ts_parts:
        return {"present": False, "file_count": len(files)}

    uniq_ts = np.unique(np.concatenate(ts_parts))
    first_ms, last_ms = int(uniq_ts[0]), int(uniq_ts[-1])
    expected = int((last_ms - first_ms) // step_ms) + 1
    cov_pct = round(100.0 * int(uniq_ts.size) / max(expected, 1), 2)
    nan_pcts = {c: round(100.0 * cnt / max(total_rows_kept, 1), 2) for c, cnt in nan_counts.items()}

    return {
        "present": True,
        "file_count": len(files),
        "size_mb": round(total_bytes / (1024.0**2), 2),
        "start_utc": _ms_to_iso(first_ms),
        "end_utc": _ms_to_iso(last_ms),
        "unique_rows": int(uniq_ts.size),
        "expected_in_span": expected,
        "coverage_pct": cov_pct,
        "nan_pct": nan_pcts,
    }


def run_dev_coverage_audit(
    data_dir: Path,
    symbols: tuple[str, ...] = ("SOL", "BTC", "ETH"),
    end_ym: str = DEV_END_YM,
) -> dict[str, Any]:
    """Run the full Development-period coverage, gap, and frozen-depth audit."""
    hist_dir = data_dir / "historical" / "binance"
    report: dict[str, Any] = {
        "audited_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dev_window": {"start_utc": _ms_to_iso(DEV_SOL_START_MS), "end_utc": _ms_to_iso(DEV_END_MS)},
        "holdout_excluded": True,
        "datasets": {},
        "aggtrades_cross_check": {},
        "book_depth_quality": {},
        "sparse_datasets": {},
    }

    minute_specs = (
        ("klines_1m", "close", "volume_base"),
        ("mark_klines_1m", "close", None),
        ("index_klines_1m", "close", None),
        ("premium_index_1m", None, None),
        ("aggtrades_1m", "last_price", "buy_base"),
    )

    for sym in symbols:
        report["datasets"][sym] = {}
        for ds_name, px_col, vol_col in minute_specs:
            files = list_monthly_parquets(hist_dir, ds_name, sym, start_ym="2020-09", end_ym=end_ym)
            report["datasets"][sym][ds_name] = audit_1m_series(
                files,
                start_ms=DEV_SOL_START_MS,
                end_ms=DEV_END_MS,
                check_price_col=px_col,
                check_vol_col=vol_col,
            )

        bd_files = list_monthly_parquets(hist_dir, "book_depth", sym, start_ym="2023-01", end_ym=end_ym)
        report["book_depth_quality"][sym] = audit_book_depth_quality(bd_files)

        m_files = list_monthly_parquets(hist_dir, "metrics_5m", sym, start_ym="2020-09", end_ym=end_ym)
        f_files = list_monthly_parquets(hist_dir, "funding_rate", sym, start_ym="2020-09", end_ym=end_ym)
        report["sparse_datasets"][sym] = {
            "metrics_5m": audit_sparse_series(
                m_files,
                "time_ms",
                300_000,
                value_cols=("sum_open_interest_value", "sum_taker_long_short_vol_ratio"),
            ),
            "funding_rate": audit_sparse_series(
                f_files,
                "funding_time_ms",
                8 * 3_600_000,
                value_cols=("funding_rate",),
            ),
        }

    report["aggtrades_cross_check"]["SOL"] = audit_aggtrades_vs_klines_full(
        hist_dir, symbol="SOL", start_ym="2020-09", end_ym=end_ym
    )

    hist_bytes = sum(p.stat().st_size for p in hist_dir.rglob("*.parquet") if p.is_file()) if hist_dir.exists() else 0
    disk = shutil.disk_usage(data_dir if data_dir.exists() else Path("/"))
    report["storage"] = {
        "historical_total_mb": round(hist_bytes / (1024.0**2), 2),
        "disk_free_gb": round(disk.free / (1024.0**3), 2),
        "disk_total_gb": round(disk.total / (1024.0**3), 2),
    }
    return report


def format_coverage_report(report: dict[str, Any]) -> str:
    """Format the Step 4 coverage, gap, and frozen-depth audit for terminal reading."""
    st = report["storage"]
    lines = [
        "=" * 96,
        "PHASE 4 STEP 4 — DEVELOPMENT DATASET COVERAGE, GAP & QUALITY AUDIT (2020-09-14 -> 2025-06-30)",
        f"Audited : {report['audited_at_utc']} | Hist Disk: {st['historical_total_mb']:.1f} MB | Free: {st['disk_free_gb']:.1f} / {st['disk_total_gb']:.1f} GB",
        "=" * 96,
        "\n1. 1-MINUTE CONTINUITY & GAPS (HOLDOUT STRICTLY EXCLUDED)",
        f"  {'Sym':<4} | {'Dataset':<17} | {'Files':>5} | {'Size MB':>7} | {'Cov %':>8} | "
        f"{'MissMin':>7} | {'Gaps>15m':>8} | {'MaxGap':>6} | {'Dup':>4} | {'NaN/0Px':>7}",
        "  " + "-" * 100,
    ]
    for sym, ds_map in report["datasets"].items():
        for ds_name, info in ds_map.items():
            if not info.get("present"):
                if ds_name == "aggtrades_1m" and sym != "SOL":
                    continue
                lines.append(f"  {sym:<4} | {ds_name:<17} | MISSING")
                continue
            bad_px = int(info["nan_price_rows"]) + int(info["non_pos_price_rows"])
            lines.append(
                f"  {sym:<4} | {ds_name:<17} | {info['file_count']:5d} | {info['size_mb']:7.1f} | "
                f"{info['coverage_pct']:7.3f}% | {info['missing_minutes']:7,d} | "
                f"{info['gaps_gt_15m']:8d} | {info['longest_gap_min']:5d}m | "
                f"{info['duplicate_rows']:4d} | {bad_px:7d}"
            )

    sol_cc = report.get("aggtrades_cross_check", {}).get("SOL", {})
    lines.append("\n2. SOL AGGTRADES <-> KLINES_1M FULL-HISTORY INTEGRITY CHECK")
    if sol_cc.get("months_checked", 0) > 0:
        lines.append(
            f"  Months checked : {sol_cc['months_checked']} ({sol_cc['matched_minutes']:,} matched minutes)"
        )
        lines.append(
            f"  Overall match  : TotalVol = {sol_cc['overall_total_vol_ratio_pct']:.4f}% | "
            f"TakerBuy = {sol_cc['overall_taker_buy_ratio_pct']:.4f}% | "
            f"Flagged months (>0.5% diff) = {len(sol_cc['flagged_months'])}"
        )
        for fm in sol_cc["flagged_months"][:5]:
            lines.append(f"    [FLAG] {fm}")
    else:
        lines.append("  Not yet built.")

    lines.append("\n3. BOOK_DEPTH QUALITY & FROZEN-FEED OUTAGE AUDIT (2023-01-01 -> 2025-06-30)")
    for sym, bd in report["book_depth_quality"].items():
        if not bd.get("present"):
            lines.append(f"  {sym:<4} : MISSING")
            continue
        lines.append(
            f"  {sym:<4} : {bd['size_mb']:6.1f} MB | Live={bd['live_days']}/{bd['expected_days']} days ({bd['live_pct']:.1f}%) | "
            f"Frozen={bd['frozen_days']} | Missing={bd['missing_days']}"
        )
        if bd["frozen_ranges"]:
            lines.append(f"         Frozen ranges  : {', '.join(bd['frozen_ranges'][:10])}" + (" ..." if len(bd["frozen_ranges"]) > 10 else ""))
        if bd["missing_ranges"]:
            lines.append(f"         Missing ranges : {', '.join(bd['missing_ranges'][:10])}")

    lines.append("\n4. SPARSE DATASETS (METRICS_5M & FUNDING_RATE)")
    for sym, sp in report["sparse_datasets"].items():
        m5, fr = sp["metrics_5m"], sp["funding_rate"]
        m_txt = (
            f"{m5['start_utc'][:10]}..{m5['end_utc'][:10]} ({m5['coverage_pct']:.1f}%, {m5['size_mb']:.1f} MB)"
            if m5.get("present")
            else "MISSING"
        )
        f_txt = (
            f"{fr['start_utc'][:10]}..{fr['end_utc'][:10]} ({fr['coverage_pct']:.1f}%, {fr['size_mb']:.2f} MB)"
            if fr.get("present")
            else "MISSING"
        )
        lines.append(f"  {sym:<4} | metrics_5m: {m_txt} | funding: {f_txt}")

    sol_kl = report["datasets"].get("SOL", {}).get("klines_1m", {})
    if sol_kl.get("top_gaps"):
        lines.append("\n5. TOP LONGEST SOL KLINES_1M GAPS (EXCHANGE MAINTENANCE / OUTAGES)")
        for g in sol_kl["top_gaps"]:
            lines.append(f"  {g['missing_minutes']:4d} min : {g['from_utc']} -> {g['to_utc']}")

    lines.append("=" * 96)
    return "\n".join(lines)


def save_coverage_report(report: dict[str, Any], out_path: Path) -> None:
    """Save compact audit JSON (stores summary + separate frozen-day list)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")