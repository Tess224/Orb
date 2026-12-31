"""Step 1 (Phase 4): Read-only audit of live SOL L2 Parquet order-book recordings.

Validates file inventory, disk growth, timestamp continuity, ingestion lag,
Binance diff sequence integrity, full order-book replay vs periodic REST
checkpoints, and Hyperliquid 20-level snapshot health.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.l2_audit
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from orb.core.config import get_settings
from orb.research.phase4.l2_book import (
    BinanceL2Reconstructor,
    OrderBookState,
    RawL2Row,
    iter_parquet_rows,
    list_venue_date_files,
    ms_to_iso,
    parse_levels,
    reorder_binance_rows,
)


def _summarize_array(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "p95": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _summarize_checkpoints(checks: list[dict[str, Any]]) -> dict[str, Any]:
    comparable = [c for c in checks if c.get("comparable")]
    if not comparable:
        return {
            "count": len(checks),
            "comparable_count": 0,
            "best_bid_ask_exact_pct": None,
            "best_bid_ask_qty_exact_pct": None,
            "median_top10_price_match_pct": None,
            "median_top10_qty_match_pct": None,
            "median_mid_diff_bps": None,
            "max_mid_diff_bps": None,
            "last_mid_diff_bps": None,
        }
    bbo_px = [100.0 if (c["best_bid_match"] and c["best_ask_match"]) else 0.0 for c in comparable]
    bbo_qty = [
        100.0 if (c["best_bid_qty_match"] and c["best_ask_qty_match"]) else 0.0
        for c in comparable
    ]
    mid_diffs = [float(c["mid_diff_bps"]) for c in comparable if c["mid_diff_bps"] is not None]
    px_pcts = [float(c["top_n_price_match_pct"]) for c in comparable]
    qty_pcts = [float(c["top_n_qty_match_pct"]) for c in comparable]
    return {
        "count": len(checks),
        "comparable_count": len(comparable),
        "best_bid_ask_exact_pct": round(float(np.mean(bbo_px)), 2),
        "best_bid_ask_qty_exact_pct": round(float(np.mean(bbo_qty)), 2),
        "median_top10_price_match_pct": round(float(np.median(px_pcts)), 2),
        "median_top10_qty_match_pct": round(float(np.median(qty_pcts)), 2),
        "median_mid_diff_bps": round(float(np.median(mid_diffs)), 4) if mid_diffs else None,
        "max_mid_diff_bps": round(float(np.max(mid_diffs)), 4) if mid_diffs else None,
        "last_mid_diff_bps": round(mid_diffs[-1], 4) if mid_diffs else None,
    }


def _fmt_usd(val: float | None) -> str:
    return f"${val:,.0f}" if val is not None else "n/a"


def audit_binance_l2(
    l2_dir: Path,
    symbol: str = "SOL",
    reorder_window: int = 128,
    sample_every: int = 20,
) -> dict[str, Any]:
    """Audit Binance full L2 snapshots, diffs, sequence chain, and book replay."""
    date_files = list_venue_date_files(l2_dir, venue="binance", symbol=symbol)
    if not date_files:
        return {"present": False, "days": []}

    day_summaries: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for date_str, files in date_files:
        size_bytes = sum(p.stat().st_size for p in files)
        total_bytes += size_bytes
        has_day = any(p.name == "day.parquet" for p in files)
        hour_count = sum(1 for p in files if p.name.startswith("hour_"))
        day_summaries[date_str] = {
            "date": date_str,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "compacted": has_day and hour_count == 0,
            "file_count": len(files),
            "rows": 0,
            "diffs": 0,
            "snapshots": 0,
            "checkpoints": 0,
        }

    first_ts_ms: int | None = None
    last_ts_ms: int | None = None
    prev_diff_ts_ms: int | None = None
    prev_raw_any_u: int | None = None
    prev_raw_diff_u: int | None = None
    raw_any_u_regressions = 0
    raw_diff_u_regressions = 0
    gap_gt_2s = 0
    gap_gt_10s = 0
    gap_gt_60s = 0
    negative_dt_diffs = 0
    max_gap_sec = 0.0
    max_gap_at_ms: int | None = None
    lag_samples_ms: list[float] = []
    total_rows = 0

    def _raw_with_stats() -> Iterator[RawL2Row]:
        nonlocal first_ts_ms, last_ts_ms, prev_diff_ts_ms
        nonlocal prev_raw_any_u, prev_raw_diff_u
        nonlocal raw_any_u_regressions, raw_diff_u_regressions
        nonlocal gap_gt_2s, gap_gt_10s, gap_gt_60s, negative_dt_diffs
        nonlocal max_gap_sec, max_gap_at_ms, total_rows

        for row in iter_parquet_rows(date_files):
            total_rows += 1
            ds = day_summaries[row.date_str]
            ds["rows"] += 1
            if row.event_type == "diff":
                ds["diffs"] += 1
            elif row.event_type == "snapshot":
                ds["snapshots"] += 1
            elif row.event_type == "checkpoint":
                ds["checkpoints"] += 1

            if first_ts_ms is None or row.event_time_ms < first_ts_ms:
                first_ts_ms = row.event_time_ms
            if last_ts_ms is None or row.event_time_ms > last_ts_ms:
                last_ts_ms = row.event_time_ms

            if prev_raw_any_u is not None and row.final_update_id < prev_raw_any_u:
                raw_any_u_regressions += 1
            prev_raw_any_u = row.final_update_id

            if row.event_type == "diff":
                if prev_raw_diff_u is not None and row.final_update_id < prev_raw_diff_u:
                    raw_diff_u_regressions += 1
                prev_raw_diff_u = row.final_update_id

                if prev_diff_ts_ms is not None:
                    dt_sec = (row.event_time_ms - prev_diff_ts_ms) / 1000.0
                    if dt_sec < 0.0:
                        negative_dt_diffs += 1
                    if dt_sec > 2.0:
                        gap_gt_2s += 1
                    if dt_sec > 10.0:
                        gap_gt_10s += 1
                    if dt_sec > 60.0:
                        gap_gt_60s += 1
                    if dt_sec > max_gap_sec:
                        max_gap_sec = dt_sec
                        max_gap_at_ms = row.event_time_ms
                prev_diff_ts_ms = row.event_time_ms

            if total_rows % sample_every == 0:
                lag_samples_ms.append(float(row.ingested_time_ms - row.event_time_ms))
            yield row

    recon = BinanceL2Reconstructor(sample_every=sample_every)
    for ordered_row in reorder_binance_rows(_raw_with_stats(), window_size=reorder_window):
        recon.process(ordered_row)

    span_hours = (
        (last_ts_ms - first_ts_ms) / 3_600_000.0
        if (first_ts_ms is not None and last_ts_ms is not None and last_ts_ms > first_ts_ms)
        else 0.0
    )
    total_mb = total_bytes / (1024 * 1024)
    est_mb_per_day = (total_mb / span_hours * 24.0) if span_hours > 0.05 else 0.0
    diffs_per_sec = (recon.diffs_seen / (span_hours * 3600.0)) if span_hours > 0.0 else 0.0
    eligible_diffs = max(recon.diffs_seen - recon.diffs_skipped_pre_snapshot, 0)
    synced_cov_pct = (
        round(100.0 * recon.diffs_applied_synced / eligible_diffs, 4) if eligible_diffs > 0 else 0.0
    )

    return {
        "present": True,
        "symbol": symbol,
        "total_size_mb": round(total_mb, 2),
        "est_mb_per_day": round(est_mb_per_day, 2),
        "start_utc": ms_to_iso(first_ts_ms),
        "end_utc": ms_to_iso(last_ts_ms),
        "span_hours": round(span_hours, 2),
        "total_rows": total_rows,
        "snapshots": recon.snapshots_seen,
        "checkpoints": recon.checkpoints_seen,
        "diffs": recon.diffs_seen,
        "diffs_per_sec": round(diffs_per_sec, 2),
        "duplicate_rows": recon.duplicate_rows,
        "raw_any_u_regressions": raw_any_u_regressions,
        "raw_diff_u_regressions": raw_diff_u_regressions,
        "gaps": {
            "gt_2s": gap_gt_2s,
            "gt_10s": gap_gt_10s,
            "gt_60s": gap_gt_60s,
            "negative_dt_diffs": negative_dt_diffs,
            "max_gap_sec": round(max_gap_sec, 2),
            "max_gap_at_utc": ms_to_iso(max_gap_at_ms),
        },
        "ingestion_lag_ms": _summarize_array(lag_samples_ms),
        "reconstruction": {
            "diffs_applied_synced": recon.diffs_applied_synced,
            "diffs_skipped_pre_snapshot": recon.diffs_skipped_pre_snapshot,
            "diffs_skipped_unsynced": recon.diffs_skipped_unsynced,
            "synced_coverage_pct": synced_cov_pct,
            "bridge_successes": recon.bridge_successes,
            "bridge_failures": recon.bridge_failures,
            "bridge_failure_samples": recon.bridge_failure_samples,
            "sequence_gaps": recon.sequence_gaps,
            "sequence_gap_samples": recon.sequence_gap_samples,
            "post_gap_resets": recon.post_gap_resets,
            "stale_late_checkpoints": recon.stale_late_checkpoints,
            "crossed_books_after_diff": recon.crossed_books_after_diff,
            "exact_id_checkpoints": _summarize_checkpoints(recon.exact_id_checks),
            "mid_batch_checkpoints": _summarize_checkpoints(recon.mid_batch_checks),
        },
        "book_quality": {
            "spread_bps": _summarize_array(recon.spread_bps_samples),
            "top1_usd": _summarize_array(recon.top1_usd_samples),
            "top5_usd": _summarize_array(recon.top5_usd_samples),
            "top20_usd": _summarize_array(recon.top20_usd_samples),
            "within_10bps_usd": _summarize_array(recon.within_10bps_usd_samples),
        },
        "days": list(day_summaries.values()),
    }


def audit_hyperliquid_l2(l2_dir: Path, symbol: str = "SOL") -> dict[str, Any]:
    """Audit Hyperliquid 20-level SOL L2 snapshot files."""
    date_files = list_venue_date_files(l2_dir, venue="hyperliquid", symbol=symbol)
    if not date_files:
        return {"present": False, "days": []}

    day_summaries: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for date_str, files in date_files:
        size_bytes = sum(p.stat().st_size for p in files)
        total_bytes += size_bytes
        has_day = any(p.name == "day.parquet" for p in files)
        hour_count = sum(1 for p in files if p.name.startswith("hour_"))
        day_summaries[date_str] = {
            "date": date_str,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "compacted": has_day and hour_count == 0,
            "file_count": len(files),
            "rows": 0,
        }

    first_ts_ms: int | None = None
    last_ts_ms: int | None = None
    prev_ts_ms: int | None = None
    total_rows = 0
    duplicate_ts = 0
    gap_gt_5s = gap_gt_30s = gap_gt_60s = 0
    max_gap_sec = 0.0
    max_gap_at_ms: int | None = None
    crossed_books = 0
    lag_ms: list[float] = []
    spread_bps: list[float] = []
    bid_cnts: list[float] = []
    ask_cnts: list[float] = []
    top1_usd: list[float] = []
    top5_usd: list[float] = []
    top20_usd: list[float] = []
    within_10bps: list[float] = []

    book = OrderBookState()
    for row in iter_parquet_rows(date_files):
        total_rows += 1
        day_summaries[row.date_str]["rows"] += 1
        if first_ts_ms is None or row.event_time_ms < first_ts_ms:
            first_ts_ms = row.event_time_ms
        if last_ts_ms is None or row.event_time_ms > last_ts_ms:
            last_ts_ms = row.event_time_ms

        if prev_ts_ms is not None:
            if row.event_time_ms == prev_ts_ms:
                duplicate_ts += 1
            elif row.event_time_ms > prev_ts_ms:
                dt_sec = (row.event_time_ms - prev_ts_ms) / 1000.0
                if dt_sec > 5.0:
                    gap_gt_5s += 1
                if dt_sec > 30.0:
                    gap_gt_30s += 1
                if dt_sec > 60.0:
                    gap_gt_60s += 1
                if dt_sec > max_gap_sec:
                    max_gap_sec = dt_sec
                    max_gap_at_ms = row.event_time_ms
        prev_ts_ms = row.event_time_ms

        lag_ms.append(float(row.ingested_time_ms - row.event_time_ms))
        book.load_snapshot(parse_levels(row.bids_json), parse_levels(row.asks_json))
        bid_cnts.append(float(len(book.bids)))
        ask_cnts.append(float(len(book.asks)))
        if book.is_crossed():
            crossed_books += 1
        sp = book.spread_bps()
        if sp is not None:
            spread_bps.append(sp)
        depth = book.depth_snapshot_usd()
        if depth["top1_usd"] > 0.0:
            top1_usd.append(depth["top1_usd"])
            top5_usd.append(depth["top5_usd"])
            top20_usd.append(depth["top20_usd"])
            within_10bps.append(depth["within_10bps_usd"])

    span_hours = (
        (last_ts_ms - first_ts_ms) / 3_600_000.0
        if (first_ts_ms is not None and last_ts_ms is not None and last_ts_ms > first_ts_ms)
        else 0.0
    )
    total_mb = total_bytes / (1024 * 1024)
    est_mb_per_day = (total_mb / span_hours * 24.0) if span_hours > 0.05 else 0.0
    updates_per_sec = (total_rows / (span_hours * 3600.0)) if span_hours > 0.0 else 0.0

    return {
        "present": True,
        "symbol": symbol,
        "total_size_mb": round(total_mb, 2),
        "est_mb_per_day": round(est_mb_per_day, 2),
        "start_utc": ms_to_iso(first_ts_ms),
        "end_utc": ms_to_iso(last_ts_ms),
        "span_hours": round(span_hours, 2),
        "total_rows": total_rows,
        "updates_per_sec": round(updates_per_sec, 3),
        "duplicate_timestamps": duplicate_ts,
        "gaps": {
            "gt_5s": gap_gt_5s,
            "gt_30s": gap_gt_30s,
            "gt_60s": gap_gt_60s,
            "max_gap_sec": round(max_gap_sec, 2),
            "max_gap_at_utc": ms_to_iso(max_gap_at_ms),
        },
        "ingestion_lag_ms": _summarize_array(lag_ms),
        "book_quality": {
            "crossed_books": crossed_books,
            "bid_levels": _summarize_array(bid_cnts),
            "ask_levels": _summarize_array(ask_cnts),
            "spread_bps": _summarize_array(spread_bps),
            "top1_usd": _summarize_array(top1_usd),
            "top5_usd": _summarize_array(top5_usd),
            "top20_usd": _summarize_array(top20_usd),
            "within_10bps_usd": _summarize_array(within_10bps),
        },
        "days": list(day_summaries.values()),
    }


def evaluate_audit_verdict(
    binance: dict[str, Any],
    hyperliquid: dict[str, Any],
) -> dict[str, Any]:
    """Produce a clear PASS / WARN / FAIL verdict with concrete findings."""
    failures: list[str] = []
    warnings: list[str] = []

    if not binance.get("present"):
        failures.append("No Binance SOL L2 Parquet files found.")
        return {"status": "FAIL", "failures": failures, "warnings": warnings}

    rc = binance["reconstruction"]
    cov = float(rc["synced_coverage_pct"])
    total_bridges = int(rc["bridge_successes"]) + int(rc["bridge_failures"])
    bridge_fail_pct = 100.0 * int(rc["bridge_failures"]) / total_bridges if total_bridges else 0.0
    crossed_pct = 100.0 * int(rc["crossed_books_after_diff"]) / max(int(rc["diffs_applied_synced"]), 1)

    if cov < 95.0:
        failures.append(f"Binance synced diff coverage is low ({cov:.2f}% < 95%).")
    elif cov < 99.5:
        warnings.append(f"Binance synced diff coverage is {cov:.2f}% (< 99.5%).")

    if total_bridges == 0:
        failures.append("Binance book never bridged a snapshot to live diffs.")
    elif bridge_fail_pct > 10.0:
        failures.append(f"Binance snapshot-to-diff bridge failure rate is {bridge_fail_pct:.1f}% (> 10%).")
    elif int(rc["bridge_failures"]) > 0:
        warnings.append(f"Binance had {rc['bridge_failures']} snapshot-to-diff bridge failure(s).")

    if crossed_pct > 0.1:
        failures.append(f"Binance replayed book was crossed on {crossed_pct:.3f}% of diffs.")
    elif int(rc["crossed_books_after_diff"]) > 0:
        warnings.append(f"Binance replayed book had {rc['crossed_books_after_diff']} momentary crossed state(s).")

    ex, mb = rc["exact_id_checkpoints"], rc["mid_batch_checkpoints"]
    if int(ex["comparable_count"]) > 0:
        bbo_pct = float(ex["best_bid_ask_exact_pct"])
        top10_pct = float(ex["median_top10_price_match_pct"])
        if bbo_pct < 95.0:
            failures.append(f"Exact-ID checkpoint BBO match is {bbo_pct:.1f}% (< 95%) — replay drift.")
        elif top10_pct < 95.0:
            warnings.append(f"Exact-ID checkpoint median top-10 price match is {top10_pct:.1f}% (< 95%).")

    if int(mb["comparable_count"]) > 0:
        med_bps = mb.get("median_mid_diff_bps")
        max_bps = mb.get("max_mid_diff_bps")
        if med_bps is not None and float(med_bps) > 5.0:
            failures.append(f"Mid-batch checkpoint median mid-price diff is {med_bps:.2f} bps (> 5 bps) — replay drift.")
        elif med_bps is not None and float(med_bps) > 1.0:
            warnings.append(f"Mid-batch checkpoint median mid-price diff is {med_bps:.2f} bps (> 1 bps).")
        elif max_bps is not None and float(max_bps) > 15.0:
            warnings.append(f"Mid-batch checkpoint max mid-price diff was {max_bps:.2f} bps (> 15 bps).")
    elif int(ex["comparable_count"]) == 0:
        warnings.append("No periodic REST checkpoints available to cross-check replay drift.")

    if int(rc["sequence_gaps"]) > 0:
        warnings.append(
            f"Binance recorded {rc['sequence_gaps']} diff sequence gap(s) "
            f"(recovered via {rc['post_gap_resets']} checkpoint reset(s))."
        )
    if int(binance["gaps"]["gt_60s"]) > 0:
        warnings.append(
            f"Binance had {binance['gaps']['gt_60s']} silence gap(s) > 60s "
            f"(max {binance['gaps']['max_gap_sec']}s)."
        )
    if int(binance["raw_any_u_regressions"]) > 0:
        warnings.append(
            f"Stored file order had {binance['raw_any_u_regressions']} update-ID regression(s) "
            f"({binance['raw_diff_u_regressions']} between diffs) — local ID reordering required on replay."
        )
    lag_p99 = binance["ingestion_lag_ms"].get("p99")
    if lag_p99 is not None and float(lag_p99) > 5000.0:
        warnings.append(f"Binance p99 ingestion lag is high ({lag_p99:.0f} ms).")

    if not hyperliquid.get("present"):
        warnings.append("No Hyperliquid SOL L2 Parquet files found.")
    elif int(hyperliquid["book_quality"]["crossed_books"]) > 0:
        warnings.append(f"Hyperliquid had {hyperliquid['book_quality']['crossed_books']} crossed snapshot(s).")

    status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {"status": status, "failures": failures, "warnings": warnings}


def audit_l2_directory(
    l2_dir: Path,
    symbol: str = "SOL",
    reorder_window: int = 128,
    sample_every: int = 20,
) -> dict[str, Any]:
    """Run the complete Step 1 SOL L2 pipeline audit."""
    binance = audit_binance_l2(
        l2_dir, symbol=symbol, reorder_window=reorder_window, sample_every=sample_every
    )
    hyperliquid = audit_hyperliquid_l2(l2_dir, symbol=symbol)
    verdict = evaluate_audit_verdict(binance, hyperliquid)

    disk = shutil.disk_usage(l2_dir if l2_dir.exists() else Path("/"))
    total_l2_mb = float(binance.get("total_size_mb", 0.0)) + float(hyperliquid.get("total_size_mb", 0.0))
    est_mb_day = float(binance.get("est_mb_per_day", 0.0)) + float(hyperliquid.get("est_mb_per_day", 0.0))

    return {
        "audited_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": symbol,
        "l2_dir": str(l2_dir),
        "storage": {
            "total_l2_mb": round(total_l2_mb, 2),
            "est_mb_per_day": round(est_mb_day, 2),
            "est_gb_per_month": round(est_mb_day * 30.0 / 1024.0, 2),
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "disk_total_gb": round(disk.total / (1024**3), 2),
        },
        "binance": binance,
        "hyperliquid": hyperliquid,
        "verdict": verdict,
    }


def format_audit_report(report: dict[str, Any]) -> str:
    """Format the audit dictionary into a concise, readable summary."""
    st = report["storage"]
    lines = [
        "=" * 72,
        f"PHASE 4 STEP 1 — {report['symbol']} L2 ORDER-BOOK PIPELINE AUDIT",
        f"Audited at : {report['audited_at_utc']}   |   Verdict: {report['verdict']['status']}",
        "=" * 72,
        "\n1. STORAGE & DISK HEADROOM",
        f"  Total L2 on disk : {st['total_l2_mb']:.2f} MB "
        f"(est. {st['est_mb_per_day']:.1f} MB/day = {st['est_gb_per_month']:.2f} GB/month)",
        f"  Server disk free : {st['disk_free_gb']:.1f} GB / {st['disk_total_gb']:.1f} GB",
        "\n2. BINANCE SOL FULL L2 (250ms DIFFS + 5-MIN CHECKPOINTS)",
    ]

    bn = report["binance"]
    if not bn.get("present"):
        lines.append("  No Binance SOL L2 files found.")
    else:
        rc, gp, lg, bq = (
            bn["reconstruction"],
            bn["gaps"],
            bn["ingestion_lag_ms"],
            bn["book_quality"],
        )
        ex, mb = rc["exact_id_checkpoints"], rc["mid_batch_checkpoints"]
        lines.extend(
            [
                f"  Coverage span    : {bn['start_utc']} -> {bn['end_utc']} ({bn['span_hours']:.2f} hrs)",
                f"  Events           : {bn['diffs']:,} diffs ({bn['diffs_per_sec']:.2f}/s), "
                f"{bn['snapshots']} snapshots, {bn['checkpoints']} checkpoints, {bn['duplicate_rows']} dupes",
                f"  Time gaps        : >2s: {gp['gt_2s']}, >10s: {gp['gt_10s']}, >60s: {gp['gt_60s']} "
                f"(max {gp['max_gap_sec']}s at {gp['max_gap_at_utc']})",
                f"  Ingestion lag ms : min={lg['min']}, med={lg['median']}, p95={lg['p95']}, "
                f"p99={lg['p99']}, max={lg['max']}",
                f"  Raw file order   : {bn['raw_any_u_regressions']} update-ID regressions "
                f"({bn['raw_diff_u_regressions']} between diffs)",
                f"  Replay coverage  : {rc['synced_coverage_pct']:.4f}% synced "
                f"({rc['diffs_applied_synced']:,} applied, {rc['diffs_skipped_pre_snapshot']:,} pre-snap, "
                f"{rc['diffs_skipped_unsynced']:,} unsynced)",
                f"  Sequence chain   : {rc['sequence_gaps']} gap(s), "
                f"bridges OK={rc['bridge_successes']}/FAIL={rc['bridge_failures']}, "
                f"post-gap resets={rc['post_gap_resets']}, crossed={rc['crossed_books_after_diff']}",
                f"  Checkpoints exact: n={ex['comparable_count']} | BBO px={ex['best_bid_ask_exact_pct']}% | "
                f"BBO qty={ex['best_bid_ask_qty_exact_pct']}% | top10 px={ex['median_top10_price_match_pct']}% | "
                f"max mid diff={ex['max_mid_diff_bps']} bps",
                f"  Checkpoints mid  : n={mb['comparable_count']} | BBO px={mb['best_bid_ask_exact_pct']}% | "
                f"top10 px={mb['median_top10_price_match_pct']}% | "
                f"med/max/last mid diff={mb['median_mid_diff_bps']}/{mb['max_mid_diff_bps']}/{mb['last_mid_diff_bps']} bps",
                f"  Book sanity      : spread med={bq['spread_bps']['median']} bps (p95={bq['spread_bps']['p95']}), "
                f"depth med top1={_fmt_usd(bq['top1_usd']['median'])}, "
                f"top5={_fmt_usd(bq['top5_usd']['median'])}, "
                f"within10bps={_fmt_usd(bq['within_10bps_usd']['median'])}",
                "  Daily breakdown  :",
            ]
        )
        for d in bn["days"]:
            state = "compacted" if d["compacted"] else f"{d['file_count']} chunk(s)"
            lines.append(
                f"    {d['date']} | {d['size_mb']:6.2f} MB | {state:<12} | "
                f"{d['diffs']:7,d} diffs | {d['snapshots']} snap | {d['checkpoints']} ckpt"
            )

    hl = report["hyperliquid"]
    lines.append("\n3. HYPERLIQUID SOL L2 (20-LEVEL SNAPSHOTS)")
    if not hl.get("present"):
        lines.append("  No Hyperliquid SOL L2 files found.")
    else:
        gp, lg, bq = hl["gaps"], hl["ingestion_lag_ms"], hl["book_quality"]
        lines.extend(
            [
                f"  Coverage span    : {hl['start_utc']} -> {hl['end_utc']} ({hl['span_hours']:.2f} hrs)",
                f"  Snapshots        : {hl['total_rows']:,} ({hl['updates_per_sec']:.2f}/s), "
                f"{hl['duplicate_timestamps']} dupe ts, {hl['total_size_mb']:.2f} MB",
                f"  Time gaps        : >5s: {gp['gt_5s']}, >30s: {gp['gt_30s']}, >60s: {gp['gt_60s']} "
                f"(max {gp['max_gap_sec']}s at {gp['max_gap_at_utc']})",
                f"  Ingestion lag ms : min={lg['min']}, med={lg['median']}, p95={lg['p95']}, "
                f"p99={lg['p99']}, max={lg['max']}",
                f"  Book sanity      : levels med={bq['bid_levels']['median']}/{bq['ask_levels']['median']}, "
                f"crossed={bq['crossed_books']}, spread med={bq['spread_bps']['median']} bps, "
                f"top5 med={_fmt_usd(bq['top5_usd']['median'])}, "
                f"within10bps med={_fmt_usd(bq['within_10bps_usd']['median'])}",
            ]
        )

    v = report["verdict"]
    lines.extend(["\n4. AUDIT VERDICT & FINDINGS", f"  Status: {v['status']}"])
    for item in v["failures"]:
        lines.append(f"  [FAIL] {item}")
    for item in v["warnings"]:
        lines.append(f"  [WARN] {item}")
    if not v["failures"] and not v["warnings"]:
        lines.append("  All pipeline checks passed cleanly with zero warnings.")
    lines.append("=" * 72)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 1: Audit live SOL L2 Parquet data.")
    parser.add_argument("--l2-dir", type=Path, default=settings.orb_data_dir / "l2")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.orb_data_dir / "research" / "phase4" / "l2_audit_report.json",
    )
    parser.add_argument("--symbol", default="SOL")
    args = parser.parse_args(argv)

    report = audit_l2_directory(args.l2_dir, symbol=args.symbol)
    print(format_audit_report(report))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON report -> {args.output}")
    return 0 if report["verdict"]["status"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())