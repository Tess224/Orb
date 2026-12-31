"""Unit tests for Phase 4 Step 1 SOL L2 book reconstruction and pipeline audit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from orb.research.phase4.l2_audit import (
    audit_l2_directory,
    format_audit_report,
    main,
)
from orb.research.phase4.l2_book import (
    BinanceL2Reconstructor,
    OrderBookState,
    RawL2Row,
    compare_top_levels,
    reorder_binance_rows,
)
from orb.storage.parquet_l2 import L2EventRecord, ParquetL2Writer


def _row(
    event_type: str,
    ts_ms: int,
    first_u: int,
    final_u: int,
    prev_u: int,
    bids: list[list[str]],
    asks: list[list[str]],
    date_str: str = "2026-12-29",
) -> RawL2Row:
    return RawL2Row(
        date_str=date_str,
        event_type=event_type,
        event_time_ms=ts_ms,
        ingested_time_ms=ts_ms + 25,
        first_update_id=first_u,
        final_update_id=final_u,
        prev_final_update_id=prev_u,
        bids_json=json.dumps(bids, separators=(",", ":")),
        asks_json=json.dumps(asks, separators=(",", ":")),
    )


def test_order_book_state_updates_deletions_and_metrics() -> None:
    book = OrderBookState()
    book.load_snapshot([(100.0, 10.0), (99.9, 20.0)], [(100.1, 15.0), (100.2, 25.0)])
    assert book.best_bid == 100.0
    assert book.best_ask == 100.1
    assert book.is_crossed() is False
    assert round(book.spread_bps() or 0.0, 2) == 10.0

    # Delete best bid, tighten best ask
    book.apply_diff([(100.0, 0.0)], [(100.05, 5.0)])
    assert book.best_bid == 99.9
    assert book.best_ask == 100.05
    assert book.is_crossed() is False

    depth = book.depth_snapshot_usd()
    assert depth["top1_usd"] > 0.0
    assert depth["top5_usd"] >= depth["top1_usd"]

    # Cross the book intentionally
    book.apply_diff([(100.1, 2.0)], [])
    assert book.is_crossed() is True


def test_reconstructor_bridges_reorders_checks_checkpoints_and_recovers_gaps() -> None:
    t0 = 1_767_000_000_000
    snap_bids = [["100.00", "10.0"], ["99.90", "20.0"]]
    snap_asks = [["100.10", "12.0"], ["100.20", "18.0"]]

    # Include: pre-snapshot diff, snapshot, overlapping bridge diff, continuous diff,
    # exact-ID checkpoint (stored slightly out of order after next diff!), mid-batch checkpoint,
    # sequence gap + recovery checkpoint + bridge.
    raw_rows = [
        _row("diff", t0 - 250, 90, 95, 89, [["99.80", "5.0"]], []),
        _row("snapshot", t0, 100, 100, 0, snap_bids, snap_asks),
        _row("diff", t0 + 250, 98, 105, 95, [["100.00", "15.0"]], [["100.10", "11.0"]]),
        _row("diff", t0 + 500, 106, 110, 105, [["99.95", "8.0"]], []),
        # Next diff arrives at 111..120; exact checkpoint at 110 stored AFTER it to test reordering
        _row("diff", t0 + 750, 111, 120, 110, [["100.00", "14.0"]], []),
        _row(
            "checkpoint",
            t0 + 800,
            110,
            110,
            0,
            [["100.00", "15.0"], ["99.95", "8.0"], ["99.90", "20.0"]],
            [["100.10", "11.0"], ["100.20", "18.0"]],
        ),
        # Mid-batch checkpoint at 125 between cur_u=120 and next diff 121..130
        _row(
            "checkpoint",
            t0 + 900,
            125,
            125,
            0,
            [["100.00", "14.0"], ["99.95", "8.0"], ["99.90", "20.0"]],
            [["100.10", "11.0"], ["100.20", "18.0"]],
        ),
        _row("diff", t0 + 1000, 121, 130, 120, [["100.00", "13.0"]], []),
        # Sequence gap: pu=199 != 130, followed by recovery checkpoint at 210 and bridge 208..215
        _row("diff", t0 + 2000, 200, 205, 199, [["100.00", "1.0"]], []),
        _row("checkpoint", t0 + 2100, 210, 210, 0, [["100.00", "50.0"]], [["100.10", "50.0"]]),
        _row("diff", t0 + 2250, 208, 215, 205, [["100.00", "49.0"]], []),
    ]

    recon = BinanceL2Reconstructor(sample_every=1)
    for row in reorder_binance_rows(iter(raw_rows), window_size=32):
        recon.process(row)

    assert recon.snapshots_seen == 1
    assert recon.checkpoints_seen == 3
    assert recon.diffs_skipped_pre_snapshot == 1
    assert recon.bridge_successes == 2
    assert recon.bridge_failures == 0
    assert recon.sequence_gaps == 1
    assert recon.post_gap_resets == 1
    assert recon.diffs_applied_synced == 5
    assert recon.crossed_books_after_diff == 0

    assert len(recon.exact_id_checks) == 1
    assert recon.exact_id_checks[0]["best_bid_match"] is True
    assert recon.exact_id_checks[0]["best_bid_qty_match"] is True
    assert recon.exact_id_checks[0]["top_n_qty_match_pct"] == 100.0

    assert len(recon.mid_batch_checks) == 1
    assert recon.mid_batch_checks[0]["mid_diff_bps"] == 0.0
    assert recon.book.bids[100.0] == 49.0


def test_compare_top_levels_detects_mismatch() -> None:
    book = OrderBookState()
    book.load_snapshot([(100.0, 10.0)], [(100.1, 10.0)])
    cmp = compare_top_levels(book, [(99.0, 10.0)], [(100.1, 10.0)], depth=5)
    assert cmp["comparable"] is True
    assert cmp["best_bid_match"] is False
    assert cmp["best_ask_match"] is True
    assert cmp["mid_diff_bps"] > 0.0


def test_end_to_end_audit_across_compacted_and_hourly_files(tmp_path: Path) -> None:
    l2_dir = tmp_path / "l2"
    writer = ParquetL2Writer(base_dir=l2_dir, max_buffer_events=500)

    # Day 1 (compacted): 2026-12-28 23:59:59.000 -> crosses midnight into Day 2 (hourly chunks)
    day1_base = int(datetime(2026, 12, 28, 23, 59, 59, tzinfo=timezone.utc).timestamp() * 1000)
    bids_json = '[["60.00","100.0"],["59.99","200.0"]]'
    asks_json = '[["60.01","110.0"],["60.02","220.0"]]'

    records = [
        L2EventRecord("binance", "SOL", "snapshot", day1_base, day1_base + 10, 1000, 1000, 0, bids_json, asks_json),
        L2EventRecord("binance", "SOL", "diff", day1_base + 250, day1_base + 260, 1000, 1005, 999, '[["60.00","105.0"]]', "[]"),
        L2EventRecord("binance", "SOL", "diff", day1_base + 500, day1_base + 510, 1006, 1010, 1005, "[]", '[["60.01","115.0"]]'),
        L2EventRecord("binance", "SOL", "checkpoint", day1_base + 501, day1_base + 515, 1010, 1010, 0, '[["60.00","105.0"],["59.99","200.0"]]', '[["60.01","115.0"],["60.02","220.0"]]'),
        # Day 2 diff continues cleanly across midnight UTC!
        L2EventRecord("binance", "SOL", "diff", day1_base + 1250, day1_base + 1265, 1011, 1015, 1010, '[["60.00","120.0"]]', "[]"),
        # Hyperliquid snapshots on Day 1 and Day 2
        L2EventRecord("hyperliquid", "SOL", "snapshot", day1_base, day1_base + 30, day1_base, day1_base, 0, "[[60.0,50.0],[59.99,80.0]]", "[[60.02,60.0],[60.03,90.0]]"),
        L2EventRecord("hyperliquid", "SOL", "snapshot", day1_base + 1500, day1_base + 1525, day1_base + 1500, day1_base + 1500, 0, "[[60.01,55.0],[60.0,80.0]]", "[[60.02,65.0],[60.03,90.0]]"),
    ]
    for r in records:
        assert writer.append(r) is True
    writer.flush()
    writer.compact_completed_days(now_utc=datetime(2026, 12, 29, 1, 0, 0, tzinfo=timezone.utc))

    report = audit_l2_directory(l2_dir, symbol="SOL", sample_every=1)
    assert report["verdict"]["status"] == "PASS"
    assert report["binance"]["present"] is True
    assert len(report["binance"]["days"]) == 2
    assert report["binance"]["days"][0]["compacted"] is True
    assert report["binance"]["days"][1]["compacted"] is False
    assert report["binance"]["reconstruction"]["synced_coverage_pct"] == 100.0
    assert report["binance"]["reconstruction"]["sequence_gaps"] == 0
    assert report["binance"]["reconstruction"]["exact_id_checkpoints"]["best_bid_ask_exact_pct"] == 100.0
    assert report["hyperliquid"]["present"] is True
    assert report["hyperliquid"]["book_quality"]["crossed_books"] == 0

    rendered = format_audit_report(report)
    assert "Verdict: PASS" in rendered
    assert "2026-12-28" in rendered
    assert "2026-12-29" in rendered

    # CLI test
    out_json = tmp_path / "audit_out.json"
    exit_code = main(["--l2-dir", str(l2_dir), "--output", str(out_json)])
    assert exit_code == 0
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["verdict"]["status"] == "PASS"


def test_audit_fails_cleanly_when_no_binance_files(tmp_path: Path) -> None:
    report = audit_l2_directory(tmp_path / "missing_l2", symbol="SOL")
    assert report["verdict"]["status"] == "FAIL"
    assert report["binance"]["present"] is False