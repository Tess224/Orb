"""Unit tests for ParquetL2Writer, daily compaction, and Binance SOL L2 parsers."""

from datetime import datetime, timezone
from pathlib import Path

import duckdb

from orb.data.exchanges.binance_sol_l2 import (
    has_sequence_gap,
    parse_binance_depth_diff,
    parse_binance_depth_snapshot,
)
from orb.storage.parquet_l2 import L2EventRecord, ParquetL2Writer


def _make_record(event_time_ms: int, final_u: int, venue: str = "binance") -> L2EventRecord:
    return L2EventRecord(
        venue=venue,
        symbol="SOL",
        event_type="diff",
        event_time_ms=event_time_ms,
        ingested_time_ms=event_time_ms + 5,
        first_update_id=final_u - 1,
        final_update_id=final_u,
        prev_final_update_id=final_u - 2,
        bids_json='[["200.0","10.0"]]',
        asks_json='[["200.1","12.0"]]',
    )


def test_parquet_writer_flushes_compacts_and_reads_with_duckdb(tmp_path: Path) -> None:
    writer = ParquetL2Writer(base_dir=tmp_path / "l2", max_buffer_events=100)

    # Two events on 2026-12-26 UTC (completed day relative to 2026-12-27)
    t1 = int(datetime(2026, 12, 26, 10, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t2 = int(datetime(2026, 12, 26, 11, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert writer.append(_make_record(t2, 200)) is True
    assert writer.append(_make_record(t1, 100)) is True

    written = writer.flush()
    assert written == 2
    assert writer.buffered_count == 0

    compacted = writer.compact_completed_days(
        now_utc=datetime(2026, 12, 27, 1, 0, 0, tzinfo=timezone.utc)
    )
    assert compacted == 1

    day_file = tmp_path / "l2" / "venue=binance" / "symbol=SOL" / "date=2026-12-26" / "day.parquet"
    assert day_file.exists()
    # Hourly chunks should be cleaned up after compaction
    assert list(day_file.parent.glob("hour_*.parquet")) == []

    # Verify DuckDB reads the compacted Parquet sorted by event_time_ms
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT event_time_ms, final_update_id FROM read_parquet('{day_file}')"
    ).fetchall()
    con.close()
    assert rows == [(t1, 100), (t2, 200)]


def test_parquet_writer_bounded_buffer_drops_safely(tmp_path: Path) -> None:
    drops: list[tuple[str, int]] = []
    writer = ParquetL2Writer(
        base_dir=tmp_path / "l2",
        max_buffer_events=2,
        on_drop=lambda v, c: drops.append((v, c)),
    )
    t0 = int(datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    assert writer.append(_make_record(t0, 1)) is True
    assert writer.append(_make_record(t0 + 250, 2)) is True
    assert writer.append(_make_record(t0 + 500, 3)) is False  # over cap
    assert writer.dropped_total == 1
    assert drops == [("binance", 1)]


def test_binance_sol_l2_parsers_and_sequence_gap() -> None:
    assert has_sequence_gap(None, 500) is False
    assert has_sequence_gap(500, 500) is False
    assert has_sequence_gap(500, 501) is True

    diff = parse_binance_depth_diff(
        "SOL",
        {
            "E": 1766836800000,
            "U": 1001,
            "u": 1005,
            "pu": 1000,
            "b": [["200.0", "5.0"]],
            "a": [["200.1", "4.0"]],
        },
    )
    assert diff is not None
    assert diff.event_type == "diff"
    assert diff.prev_final_update_id == 1000

    snap = parse_binance_depth_snapshot(
        "SOL",
        {"lastUpdateId": 2000, "E": 1766836805000, "bids": [["200.0", "5.0"]], "asks": [["200.1", "4.0"]]},
        event_type="checkpoint",
    )
    assert snap.event_type == "checkpoint"
    assert snap.final_update_id == 2000