"""Unit tests for Phase 4 Step 2 Binance archive inventory probe (no network)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from orb.research.phase4.binance_inventory import (
    format_inventory_report,
    parse_s3_list_xml,
    scan_local_historical_cache,
    summarize_archive_entries,
)


def test_parse_s3_list_xml_handles_namespace_checksums_and_pagination() -> None:
    xml_body = """<?xml version="1.0" encoding="UTF-8"?>
    <ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
      <Name>data.binance.vision</Name>
      <IsTruncated>true</IsTruncated>
      <NextContinuationToken>tok-123</NextContinuationToken>
      <Contents>
        <Key>data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-09.zip</Key>
        <Size>10485760</Size>
      </Contents>
      <Contents>
        <Key>data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-09.zip.CHECKSUM</Key>
        <Size>96</Size>
      </Contents>
      <Contents>
        <Key>data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-10.zip</Key>
        <Size>20971520</Size>
      </Contents>
    </ListBucketResult>
    """
    entries, truncated, next_tok = parse_s3_list_xml(xml_body)
    assert truncated is True
    assert next_tok == "tok-123"
    assert entries == [
        ("data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-09.zip", 10485760),
        ("data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-10.zip", 20971520),
    ]


def test_summarize_archive_entries_deduplicates_monthly_and_daily_and_finds_gaps() -> None:
    mb = 1024 * 1024
    # Monthly covers 2020-10 and 2020-12 (missing 2020-11), plus holdout 2025-07
    monthly = [
        ("data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-10.zip", 100 * mb),
        ("data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-12.zip", 150 * mb),
        ("data/futures/um/monthly/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2025-07.zip", 200 * mb),
    ]
    # Daily covers partial start month 2020-09-14..15, overlaps 2020-10-01 (should NOT double-count!),
    # and fills one day in 2025-08-01
    daily = [
        ("data/futures/um/daily/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-09-14.zip", 5 * mb),
        ("data/futures/um/daily/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-09-15.zip", 7 * mb),
        ("data/futures/um/daily/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2020-10-01.zip", 4 * mb),
        ("data/futures/um/daily/aggTrades/SOLUSDT/SOLUSDT-aggTrades-2025-08-01.zip", 8 * mb),
    ]
    summary = summarize_archive_entries(
        monthly,
        daily,
        start_date=date(2020, 9, 14),
        dev_end=date(2025, 6, 30),
        holdout_end=date(2026, 12, 31),
    )

    assert summary["available"] is True
    assert summary["cadence"] == "monthly+daily"
    assert summary["effective_first"] == "2020-09-14"
    assert summary["effective_last"] == "2025-08-01"
    # Dev = 5 + 7 (Sep partial) + 100 (Oct monthly, ignoring 4 MB daily overlap) + 150 (Dec monthly) = 262 MB
    assert summary["dev_size_mb"] == 262.0
    # Holdout = 200 (2025-07 monthly) + 8 (2025-08-01 daily) = 208 MB
    assert summary["holdout_size_mb"] == 208.0
    assert summary["total_phase4_mb"] == 470.0
    assert summary["monthly"]["missing_count"] > 0
    assert "2020-11" in summary["monthly"]["missing_sample"]
    assert summary["monthly"]["max_file_mb"] == 200.0
    assert summary["daily"]["max_file_mb"] == 8.0


def test_summarize_archive_entries_unavailable_dataset() -> None:
    summary = summarize_archive_entries([], [])
    assert summary["available"] is False
    assert summary["cadence"] == "unavailable"
    assert summary["total_phase4_mb"] == 0.0


def test_scan_local_cache_and_format_report(tmp_path: Path) -> None:
    hist = tmp_path / "historical" / "binance" / "klines_1m" / "symbol=SOL"
    hist.mkdir(parents=True)
    tbl = pa.table({"open_time_ms": [1, 2]})
    pq.write_table(tbl, hist / "2023-01.parquet")
    pq.write_table(tbl, hist / "2026-12.parquet")

    cache = scan_local_historical_cache(tmp_path / "historical" / "binance")
    assert len(cache) == 1
    assert cache[0]["dataset"] == "klines_1m"
    assert cache[0]["symbol"] == "SOL"
    assert cache[0]["first_file"] == "2023-01"
    assert cache[0]["last_file"] == "2026-12"

    fake_report = {
        "probed_at_utc": "2026-12-31T04:00:00Z",
        "storage": {"disk_free_gb": 69.8, "disk_total_gb": 76.5, "local_historical_cache_mb": 120.5},
        "local_cache": cache,
        "rest_probe": {
            "symbols": {"SOLUSDT": {"status": "TRADING", "onboard_utc": "2020-09-14T07:00:00Z"}},
            "endpoints": {"sol_allForceOrders": {"http_status": 400, "detail": "restricted"}},
        },
        "archives": {
            "SOLUSDT": {
                "aggTrades": summarize_archive_entries([], []),
            }
        },
    }
    text = format_inventory_report(fake_report)
    assert "PHASE 4 STEP 2" in text
    assert "SOLUSDT" in text
    assert "UNAVAILABLE" in text
    assert "2023-01 -> 2026-12" in text