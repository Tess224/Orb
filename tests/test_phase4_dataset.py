"""Unit tests for Phase 4 Step 4 dataset builder & Development coverage/frozen-depth audit."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from orb.research.download_binance import KLINE_1M_SCHEMA
from orb.research.phase4.build_dataset import concat_dedup_tables, iter_year_months
from orb.research.phase4.coverage_audit import (
    audit_1m_series,
    audit_aggtrades_vs_klines_full,
    audit_book_depth_quality,
    format_coverage_report,
    list_monthly_parquets,
    run_dev_coverage_audit,
)
from orb.research.phase4.historical_parsers import (
    AGGTRADE_1M_SCHEMA,
    BOOK_DEPTH_SCHEMA,
    write_parquet_atomic,
)


def _utc_ms(y: int, m: int, d: int, hh: int = 0, mm: int = 0) -> int:
    return int(datetime(y, m, d, hh, mm, tzinfo=timezone.utc).timestamp() * 1000)


def test_iter_year_months_and_concat_dedup() -> None:
    yms = iter_year_months("2020-09", "2021-01")
    assert yms == ["2020-09", "2020-10", "2020-11", "2020-12", "2021-01"]

    schema = pa.schema([("open_time_ms", pa.int64()), ("val", pa.float64())])
    t1 = pa.table({"open_time_ms": [200, 100], "val": [2.0, 1.0]}, schema=schema)
    t2 = pa.table({"open_time_ms": [200, 300], "val": [2.5, 3.0]}, schema=schema)
    out = concat_dedup_tables([t1, t2], schema, "open_time_ms")
    assert out["open_time_ms"].to_pylist() == [100, 200, 300]
    assert out["val"].to_pylist() == [1.0, 2.5, 3.0]


def test_list_monthly_parquets_strictly_excludes_holdout(tmp_path: Path) -> None:
    sym_dir = tmp_path / "klines_1m" / "symbol=SOL"
    sym_dir.mkdir(parents=True)
    tbl = pa.table({"open_time_ms": [1]})
    for ym in ("2025-05", "2025-06", "2025-07", "2026-12"):
        pq.write_table(tbl, sym_dir / f"{ym}.parquet")

    files = list_monthly_parquets(tmp_path, "klines_1m", "SOL", start_ym="2020-09", end_ym="2025-06")
    assert [p.stem for p in files] == ["2025-05", "2025-06"]


def test_audit_1m_series_detects_gaps_duplicates_and_bad_prices(tmp_path: Path) -> None:
    t0 = _utc_ms(2024, 1, 1, 0, 0)
    # Present: min 0, 1, 2 (dup), then gap of 20 mins -> min 23, 24 (zero vol)
    ts = [t0, t0 + 60_000, t0 + 120_000, t0 + 120_000, t0 + 23 * 60_000, t0 + 24 * 60_000]
    tbl = pa.table(
        {
            "open_time_ms": ts,
            "open": [100.0] * 6,
            "high": [101.0] * 6,
            "low": [99.0] * 6,
            "close": [100.0, 100.0, 100.0, 100.0, float("nan"), 100.0],
            "volume_base": [10.0, 10.0, 10.0, 10.0, 10.0, 0.0],
            "volume_quote": [1000.0] * 6,
            "trade_count": [5] * 6,
            "taker_buy_base": [5.0] * 6,
            "taker_buy_quote": [500.0] * 6,
        },
        schema=KLINE_1M_SCHEMA,
    )
    f = tmp_path / "2024-01.parquet"
    write_parquet_atomic(tbl, f)

    res = audit_1m_series(
        [f],
        start_ms=t0,
        end_ms=t0 + 24 * 60_000,
        check_price_col="close",
        check_vol_col="volume_base",
    )
    assert res["present"] is True
    assert res["unique_minutes"] == 5
    assert res["expected_minutes"] == 25
    assert res["duplicate_rows"] == 1
    assert res["missing_minutes"] == 20
    assert res["gaps_gt_15m"] == 1
    assert res["longest_gap_min"] == 20
    assert res["nan_price_rows"] == 1
    assert res["zero_vol_rows"] == 1


def test_book_depth_audit_detects_live_frozen_and_missing_days(tmp_path: Path) -> None:
    # Day 1 (2025-05-14): live (varying notional across 10 snapshots)
    # Day 2 (2025-05-15): frozen (constant notional like real Binance outage!)
    # Day 3 (2025-05-16): missing
    d1_base = _utc_ms(2025, 5, 14, 0, 0)
    d2_base = _utc_ms(2025, 5, 15, 0, 0)

    times = [d1_base + i * 30_000 for i in range(10)] + [d2_base + i * 30_000 for i in range(10)]
    b1 = [100_000.0 + i * 1000.0 for i in range(10)] + [500_000.0] * 10
    a1 = [110_000.0 + i * 900.0 for i in range(10)] + [510_000.0] * 10
    b5 = [400_000.0 + i * 2000.0 for i in range(10)] + [2_000_000.0] * 10
    a5 = [420_000.0 + i * 2100.0 for i in range(10)] + [2_100_000.0] * 10

    cols = {f.name: [0.0] * 20 for f in BOOK_DEPTH_SCHEMA}
    cols["time_ms"] = times
    cols["bid_notional_1pct"] = b1
    cols["ask_notional_1pct"] = a1
    cols["bid_notional_5pct"] = b5
    cols["ask_notional_5pct"] = a5
    f = tmp_path / "2025-05.parquet"
    write_parquet_atomic(pa.table(cols, schema=BOOK_DEPTH_SCHEMA), f)

    res = audit_book_depth_quality(
        [f],
        start_date=date(2025, 5, 14),
        end_date=date(2025, 5, 16),
    )
    assert res["live_days"] == 1
    assert res["frozen_days"] == 1
    assert res["missing_days"] == 1
    assert res["frozen_ranges"] == ["2025-05-15"]
    assert res["missing_ranges"] == ["2025-05-16"]
    assert res["daily_mask"]["2025-05-14"]["status"] == "live"
    assert res["daily_mask"]["2025-05-15"]["status"] == "frozen"


def test_full_aggtrades_vs_klines_cross_check_and_dev_report(tmp_path: Path) -> None:
    hist = tmp_path / "historical" / "binance"
    t0 = _utc_ms(2024, 3, 15, 0, 0)

    kl = pa.table(
        {
            "open_time_ms": [t0, t0 + 60_000],
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.5, 100.5],
            "volume_base": [20.0, 30.0],
            "volume_quote": [2000.0, 3000.0],
            "trade_count": [4, 6],
            "taker_buy_base": [12.0, 15.0],
            "taker_buy_quote": [1200.0, 1500.0],
        },
        schema=KLINE_1M_SCHEMA,
    )
    write_parquet_atomic(kl, hist / "klines_1m" / "symbol=SOL" / "2024-03.parquet")

    ag_cols = {f.name: [0.0 if pa.types.is_floating(f.type) else 0] * 2 for f in AGGTRADE_1M_SCHEMA}
    ag_cols["open_time_ms"] = [t0, t0 + 60_000]
    ag_cols["buy_base"] = [12.0, 15.0]
    ag_cols["sell_base"] = [8.0, 15.0]
    ag_cols["last_price"] = [100.5, 100.5]
    write_parquet_atomic(pa.table(ag_cols, schema=AGGTRADE_1M_SCHEMA), hist / "aggtrades_1m" / "symbol=SOL" / "2024-03.parquet")

    cc = audit_aggtrades_vs_klines_full(hist, symbol="SOL", start_ym="2020-09", end_ym="2025-06")
    assert cc["months_checked"] == 1
    assert cc["overall_total_vol_ratio_pct"] == 100.0
    assert cc["overall_taker_buy_ratio_pct"] == 100.0
    assert cc["flagged_months"] == []

    report = run_dev_coverage_audit(tmp_path, symbols=("SOL",))
    text = format_coverage_report(report)
    assert "PHASE 4 STEP 4" in text
    assert "100.0000%" in text