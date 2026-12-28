"""Unit tests for Binance Vision CSV parsers, date splitting, and Parquet output."""

from datetime import date
from pathlib import Path

import duckdb
import pytest

from orb.research.download_binance import (
    KLINE_1M_SCHEMA,
    _dedup_and_write_parquet,
    parse_funding_csv,
    parse_klines_csv,
    parse_metrics_csv,
    parse_price_klines_csv,
    split_months_and_trailing_days,
)


def test_split_months_and_trailing_days() -> None:
    months, days = split_months_and_trailing_days(date(2026, 10, 1), date(2026, 12, 23))
    assert months == [(2026, 10), (2026, 11)]
    assert len(days) == 23
    assert days[0] == date(2026, 12, 1)
    assert days[-1] == date(2026, 12, 23)


def test_parse_klines_handles_header_and_headerless() -> None:
    csv_with_header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
        "taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "1704067200000,100.0,101.5,99.5,101.0,50.0,1704067259999,5025.0,120,30.0,3015.0,0\n"
    )
    csv_no_header = (
        "1704067260000,101.0,102.0,100.5,101.5,40.0,1704067319999,4050.0,95,20.0,2025.0,0\n"
    )
    t1 = parse_klines_csv(csv_with_header)
    t2 = parse_klines_csv(csv_no_header)
    assert t1.num_rows == 1
    assert t2.num_rows == 1
    assert t1["taker_buy_quote"][0].as_py() == pytest.approx(3015.0)
    assert t2["close"][0].as_py() == pytest.approx(101.5)


def test_parse_mark_funding_and_metrics_preserves_nulls() -> None:
    mark_csv = "open_time,open,high,low,close,ignore\n1704067200000,200,202,199,201,0\n"
    mt = parse_price_klines_csv(mark_csv)
    assert mt.num_rows == 1 and mt["high"][0].as_py() == pytest.approx(202.0)

    fund_csv = "calc_time,funding_interval_hours,last_funding_rate\n1704067200000,8,0.0001\n"
    ft = parse_funding_csv(fund_csv)
    assert ft.num_rows == 1
    assert ft["funding_interval_hours"][0].as_py() == 8
    assert ft["funding_rate"][0].as_py() == pytest.approx(0.0001)

    metrics_csv = (
        "create_time,symbol,sum_open_interest,sum_open_interest_value,"
        "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
        "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
        "2026-01-01 00:05:00,SOLUSDT,1000.5,200100.0,1.2,,0.95,1.05\n"
    )
    ox = parse_metrics_csv(metrics_csv)
    assert ox.num_rows == 1
    assert ox["sum_open_interest_value"][0].as_py() == pytest.approx(200100.0)
    # Blank field stays None, never fake 0
    assert ox["sum_toptrader_long_short_ratio"][0].as_py() is None


def test_dedup_and_write_parquet_sorted(tmp_path: Path) -> None:
    row_a = "1704067260000,101,102,100,101.5,10,1704067319999,1010,5,5,505,0\n"
    row_b = "1704067200000,100,101,99,100.5,10,1704067259999,1000,5,5,500,0\n"
    out = tmp_path / "test.parquet"
    n = _dedup_and_write_parquet(
        [parse_klines_csv(row_a + row_b + row_a)],
        KLINE_1M_SCHEMA,
        "open_time_ms",
        out,
    )
    assert n == 2
    con = duckdb.connect()
    rows = con.execute(f"SELECT open_time_ms FROM read_parquet('{out}')").fetchall()
    con.close()
    assert rows == [(1704067200000,), (1704067260000,)]