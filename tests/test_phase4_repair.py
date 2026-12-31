"""Unit tests for Phase 4 agg_trade_id dedup, minute coalescing, and gap repair helpers."""

from __future__ import annotations

import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa

from orb.research.download_binance import KLINE_1M_SCHEMA
from orb.research.phase4.historical_parsers import (
    aggregate_aggtrades_zip_to_1m,
    write_parquet_atomic,
)
from orb.research.phase4.repair_gaps import (
    find_incomplete_days_in_month,
    parse_rest_klines_json,
)


def _write_csv_zip(path: Path, name: str, body: str) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, body)
    return path


def test_aggtrades_deduplicates_2x_4x_binance_duplicate_ids_and_coalesces_split_minutes(
    tmp_path: Path,
) -> None:
    # Simulate Binance 2022-09 bug: agg_trade_id 101 repeated 4x, plus out-of-order chunk split!
    rows = [
        "101,35.0,10.0,1,1,600100,false",
        "101,35.0,10.0,1,1,600100,false",
        "101,35.0,10.0,1,1,600100,false",
        "101,35.0,10.0,1,1,600100,false",
        "102,35.1,5.0,2,2,660100,true",    # Minute 2
        "103,35.2,7.0,3,3,720100,false",   # Minute 3
        # Out-of-order trade returning to Minute 1 in a later chunk!
        "104,35.3,4.0,4,4,605000,false",
    ]
    zp = _write_csv_zip(tmp_path / "dup.zip", "dup.csv", "\n".join(rows) + "\n")
    # Small chunk_rows=3 forces Minute 1 to emit in chunk 1 AND again in chunk 3 -> must coalesce!
    tbl, _ = aggregate_aggtrades_zip_to_1m(zp, chunk_rows=3)
    df = tbl.to_pandas()

    assert len(df) == 3  # 0 duplicate open_time_ms rows!
    m1 = df.loc[df["open_time_ms"] == 600_000].iloc[0]
    # 10.0 (deduped from 4 copies!) + 4.0 (coalesced from late chunk) = 14.0
    assert np.isclose(m1["buy_base"], 14.0)
    assert int(m1["agg_trade_count"]) == 2


def test_find_incomplete_days_and_parse_rest_klines(tmp_path: Path) -> None:
    # Build a synthetic 2022-04 month missing 2022-04-01 and 2022-04-02 (all other days have 1440 mins)
    ts_list: list[int] = []
    for day in range(3, 31):
        base = int(datetime(2022, 4, day, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        ts_list.extend(base + i * 60_000 for i in range(1440))

    tbl = pa.table(
        {
            "open_time_ms": ts_list,
            "open": [100.0] * len(ts_list),
            "high": [101.0] * len(ts_list),
            "low": [99.0] * len(ts_list),
            "close": [100.0] * len(ts_list),
            "volume_base": [10.0] * len(ts_list),
            "volume_quote": [1000.0] * len(ts_list),
            "trade_count": [5] * len(ts_list),
            "taker_buy_base": [5.0] * len(ts_list),
            "taker_buy_quote": [500.0] * len(ts_list),
        },
        schema=KLINE_1M_SCHEMA,
    )
    pq_path = tmp_path / "2022-04.parquet"
    write_parquet_atomic(tbl, pq_path)

    bad = find_incomplete_days_in_month(pq_path, "2022-04")
    assert bad == [date(2022, 4, 1), date(2022, 4, 2)]

    raw_rest = [
        [1648771200000, "120.0", "121.0", "119.5", "120.5", "500.0", 1648771259999, "60250.0", 150, "260.0", "31330.0", "0"]
    ]
    full_tbl = parse_rest_klines_json(raw_rest, is_full_kline=True)
    price_tbl = parse_rest_klines_json(raw_rest, is_full_kline=False)
    assert full_tbl.num_rows == 1
    assert np.isclose(full_tbl["taker_buy_base"][0].as_py(), 260.0)
    assert price_tbl.num_rows == 1
    assert np.isclose(price_tbl["close"][0].as_py(), 120.5)