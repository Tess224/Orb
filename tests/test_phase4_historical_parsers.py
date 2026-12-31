"""Unit tests for Phase 4 Step 3 streaming Binance ZIP parsers & microstructure bars."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from orb.research.phase4.historical_parsers import (
    aggregate_aggtrades_zip_to_1m,
    check_disk_headroom,
    cross_check_aggtrades_vs_klines,
    parse_book_depth_zip,
    parse_kline_1m_zip,
    parse_price_kline_1m_zip,
)
from orb.research.phase4.sample_download import format_sample_report


def _write_csv_zip(path: Path, csv_name: str, body: str) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(csv_name, body)
    return path


def test_aggtrades_parser_chunk_boundary_matches_single_pass_and_handles_headers(
    tmp_path: Path,
) -> None:
    # Minute 1: 600_000 .. 659_999 (4 trades: 2 buys, 2 sells; includes whale buy >= $50k)
    # Minute 2: 660_000 .. 719_999 (3 trades: low before high)
    rows = [
        # id, price, qty, first_id, last_id, transact_time, is_buyer_maker
        # is_buyer_maker=false -> aggressive BUY
        "1,100.0,600.0,10,14,600500,false",   # BUY $60,000 (whale >= $50k, 5 fills)
        "2,100.5,120.0,15,16,601500,false",   # BUY $12,060 (mid >= $10k, 2 fills, run=2)
        "3,100.2,50.0,17,17,603500,true",     # SELL $5,010 (1 fill)
        "4,99.8,200.0,18,20,605500,true",     # SELL $19,960 (mid >= $10k, 3 fills, run=2)
        # Minute 2
        "5,99.5,10.0,21,21,660100,true",      # SELL low=99.5 at sec 0
        "6,100.0,20.0,22,23,661200,false",    # BUY at sec 1
        "7,101.0,30.0,24,25,662300,false",    # BUY high=101.0 at sec 2 -> low before high (-1)
    ]
    body_no_hdr = "\n".join(rows) + "\n"
    body_hdr = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n" + body_no_hdr

    z_no_hdr = _write_csv_zip(tmp_path / "agg_no_hdr.zip", "SOLUSDT-aggTrades-2021-01-15.csv", body_no_hdr)
    z_hdr = _write_csv_zip(tmp_path / "agg_hdr.zip", "SOLUSDT-aggTrades-2024-03-15.csv", body_hdr)

    # Single-chunk pass vs tiny chunk_rows=2 pass (splits Minute 1 across chunks!)
    tbl_single, st_single = aggregate_aggtrades_zip_to_1m(z_no_hdr, chunk_rows=100)
    tbl_chunked, st_chunked = aggregate_aggtrades_zip_to_1m(z_hdr, chunk_rows=2)

    assert st_single["has_header"] is False
    assert st_chunked["has_header"] is True
    assert st_single["raw_rows"] == 7
    assert tbl_single.num_rows == 2
    assert tbl_chunked.num_rows == 2

    df1 = tbl_single.to_pandas()
    df2 = tbl_chunked.to_pandas()
    for col in df1.columns:
        assert np.allclose(df1[col].to_numpy(dtype=np.float64), df2[col].to_numpy(dtype=np.float64))

    m1 = df1.iloc[0]
    assert int(m1["open_time_ms"]) == 600_000
    assert np.isclose(m1["buy_base"], 720.0)
    assert np.isclose(m1["sell_base"], 250.0)
    assert int(m1["agg_trade_count"]) == 4
    assert int(m1["raw_fill_count"]) == 11
    assert int(m1["large_buy_count"]) == 1
    assert np.isclose(m1["large_buy_quote"], 60_000.0)
    assert np.isclose(m1["mid_buy_quote"], 72_060.0)
    assert np.isclose(m1["mid_sell_quote"], 19_960.0)
    assert int(m1["max_buy_run"]) == 2
    assert int(m1["max_sell_run"]) == 2
    # Signs: [+1, +1, -1, -1] -> products: [+1, -1, +1] -> sum = +1
    assert int(m1["sign_autocorr_num"]) == 1
    assert int(m1["active_seconds"]) == 4
    assert int(m1["high_before_low"]) == 1  # high=100.5 at idx 1, low=99.8 at idx 3
    # Positive signed flow moves price up, negative moves price down -> Kyle lambda cov > 0
    assert float(m1["signed_flow_cov"]) > 0.0
    assert float(m1["signed_flow_var"]) > 0.0
    assert float(m1["tick_rv_sq"]) > 0.0

    m2 = df1.iloc[1]
    assert int(m2["high_before_low"]) == -1


def test_kline_and_aggtrades_cross_check_proves_buy_direction(tmp_path: Path) -> None:
    agg_csv = (
        "1,50.0,10.0,1,1,600100,false\n"   # BUY 10 base, 500 quote
        "2,50.0,4.0,2,2,601100,true\n"     # SELL 4 base, 200 quote
    )
    kline_csv = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
        "600000,50.0,50.0,50.0,50.0,14.0,659999,700.0,2,10.0,500.0,0\n"
    )
    agg_tbl, _ = aggregate_aggtrades_zip_to_1m(_write_csv_zip(tmp_path / "a.zip", "a.csv", agg_csv))
    kl_tbl, _ = parse_kline_1m_zip(_write_csv_zip(tmp_path / "k.zip", "k.csv", kline_csv))

    cc = cross_check_aggtrades_vs_klines(agg_tbl, kl_tbl)
    assert cc["matched_minutes"] == 1
    assert cc["total_vol_ratio_pct"] == 100.0
    assert cc["taker_buy_ratio_pct"] == 100.0
    assert cc["median_min_buy_rel_err_pct"] == 0.0


def test_book_depth_and_premium_index_parsers(tmp_path: Path) -> None:
    bd_csv = (
        "timestamp,percentage,depth,notional\n"
        "2024-03-15 00:00:30,-5,5000.0,900000.0\n"
        "2024-03-15 00:00:30,-1,1000.0,180000.0\n"
        "2024-03-15 00:00:30,1,1200.0,216000.0\n"
        "2024-03-15 00:00:30,5,6000.0,1080000.0\n"
        "2024-03-15 00:01:00,-1,1100.0,198000.0\n"
        "2024-03-15 00:01:00,1,1300.0,234000.0\n"
    )
    bd_tbl, bd_st = parse_book_depth_zip(_write_csv_zip(tmp_path / "bd.zip", "bd.csv", bd_csv))
    assert bd_st["has_header"] is True
    assert bd_tbl.num_rows == 2
    assert bd_st["pct_bands_seen"] == [-5, -1, 1, 5]
    bdf = bd_tbl.to_pandas()
    assert bdf.loc[0, "bid_notional_1pct"] == 180_000.0
    assert bdf.loc[0, "ask_notional_1pct"] == 216_000.0
    assert bdf.loc[0, "bid_depth_5pct"] == 5000.0
    assert np.isnan(bdf.loc[1, "bid_notional_5pct"])

    pm_csv = "600000,0.0001,0.0002,-0.0001,0.00015,0,659999,0,0,0,0,0\n"
    pm_tbl, pm_st = parse_price_kline_1m_zip(_write_csv_zip(tmp_path / "pm.zip", "pm.csv", pm_csv))
    assert pm_st["has_header"] is False
    assert pm_tbl.num_rows == 1
    assert np.isclose(pm_tbl.to_pandas().loc[0, "close"], 0.00015)


def test_disk_headroom_guard_and_report_formatter(tmp_path: Path) -> None:
    free_gb = check_disk_headroom(tmp_path, min_free_gb=0.01)
    assert free_gb > 0.0
    with pytest.raises(RuntimeError, match="Disk safety floor breached"):
        check_disk_headroom(tmp_path, min_free_gb=1e9)

    report = {
        "benchmarked_at_utc": "2026-12-31T04:30:00Z",
        "storage": {"sample_parquet_total_mb": 1.25, "disk_free_gb": 69.8},
        "samples": [
            {
                "symbol": "SOLUSDT",
                "date": "2024-03-15",
                "aggTrades": {
                    "zip_mb": 25.0,
                    "parquet_kb": 80.0,
                    "compression_x": 320.0,
                    "raw_rows": 1_500_000,
                    "dl_sec": 1.5,
                    "parse_sec": 2.0,
                    "has_header": True,
                },
                "cross_check": {"total_vol_ratio_pct": 100.0, "taker_buy_ratio_pct": 100.0},
                "bookDepth": {
                    "zip_kb": 250.0,
                    "parquet_kb": 95.0,
                    "output_snapshots": 2880,
                    "pct_bands_seen": [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5],
                },
            }
        ],
    }
    text = format_sample_report(report)
    assert "PHASE 4 STEP 3" in text
    assert "320x" in text
    assert "100.000%" in text
    assert "PROJECTED STEP 4 FOOTPRINT" in text