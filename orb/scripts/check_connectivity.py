"""Verify live public connectivity to Binance Futures and Hyperliquid.

Run with:
    python -m orb.scripts.check_connectivity
"""

import asyncio
import sys
import time
from typing import Any

import aiohttp

from orb.core.assets import ALL_ASSETS, Venue
from orb.core.config import get_settings


async def check_binance(session: aiohttp.ClientSession, base_url: str) -> bool:
    """Check Binance Futures REST reachability, latency, and all 13 perpetuals."""
    print("\n--- Checking Binance Futures (USD-M) ---")
    t0 = time.perf_counter()
    try:
        async with session.get(f"{base_url}/fapi/v1/time", timeout=10) as resp:
            latency_ms = (time.perf_counter() - t0) * 1000
            if resp.status == 451:
                print(
                    "FAIL: Binance returned HTTP 451 (geo-blocked in this server location)."
                )
                return False
            if resp.status != 200:
                print(f"FAIL: /fapi/v1/time returned HTTP {resp.status}")
                return False
            time_data = await resp.json()
            drift_ms = abs(int(time.time() * 1000) - int(time_data["serverTime"]))
            print(f"OK: /fapi/v1/time ({latency_ms:.0f} ms, clock drift {drift_ms} ms)")

        async with session.get(f"{base_url}/fapi/v1/exchangeInfo", timeout=15) as resp:
            if resp.status != 200:
                print(f"FAIL: /fapi/v1/exchangeInfo returned HTTP {resp.status}")
                return False
            info = await resp.json()
    except Exception as exc:
        print(f"FAIL: Could not reach Binance Futures ({exc})")
        return False

    active_perps = {
        s["symbol"]
        for s in info.get("symbols", [])
        if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING"
    }

    missing = [
        a.binance_symbol for a in ALL_ASSETS if a.binance_symbol not in active_perps
    ]
    if missing:
        print(f"FAIL: Missing or inactive Binance perpetuals: {missing}")
        return False

    print(f"OK: All {len(ALL_ASSETS)} V1 perpetual contracts are active on Binance.")
    return True


async def check_hyperliquid(session: aiohttp.ClientSession, info_url: str) -> bool:
    """Check Hyperliquid public /info reachability, latency, and all 13 perpetuals."""
    print("\n--- Checking Hyperliquid ---")
    t0 = time.perf_counter()
    try:
        async with session.post(
            info_url,
            json={"type": "metaAndAssetCtxs"},
            timeout=15,
        ) as resp:
            latency_ms = (time.perf_counter() - t0) * 1000
            if resp.status != 200:
                print(f"FAIL: Hyperliquid /info returned HTTP {resp.status}")
                return False
            payload: list[Any] = await resp.json()
    except Exception as exc:
        print(f"FAIL: Could not reach Hyperliquid ({exc})")
        return False

    print(f"OK: /info metaAndAssetCtxs ({latency_ms:.0f} ms)")
    universe = payload[0].get("universe", [])
    ctxs = payload[1]

    active_map: dict[str, dict[str, Any]] = {}
    for meta, ctx in zip(universe, ctxs):
        if not meta.get("isDelisted", False):
            active_map[meta["name"].upper()] = ctx

    missing = [
        a.hyperliquid_symbol
        for a in ALL_ASSETS
        if a.hyperliquid_symbol.upper() not in active_map
    ]
    if missing:
        print(f"FAIL: Missing or delisted Hyperliquid perpetuals: {missing}")
        return False

    print(f"OK: All {len(ALL_ASSETS)} V1 perpetual contracts are active on Hyperliquid.")
    for sym in ("BTC", "ETH", "SOL"):
        ctx = active_map[sym]
        mark = float(ctx["markPx"])
        oi_usd = float(ctx["openInterest"]) * mark
        print(f"    {sym}: mark=${mark:,.2f} | OI=${oi_usd:,.0f}")
    return True


async def main() -> int:
    settings = get_settings()
    async with aiohttp.ClientSession() as session:
        binance_ok = await check_binance(session, settings.binance_futures_rest_url)
        hl_ok = await check_hyperliquid(session, settings.hyperliquid_info_url)

    print("\n=== SUMMARY ===")
    print(f"Binance Futures : {'PASS' if binance_ok else 'FAIL'}")
    print(f"Hyperliquid     : {'PASS' if hl_ok else 'FAIL'}")
    return 0 if (binance_ok and hl_ok) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))