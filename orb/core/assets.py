"""Canonical asset universe, venue mappings, and horizons for ORB V1."""

from dataclasses import dataclass
from enum import Enum


class Venue(str, Enum):
    """Supported futures venues in V1."""

    BINANCE = "binance"
    HYPERLIQUID = "hyperliquid"


class AssetTier(str, Enum):
    """Tiered rollout roles from docs/v1_spec.md."""

    PRIMARY = "primary"        # Signals & full evaluation
    SHADOW = "shadow"          # Forecast & evaluate silently
    COLLECTION = "collection"  # Record data only


class Horizon(str, Enum):
    """Forecast horizons."""

    H1 = "1h"
    H4 = "4h"
    H24 = "24h"

    @property
    def hours(self) -> int:
        return int(self.value[:-1])

    @property
    def minutes(self) -> int:
        return self.hours * 60

    @property
    def is_primary(self) -> bool:
        return self in (Horizon.H1, Horizon.H4)


@dataclass(frozen=True)
class AssetSpec:
    """Canonical instrument metadata across venues."""

    symbol: str
    tier: AssetTier
    binance_symbol: str
    hyperliquid_symbol: str
    capture_full_l2: bool = False
    is_market_factor: bool = False

    def venue_symbol(self, venue: Venue) -> str:
        """Return the exchange-specific contract symbol."""
        if venue is Venue.BINANCE:
            return self.binance_symbol
        if venue is Venue.HYPERLIQUID:
            return self.hyperliquid_symbol
        raise ValueError(f"Unsupported venue: {venue}")


# Official V1 13-asset universe
ALL_ASSETS: tuple[AssetSpec, ...] = (
    # Primary tier (signals & full evaluation)
    AssetSpec("BTC", AssetTier.PRIMARY, "BTCUSDT", "BTC", is_market_factor=True),
    AssetSpec("ETH", AssetTier.PRIMARY, "ETHUSDT", "ETH"),
    AssetSpec("SOL", AssetTier.PRIMARY, "SOLUSDT", "SOL", capture_full_l2=True),
    # Shadow tier (forecast & evaluate silently)
    AssetSpec("XRP", AssetTier.SHADOW, "XRPUSDT", "XRP"),
    AssetSpec("HYPE", AssetTier.SHADOW, "HYPEUSDT", "HYPE"),
    AssetSpec("ZEC", AssetTier.SHADOW, "ZECUSDT", "ZEC"),
    AssetSpec("DOGE", AssetTier.SHADOW, "DOGEUSDT", "DOGE"),
    # Collection-only tier (build dataset for future expansion)
    AssetSpec("SUI", AssetTier.COLLECTION, "SUIUSDT", "SUI"),
    AssetSpec("AVAX", AssetTier.COLLECTION, "AVAXUSDT", "AVAX"),
    AssetSpec("LINK", AssetTier.COLLECTION, "LINKUSDT", "LINK"),
    AssetSpec("NEAR", AssetTier.COLLECTION, "NEARUSDT", "NEAR"),
    AssetSpec("ARB", AssetTier.COLLECTION, "ARBUSDT", "ARB"),
    AssetSpec("OP", AssetTier.COLLECTION, "OPUSDT", "OP"),
)

ASSET_BY_SYMBOL: dict[str, AssetSpec] = {a.symbol: a for a in ALL_ASSETS}
_BY_VENUE_SYMBOL: dict[tuple[Venue, str], AssetSpec] = {
    (venue, a.venue_symbol(venue)): a
    for a in ALL_ASSETS
    for venue in Venue
}


def get_asset(symbol: str) -> AssetSpec:
    """Look up a canonical asset by symbol (e.g. 'SOL')."""
    key = symbol.upper()
    if key not in ASSET_BY_SYMBOL:
        raise KeyError(f"Unknown canonical asset: {symbol}")
    return ASSET_BY_SYMBOL[key]


def from_venue_symbol(venue: Venue, venue_symbol: str) -> AssetSpec:
    """Map a venue-specific symbol (e.g. 'SOLUSDT') back to its AssetSpec."""
    key = (venue, venue_symbol.upper())
    if key not in _BY_VENUE_SYMBOL:
        raise KeyError(f"Unknown symbol {venue_symbol!r} for venue {venue.value}")
    return _BY_VENUE_SYMBOL[key]


def get_assets_by_tier(tier: AssetTier) -> tuple[AssetSpec, ...]:
    """Return all assets belonging to the given tier."""
    return tuple(a for a in ALL_ASSETS if a.tier is tier)


def get_full_l2_assets() -> tuple[AssetSpec, ...]:
    """Return assets configured for full order-book capture (SOL in V1)."""
    return tuple(a for a in ALL_ASSETS if a.capture_full_l2)