# ORB

Cross-exchange cryptocurrency futures intelligence, probabilistic price-target forecasting, and market simulation platform.

## V1 Focus
- **Venues:** Binance Futures (USD-M) and Hyperliquid
- **Primary assets:** BTC, ETH, SOL
- **Shadow assets:** XRP, HYPE, ZEC, DOGE
- **Data collection assets:** SUI, AVAX, LINK, NEAR, ARB, OP
- **Horizons:** 1h and 4h primary; 24h shadow
- **Intensive L2 order-book capture:** SOL (250ms Binance depth + Hyperliquid 20-level L2, stored in compressed Parquet)
- **Structured data & predictions:** PostgreSQL
- **Execution:** Out of scope for V1 (analysis, forecasting, and evaluation only)

## Project Layout
- `docs/` — Frozen specifications and design notes
- `orb/` — V1 application, data recorder, research, and prediction code
- `tests/` — Automated tests
- `legacy/` — Archived previous Solana analytics backend