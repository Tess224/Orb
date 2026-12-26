# ORB V1 — Frozen Technical Specification

**Status:** Locked before implementation (December 2026)

## 1. Asset Tiers
- **Primary (signals & evaluation):** BTC, ETH, SOL
- **Shadow (forecast & evaluate silently):** XRP, HYPE, ZEC, DOGE
- **Data collection only:** SUI, AVAX, LINK, NEAR, ARB, OP

Promotion from Shadow to Primary requires passing 30-day median volume, open interest, spread, and depth rules **on the thinner venue**, with active perpetual contracts on both Binance and Hyperliquid.

## 2. Horizons
- **Primary:** 1h, 4h (independent models and evaluators)
- **Shadow:** 24h (recorded for research only)
- **Deferred:** 15m

## 3. Reference Price, Thresholds & Excursions
- **Reference price:** Binance Futures mark price (1m mark-price candles, UTC).
- **Terminal return:** `r = (P(t + H) - P(t)) / P(t)`
- **Excursions over `(t, t + H]`:**
  - Max upward excursion (`M+`): highest 1m mark high relative to `P(t)`
  - Max downward excursion (`M-`): lowest 1m mark low relative to `P(t)`
  - Also store `max_price`, `min_price`, `time_of_max_utc`, `time_of_min_utc` (minute-level; intra-minute high/low order is unknown).
- **Expected volatility (`sigma_H`):** Strictly past-only volatility estimate scaled to horizon `H`.
- **Dual thresholds:**
  - Statistical movement threshold: `theta_stat = k * sigma_H` (`k` selected in `0.3–0.5` on training data only, then frozen).
  - Actionable threshold: `theta_act = max(k * sigma_H, cost_floor)`.

## 4. Fixed 6-Scenario Definitions
- **Primary holding parameter:** `alpha = 0.5` (sensitivity test: `alpha = 1.0`).
- **Barriers:** Upper `+theta_stat`, Lower `-theta_stat`, Hold level `+/- alpha * theta_stat`.
- **Priority rule:** Two-sided/whipsaw is checked first so all 6 classes are strictly mutually exclusive and sum to 100%.

| Scenario | Exact Rule |
|---|---|
| Two-sided / whipsaw | `M+ >= +theta_stat` AND `M- <= -theta_stat` |
| Rise and hold | `M+ >= +theta_stat`, `M- > -theta_stat`, AND `r >= +alpha * theta_stat` |
| Rise then reverse | `M+ >= +theta_stat`, `M- > -theta_stat`, AND `r < +alpha * theta_stat` |
| Fall and hold | `M- <= -theta_stat`, `M+ < +theta_stat`, AND `r <= -alpha * theta_stat` |
| Fall then recover | `M- <= -theta_stat`, `M+ < +theta_stat`, AND `r > -alpha * theta_stat` |
| Range | `M+ < +theta_stat` AND `M- > -theta_stat` |

## 5. Separate Target-Attainment Probabilities
- Upside: `P(max P_u >= L | I_t)`
- Downside: `P(min P_u <= L | I_t)`
- Tracked separately from the 6-scenario partition (these probabilities are not mutually exclusive and do not sum to 100%).

## 6. Storage & Order-Book Strategy
- **Intensive L2 asset:** SOL only (Binance Futures 250ms depth updates + Hyperliquid 20-level L2).
  - Stored as hourly Zstandard-compressed Parquet chunks compacted into daily partitions by `(venue, symbol, utc_date)`, with periodic full-book checkpoints and bounded memory buffers.
  - 100ms Binance depth is deferred unless 250ms research justifies it.
- **All 13 assets (including BTC, ETH, SOL):** Continuous stream-computed 1-minute summaries (spreads, depth, withdrawals/replenishment, 1m candles, Binance 1m mark candles, funding, OI, trade flow/CVD, Binance liquidations) stored in **PostgreSQL**.
- **24-hour pilot + high-volatility re-test** required on the 4 GB VPS before setting retention policy.

## 7. Two-Track Evaluation & Locked Test Window
- **Track A (Historical research, Binance multi-year data):**
  - Development & calibration: strictly before `2026-07-01 00:00:00 UTC`.
  - **Untouched final test window:** `2026-07-01` to `2026-12-23 UTC` (~5.8 months).
  - Purge gap `>= H` between adjacent splits.
  - **4 mandatory benchmarks:** Historical-frequency, Random-walk, Volatility-only, Price-history-only.
  - **Coin-specific chart history ablation (Models A–E)** evaluated on identical dates, assets, and observations.
- **Track B (Prospective microstructure research):** Live Binance + Hyperliquid data evaluated strictly on identical prospective dates/observations.
- **Pre-commercial licensing gate:** Resolve Binance Vision commercial data licensing and review Hyperliquid data-use terms before commercial deployment.