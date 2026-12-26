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
- **Expected volatility (`sigma_H`):** EWMA of past 1h log returns, adjusted for time of day and weekends.
  - The time-of-day and weekend adjustment (one factor per hour of the week) is learned from training data only.
  - Half-life candidates: 12h, 24h, 48h. Chosen on training data only, then frozen.
  - Longer horizons: add up the expected **variances** (each hourly size squared) of the next `H` hours, then take the square root. Never add the sizes themselves.
  - Warm-up: no `sigma_H` until at least 7 days of clean history exist.
  - Missing data: an hour counts only if at least 55 of its 60 one-minute candles exist. Missing hours are skipped, never treated as a zero return. Forecasts are paused if more than 2 of the last 24 hours are unusable.
  - No future data: every value at time `t` uses only data up to `t`, and tests must check this.
  - Challengers: HAR and GARCH(1,1) are compared against EWMA in Phase 2 using QLIKE, with "what actually happened" measured from 5-minute returns. The winner is frozen before any labels are final.
- **Thresholds (one `k` per horizon, shared by BTC, ETH and SOL, picked on the first training window only, then frozen):**
  - Terminal threshold: `theta_term = k_terminal * sigma_H`. `k_terminal` is the value in `0.30–0.50` where the UP, RANGE and DOWN shares are closest to one third each.
  - Scenario threshold: `theta_scen = k_scenario * sigma_H`. `k_scenario` is the largest value up to `1.00` (step `0.01`) where every one of the 6 scenarios happens at least 5% of the time. Expected to land near `0.7`.
  - Actionable threshold: `theta_act = max(theta, cost_floor)` with `cost_floor = 0.0015` (0.15%) for all assets.
- **Terminal label (3-way):** UP if `r > +theta_term`, DOWN if `r < -theta_term`, otherwise RANGE.

## 4. Fixed 6-Scenario Definitions
- **Holding parameter:** `alpha = 0.5` (main rule). `alpha = 1.0` is kept as a side test only.
- **Lines:** Upper `+theta_scen`, Lower `-theta_scen`, Hold level `+/- alpha * theta_scen`.
- **Priority rule:** Whipsaw is checked first, so all 6 classes are mutually exclusive and sum to 100%.

| Scenario | Exact Rule |
|---|---|
| Whipsaw | `M+ >= +theta_scen` AND `M- <= -theta_scen` |
| Rise and hold | `M+ >= +theta_scen`, `M- > -theta_scen`, AND `r >= +alpha * theta_scen` |
| Rise then reverse | `M+ >= +theta_scen`, `M- > -theta_scen`, AND `r < +alpha * theta_scen` |
| Fall and hold | `M- <= -theta_scen`, `M+ < +theta_scen`, AND `r <= -alpha * theta_scen` |
| Fall then recover | `M- <= -theta_scen`, `M+ < +theta_scen`, AND `r > -alpha * theta_scen` |
| Range | `M+ < +theta_scen` AND `M- > -theta_scen` |

### 4.1 Reversal Readouts
- **Before the move:** Rise then reverse, Fall then recover and Whipsaw probabilities are shown on their own, not hidden inside the full scenario list.
- **After a line is touched (touch-triggered forecast):** When price first touches `+theta_scen` or `-theta_scen` inside an open forecast window, Orb issues a new, appended forecast: "Will price give back more than half (end below `+0.5 * theta_scen`, or above `-0.5 * theta_scen`) by the end of the original window?"
  - It has its own small model, trained only on past line touches.
  - Clues to test (none proven yet): fading aggressive volume, price stalling despite heavy aggressive buying or selling, and falling open interest.
  - The original forecast is never changed. The touch forecast is a separate record linked to it.
- **Severity:** For every reversal, also record whether price went all the way back past the starting price. This is checked (a) at any minute after the touch and (b) at the end of the window.
- **Scoring:** Reversal outcomes are scored separately (calibration, Brier score, hit rate), so good results on common outcomes can't hide poor reversal calls.
- **Timing note:** Touches are detected on 1-minute candles. If both lines are touched within the same minute, the order is unknown and the outcome counts as Whipsaw.

## 5. Separate Target-Attainment Probabilities
- Upside: `P(max P_u >= L | I_t)`
- Downside: `P(min P_u <= L | I_t)`
- Tracked separately from the 6-scenario partition. These probabilities are not mutually exclusive and do not sum to 100%.
- **Main method: target ladder.** Levels at `0.25, 0.5, 1.0, 1.5, 2.0 x sigma_H`, both up and down from `P(t)`.
  - A farther target can never get a higher probability than a nearer one.
  - A price for a chosen probability (for example a 70% target) is read from the ladder.
  - Random-walk reference: 0.25σ ≈ 80%, 0.5σ ≈ 62%, 1.0σ ≈ 32%, 1.5σ ≈ 13%, 2.0σ ≈ 5%.
- **Challenger only:** LightGBM quantile regression. Note: the q-th percentile of the maximum move is reached about `(1 - q)` of the time, so a 70% target is the 30th percentile.
- **Calibration:** Temperature scaling is the first calibration method, but calibration must still be checked at every probability level. It is never assumed.

## 6. Storage & Order-Book Strategy
- **Intensive L2 asset:** SOL only (Binance Futures 250ms depth updates + Hyperliquid 20-level L2).
  - Stored as hourly Zstandard-compressed Parquet chunks compacted into daily partitions by `(venue, symbol, utc_date)`, with periodic full-book checkpoints and bounded memory buffers.
  - 100ms Binance depth is deferred unless 250ms research justifies it.
- **All 13 assets (including BTC, ETH, SOL):** Continuous stream-computed 1-minute summaries (spreads, depth, withdrawals/replenishment, 1m candles, Binance 1m mark candles, funding, OI, trade flow/CVD, Binance liquidations) stored in **PostgreSQL**.
- **24-hour pilot + high-volatility re-test** required on the 4 GB VPS before setting retention policy.
- **Recorder rollout:**
  1. Start with SOL full books on **both** Binance (250ms) and Hyperliquid (20 levels), plus 1-minute summaries for all 13 assets.
  2. Run for 24 hours and measure storage, bandwidth, CPU, memory and dropped updates.
  3. Add full books for BTC or ETH only after the measurements show there is room.
- **Connections:** The recorder uses each exchange's own live feeds, so no exchange-specific fields are lost. `ccxt` is used for ordinary data requests only.
- **Databases:** PostgreSQL stores live data. DuckDB is used for research on Parquet files.

## 7. Two-Track Evaluation & Locked Test Window
- **Track A (Historical research, Binance multi-year data):**
  - Development & calibration: strictly before `2026-07-01 00:00:00 UTC`.
  - **Untouched final test window:** `2026-07-01` to `2026-12-23 UTC` (~5.8 months).
  - Purge gap `>= H` between adjacent splits.
  - **4 mandatory benchmarks:** Historical-frequency, Random-walk, Volatility-only, Price-history-only.
  - **Coin-specific chart history ablation (Models A–E)** evaluated on identical dates, assets, and observations.
  - **Order of work in Phase 2:** (1) pick the volatility model (EWMA vs HAR vs GARCH, by QLIKE), (2) freeze `k_terminal` and `k_scenario`, (3) only then build labels and train models.
- **Track B (Prospective microstructure research):** Live Binance + Hyperliquid data evaluated strictly on identical prospective dates/observations.
- **Pre-commercial licensing gate:** Resolve Binance Vision commercial data licensing and review Hyperliquid data-use terms before commercial deployment.

## 8. Tools & Phase Order
- **Open-source tools:** `ccxt`, `tenacity`, `arch`, `scikit-learn`, `lightgbm`, `scipy`, `duckdb`, `pyarrow`, PostgreSQL. Use recent stable versions that install together without conflicts.
- **Phase order:** Phase 2 (historical proof of concept) and Phase 3 (live recorder) run **at the same time**. A basic recorder starts first, and the historical work begins while it runs.
- **Models (V1):**
  - Scenarios: Model 0 (rolling frequency) → Model 1 (regularised multinomial logistic regression) → Model 2 (LightGBM + temperature scaling).
  - Targets: the ladder from section 5.
  - Benchmarks: historical frequency, random walk, volatility-only, price-history-only.