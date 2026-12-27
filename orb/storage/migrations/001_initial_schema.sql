-- =====================================================================
-- ORB V1 — Initial PostgreSQL Schema
-- All timestamps are stored as TIMESTAMPTZ (UTC).
-- Prediction and outcome tables are separate and append-only.
-- =====================================================================

-- 1. Canonical instruments & venue metadata
CREATE TABLE IF NOT EXISTS instruments (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    venue_symbol TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('primary', 'shadow', 'collection')),
    quote_asset TEXT NOT NULL,
    tick_size DOUBLE PRECISION,
    lot_size DOUBLE PRECISION,
    contract_multiplier DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol)
);

-- 2. 1-minute trade candles (Binance & Hyperliquid)
CREATE TABLE IF NOT EXISTS candles_1m (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    open_time_utc TIMESTAMPTZ NOT NULL,
    open DOUBLE PRECISION NOT NULL,
    high DOUBLE PRECISION NOT NULL,
    low DOUBLE PRECISION NOT NULL,
    close DOUBLE PRECISION NOT NULL,
    volume_base DOUBLE PRECISION NOT NULL,
    volume_quote DOUBLE PRECISION NOT NULL,
    taker_buy_base DOUBLE PRECISION,
    taker_buy_quote DOUBLE PRECISION,
    trade_count INTEGER,
    is_complete BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol, open_time_utc)
);
CREATE INDEX IF NOT EXISTS idx_candles_1m_symbol_time
    ON candles_1m (symbol, open_time_utc DESC);

-- 3. 1-minute mark-price candles (Binance mark price = V1 reference price)
CREATE TABLE IF NOT EXISTS mark_candles_1m (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    open_time_utc TIMESTAMPTZ NOT NULL,
    open DOUBLE PRECISION NOT NULL,
    high DOUBLE PRECISION NOT NULL,
    low DOUBLE PRECISION NOT NULL,
    close DOUBLE PRECISION NOT NULL,
    is_complete BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol, open_time_utc)
);
CREATE INDEX IF NOT EXISTS idx_mark_candles_1m_symbol_time
    ON mark_candles_1m (symbol, open_time_utc DESC);

-- 4. 1-hour historical candle backfill (e.g. Hyperliquid's recent 5,000 1h candles)
CREATE TABLE IF NOT EXISTS candles_1h_backfill (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    open_time_utc TIMESTAMPTZ NOT NULL,
    open DOUBLE PRECISION NOT NULL,
    high DOUBLE PRECISION NOT NULL,
    low DOUBLE PRECISION NOT NULL,
    close DOUBLE PRECISION NOT NULL,
    volume_base DOUBLE PRECISION NOT NULL,
    volume_quote DOUBLE PRECISION NOT NULL,
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol, open_time_utc)
);

-- 5. Funding rates (settled and predicted)
CREATE TABLE IF NOT EXISTS funding_rates (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    funding_time_utc TIMESTAMPTZ NOT NULL,
    is_settled BOOLEAN NOT NULL,
    rate DOUBLE PRECISION NOT NULL,
    funding_interval_hours INTEGER NOT NULL CHECK (funding_interval_hours > 0),
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol, funding_time_utc, is_settled)
);
CREATE INDEX IF NOT EXISTS idx_funding_symbol_time
    ON funding_rates (symbol, funding_time_utc DESC);

-- 6. 1-minute derivatives context (OI in base & USD, mark/index/oracle, basis)
CREATE TABLE IF NOT EXISTS market_context_1m (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    minute_utc TIMESTAMPTZ NOT NULL,
    mark_price DOUBLE PRECISION,
    index_price DOUBLE PRECISION,
    oracle_price DOUBLE PRECISION,
    open_interest_base DOUBLE PRECISION,
    open_interest_usd DOUBLE PRECISION,
    predicted_funding_rate DOUBLE PRECISION,
    basis_bps DOUBLE PRECISION,
    is_complete BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol, minute_utc)
);
CREATE INDEX IF NOT EXISTS idx_market_context_1m_symbol_time
    ON market_context_1m (symbol, minute_utc DESC);

-- 7. Stream-computed 1-minute order-book & spread summaries (all 13 assets)
CREATE TABLE IF NOT EXISTS orderbook_summary_1m (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    minute_utc TIMESTAMPTZ NOT NULL,
    spread_bps_min DOUBLE PRECISION,
    spread_bps_median DOUBLE PRECISION,
    spread_bps_max DOUBLE PRECISION,
    spread_bps_close DOUBLE PRECISION,
    best_bid_size_median DOUBLE PRECISION,
    best_ask_size_median DOUBLE PRECISION,
    bid_depth_10bps_median DOUBLE PRECISION,
    ask_depth_10bps_median DOUBLE PRECISION,
    bid_withdrawal_count INTEGER NOT NULL DEFAULT 0,
    ask_withdrawal_count INTEGER NOT NULL DEFAULT 0,
    bid_replenish_count INTEGER NOT NULL DEFAULT 0,
    ask_replenish_count INTEGER NOT NULL DEFAULT 0,
    update_count INTEGER NOT NULL DEFAULT 0,
    is_complete BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol, minute_utc)
);
CREATE INDEX IF NOT EXISTS idx_orderbook_summary_1m_symbol_time
    ON orderbook_summary_1m (symbol, minute_utc DESC);

-- 8. 1-minute aggressive trade flow & CVD delta
CREATE TABLE IF NOT EXISTS trade_flow_1m (
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    minute_utc TIMESTAMPTZ NOT NULL,
    buy_volume_usd DOUBLE PRECISION,
    sell_volume_usd DOUBLE PRECISION,
    cvd_delta_usd DOUBLE PRECISION,
    trade_count INTEGER,
    largest_trade_usd DOUBLE PRECISION,
    is_complete BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (venue, symbol, minute_utc)
);
CREATE INDEX IF NOT EXISTS idx_trade_flow_1m_symbol_time
    ON trade_flow_1m (symbol, minute_utc DESC);

-- 9. Liquidation events (Binance forceOrder; flagged as throttled)
CREATE TABLE IF NOT EXISTS liquidations (
    id BIGSERIAL PRIMARY KEY,
    venue TEXT NOT NULL,
    symbol TEXT NOT NULL,
    event_time_utc TIMESTAMPTZ NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    price DOUBLE PRECISION NOT NULL,
    qty_base DOUBLE PRECISION NOT NULL,
    notional_usd DOUBLE PRECISION NOT NULL,
    is_throttled BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_liquidations_symbol_time
    ON liquidations (venue, symbol, event_time_utc DESC);

-- 10. Immutable main predictions (append-only; never overwritten)
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id UUID PRIMARY KEY,
    model_version TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    vol_model_version TEXT NOT NULL,
    symbol TEXT NOT NULL,
    horizon TEXT NOT NULL CHECK (horizon IN ('1h', '4h', '24h')),
    issued_at_utc TIMESTAMPTZ NOT NULL,
    window_end_utc TIMESTAMPTZ NOT NULL,
    reference_price DOUBLE PRECISION NOT NULL,
    sigma_h DOUBLE PRECISION NOT NULL,
    k_terminal DOUBLE PRECISION NOT NULL,
    k_scenario DOUBLE PRECISION NOT NULL,
    alpha DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    theta_term DOUBLE PRECISION NOT NULL,
    theta_scen DOUBLE PRECISION NOT NULL,
    theta_act DOUBLE PRECISION NOT NULL,
    scenario_probs JSONB NOT NULL,
    target_ladder JSONB NOT NULL,
    eligibility_passed BOOLEAN NOT NULL,
    eligibility_reason TEXT,
    top_features JSONB NOT NULL DEFAULT '{}'::jsonb,
    data_quality JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_predictions_symbol_horizon_issued
    ON predictions (symbol, horizon, issued_at_utc DESC);

-- 11. Touch-triggered reversal forecasts (appended separately, linked to parent)
CREATE TABLE IF NOT EXISTS reversal_touch_forecasts (
    touch_forecast_id UUID PRIMARY KEY,
    parent_prediction_id UUID NOT NULL REFERENCES predictions(prediction_id),
    model_version TEXT NOT NULL,
    symbol TEXT NOT NULL,
    horizon TEXT NOT NULL CHECK (horizon IN ('1h', '4h', '24h')),
    touched_side TEXT NOT NULL CHECK (touched_side IN ('upper', 'lower')),
    touched_at_utc TIMESTAMPTZ NOT NULL,
    window_end_utc TIMESTAMPTZ NOT NULL,
    touch_price DOUBLE PRECISION NOT NULL,
    prob_reverse_half DOUBLE PRECISION NOT NULL,
    prob_reverse_past_start DOUBLE PRECISION,
    top_features JSONB NOT NULL DEFAULT '{}'::jsonb,
    data_quality JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_reversal_touch_parent
    ON reversal_touch_forecasts (parent_prediction_id);

-- 12. Realized prediction outcomes (separate append-only table)
CREATE TABLE IF NOT EXISTS prediction_outcomes (
    prediction_id UUID PRIMARY KEY REFERENCES predictions(prediction_id),
    scored_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    end_price DOUBLE PRECISION NOT NULL,
    terminal_return DOUBLE PRECISION NOT NULL,
    terminal_class TEXT NOT NULL CHECK (terminal_class IN ('up', 'range', 'down')),
    scenario_class_alpha_05 TEXT NOT NULL,
    scenario_class_alpha_10 TEXT NOT NULL,
    max_up_excursion DOUBLE PRECISION NOT NULL,
    max_down_excursion DOUBLE PRECISION NOT NULL,
    max_price DOUBLE PRECISION NOT NULL,
    min_price DOUBLE PRECISION NOT NULL,
    time_of_max_utc TIMESTAMPTZ NOT NULL,
    time_of_min_utc TIMESTAMPTZ NOT NULL,
    reversed_past_start_intrawindow BOOLEAN NOT NULL,
    reversed_past_start_at_end BOOLEAN NOT NULL,
    upside_ladder_hits JSONB NOT NULL DEFAULT '{}'::jsonb,
    downside_ladder_hits JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- 13. Recorder health & stale-feed tracking
CREATE TABLE IF NOT EXISTS recorder_health (
    id BIGSERIAL PRIMARY KEY,
    venue TEXT NOT NULL,
    stream_name TEXT NOT NULL,
    checked_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_event_utc TIMESTAMPTZ,
    ingestion_lag_ms DOUBLE PRECISION,
    dropped_events INTEGER NOT NULL DEFAULT 0,
    reconnect_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('ok', 'degraded', 'stale'))
);
CREATE INDEX IF NOT EXISTS idx_recorder_health_venue_time
    ON recorder_health (venue, stream_name, checked_at_utc DESC);