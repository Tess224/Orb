"""Step 8 (Phase 4): Frozen Experimental Model Specifications & Pairwise Acceptance Gates.

Locks every methodological rule, feature set, hyperparameter search space,
first-passage formulation, Hawkes channel/kernel spec, path-signature spec,
19-level magnitude quantile grid, and Step 11 hybrid/stacking/ablation stage
BEFORE any Step 9, 10, or 11 model is trained or compared.

Key anti-leakage safeguards encoded here:
1. Step 7 is recorded strictly as exploratory diagnostic analysis — zero features
   are shortlisted or pruned post-hoc from Step 7's 2022-2025 outcomes. Track 1
   and Track 2 use the complete pre-registered domain feature sets.
2. Event thresholds ``k_{H,fold}`` (95th percentile of ``max_excursion_z``) and
   volatility regime cutoffs (``p33/p67/p90``) are estimated strictly from each
   walk-forward fold's training set, then frozen before evaluating its test fold.
   Global Dev ``k_{H,dev}`` is used ONLY for the final locked holdout.
3. Explicit pairwise A/B comparisons (``A vs Baseline``, ``B1 vs A``, ``B2 vs B1``,
   ``B1/B2 vs Baseline``) on identical timestamps, labels, and folds.
4. Dedicated Step 11 Hybrid/Ensemble/Stacking/Ablation stage with leave-one-out
   OOF ablation retention rules.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orb.research.phase4.evaluation import (
    DEV_QUARTERLY_FOLDS,
    MAX_COUNT_RATIO_ERR,
    MAX_ECE,
    MIN_BRIER_IMPROVEMENT,
    MIN_CRPS_IMPROVEMENT,
    MIN_FOLD_WIN_RATE,
    MIN_IBS_IMPROVEMENT,
    MIN_LOGLOSS_IMPROVEMENT,
    MIN_MEDIAN_LEAD_FRAC,
    MIN_PRECISION_LIFT,
    MIN_REGIME_EVENTS,
    QUANTILE_GRID,
    survival_checkpoints,
)
from orb.research.phase4.event_labels import HORIZONS_MIN, TARGET_EVENT_RATE
from orb.research.phase4.feature_builder import (
    FEATURE_GROUP_AGGRESSIVE_FLOW,
    FEATURE_GROUP_BOOK_DEPTH,
    FEATURE_GROUP_CROSS_ASSET,
    FEATURE_GROUP_IMPACT_LIQ,
    FEATURE_GROUP_INTENSITY,
    FEATURE_GROUP_PRICE_VOL,
    FEATURE_GROUP_VOLUME,
)
from orb.research.phase4.vol_baseline import VOL_BASELINE_FEATURES

SPEC_VERSION = "phase4_v1.0_frozen"

# Pre-registered, strictly nested domain feature sets (ZERO Step 7 post-hoc pruning)
METRICS_5M_POSITIONING_FEATURES: tuple[str, ...] = (
    "sol_oi_chg_1h",
    "sol_oi_chg_4h",
    "sol_top_ls_log",
)

TRACK1_CROSS_ASSET_2020_FEATURES: tuple[str, ...] = tuple(
    f for f in FEATURE_GROUP_CROSS_ASSET if f not in set(METRICS_5M_POSITIONING_FEATURES)
)

BASELINE_FEATURES: tuple[str, ...] = VOL_BASELINE_FEATURES  # 24 features

VERSION_A_FEATURES: tuple[str, ...] = (
    BASELINE_FEATURES
    + FEATURE_GROUP_PRICE_VOL
    + FEATURE_GROUP_VOLUME
)  # 43 features: price, volatility, range, total volume, clock (zero flow/cross/depth)

VERSION_B1_FEATURES: tuple[str, ...] = (
    VERSION_A_FEATURES
    + FEATURE_GROUP_AGGRESSIVE_FLOW
    + FEATURE_GROUP_INTENSITY
    + FEATURE_GROUP_IMPACT_LIQ
    + TRACK1_CROSS_ASSET_2020_FEATURES
)  # 142 features: Version A + full 2020-09+ SOL aggTrades flow/micro + BTC/ETH + funding

TRACK2_DEPTH_POSITIONING_ADDITIONS: tuple[str, ...] = (
    FEATURE_GROUP_BOOK_DEPTH + METRICS_5M_POSITIONING_FEATURES
)  # 26 features: 23 live-masked book_depth + 3 SOL metrics_5m OI/top-LS

VERSION_B2_FEATURES: tuple[str, ...] = (
    VERSION_B1_FEATURES + TRACK2_DEPTH_POSITIONING_ADDITIONS
)  # 168 features: Version B1 + live-masked book_depth + OI/top-LS

# Frozen walk-forward fold tracks inside Development (2020-09-14 -> 2025-06-30)
TRACK1_FOLDS_SPEC: tuple[tuple[str, str, str], ...] = DEV_QUARTERLY_FOLDS  # 12 folds: 2022Q3..2025Q2
TRACK2_FOLDS_SPEC: tuple[tuple[str, str, str], ...] = DEV_QUARTERLY_FOLDS[4:]  # 8 folds: 2023Q3..2025Q2
TRACK2_MIN_TRAIN_ISO = "2023-01-01"  # 6 months initial live book_depth training before F05_2023Q3

# Frozen inner chronological validation split inside each fold's training set (strictly purged)
INNER_VAL_FRAC = 0.20

# Frozen model specifications (cannot be altered after seeing Step 9-11 results)
LOGISTIC_SPEC: dict[str, Any] = {
    "family": "logistic_regression",
    "imputation": "per_fold_train_median",
    "scaling": "per_fold_train_standard_scaler",
    "penalty": "l2",
    "c_grid": [0.01, 0.05, 0.25, 1.0],
    "selection_metric": "purged_inner_val_log_loss",
    "heads": ["binary_event_k", "binary_event_3pct", "multinomial_4class", "binary_hit_up_k", "binary_hit_down_k"],
}

LIGHTGBM_SPEC: dict[str, Any] = {
    "family": "lightgbm",
    "search_grid": {
        "max_depth": [3, 5],
        "num_leaves": [7, 15],
        "min_child_samples": [200, 500],
        "reg_lambda": [5.0, 20.0],
    },
    "fixed_params": {
        "learning_rate": 0.03,
        "colsample_bytree": 0.70,
        "subsample": 0.80,
        "subsample_freq": 1,
        "n_estimators_max": 600,
        "early_stopping_rounds": 40,
        "random_state": 42,
    },
    "selection_metric": "purged_inner_val_log_loss_or_pinball",
    "magnitude_quantile_levels": list(QUANTILE_GRID),  # exact 19 levels: 0.05, 0.10, ..., 0.95
    "monotonic_quantile_enforcement": "rowwise_sort_non_crossing",
    "heads": ["binary_event_k", "binary_event_3pct", "multiclass_4class", "quantile_19_crps"],
}

SURVIVAL_SPEC: dict[str, Any] = {
    "family": "discrete_time_cloglog_survival",
    "link": "complementary_log_log",
    "equation": "log(-log(1 - h_t)) = alpha_t + beta^T X; S(t_m|X) = prod_{j<=m}(1 - h_j)",
    "optimizer": "L-BFGS-B_exact_analytic_gradient",
    "l2_lambda_grid": [1.0, 10.0, 100.0],
    "selection_metric": "purged_inner_val_ibs",
    "checkpoints_by_horizon": {h: list(survival_checkpoints(m)) for h, m in HORIZONS_MIN.items()},
}

FIRST_PASSAGE_SPEC: dict[str, Any] = {
    "family": "first_passage_barriers",
    "targets": [
        "P(tau_+k <= T)",
        "P(tau_-k <= T)",
        "P(tau_+k < tau_-k)",
        "P(tau_+k < tau_-k | min(tau_+k, tau_-k) <= T)",
    ],
    "variants": {
        "drift_diffusion_physics": {
            "log_barriers": {"upper": "log(1 + theta_k)", "lower": "-log(1 - theta_k)"},
            "one_sided_touch": "exact_reflection_principle_log_space",
            "two_sided_first_exit": "exact_method_of_images_series_n_minus8_to_8",
            "never_ratio_one_sided": True,
            "calibration": "per_fold_causal_ridge_drift_and_log_vol_scale",
            "documented_approximation_note": (
                "Gaussian drift-diffusion is an explicit approximation: real crypto returns "
                "exhibit jumps, stochastic volatility, and fat tails. Benchmarked directly "
                "against nonparametric competing-risks barrier hazards."
            ),
        },
        "competing_risks_cloglog": {
            "formulation": "cause_specific_discrete_time_hazards_h_up_h_down",
            "outputs": "exact_cumulative_incidence_CIF_up_CIF_down_and_CIF_up_over_total",
            "l2_lambda_grid": [1.0, 10.0, 100.0],
        },
    },
}

HAWKES_SPEC: dict[str, Any] = {
    "family": "multivariate_marked_hawkes",
    "sampling_resolution_min": 1,
    "threshold_causality": "strictly_causal_trailing_24h_rolling_only",
    "channels_track1": [
        {
            "id": "ch0_buy_surge",
            "rule": "buy_quote > 3.0 * (tot_quote_24h / 2880) AND ofi_1m > 0.25",
            "mark": "log1p(buy_quote / (tot_quote_24h / 2880))",
        },
        {
            "id": "ch1_sell_surge",
            "rule": "sell_quote > 3.0 * (tot_quote_24h / 2880) AND ofi_1m < -0.25",
            "mark": "log1p(sell_quote / (tot_quote_24h / 2880))",
        },
        {
            "id": "ch2_sol_jump",
            "rule": "|log(mark_close_t / mark_close_{t-1})| > 2.5 * sigma_1m_24h",
            "mark": "clip(|ret_1m| / sigma_1m_24h, 0, 15)",
        },
        {
            "id": "ch3_btc_shock",
            "rule": "|log(btc_close_t / btc_close_{t-1})| > 2.5 * btc_sigma_1m_24h",
            "mark": "clip(|btc_ret_1m| / btc_sigma_1m_24h, 0, 15)",
        },
    ],
    "additional_channel_track2_live_depth": {
        "id": "ch4_depth_drop",
        "rule": "5m_live_tot_depth_1pct_log_chg < -0.15",
        "mark": "clip(|chg| / 0.15, 0, 10)",
    },
    "kernel_half_lives_min": [5, 20, 90],
    "estimation": "per_fold_train_penalized_point_process_mle_nonnegative_alpha",
    "stability_constraint": "spectral_radius_branching_matrix < 0.99",
    "derived_features": [
        "channel_intensities_lambda_i",
        "self_vs_cross_excitation_ratios",
        "buy_sell_intensity_imbalance",
        "instantaneous_total_intensity_and_branching_proximity",
    ],
}

PATH_SIGNATURE_SPEC: dict[str, Any] = {
    "family": "truncated_path_signatures",
    "truncation_depth": 2,
    "terms": ["level1_increments_S_i", "level2_iterated_integrals_S_ij", "levy_signed_areas_A_ij"],
    "increment_winsorize_clip": 10.0,
    "track1_path": {
        "sampling_freq_min": 1,
        "lookback_windows_min": [15, 60],
        "dim": 5,
        "coordinates": [
            "t_norm_0_to_1",
            "cum_ret_1m / (sigma_1m_24h * sqrt(W))",
            "cum_buy_quote / ((tot_quote_24h / 2880) * W)",
            "cum_sell_quote / ((tot_quote_24h / 2880) * W)",
            "cum_agg_trade_count / ((agg_cnt_24h / 1440) * W)",
        ],
        "feature_count": 60,
    },
    "track2_live_depth_path": {
        "sampling_freq_min": 5,
        "lookback_windows_min": [30, 60],
        "dim": 6,
        "coordinates": [
            "t_norm_0_to_1",
            "cum_ret_5m / (sigma_1m_24h * sqrt(W))",
            "cum_buy_quote_5m / ((tot_quote_24h / 2880) * W)",
            "cum_sell_quote_5m / ((tot_quote_24h / 2880) * W)",
            "cum_agg_trade_count_5m / ((agg_cnt_24h / 1440) * W)",
            "cum_live_tot_depth_1pct_log_chg",
        ],
        "feature_count": 84,
    },
    "predictive_heads": ["l2_logistic_regression", "regularized_lightgbm"],
}

HYBRID_ARCHITECTURE_SPEC: dict[str, Any] = {
    "stage_name": "Step 11 — Predictive Architecture Competition (Before Locked Holdout)",
    "stages": [
        "Stage 1: Individual Models (Step 9 Core Models 1-4 + Step 10 Challengers 1-2)",
        "Stage 2: Feature-Level Hybrids",
        "Stage 3: Prediction-Level Ensembles & Causal Out-of-Fold Stacked Generalization",
        "Stage 4: Leave-One-Out Ablation, Final Calibration & Freeze for Locked Holdout",
    ],
    "feature_level_hybrids": [
        {"name": "lgbm_plus_hawkes", "components": ["lightgbm", "hawkes_features"]},
        {"name": "lgbm_plus_path_sig", "components": ["lightgbm", "path_signature_features"]},
        {"name": "logistic_plus_hawkes", "components": ["logistic", "hawkes_features"]},
        {"name": "lgbm_plus_survival", "components": ["lightgbm", "cloglog_survival_hazards"]},
        {"name": "hawkes_plus_path_sig", "components": ["hawkes_features", "path_signature_features"]},
        {"name": "combined_all_useful", "components": ["core_features", "hawkes_features", "path_signature_features", "survival_hazards"]},
    ],
    "ensemble_and_stacking": {
        "probability_pooling": "strictly_causal_expanding_oof_simplex_logloss_weights",
        "stacked_generalization": "l2_logistic_meta_learner_fit_strictly_on_past_oof_folds",
        "zero_future_fold_leakage": True,
    },
    "component_retention_rule": {
        "standalone_beat_required": False,
        "system_must_pass_all_phase4_gates_vs_baseline": True,
        "ablation_requirement": (
            "Each component in a retained hybrid/ensemble must demonstrate positive "
            "out-of-sample walk-forward contribution under leave-one-out ablation "
            "(removing the component degrades OOF Brier/LogLoss/CRPS/IBS across folds)."
        ),
    },
}


def validate_feature_sets() -> None:
    """Assert strict nesting, zero duplicates, and exact expected feature counts."""
    sets = (
        ("BASELINE", BASELINE_FEATURES, 24),
        ("VERSION_A", VERSION_A_FEATURES, 43),
        ("VERSION_B1", VERSION_B1_FEATURES, 142),
        ("VERSION_B2", VERSION_B2_FEATURES, 168),
    )
    for label, feats, expected_n in sets:
        if len(feats) != expected_n:
            raise AssertionError(f"{label} expected {expected_n} features, got {len(feats)}")
        if len(set(feats)) != len(feats):
            raise AssertionError(f"{label} contains duplicate feature names")

    if not set(BASELINE_FEATURES).issubset(VERSION_A_FEATURES):
        raise AssertionError("BASELINE must be a strict subset of VERSION_A")
    if not set(VERSION_A_FEATURES).issubset(VERSION_B1_FEATURES):
        raise AssertionError("VERSION_A must be a strict subset of VERSION_B1")
    if not set(VERSION_B1_FEATURES).issubset(VERSION_B2_FEATURES):
        raise AssertionError("VERSION_B1 must be a strict subset of VERSION_B2")


def build_frozen_experiment_spec() -> dict[str, Any]:
    """Assemble the canonical, SHA-256-stamped Step 8 frozen specification."""
    validate_feature_sets()

    payload: dict[str, Any] = {
        "spec_version": SPEC_VERSION,
        "symbol": "SOL",
        "horizons_min": dict(HORIZONS_MIN),
        "target_event_rate": TARGET_EVENT_RATE,
        "development_period": {"start_utc": "2020-09-14T07:00:00Z", "end_utc": "2025-06-30T23:59:59Z"},
        "locked_holdout_period": {
            "start_utc": "2025-07-01T00:00:00Z",
            "end_utc": "2026-12-31T23:59:59Z",
            "status": "LOCKED_UNTOUCHED_ONE_SHOT_ONLY",
        },
        "anti_leakage_rules": {
            "step7_role": "exploratory_diagnostic_only_zero_posthoc_shortlist",
            "feature_selection_rule": "pre_registered_domain_groups_only_tuning_inside_each_fold_train_set",
            "causal_fold_k_rule": (
                "Estimate k_{H,fold} (95th pct max_excursion_z) and vol regime cutoffs (p33/p67/p90) "
                "strictly from each walk-forward fold's training set, freeze before evaluating that test fold. "
                "Use Dev-only k_{H,dev} strictly for the final locked holdout."
            ),
            "inner_validation_frac": INNER_VAL_FRAC,
            "purge_and_embargo": "train_ts + H + max(H, 240) min <= test_start",
        },
        "tracks": {
            "track1_trade_flow": {
                "description": "Full historical trade-flow & cross-asset A/B (2020-09 -> 2025-06)",
                "n_folds": len(TRACK1_FOLDS_SPEC),
                "folds": [{"fold_id": f, "test_start": s, "test_end": e} for f, s, e in TRACK1_FOLDS_SPEC],
                "min_train_iso": "2020-09-21",
                "live_depth_mask_required": False,
                "feature_sets": ["baseline", "version_a", "version_b1"],
                "required_pairwise_comparisons": [
                    {"id": "A_vs_Baseline", "cand": "version_a", "ref": "baseline", "question": "Does extra price/range/volume help?"},
                    {"id": "B1_vs_A", "cand": "version_b1", "ref": "version_a", "question": "Does historical trade flow & cross-asset add value?"},
                    {"id": "B1_vs_Baseline", "cand": "version_b1", "ref": "baseline", "question": "Does Track 1 improve Orb overall?"},
                ],
            },
            "track2_depth_and_positioning": {
                "description": "Live non-frozen book_depth & OI/positioning A/B (2023-01 -> 2025-06; 6m warmup before F05)",
                "n_folds": len(TRACK2_FOLDS_SPEC),
                "folds": [{"fold_id": f, "test_start": s, "test_end": e} for f, s, e in TRACK2_FOLDS_SPEC],
                "min_train_iso": TRACK2_MIN_TRAIN_ISO,
                "live_depth_mask_required": True,
                "feature_sets": ["baseline", "version_a", "version_b1", "version_b2"],
                "required_pairwise_comparisons": [
                    {"id": "A_vs_Baseline", "cand": "version_a", "ref": "baseline", "question": "Does extra price/range/volume help on live depth days?"},
                    {"id": "B1_vs_A", "cand": "version_b1", "ref": "version_a", "question": "Does trade flow add value on live depth days?"},
                    {"id": "B2_vs_B1", "cand": "version_b2", "ref": "version_b1", "question": "Does resting book depth & positioning add incremental value over B1?"},
                    {"id": "B2_vs_Baseline", "cand": "version_b2", "ref": "baseline", "question": "Does complete Track 2 set improve Orb?"},
                ],
            },
        },
        "feature_sets": {
            "baseline": {"count": len(BASELINE_FEATURES), "features": list(BASELINE_FEATURES)},
            "version_a": {"count": len(VERSION_A_FEATURES), "features": list(VERSION_A_FEATURES)},
            "version_b1": {"count": len(VERSION_B1_FEATURES), "features": list(VERSION_B1_FEATURES)},
            "version_b2": {"count": len(VERSION_B2_FEATURES), "features": list(VERSION_B2_FEATURES)},
        },
        "acceptance_gates": {
            "min_brier_rel_improvement": MIN_BRIER_IMPROVEMENT,
            "min_logloss_rel_improvement": MIN_LOGLOSS_IMPROVEMENT,
            "min_fold_win_rate": MIN_FOLD_WIN_RATE,
            "max_count_ratio_err": MAX_COUNT_RATIO_ERR,
            "max_regime_ece": MAX_ECE,
            "min_regime_events_for_pass": MIN_REGIME_EVENTS,
            "min_crps_rel_improvement": MIN_CRPS_IMPROVEMENT,
            "min_ibs_rel_improvement": MIN_IBS_IMPROVEMENT,
            "min_warning_precision_lift": MIN_PRECISION_LIFT,
            "min_warning_median_lead_frac": MIN_MEDIAN_LEAD_FRAC,
            "apply_to_all_pairwise_ab_comparisons": True,
        },
        "models": {
            "core_1_logistic": LOGISTIC_SPEC,
            "core_2_lightgbm": LIGHTGBM_SPEC,
            "core_3_survival_cloglog": SURVIVAL_SPEC,
            "core_4_first_passage": FIRST_PASSAGE_SPEC,
            "challenger_1_hawkes": HAWKES_SPEC,
            "challenger_2_path_signatures": PATH_SIGNATURE_SPEC,
        },
        "step11_hybrid_architecture": HYBRID_ARCHITECTURE_SPEC,
    }

    canonical_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    spec_hash = hashlib.sha256(canonical_bytes).hexdigest()
    return {
        "spec_sha256": spec_hash,
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **payload,
    }


def save_frozen_experiment_spec(out_path: Path) -> dict[str, Any]:
    """Write ``frozen_experiment_spec.json`` atomically and return the spec dict."""
    spec = build_frozen_experiment_spec()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return spec