"""Core modeling, calibration, benchmarks, and evaluation metrics for Phase 2.

Implements:
- Scoring rules: multiclass & binary Brier score, Log Loss, Brier Skill Score,
  Expected Calibration Error (ECE), probability bucket calibration,
  risk-coverage (confidence threshold) analysis, and a dedicated Reversal
  evaluation block (docs/v1_spec.md §4.1).
- Benchmarks: Historical Frequency (Model 0) and Random Walk (exact Normal
  formula for 3-class terminal outcomes, analytical reflection principle for
  the target ladder, and high-precision Brownian simulation for the 6 scenarios).
- Models: Regularized Logistic Regression (Model 1) and LightGBM (Model 2)
  with post-hoc Temperature Scaling fit strictly on a separate calibration fold.
- Monotone target-ladder projection (Pool Adjacent Violators Algorithm) so
  farther price targets can never receive higher probability than nearer ones.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, softmax
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from orb.prediction.labels import SCENARIO_ORDER, TerminalClass

TERMINAL_NAMES: tuple[str, ...] = (
    TerminalClass.UP.value,
    TerminalClass.RANGE.value,
    TerminalClass.DOWN.value,
)
TERMINAL_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(TERMINAL_NAMES)}

SCENARIO_NAMES: tuple[str, ...] = tuple(s.value for s in SCENARIO_ORDER)
SCENARIO_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(SCENARIO_NAMES)}
# Indices of the 3 reversal classes: whipsaw (0), rise_then_reverse (2), fall_then_recover (4)
REVERSAL_CLASS_INDICES: tuple[int, ...] = (0, 2, 4)

PROB_EPS = 1e-6


# ----------------------------------------------------------------------
# 1. Proper Scoring Rules, Calibration & Risk-Coverage Diagnostics
# ----------------------------------------------------------------------


def _sanitize_matrix(X: np.ndarray) -> np.ndarray:
    """Convert non-finite values (+inf/-inf) to NaN for safe imputation."""
    arr = np.asarray(X, dtype=np.float64)
    return np.where(np.isfinite(arr), arr, np.nan)


def clip_probs(probs: np.ndarray) -> np.ndarray:
    """Clip probabilities away from exact 0/1 and re-normalize multiclass rows."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, PROB_EPS, 1.0 - PROB_EPS)
    if p.ndim == 2:
        p = p / np.sum(p, axis=1, keepdims=True)
    return p


def multiclass_brier(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass Brier score (0.0 is perfect, max 2.0; lower is better)."""
    y = np.asarray(y_true_idx, dtype=int)
    p = clip_probs(probs)
    n, k = p.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def multiclass_log_loss(y_true_idx: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass log loss / cross-entropy (lower is better)."""
    y = np.asarray(y_true_idx, dtype=int)
    p = clip_probs(probs)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def binary_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Binary Brier score (0.0 is perfect; lower is better)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(probs)
    return float(np.mean((p - y) ** 2))


def binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Binary log loss (lower is better)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(probs)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_skill_score(model_brier: float, reference_brier: float) -> float:
    """Brier Skill Score vs. baseline (> 0 means model beats baseline)."""
    if reference_brier <= 0:
        return 0.0
    return float(1.0 - (model_brier / reference_brier))


def binary_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error for binary probabilities (lower is better)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(probs)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def multiclass_classwise_ece(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Class-wise average ECE across all K classes (checks full calibration)."""
    y = np.asarray(y_true_idx, dtype=int)
    p = clip_probs(probs)
    k = p.shape[1]
    return float(np.mean([binary_ece((y == c).astype(float), p[:, c], n_bins=n_bins) for c in range(k)]))


def probability_bucket_calibration(
    y_true: np.ndarray,
    probs: np.ndarray,
    buckets: tuple[tuple[str, float, float], ...] = (
        ("0-20%", 0.00, 0.20),
        ("20-40%", 0.20, 0.40),
        ("40-60%", 0.40, 0.60),
        ("60-80% (~70%)", 0.60, 0.80),
        ("80-100%", 0.80, 1.01),
    ),
) -> list[dict[str, Any]]:
    """Compare mean predicted probability vs. actual hit rate per bucket."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    n_total = len(y)
    rows: list[dict[str, Any]] = []
    for label, lo, hi in buckets:
        mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        rows.append(
            {
                "bucket": label,
                "count": cnt,
                "coverage": float(cnt / n_total) if n_total > 0 else 0.0,
                "pred_mean": float(np.mean(p[mask])) if cnt > 0 else None,
                "actual_rate": float(np.mean(y[mask])) if cnt > 0 else None,
            }
        )
    return rows


def risk_coverage_multiclass(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    thresholds: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65, 0.70),
) -> list[dict[str, Any]]:
    """Evaluate top-pick accuracy and coverage as minimum confidence rises."""
    y = np.asarray(y_true_idx, dtype=int)
    p = clip_probs(probs)
    top_cls = np.argmax(p, axis=1)
    top_p = np.max(p, axis=1)
    n = len(y)
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        mask = top_p >= thr
        cnt = int(np.sum(mask))
        rows.append(
            {
                "min_conf": thr,
                "count": cnt,
                "coverage": float(cnt / n) if n > 0 else 0.0,
                "mean_conf": float(np.mean(top_p[mask])) if cnt > 0 else None,
                "accuracy": float(np.mean(top_cls[mask] == y[mask])) if cnt > 0 else None,
            }
        )
    return rows


def reversal_metrics(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    base_rev_rate: float,
) -> dict[str, float]:
    """Dedicated reversal evaluation (whipsaw + rise_then_reverse + fall_then_recover)."""
    y = np.asarray(y_true_idx, dtype=int)
    p = clip_probs(probs)
    is_rev = np.isin(y, REVERSAL_CLASS_INDICES).astype(np.float64)
    p_rev = np.sum(p[:, list(REVERSAL_CLASS_INDICES)], axis=1)

    brier_rev = binary_brier(is_rev, p_rev)
    base_brier = binary_brier(is_rev, np.full(len(is_rev), base_rev_rate))
    bss_rev = brier_skill_score(brier_rev, base_brier)
    ece_rev = binary_ece(is_rev, p_rev)

    # Top-decile reversal warning hit rate vs. base rate
    cutoff = float(np.quantile(p_rev, 0.90))
    top_mask = p_rev >= cutoff
    top_hit = float(np.mean(is_rev[top_mask])) if np.any(top_mask) else float("nan")

    return {
        "rev_brier": brier_rev,
        "rev_bss": bss_rev,
        "rev_ece": ece_rev,
        "rev_base_rate": float(np.mean(is_rev)),
        "rev_top10_hit_rate": top_hit,
    }


# ----------------------------------------------------------------------
# 2. Benchmarks (Historical Frequency & Random Walk)
# ----------------------------------------------------------------------


def fit_hist_freq_multiclass(y_train_idx: np.ndarray, n_classes: int = 6) -> np.ndarray:
    """Empirical class distribution on training rows."""
    counts = np.bincount(np.asarray(y_train_idx, dtype=int), minlength=n_classes).astype(float)
    probs = (counts + 1e-6) / (np.sum(counts) + n_classes * 1e-6)
    return probs


def random_walk_terminal_probs(k_terminal: float) -> np.ndarray:
    """Exact driftless Normal(0, 1) probabilities for [UP, RANGE, DOWN]."""
    p_tail = float(norm.sf(k_terminal))
    p_range = max(PROB_EPS, 1.0 - 2.0 * p_tail)
    return clip_probs(np.array([[p_tail, p_range, p_tail]], dtype=np.float64))[0]


def random_walk_ladder_probs(
    ladder_sigmas: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0),
) -> np.ndarray:
    """Exact Brownian reflection-principle hit probabilities: P(max W_u >= m) = 2*(1-Phi(m))."""
    return np.array([float(2.0 * norm.sf(m)) for m in ladder_sigmas], dtype=np.float64)


def random_walk_scenario_probs(
    k_scenario: float,
    alpha: float = 0.5,
    n_paths: int = 50_000,
    n_steps: int = 120,
    seed: int = 2026,
) -> np.ndarray:
    """High-precision driftless Brownian benchmark for the 6 fixed scenarios."""
    rng = np.random.default_rng(seed)
    dt_sd = 1.0 / np.sqrt(n_steps)
    inc = rng.normal(0.0, dt_sd, size=(n_paths, n_steps))
    path = np.cumsum(inc, axis=1)
    max_up = np.maximum(np.max(path, axis=1), 0.0)
    max_dn = np.minimum(np.min(path, axis=1), 0.0)
    r = path[:, -1]

    hit_up = max_up >= k_scenario
    hit_dn = max_dn <= -k_scenario
    whipsaw = hit_up & hit_dn
    up_only = hit_up & ~hit_dn
    dn_only = hit_dn & ~hit_up
    rng_mask = ~hit_up & ~hit_dn

    probs = np.array(
        [
            float(np.mean(whipsaw)),
            float(np.mean(up_only & (r >= alpha * k_scenario))),
            float(np.mean(up_only & (r < alpha * k_scenario))),
            float(np.mean(dn_only & (r <= -alpha * k_scenario))),
            float(np.mean(dn_only & (r > -alpha * k_scenario))),
            float(np.mean(rng_mask)),
        ],
        dtype=np.float64,
    )
    return clip_probs(probs[None, :])[0]


# ----------------------------------------------------------------------
# 3. Post-Hoc Temperature Scaling & Monotone Ladder Projection
# ----------------------------------------------------------------------


class TemperatureScaler:
    """Post-hoc temperature scaling fit strictly on a separate calibration fold."""

    def __init__(self, binary_fit_bias: bool = False) -> None:
        self.temperature: float = 1.0
        self.bias: float = 0.0
        self._binary_fit_bias = binary_fit_bias

    def fit_multiclass(self, probs_cal: np.ndarray, y_cal_idx: np.ndarray) -> "TemperatureScaler":
        logits = np.log(clip_probs(probs_cal))
        y = np.asarray(y_cal_idx, dtype=int)
        if len(y) == 0:
            return self

        def loss(temp: float) -> float:
            scaled = softmax(logits / temp, axis=1)
            return multiclass_log_loss(y, scaled)

        res = minimize_scalar(loss, bounds=(0.15, 10.0), method="bounded")
        self.temperature = float(res.x) if res.success else 1.0
        self.bias = 0.0
        return self

    def transform_multiclass(self, probs: np.ndarray) -> np.ndarray:
        logits = np.log(clip_probs(probs))
        return clip_probs(softmax(logits / self.temperature, axis=1))

    def fit_binary(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "TemperatureScaler":
        z = logit(clip_probs(probs_cal))
        y = np.asarray(y_cal, dtype=np.float64)
        if len(y) == 0 or len(np.unique(y)) < 2:
            return self

        if self._binary_fit_bias:
            def loss_tb(params: np.ndarray) -> float:
                temp, b = float(params[0]), float(params[1])
                return binary_log_loss(y, expit((z + b) / temp))

            res = minimize(
                loss_tb,
                x0=np.array([1.0, 0.0]),
                method="L-BFGS-B",
                bounds=[(0.15, 10.0), (-3.0, 3.0)],
            )
            if res.success:
                self.temperature = float(res.x[0])
                self.bias = float(res.x[1])
        else:
            def loss_t(temp: float) -> float:
                return binary_log_loss(y, expit(z / temp))

            res = minimize_scalar(loss_t, bounds=(0.15, 10.0), method="bounded")
            self.temperature = float(res.x) if res.success else 1.0
            self.bias = 0.0
        return self

    def transform_binary(self, probs: np.ndarray) -> np.ndarray:
        z = logit(clip_probs(probs))
        return clip_probs(expit((z + self.bias) / self.temperature))


def _pava_non_increasing_1d(vals: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators projection onto non-increasing order."""
    # Blocks stored as [weighted_sum, count]
    blocks: list[list[float]] = []
    for v in vals:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) < (
            blocks[-1][0] / blocks[-1][1]
        ):
            last = blocks.pop()
            blocks[-1][0] += last[0]
            blocks[-1][1] += last[1]
    out = np.empty(len(vals), dtype=np.float64)
    idx = 0
    for total, cnt in blocks:
        c_int = int(cnt)
        out[idx : idx + c_int] = total / cnt
        idx += c_int
    return out


def enforce_monotone_decreasing(probs_matrix: np.ndarray) -> np.ndarray:
    """Enforce p[0] >= p[1] >= ... >= p[M-1] across each row of a target ladder."""
    arr = np.asarray(probs_matrix, dtype=np.float64)
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        out[i] = _pava_non_increasing_1d(arr[i])
    return np.clip(out, PROB_EPS, 1.0 - PROB_EPS)


# ----------------------------------------------------------------------
# 4. Model 1 (Logistic Regression) & Model 2 (Calibrated LightGBM)
# ----------------------------------------------------------------------


@dataclass
class FittedModelResult:
    """Validation predictions plus calibration temperature and feature importances."""

    val_probs: np.ndarray
    temperature: float
    feature_importances: dict[str, float]


_LR_SUPPORTS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters
_LGB_SUPPORTS_EVAL_XY = "eval_X" in inspect.signature(lgb.LGBMClassifier.fit).parameters


def _make_logit_pipeline(c_reg: float = 0.1) -> Pipeline:
    lr_kwargs: dict[str, Any] = {"max_iter": 1000, "random_state": 42}
    if _LR_SUPPORTS_ALPHA:
        lr_kwargs["alpha"] = 1.0 / c_reg
    else:
        lr_kwargs["C"] = c_reg
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(**lr_kwargs)),
        ]
    )


def _fit_lgbm_with_early_stopping(
    clf: lgb.LGBMClassifier,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
) -> None:
    if _LGB_SUPPORTS_EVAL_XY:
        clf.fit(
            X_fit,
            y_fit,
            eval_X=X_es,
            eval_y=y_es,
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
    else:
        clf.fit(
            X_fit,
            y_fit,
            eval_set=[(X_es, y_es)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )


def _lgbm_common_params() -> dict[str, Any]:
    return {
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": 42,
        "n_jobs": 2,
        "verbose": -1,
    }


def _align_multiclass_probs(raw_probs: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.full((raw_probs.shape[0], n_classes), PROB_EPS, dtype=np.float64)
    for col_idx, cls_id in enumerate(classes):
        out[:, int(cls_id)] = raw_probs[:, col_idx]
    return clip_probs(out)


def fit_predict_multiclass(
    model_kind: Literal["logit", "lgbm"],
    feature_names: list[str],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_val: np.ndarray,
    n_classes: int = 6,
) -> FittedModelResult:
    """Train Model 1 (Logit) or Model 2 (LightGBM), calibrate on X_cal, predict X_val."""
    Xf = _sanitize_matrix(X_fit)
    Xe = _sanitize_matrix(X_es)
    Xc = _sanitize_matrix(X_cal)
    Xv = _sanitize_matrix(X_val)

    if model_kind == "logit":
        # Logistic regression doesn't use early stopping; fit on fit + es combined
        X_tr = np.vstack([Xf, Xe]) if len(Xe) > 0 else Xf
        y_tr = np.concatenate([y_fit, y_es]) if len(y_es) > 0 else y_fit
        pipe = _make_logit_pipeline(c_reg=0.1)
        pipe.fit(X_tr, y_tr)
        clf = pipe.named_steps["clf"]
        cal_raw = _align_multiclass_probs(pipe.predict_proba(Xc), clf.classes_, n_classes)
        val_raw = _align_multiclass_probs(pipe.predict_proba(Xv), clf.classes_, n_classes)
        coef_mag = np.mean(np.abs(clf.coef_), axis=0)
        importances = {f: float(w) for f, w in zip(feature_names, coef_mag)}
    else:
        params = _lgbm_common_params()
        params["objective"] = "multiclass"
        params["num_class"] = n_classes
        clf = lgb.LGBMClassifier(**params)
        if len(Xe) > 0 and len(np.unique(y_es)) == len(np.unique(y_fit)):
            _fit_lgbm_with_early_stopping(clf, Xf, y_fit, Xe, y_es)
        else:
            clf.fit(Xf, y_fit)
        cal_raw = _align_multiclass_probs(clf.predict_proba(Xc), clf.classes_, n_classes)
        val_raw = _align_multiclass_probs(clf.predict_proba(Xv), clf.classes_, n_classes)
        gains = clf.booster_.feature_importance(importance_type="gain")
        importances = {f: float(g) for f, g in zip(feature_names, gains)}

    scaler = TemperatureScaler().fit_multiclass(cal_raw, y_cal)
    val_cal = scaler.transform_multiclass(val_raw)
    return FittedModelResult(
        val_probs=val_cal,
        temperature=scaler.temperature,
        feature_importances=importances,
    )


def fit_predict_binary(
    model_kind: Literal["logit", "lgbm"],
    feature_names: list[str],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_val: np.ndarray,
) -> FittedModelResult:
    """Train binary Model 1 (Logit) or Model 2 (LightGBM), calibrate on X_cal, predict X_val."""
    Xf = _sanitize_matrix(X_fit)
    Xe = _sanitize_matrix(X_es)
    Xc = _sanitize_matrix(X_cal)
    Xv = _sanitize_matrix(X_val)

    # Degenerate constant-target safeguard (e.g., ultra-rare extreme rung)
    if len(np.unique(y_fit)) < 2:
        const_p = float(np.clip(np.mean(y_fit), PROB_EPS, 1.0 - PROB_EPS))
        return FittedModelResult(
            val_probs=np.full(len(Xv), const_p, dtype=np.float64),
            temperature=1.0,
            feature_importances={f: 0.0 for f in feature_names},
        )

    if model_kind == "logit":
        X_tr = np.vstack([Xf, Xe]) if len(Xe) > 0 else Xf
        y_tr = np.concatenate([y_fit, y_es]) if len(y_es) > 0 else y_fit
        pipe = _make_logit_pipeline(c_reg=0.1)
        pipe.fit(X_tr, y_tr)
        clf = pipe.named_steps["clf"]
        cal_raw = pipe.predict_proba(Xc)[:, 1]
        val_raw = pipe.predict_proba(Xv)[:, 1]
        importances = {f: float(abs(w)) for f, w in zip(feature_names, clf.coef_[0])}
    else:
        params = _lgbm_common_params()
        params["objective"] = "binary"
        clf = lgb.LGBMClassifier(**params)
        if len(Xe) > 0 and len(np.unique(y_es)) == 2:
            _fit_lgbm_with_early_stopping(clf, Xf, y_fit, Xe, y_es)
        else:
            clf.fit(Xf, y_fit)
        cal_raw = clf.predict_proba(Xc)[:, 1]
        val_raw = clf.predict_proba(Xv)[:, 1]
        gains = clf.booster_.feature_importance(importance_type="gain")
        importances = {f: float(g) for f, g in zip(feature_names, gains)}

    scaler = TemperatureScaler(binary_fit_bias=True).fit_binary(cal_raw, y_cal)
    val_cal = scaler.transform_binary(val_raw)
    return FittedModelResult(
        val_probs=val_cal,
        temperature=scaler.temperature,
        feature_importances=importances,
    )