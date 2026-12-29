"""Frozen ORB V1 model bundle container for serialization and live inference.

Stores calibrated LightGBM models (Terminal 3-class, 6 Fixed Scenarios for
alpha=0.5 and alpha=1.0, 10 monotone Price-Target Ladder rungs, and the
After-Touch Reversal model) together with their exact frozen thresholds and
feature schemas, so Phase 3 live forecasting loads the exact models verified
in the Phase 2 Locked Holdout Final Exam.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import numpy as np

from orb.research.models import (
    PROB_EPS,
    TemperatureScaler,
    _align_multiclass_probs,
    _fit_lgbm_with_early_stopping,
    _lgbm_common_params,
    _sanitize_matrix,
    enforce_monotone_decreasing,
)


@dataclass
class CalibratedLGBM:
    """A fitted LightGBM classifier paired with its chronological TemperatureScaler."""

    task: Literal["multiclass", "binary"]
    feature_names: tuple[str, ...]
    n_classes: int
    model: lgb.LGBMClassifier | None
    scaler: TemperatureScaler
    feature_importances: dict[str, float]
    constant_prob: float | None = None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated probabilities on a feature matrix aligned to feature_names."""
        Xv = _sanitize_matrix(X)
        if Xv.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {Xv.shape[1]}"
            )

        if self.task == "binary":
            if self.model is None:
                p = self.constant_prob if self.constant_prob is not None else 0.5
                return np.full(len(Xv), p, dtype=np.float64)
            raw = self.model.predict_proba(Xv)[:, 1]
            return self.scaler.transform_binary(raw)

        if self.model is None:
            return np.full((len(Xv), self.n_classes), 1.0 / self.n_classes, dtype=np.float64)
        raw_mc = _align_multiclass_probs(
            self.model.predict_proba(Xv), self.model.classes_, self.n_classes
        )
        return self.scaler.transform_multiclass(raw_mc)


def fit_calibrated_lgbm_multiclass(
    feature_names: list[str] | tuple[str, ...],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    n_classes: int,
) -> CalibratedLGBM:
    """Fit a multiclass LightGBM classifier with early stopping & temperature scaling."""
    f_names = tuple(feature_names)
    Xf = _sanitize_matrix(X_fit)
    Xe = _sanitize_matrix(X_es)
    Xc = _sanitize_matrix(X_cal)

    params = _lgbm_common_params()
    params["objective"] = "multiclass"
    params["num_class"] = n_classes
    clf = lgb.LGBMClassifier(**params)

    if len(Xe) > 0 and len(np.unique(y_es)) == len(np.unique(y_fit)):
        _fit_lgbm_with_early_stopping(clf, Xf, y_fit, Xe, y_es)
    else:
        clf.fit(Xf, y_fit)

    cal_raw = _align_multiclass_probs(clf.predict_proba(Xc), clf.classes_, n_classes)
    scaler = TemperatureScaler().fit_multiclass(cal_raw, y_cal)
    gains = clf.booster_.feature_importance(importance_type="gain")
    importances = {f: float(g) for f, g in zip(f_names, gains)}

    return CalibratedLGBM(
        task="multiclass",
        feature_names=f_names,
        n_classes=n_classes,
        model=clf,
        scaler=scaler,
        feature_importances=importances,
    )


def fit_calibrated_lgbm_binary(
    feature_names: list[str] | tuple[str, ...],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
) -> CalibratedLGBM:
    """Fit a binary LightGBM classifier with early stopping & temperature+bias scaling."""
    f_names = tuple(feature_names)
    Xf = _sanitize_matrix(X_fit)
    Xe = _sanitize_matrix(X_es)
    Xc = _sanitize_matrix(X_cal)

    if len(np.unique(y_fit)) < 2:
        const_p = float(np.clip(np.mean(y_fit), PROB_EPS, 1.0 - PROB_EPS))
        return CalibratedLGBM(
            task="binary",
            feature_names=f_names,
            n_classes=2,
            model=None,
            scaler=TemperatureScaler(binary_fit_bias=True),
            feature_importances={f: 0.0 for f in f_names},
            constant_prob=const_p,
        )

    params = _lgbm_common_params()
    params["objective"] = "binary"
    clf = lgb.LGBMClassifier(**params)
    if len(Xe) > 0 and len(np.unique(y_es)) == 2:
        _fit_lgbm_with_early_stopping(clf, Xf, y_fit, Xe, y_es)
    else:
        clf.fit(Xf, y_fit)

    cal_raw = clf.predict_proba(Xc)[:, 1]
    scaler = TemperatureScaler(binary_fit_bias=True).fit_binary(cal_raw, y_cal)
    gains = clf.booster_.feature_importance(importance_type="gain")
    importances = {f: float(g) for f, g in zip(f_names, gains)}

    return CalibratedLGBM(
        task="binary",
        feature_names=f_names,
        n_classes=2,
        model=clf,
        scaler=scaler,
        feature_importances=importances,
    )


@dataclass
class V1HorizonBundle:
    """Complete frozen V1 model suite for a single forecasting horizon."""

    version: str
    horizon_hours: int
    is_shadow: bool
    vol_model: str
    train_cutoff_utc: str
    k_terminal: float
    k_scenario: float
    alpha_primary: float
    alpha_sensitivity: float
    cost_floor: float
    ladder_sigmas: tuple[float, ...]
    feature_names: tuple[str, ...]
    touch_feature_names: tuple[str, ...]
    terminal_model: CalibratedLGBM
    scenario_model: CalibratedLGBM
    scenario_alpha10_model: CalibratedLGBM
    ladder_up_models: tuple[CalibratedLGBM, ...]
    ladder_dn_models: tuple[CalibratedLGBM, ...]
    touch_model: CalibratedLGBM

    def predict_hourly(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Generate calibrated hourly predictions with monotone target ladders."""
        n = len(X)
        m = len(self.ladder_sigmas)
        up_raw = np.empty((n, m), dtype=np.float64)
        dn_raw = np.empty((n, m), dtype=np.float64)
        for j in range(m):
            up_raw[:, j] = self.ladder_up_models[j].predict_proba(X)
            dn_raw[:, j] = self.ladder_dn_models[j].predict_proba(X)

        return {
            "terminal": self.terminal_model.predict_proba(X),
            "scenario_alpha_05": self.scenario_model.predict_proba(X),
            "scenario_alpha_10": self.scenario_alpha10_model.predict_proba(X),
            "ladder_up": enforce_monotone_decreasing(up_raw),
            "ladder_dn": enforce_monotone_decreasing(dn_raw),
        }

    def predict_touch_reversal(self, X_touch: np.ndarray) -> np.ndarray:
        """Predict calibrated after-touch reversal probability P(gave_back_half)."""
        return self.touch_model.predict_proba(X_touch)

    def save(self, out_path: Path) -> None:
        """Atomically persist the frozen model bundle via joblib."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.parent / f".{out_path.name}.tmp"
        joblib.dump(self, tmp_path, compress=3)
        os.replace(tmp_path, out_path)

    @classmethod
    def load(cls, path: Path) -> "V1HorizonBundle":
        """Load a previously frozen V1HorizonBundle."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected V1HorizonBundle at {path}, got {type(obj).__name__}")
        return obj