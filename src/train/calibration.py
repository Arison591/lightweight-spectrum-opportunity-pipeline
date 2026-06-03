from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


def fit_isotonic_calibrator(y_true: np.ndarray, raw_proba: np.ndarray) -> IsotonicRegression | None:
    if len(y_true) < 10:
        return None
    if len(np.unique(y_true)) < 2:
        return None
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_proba, y_true)
    return calibrator


def apply_calibration(calibrator: IsotonicRegression | None, raw_proba: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return raw_proba
    return calibrator.predict(raw_proba)
