from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def extract_recent_durations(
    history: pd.DataFrame,
    state_value: int,
    count: int,
) -> list[float]:
    durations = history.loc[history["state"] == state_value, "duration_ms"].tail(count).tolist()
    missing = [np.nan] * max(count - len(durations), 0)
    return missing + durations


def compute_rolling_stats(history: pd.DataFrame, window: int) -> dict[str, float]:
    durations = history["duration_ms"].tail(window)
    if durations.empty:
        return {
            "rolling_mean_duration": np.nan,
            "rolling_std_duration": np.nan,
            "rolling_max_duration": np.nan,
            "rolling_median_duration": np.nan,
        }
    return {
        "rolling_mean_duration": float(durations.mean()),
        "rolling_std_duration": float(durations.std(ddof=0)) if len(durations) > 1 else 0.0,
        "rolling_max_duration": float(durations.max()),
        "rolling_median_duration": float(durations.median()),
    }


def compute_recent_busy_ratio(history: pd.DataFrame, window: int) -> float:
    tail = history["state"].tail(window)
    if tail.empty:
        return np.nan
    return float((tail == 1).mean())


def apply_log1p(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    transformed = frame.copy()
    for column in columns:
        if column in transformed.columns:
            transformed[column] = np.log1p(transformed[column].astype(float))
    return transformed

