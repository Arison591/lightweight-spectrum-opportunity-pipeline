from __future__ import annotations

import numpy as np


def derive_power_threshold(log_power_samples: np.ndarray, method: str, quantile: float, mad_k: float) -> float:
    samples = np.asarray(log_power_samples, dtype=float)
    if samples.size == 0:
        return -9.0
    if method == "quantile":
        return float(np.quantile(samples, quantile))
    if method == "median_mad":
        median = float(np.median(samples))
        mad = float(np.median(np.abs(samples - median)))
        robust_sigma = 1.4826 * mad
        return median + mad_k * robust_sigma
    if method == "hybrid":
        median = float(np.median(samples))
        mad = float(np.median(np.abs(samples - median)))
        robust_sigma = 1.4826 * mad
        return max(median + mad_k * robust_sigma, float(np.quantile(samples, quantile)))
    raise ValueError(f"Unknown threshold method: {method}")


def smooth_binary_trace(
    states: np.ndarray,
    min_busy_run_bins: int,
    merge_gap_bins: int,
) -> np.ndarray:
    smoothed = np.asarray(states, dtype=int).copy()
    if smoothed.size == 0:
        return smoothed
    if merge_gap_bins > 0:
        smoothed = _merge_small_gaps(smoothed, merge_gap_bins)
    if min_busy_run_bins > 1:
        smoothed = _remove_short_busy_runs(smoothed, min_busy_run_bins)
    return smoothed


def _merge_small_gaps(states: np.ndarray, max_gap: int) -> np.ndarray:
    output = states.copy()
    starts, ends, values = _run_boundaries(output)
    for start, end, value in zip(starts, ends, values):
        if value != 0:
            continue
        gap_len = end - start
        if gap_len > max_gap:
            continue
        left_busy = start > 0 and output[start - 1] == 1
        right_busy = end < len(output) and output[end] == 1
        if left_busy and right_busy:
            output[start:end] = 1
    return output


def _remove_short_busy_runs(states: np.ndarray, min_len: int) -> np.ndarray:
    output = states.copy()
    starts, ends, values = _run_boundaries(output)
    for start, end, value in zip(starts, ends, values):
        if value == 1 and (end - start) < min_len:
            output[start:end] = 0
    return output


def _run_boundaries(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    change_points = np.flatnonzero(np.diff(states) != 0) + 1
    starts = np.r_[0, change_points]
    ends = np.r_[change_points, len(states)]
    values = states[starts]
    return starts, ends, values
