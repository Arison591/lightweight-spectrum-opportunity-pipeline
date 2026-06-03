from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from src.features.feature_utils import apply_log1p


def build_samples_for_domain(
    events: pd.DataFrame,
    band_family: str,
    thresholds_ms: list[int],
    history_busy: int,
    history_idle: int,
    rolling_window: int,
) -> pd.DataFrame:
    if len(events) < 2:
        return pd.DataFrame()

    events = events.sort_values("event_idx").reset_index(drop=True)
    has_timestamp = events["timestamp"].notna().any()
    states = events["state"].astype(int).to_numpy()
    durations = events["duration_ms"].astype(float).to_numpy()
    timestamps = pd.to_datetime(events["timestamp"], errors="coerce")
    segment_ids = events["segment_id"].astype(int).to_numpy() if "segment_id" in events.columns else np.zeros(len(events), dtype=int)

    recent_busy: deque[float] = deque(maxlen=history_busy)
    recent_idle: deque[float] = deque(maxlen=history_idle)
    rolling_durations: deque[float] = deque(maxlen=rolling_window)
    rolling_states: deque[int] = deque(maxlen=rolling_window)
    rolling_sum = 0.0
    rolling_sumsq = 0.0
    rolling_busy = 0
    rows: list[dict] = []

    for idx in range(len(events) - 1):
        current_state = int(states[idx])
        current_duration = float(durations[idx])
        if len(rolling_durations) == rolling_window:
            dropped_duration = rolling_durations[0]
            dropped_state = rolling_states[0]
            rolling_sum -= dropped_duration
            rolling_sumsq -= dropped_duration * dropped_duration
            rolling_busy -= dropped_state
        rolling_durations.append(current_duration)
        rolling_states.append(current_state)
        rolling_sum += current_duration
        rolling_sumsq += current_duration * current_duration
        rolling_busy += current_state

        if current_state == 1:
            recent_busy.append(current_duration)
        else:
            recent_idle.append(current_duration)

        next_state = int(states[idx + 1])
        if current_state != 1 or next_state != 0 or segment_ids[idx] != segment_ids[idx + 1]:
            continue

        busy_values = [np.nan] * max(history_busy - len(recent_busy), 0) + list(recent_busy)
        idle_values = [np.nan] * max(history_idle - len(recent_idle), 0) + list(recent_idle)
        rolling_array = np.array(rolling_durations, dtype=float)
        rolling_len = len(rolling_array)
        rolling_mean = float(rolling_sum / rolling_len) if rolling_len else np.nan
        rolling_var = float(max(rolling_sumsq / rolling_len - rolling_mean * rolling_mean, 0.0)) if rolling_len else np.nan

        current_timestamp = timestamps.iloc[idx]
        row = {
            "domain_id": events["domain_id"].iloc[idx],
            "sample_idx": len(rows),
            "anchor_event_idx": int(events["event_idx"].iloc[idx]),
            "timestamp": current_timestamp if has_timestamp else pd.NaT,
            "next_idle_duration_ms": float(durations[idx + 1]),
            "band_family": band_family,
            "recent_busy_ratio": float(rolling_busy / rolling_len) if rolling_len else np.nan,
            "rolling_mean_duration": rolling_mean,
            "rolling_std_duration": float(math.sqrt(rolling_var)) if rolling_len else np.nan,
            "rolling_max_duration": float(np.max(rolling_array)) if rolling_len else np.nan,
            "rolling_median_duration": float(np.median(rolling_array)) if rolling_len else np.nan,
        }

        for offset, value in enumerate(busy_values, start=1):
            row[f"busy_dur_lag_{history_busy - offset + 1}"] = value
        for offset, value in enumerate(idle_values, start=1):
            row[f"idle_dur_lag_{history_idle - offset + 1}"] = value

        if has_timestamp and pd.notna(current_timestamp):
            hour = current_timestamp.hour + current_timestamp.minute / 60.0
            radians = 2.0 * math.pi * hour / 24.0
            row["hour_sin"] = math.sin(radians)
            row["hour_cos"] = math.cos(radians)
        else:
            row["hour_sin"] = np.nan
            row["hour_cos"] = np.nan

        for gamma in thresholds_ms:
            row[f"y_g{gamma}"] = int(durations[idx + 1] >= gamma)
        rows.append(row)

    samples = pd.DataFrame(rows)
    if samples.empty:
        return samples

    duration_feature_cols = [
        column
        for column in samples.columns
        if column.startswith("busy_dur_lag_")
        or column.startswith("idle_dur_lag_")
        or column.startswith("rolling_")
    ]
    samples = apply_log1p(samples, duration_feature_cols)
    return samples


def save_samples(samples: pd.DataFrame, output_dir: str | Path) -> Path:
    output_path = Path(output_dir) / f"samples_{samples['domain_id'].iloc[0]}.csv"
    samples.to_csv(output_path, index=False)
    return output_path
