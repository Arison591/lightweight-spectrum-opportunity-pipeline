from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import ensure_dir, slugify
from src.features.threshold_occupancy import derive_power_threshold, smooth_binary_trace


def band_family_from_frequency_mhz(frequency_mhz: float) -> str:
    if 700.0 <= frequency_mhz < 1000.0:
        return "cellular uplink"
    if 2400.0 <= frequency_mhz < 2500.0:
        return "2.4 GHz ISM"
    if 5000.0 <= frequency_mhz < 5900.0:
        return "5 GHz U-NII"
    return "other"


def band_id_from_frequency_mhz(frequency_mhz: float) -> str:
    if float(frequency_mhz).is_integer():
        return f"{int(frequency_mhz)}mhz"
    return f"{frequency_mhz:.3f}mhz".replace(".", "p")


def domain_id_from_site_frequency(site_id: str, frequency_mhz: float) -> str:
    return slugify(f"{site_id}_{band_id_from_frequency_mhz(frequency_mhz)}")


def estimate_domain_thresholds(
    raw_catalog: pd.DataFrame,
    selected_band_families: list[str],
    chunk_rows: int,
    sample_rows_per_domain: int,
    threshold_method: str,
    threshold_quantile: float,
    threshold_mad_k: float,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, dict]]:
    sampled_values: dict[str, list[np.ndarray]] = defaultdict(list)
    sampled_row_counts: dict[str, int] = defaultdict(int)
    domain_meta: dict[str, dict] = {}

    for row in raw_catalog.sort_values(["site_id", "file_order_key"]).itertuples(index=False):
        trace_columns = read_trace_columns(row.source_file)
        usecols = ["Time", "Frequency", "Sweep"] + trace_columns
        for chunk in pd.read_csv(row.source_file, usecols=usecols, chunksize=chunk_rows):
            chunk = chunk.dropna(subset=["Frequency"])
            chunk["Frequency"] = chunk["Frequency"].astype(float)
            for frequency_mhz, group in chunk.groupby("Frequency"):
                band_family = band_family_from_frequency_mhz(float(frequency_mhz))
                if band_family not in selected_band_families:
                    continue
                domain_id = domain_id_from_site_frequency(row.site_id, float(frequency_mhz))
                domain_meta.setdefault(
                    domain_id,
                    {
                        "domain_id": domain_id,
                        "site_id": row.site_id,
                        "band_id": band_id_from_frequency_mhz(float(frequency_mhz)),
                        "band_family": band_family,
                        "frequency_mhz": float(frequency_mhz),
                    },
                )
                remaining = sample_rows_per_domain - sampled_row_counts[domain_id]
                if remaining <= 0:
                    continue
                sample_group = group.head(remaining)
                log_power = np.log10(np.maximum(sample_group[trace_columns].to_numpy(dtype=float), 1e-15))
                sampled_values[domain_id].append(log_power.reshape(-1))
                sampled_row_counts[domain_id] += len(sample_group)

    threshold_records = []
    thresholds = {}
    for domain_id, arrays in sampled_values.items():
        flat_values = np.concatenate(arrays) if arrays else np.array([])
        threshold = derive_power_threshold(
            log_power_samples=flat_values,
            method=threshold_method,
            quantile=threshold_quantile,
            mad_k=threshold_mad_k,
        )
        thresholds[domain_id] = float(threshold)
        meta = domain_meta[domain_id]
        threshold_records.append(
            {
                **meta,
                "threshold_log10_power": float(threshold),
                "n_sample_rows_for_threshold": int(sampled_row_counts.get(domain_id, 0)),
                "n_sample_bins_for_threshold": int(flat_values.size),
            }
        )
    threshold_frame = pd.DataFrame(threshold_records).sort_values(["site_id", "frequency_mhz"]).reset_index(drop=True)
    return threshold_frame, thresholds, domain_meta


def build_events_from_raw_files(
    raw_catalog: pd.DataFrame,
    thresholds: dict[str, float],
    domain_meta: dict[str, dict],
    selected_band_families: list[str],
    chunk_rows: int,
    min_busy_run_bins: int,
    merge_gap_bins: int,
    temp_event_dir: str | Path,
) -> pd.DataFrame:
    temp_dir = ensure_dir(temp_event_dir)
    segment_counters: dict[str, int] = defaultdict(int)
    append_headers: dict[str, bool] = {}

    for row in raw_catalog.sort_values(["site_id", "file_order_key"]).itertuples(index=False):
        trace_columns = read_trace_columns(row.source_file)
        trace_offsets_s = np.array([float(column) for column in trace_columns], dtype=float)
        bin_step_ms = infer_bin_step_ms(trace_offsets_s)
        usecols = ["Time", "Frequency", "Sweep"] + trace_columns
        for chunk in pd.read_csv(row.source_file, usecols=usecols, chunksize=chunk_rows):
            chunk["Time"] = pd.to_datetime(chunk["Time"], errors="coerce")
            chunk = chunk.dropna(subset=["Time", "Frequency"])
            chunk["Frequency"] = chunk["Frequency"].astype(float)
            chunk = chunk.sort_values(["Time", "Frequency"]).reset_index(drop=True)
            events_by_domain: dict[str, list[dict]] = defaultdict(list)

            for row_idx, raw_row in enumerate(chunk.itertuples(index=False)):
                band_family = band_family_from_frequency_mhz(float(raw_row.Frequency))
                if band_family not in selected_band_families:
                    continue
                domain_id = domain_id_from_site_frequency(row.site_id, float(raw_row.Frequency))
                threshold = thresholds.get(domain_id)
                if threshold is None:
                    continue
                power_values = np.array(raw_row[3:], dtype=float)
                log_power = np.log10(np.maximum(power_values, 1e-15))
                states = (log_power >= threshold).astype(int)
                states = smooth_binary_trace(states, min_busy_run_bins=min_busy_run_bins, merge_gap_bins=merge_gap_bins)
                segment_id = segment_counters[domain_id]
                segment_counters[domain_id] += 1
                row_events = compress_trace_to_events(
                    domain_id=domain_id,
                    source_file=row.source_file,
                    segment_id=segment_id,
                    row_time=pd.Timestamp(raw_row.Time),
                    trace_offsets_s=trace_offsets_s,
                    states=states,
                    bin_step_ms=bin_step_ms,
                )
                events_by_domain[domain_id].extend(row_events)

            for domain_id, event_rows in events_by_domain.items():
                event_frame = pd.DataFrame(event_rows)
                output_path = temp_dir / f"{domain_id}.csv"
                header = domain_id not in append_headers
                event_frame.to_csv(output_path, mode="a", header=header, index=False)
                append_headers[domain_id] = False

    summary_records = []
    for domain_id, meta in sorted(domain_meta.items()):
        temp_path = temp_dir / f"{domain_id}.csv"
        if not temp_path.exists():
            continue
        event_frame = pd.read_csv(temp_path, parse_dates=["timestamp"])
        if event_frame.empty:
            continue
        event_frame = event_frame.sort_values(["timestamp", "segment_id", "segment_order"]).reset_index(drop=True)
        event_frame["event_idx"] = range(len(event_frame))
        event_frame.insert(0, "domain_id", domain_id)
        event_frame = event_frame[
            [
                "domain_id",
                "event_idx",
                "segment_id",
                "segment_order",
                "state",
                "duration_ms",
                "timestamp",
                "source_file",
            ]
        ]
        event_frame.to_csv(temp_path, index=False)

        busy = event_frame.loc[event_frame["state"] == 1, "duration_ms"]
        idle = event_frame.loc[event_frame["state"] == 0, "duration_ms"]
        total_duration = event_frame["duration_ms"].sum()
        summary_records.append(
            {
                **meta,
                "n_events": int(len(event_frame)),
                "n_busy_events": int((event_frame["state"] == 1).sum()),
                "n_idle_events": int((event_frame["state"] == 0).sum()),
                "total_duration_ms": float(total_duration),
                "median_busy_duration_ms": float(busy.median()) if not busy.empty else 0.0,
                "median_idle_duration_ms": float(idle.median()) if not idle.empty else 0.0,
                "occupancy_ratio": float(busy.sum() / total_duration) if total_duration > 0 else 0.0,
                "has_timestamp": True,
            }
        )
    return pd.DataFrame(summary_records)


def compress_trace_to_events(
    domain_id: str,
    source_file: str,
    segment_id: int,
    row_time: pd.Timestamp,
    trace_offsets_s: np.ndarray,
    states: np.ndarray,
    bin_step_ms: float,
) -> list[dict]:
    if states.size == 0:
        return []
    change_points = np.flatnonzero(np.diff(states) != 0) + 1
    starts = np.r_[0, change_points]
    ends = np.r_[change_points, len(states)]
    events: list[dict] = []
    for order, (start, end) in enumerate(zip(starts, ends)):
        start_offset_s = float(trace_offsets_s[start])
        event_timestamp = row_time + pd.to_timedelta(start_offset_s, unit="s")
        events.append(
            {
                "segment_id": int(segment_id),
                "segment_order": int(order),
                "state": int(states[start]),
                "duration_ms": float((end - start) * bin_step_ms),
                "timestamp": event_timestamp,
                "source_file": source_file,
            }
        )
    return events


def read_trace_columns(source_file: str | Path) -> list[str]:
    preview = pd.read_csv(source_file, nrows=1)
    return preview.columns.tolist()[3:]


def infer_bin_step_ms(trace_offsets_s: np.ndarray) -> float:
    if trace_offsets_s.size < 2:
        return 1.0
    diffs_s = np.diff(trace_offsets_s)
    positive = diffs_s[diffs_s > 0]
    if positive.size == 0:
        return 1.0
    return float(np.median(positive) * 1000.0)
