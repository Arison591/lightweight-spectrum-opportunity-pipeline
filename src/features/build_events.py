from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.io.parse_duration_files import parse_duration_file


def build_domain_events(domain_catalog: pd.DataFrame) -> pd.DataFrame:
    event_frames: list[pd.DataFrame] = []
    ordered_catalog = domain_catalog.sort_values(["file_order_key", "source_file"]).reset_index(drop=True)
    for row in ordered_catalog.itertuples(index=False):
        parsed = parse_duration_file(row.source_file, row.parser_name)
        parsed["source_file"] = row.source_file
        event_frames.append(parsed)

    if not event_frames:
        return pd.DataFrame(columns=["domain_id", "event_idx", "segment_id", "segment_order", "state", "duration_ms", "timestamp", "source_file"])

    events = pd.concat(event_frames, ignore_index=True)
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="coerce")
    if events["timestamp"].notna().any():
        events = events.sort_values(["timestamp", "source_file"]).reset_index(drop=True)
    else:
        events = events.reset_index(drop=True)

    domain_id = str(ordered_catalog["domain_id"].iloc[0])
    events["domain_id"] = domain_id
    events["event_idx"] = range(len(events))
    events["segment_id"] = 0
    events["segment_order"] = events["event_idx"]
    return events[["domain_id", "event_idx", "segment_id", "segment_order", "state", "duration_ms", "timestamp", "source_file"]]


def summarize_domain_events(events: pd.DataFrame, site_id: str, band_id: str, band_family: str) -> dict:
    busy = events.loc[events["state"] == 1, "duration_ms"]
    idle = events.loc[events["state"] == 0, "duration_ms"]
    total_duration = events["duration_ms"].sum()
    busy_duration = busy.sum()
    return {
        "domain_id": str(events["domain_id"].iloc[0]) if not events.empty else "",
        "site_id": site_id,
        "band_id": band_id,
        "band_family": band_family,
        "n_events": int(len(events)),
        "n_busy_events": int((events["state"] == 1).sum()),
        "n_idle_events": int((events["state"] == 0).sum()),
        "total_duration_ms": float(total_duration),
        "median_busy_duration_ms": float(busy.median()) if not busy.empty else 0.0,
        "median_idle_duration_ms": float(idle.median()) if not idle.empty else 0.0,
        "occupancy_ratio": float(busy_duration / total_duration) if total_duration > 0 else 0.0,
        "has_timestamp": bool(events["timestamp"].notna().any()),
    }


def save_events(events: pd.DataFrame, output_dir: str | Path) -> Path:
    output_path = Path(output_dir) / f"events_{events['domain_id'].iloc[0]}.csv"
    events.to_csv(output_path, index=False)
    return output_path
