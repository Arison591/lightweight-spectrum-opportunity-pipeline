from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.common import slugify
from src.io.discover_files import infer_file_order_key, infer_site_id


@dataclass
class RawFileInspection:
    source_file: str
    status: str
    parser_name: str
    site_id: str
    file_order_key: str
    n_trace_bins: int
    trace_start_offset_s: float
    trace_end_offset_s: float
    trace_bin_step_ms: float
    preview_frequency_values: str
    n_preview_rows: int
    notes: str


def discover_raw_power_files(raw_dir: str | Path) -> pd.DataFrame:
    raw_path = Path(raw_dir)
    records: list[dict] = []
    for path in sorted(p for p in raw_path.rglob("*.csv") if p.is_file()):
        records.append(inspect_raw_file(path).__dict__)
    return pd.DataFrame(records)


def inspect_raw_file(path: Path) -> RawFileInspection:
    try:
        preview = pd.read_csv(path, nrows=256)
    except Exception as exc:
        return RawFileInspection(
            source_file=str(path),
            status="ignored",
            parser_name="csv",
            site_id=infer_site_id(path),
            file_order_key=infer_file_order_key(path),
            n_trace_bins=0,
            trace_start_offset_s=0.0,
            trace_end_offset_s=0.0,
            trace_bin_step_ms=0.0,
            preview_frequency_values="",
            n_preview_rows=0,
            notes=f"preview_failed:{type(exc).__name__}",
        )

    columns = preview.columns.tolist()
    if len(columns) < 10 or not {"Time", "Frequency", "Sweep"}.issubset(columns[:3]):
        return RawFileInspection(
            source_file=str(path),
            status="ignored",
            parser_name="csv",
            site_id=infer_site_id(path),
            file_order_key=infer_file_order_key(path),
            n_trace_bins=0,
            trace_start_offset_s=0.0,
            trace_end_offset_s=0.0,
            trace_bin_step_ms=0.0,
            preview_frequency_values="",
            n_preview_rows=len(preview),
            notes="missing_raw_trace_columns",
        )

    try:
        offsets = [float(column) for column in columns[3:]]
    except ValueError:
        return RawFileInspection(
            source_file=str(path),
            status="ignored",
            parser_name="csv",
            site_id=infer_site_id(path),
            file_order_key=infer_file_order_key(path),
            n_trace_bins=0,
            trace_start_offset_s=0.0,
            trace_end_offset_s=0.0,
            trace_bin_step_ms=0.0,
            preview_frequency_values="",
            n_preview_rows=len(preview),
            notes="trace_columns_not_numeric",
        )

    preview_freqs = sorted(preview["Frequency"].dropna().astype(float).unique().tolist())
    step_ms = (offsets[1] - offsets[0]) * 1000.0 if len(offsets) > 1 else 0.0
    return RawFileInspection(
        source_file=str(path),
        status="raw_power_candidate",
        parser_name="csv",
        site_id=infer_site_id(path),
        file_order_key=infer_file_order_key(path),
        n_trace_bins=len(offsets),
        trace_start_offset_s=float(offsets[0]),
        trace_end_offset_s=float(offsets[-1]),
        trace_bin_step_ms=float(step_ms),
        preview_frequency_values="|".join(slugify(str(freq)) for freq in preview_freqs[:25]),
        n_preview_rows=len(preview),
        notes="",
    )
