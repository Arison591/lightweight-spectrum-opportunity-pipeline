from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


PARSER_REGISTRY: dict[str, Callable[[Path, str], pd.DataFrame]] = {}


def register_parser(name: str) -> Callable[[Callable[[Path, str], pd.DataFrame]], Callable[[Path, str], pd.DataFrame]]:
    def decorator(func: Callable[[Path, str], pd.DataFrame]) -> Callable[[Path, str], pd.DataFrame]:
        PARSER_REGISTRY[name] = func
        return func

    return decorator


def parse_duration_file(path: str | Path, parser_name: str) -> pd.DataFrame:
    path_obj = Path(path)
    if parser_name not in PARSER_REGISTRY:
        raise ValueError(f"No parser registered for {parser_name}")
    frame = PARSER_REGISTRY[parser_name](path_obj, parser_name)
    standardized = standardize_duration_frame(frame)
    return standardized


def standardize_duration_frame(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.copy()
    renamed.columns = [str(col).strip() for col in renamed.columns]
    duration_col = _find_column(renamed.columns, ("duration", "duration_ms", "dwell", "length", "time_ms"))
    state_col = _find_column(renamed.columns, ("state", "occupancy", "busy", "idle", "status", "label"))
    timestamp_col = _find_column(renamed.columns, ("timestamp", "datetime", "date", "time"))

    if duration_col is None or state_col is None:
        raise ValueError("Could not identify duration/state columns")

    standardized = pd.DataFrame()
    standardized["duration_ms"] = renamed[duration_col].apply(_coerce_numeric_duration)
    standardized["state"] = renamed[state_col].apply(_normalize_state)
    if timestamp_col is not None and timestamp_col not in {duration_col, state_col}:
        standardized["timestamp"] = pd.to_datetime(renamed[timestamp_col], errors="coerce", format="mixed")
    else:
        standardized["timestamp"] = pd.NaT
    standardized = standardized.dropna(subset=["duration_ms", "state"]).copy()
    standardized = standardized[standardized["duration_ms"] > 0].copy()
    standardized["state"] = standardized["state"].astype(int)
    standardized["duration_ms"] = standardized["duration_ms"].astype(float)
    return standardized.reset_index(drop=True)


def _find_column(columns: pd.Index, hints: tuple[str, ...]) -> str | None:
    lowered = {str(col).lower(): col for col in columns}
    for lower_name, original in lowered.items():
        if any(hint == lower_name for hint in hints):
            return original
    for lower_name, original in lowered.items():
        if any(hint in lower_name for hint in hints):
            return original
    return None


def _coerce_numeric_duration(value: object) -> float | None:
    if pd.isna(value):
        return None
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped.endswith("ms"):
            stripped = stripped[:-2]
        elif stripped.endswith("s"):
            try:
                return float(stripped[:-1]) * 1000.0
            except ValueError:
                return None
        try:
            return float(stripped)
        except ValueError:
            return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(numeric):
        return None
    if 0 < numeric < 1:
        return numeric * 1000.0
    return numeric


def _normalize_state(value: object) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "busy", "occupied", "true", "on"}:
            return 1
        if lowered in {"0", "idle", "free", "false", "off"}:
            return 0
    if value in {1, True}:
        return 1
    if value in {0, False}:
        return 0
    return None


@register_parser("csv")
def _parse_csv(path: Path, _: str) -> pd.DataFrame:
    return pd.read_csv(path)


@register_parser("tsv")
def _parse_tsv(path: Path, _: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep="\t")
    except Exception:
        return pd.read_csv(path, delim_whitespace=True)


@register_parser("json")
def _parse_json(path: Path, _: str) -> pd.DataFrame:
    try:
        return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
    except ValueError:
        return pd.read_json(path)


@register_parser("parquet")
def _parse_parquet(path: Path, _: str) -> pd.DataFrame:
    return pd.read_parquet(path)
