from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.common import slugify


CANDIDATE_EXTENSIONS = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".parquet"}
DURATION_HINTS = ("duration", "duration_ms", "dwell", "length", "time_ms")
STATE_HINTS = ("state", "occupancy", "busy", "idle", "status", "label")
TIMESTAMP_HINTS = ("timestamp", "time", "datetime", "date")
BAND_HINTS = (
    ("cellular uplink", ("uplink", "ul", "cellular_ul", "cell_ul")),
    ("2.4 GHz ISM", ("2.4", "24ghz", "ism", "wifi24", "2g4")),
    ("5 GHz U-NII", ("5ghz", "5g", "unii", "u-nii", "wifi5")),
)


@dataclass
class FileInspection:
    source_file: str
    file_ext: str
    parser_name: str
    status: str
    site_id: str
    band_id: str
    band_family: str
    domain_id: str
    file_order_key: str
    has_duration: bool
    has_state: bool
    has_timestamp: bool
    n_rows_raw: int
    column_names: str
    notes: str


def discover_duration_files(raw_dir: str | Path) -> pd.DataFrame:
    raw_path = Path(raw_dir)
    records: list[dict] = []
    for path in sorted(p for p in raw_path.rglob("*") if p.is_file()):
        records.append(inspect_file(path).__dict__)
    return pd.DataFrame(records)


def inspect_file(path: Path) -> FileInspection:
    suffix = path.suffix.lower()
    parser_name = "unknown"
    status = "ignored"
    columns: list[str] = []
    n_rows = 0
    notes = ""
    has_duration = False
    has_state = False
    has_timestamp = False

    if suffix in CANDIDATE_EXTENSIONS:
        parser_name = _guess_parser(path)
        preview = _preview_table(path, parser_name)
        if preview is not None:
            columns = [str(col) for col in preview.columns]
            n_rows = len(preview.index)
            lowered = [col.lower() for col in columns]
            has_duration = any(any(hint in col for hint in DURATION_HINTS) for col in lowered)
            has_state = any(any(hint in col for hint in STATE_HINTS) for col in lowered)
            has_timestamp = any(any(hint in col for hint in TIMESTAMP_HINTS) for col in lowered)
            status = "candidate" if has_duration and has_state else "ignored"
        else:
            notes = "preview_failed"

    site_id = infer_site_id(path)
    band_id = infer_band_id(path)
    band_family = infer_band_family(path)
    domain_id = slugify(f"{site_id}_{band_id}")
    file_order_key = infer_file_order_key(path)
    return FileInspection(
        source_file=str(path),
        file_ext=suffix,
        parser_name=parser_name,
        status=status,
        site_id=site_id,
        band_id=band_id,
        band_family=band_family,
        domain_id=domain_id,
        file_order_key=file_order_key,
        has_duration=has_duration,
        has_state=has_state,
        has_timestamp=has_timestamp,
        n_rows_raw=n_rows,
        column_names="|".join(columns),
        notes=notes,
    )


def _preview_table(path: Path, parser_name: str) -> pd.DataFrame | None:
    try:
        if parser_name == "csv":
            return pd.read_csv(path, nrows=50)
        if parser_name == "tsv":
            return pd.read_csv(path, sep="\t", nrows=50)
        if parser_name == "json":
            return pd.read_json(path, lines=path.suffix.lower() == ".jsonl")
        if parser_name == "parquet":
            return pd.read_parquet(path).head(50)
    except Exception:
        return None
    return None


def _guess_parser(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in {".tsv", ".txt"}:
        return "tsv"
    if suffix in {".json", ".jsonl"}:
        return "json"
    if suffix == ".parquet":
        return "parquet"
    return "unknown"


def infer_site_id(path: Path) -> str:
    tokens = _tokenize(path)
    for token in tokens:
        if re.fullmatch(r"(site|s)[_-]?\d+", token):
            return token
    for token in tokens:
        if "residential" in token or "health" in token:
            return token
    return slugify(path.parent.name or "site_unknown")


def infer_band_id(path: Path) -> str:
    family = infer_band_family(path)
    if family != "other":
        return slugify(family)
    tokens = _tokenize(path)
    for token in tokens:
        if any(marker in token for marker in ("band", "uplink", "downlink", "ism", "unii", "ghz", "mhz")):
            return token
    return slugify(path.stem)


def infer_band_family(path: Path) -> str:
    joined = str(path).lower().replace("\\", " ").replace("/", " ")
    for family, hints in BAND_HINTS:
        if any(hint in joined for hint in hints):
            return family
    return "other"


def infer_file_order_key(path: Path) -> str:
    name = path.stem.lower()
    match = re.search(r"(20\d{2}[-_]?\d{2}[-_]?\d{2}([t_ -]?\d{2}[-_:]?\d{2}[-_:]?\d{2})?)", name)
    if match:
        return match.group(1)
    return f"{int(path.stat().st_mtime)}_{slugify(path.name)}"


def _tokenize(path: Path) -> Iterable[str]:
    text = " ".join(path.parts)
    return [slugify(part) for part in re.split(r"[\\/ _\-.]+", text) if part]
