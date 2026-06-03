from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = REPO_ROOT / config_file
    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config["_config_path"] = str(config_file)
    return config


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def get_paths(config: Dict[str, Any]) -> Dict[str, Path]:
    configured = config.get("paths", {})
    raw_dir = REPO_ROOT / configured.get("raw_dir", "data/raw")
    interim_dir = REPO_ROOT / configured.get("interim_dir", "data/interim")
    processed_dir = REPO_ROOT / configured.get("processed_dir", "data/processed")
    outputs_dir = REPO_ROOT / configured.get("outputs_dir", "outputs")
    paths = {
        "root": REPO_ROOT,
        "raw": ensure_dir(raw_dir),
        "interim": ensure_dir(interim_dir),
        "processed": ensure_dir(processed_dir),
        "outputs": ensure_dir(outputs_dir),
        "domain_stats": ensure_dir(outputs_dir / "domain_stats"),
        "models": ensure_dir(outputs_dir / "models"),
        "preds": ensure_dir(outputs_dir / "preds"),
        "metrics": ensure_dir(outputs_dir / "metrics"),
        "figures": ensure_dir(outputs_dir / "figures"),
        "tables": ensure_dir(outputs_dir / "tables"),
        "logs": ensure_dir(outputs_dir / "logs"),
    }
    return paths


def setup_logger(name: str, log_path: str | Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.propagate = False
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def snapshot_config(config: Dict[str, Any], output_path: str | Path) -> None:
    output_file = Path(output_path)
    with output_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def write_json(data: Any, output_path: str | Path) -> None:
    output_file = Path(output_path)
    with output_file.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)


def slugify(value: str) -> str:
    lowered = value.strip().lower()
    lowered = re.sub(r"[^a-z0-9]+", "_", lowered)
    lowered = re.sub(r"_+", "_", lowered)
    return lowered.strip("_") or "unknown"


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def stable_split_sizes(n_items: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    train_ratio, val_ratio, test_ratio = ratios
    train_end = int(n_items * train_ratio)
    val_end = train_end + int(n_items * val_ratio)
    test_end = n_items
    return train_end, val_end, test_end
