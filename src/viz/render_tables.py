from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_table(path: str | Path, required: bool = True) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        if required:
            raise FileNotFoundError(f"Required table not found: {file_path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(file_path)
    except pd.errors.EmptyDataError:
        if required:
            raise
        return pd.DataFrame()
