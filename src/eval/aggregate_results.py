from __future__ import annotations

from pathlib import Path

import pandas as pd


METRIC_COLUMNS = [
    "domain_id",
    "setting",
    "gamma",
    "method",
    "train_n",
    "val_n",
    "test_n",
    "support_n",
    "selected_sources",
    "prediction_file",
    "F1",
    "PR_AUC",
    "ROC_AUC",
    "Brier_score",
    "CAP@g5",
    "COL@g5",
    "RU@g5",
    "CAP@g10",
    "COL@g10",
    "RU@g10",
    "CAP@g20",
    "COL@g20",
    "RU@g20",
]


def save_metrics_table(records: list[dict], output_path: str | Path) -> pd.DataFrame:
    if records:
        frame = pd.DataFrame(records)
        for column in METRIC_COLUMNS:
            if column not in frame.columns:
                frame[column] = pd.NA
        frame = frame[METRIC_COLUMNS]
    else:
        frame = pd.DataFrame(columns=METRIC_COLUMNS)
    output_file = Path(output_path)
    frame.to_csv(output_file, index=False)
    return frame
