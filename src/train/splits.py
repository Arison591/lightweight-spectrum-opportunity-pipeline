from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class DomainSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    support: pd.DataFrame


def temporal_split(samples: pd.DataFrame, support_ratio: float) -> DomainSplit:
    ordered = samples.sort_values(["timestamp", "sample_idx"], na_position="last").reset_index(drop=True)
    n_samples = len(ordered)
    train_end = int(n_samples * 0.6)
    val_end = train_end + int(n_samples * 0.2)

    train_base = ordered.iloc[:train_end].copy()
    val = ordered.iloc[train_end:val_end].copy()
    test = ordered.iloc[val_end:].copy()

    support_size = int(len(train_base) * support_ratio)
    if support_size > 0:
        support = train_base.iloc[-support_size:].copy()
        train = train_base.iloc[:-support_size].copy()
    else:
        support = train_base.iloc[0:0].copy()
        train = train_base.copy()

    if train.empty and not support.empty:
        train = support.iloc[0:0].copy()
    return DomainSplit(train=train, val=val, test=test, support=support)
