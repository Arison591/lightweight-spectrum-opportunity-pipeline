from __future__ import annotations

import numpy as np


def compute_replay_metrics(next_idle_duration_ms: np.ndarray, proba: np.ndarray, gamma: int, threshold: float) -> dict[str, float]:
    epsilon = 1e-9
    decision = (proba >= threshold).astype(int)
    success = (next_idle_duration_ms >= gamma).astype(int)
    useful_duration = np.minimum(next_idle_duration_ms, gamma)

    cap = float((decision * success).sum() / (success.sum() + epsilon))
    attempted = decision.sum()
    col = float((decision * (1 - success)).sum() / (attempted + epsilon))
    ru = float((decision * useful_duration).sum() / (useful_duration.sum() + epsilon))

    return {
        f"CAP@g{gamma}": cap,
        f"COL@g{gamma}": col,
        f"RU@g{gamma}": ru,
    }
