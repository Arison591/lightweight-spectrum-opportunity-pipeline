from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.spatial.distance import jensenshannon


def select_topk_sources(
    candidate_domains: Iterable[str],
    target_idle_durations_ms: np.ndarray,
    source_idle_by_domain: dict[str, np.ndarray],
    topk: int,
) -> tuple[list[str], dict[str, float]]:
    candidate_list = list(candidate_domains)
    if len(candidate_list) <= topk:
        return candidate_list, {domain: 0.0 for domain in candidate_list}

    scores = {}
    for domain in candidate_list:
        source_idle = source_idle_by_domain.get(domain, np.array([]))
        scores[domain] = idle_duration_jsd(target_idle_durations_ms, source_idle)
    ranked = sorted(scores.items(), key=lambda item: item[1])
    selected = [domain for domain, _ in ranked[:topk]]
    return selected, scores


def idle_duration_jsd(target_idle: np.ndarray, source_idle: np.ndarray) -> float:
    if len(target_idle) == 0 or len(source_idle) == 0:
        return 1.0
    target_log = np.log1p(target_idle)
    source_log = np.log1p(source_idle)
    bins = np.histogram_bin_edges(np.concatenate([target_log, source_log]), bins=min(20, max(5, int(np.sqrt(len(target_log) + len(source_log))))))
    target_hist, _ = np.histogram(target_log, bins=bins, density=False)
    source_hist, _ = np.histogram(source_log, bins=bins, density=False)
    target_prob = (target_hist + 1e-8) / (target_hist.sum() + 1e-8 * len(target_hist))
    source_prob = (source_hist + 1e-8) / (source_hist.sum() + 1e-8 * len(source_hist))
    return float(jensenshannon(target_prob, source_prob, base=2.0))
