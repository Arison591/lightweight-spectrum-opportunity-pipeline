from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import get_paths, load_config, setup_logger, snapshot_config
from src.features.build_events import build_domain_events, save_events, summarize_domain_events
from src.features.build_samples import build_samples_for_domain, save_samples
from src.io.discover_files import discover_duration_files
from src.io.discover_raw_files import discover_raw_power_files
from src.features.raw_to_events import build_events_from_raw_files, estimate_domain_thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare public duration data into events and samples.")
    parser.add_argument("--config", default="configs/lite.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = get_paths(config)
    logger = setup_logger("prepare", paths["logs"] / "prepare.log")
    snapshot_config(config, paths["logs"] / "prepare_config_snapshot.yaml")

    catalog = discover_duration_files(paths["raw"])
    raw_trace_config = config.get("raw_trace", {})
    selected_families = set(config["selected_band_families"])
    failures: list[tuple[str, str]] = []

    if not catalog.empty:
        catalog.to_csv(paths["interim"] / "catalog_duration_scan.csv", index=False)
    candidate_catalog = pd.DataFrame()
    if not catalog.empty:
        candidate_catalog = catalog[
            (catalog["status"] == "candidate") & (catalog["band_family"].isin(selected_families))
        ].copy()

    if not candidate_catalog.empty:
        candidate_catalog.to_csv(paths["interim"] / "catalog.csv", index=False)
        summary_frame, domain_events = prepare_from_duration_catalog(candidate_catalog, logger, failures)
    else:
        if not raw_trace_config.get("enabled_fallback", True):
            raise ValueError("No candidate duration files detected and raw trace fallback is disabled.")
        raw_catalog = discover_raw_power_files(paths["raw"])
        if raw_catalog.empty:
            raise FileNotFoundError("No duration files or raw power CSV files were found in data/raw.")
        raw_catalog.to_csv(paths["interim"] / "catalog.csv", index=False)
        logger.info("No occupancy-duration files found. Falling back to raw power trace processing.")
        summary_frame, domain_events = prepare_from_raw_catalog(
            raw_catalog=raw_catalog,
            config=config,
            paths=paths,
            logger=logger,
        )

    if summary_frame.empty:
        raise RuntimeError("No domains could be parsed into event tables.")

    selected_domains = select_domains(summary_frame, config)
    selected_domain_ids = selected_domains["domain_id"].tolist()
    if not selected_domain_ids:
        raise RuntimeError("No domains remain after filtering and selection.")

    if not candidate_catalog.empty:
        selected_catalog = candidate_catalog[candidate_catalog["domain_id"].isin(selected_domain_ids)].copy()
        selected_catalog.to_csv(paths["tables"] / "catalog.csv", index=False)
    else:
        selected_domains.to_csv(paths["tables"] / "catalog.csv", index=False)

    sample_counts = {}
    for domain_id in selected_domain_ids:
        events = domain_events[domain_id]
        save_events(events, paths["processed"])
        band_family = selected_domains.loc[selected_domains["domain_id"] == domain_id, "band_family"].iloc[0]
        samples = build_samples_for_domain(
            events=events,
            band_family=band_family,
            thresholds_ms=config["thresholds_ms"],
            history_busy=config["history_busy"],
            history_idle=config["history_idle"],
            rolling_window=config["rolling_window"],
        )
        if samples.empty:
            logger.warning("Domain %s produced zero samples", domain_id)
            sample_counts[domain_id] = 0
            continue
        save_samples(samples, paths["processed"])
        sample_counts[domain_id] = int(len(samples))
        logger.info("Saved %s samples for domain %s", len(samples), domain_id)

    selected_domains["n_samples"] = selected_domains["domain_id"].map(sample_counts).fillna(0).astype(int)
    selected_domains.to_csv(paths["tables"] / "domain_summary.csv", index=False)
    selected_domains.to_csv(paths["domain_stats"] / "domain_summary.csv", index=False)
    selected_domains.to_csv(paths["processed"] / "domain_summary.csv", index=False)

    failure_path = paths["logs"] / "prepare_failures.csv"
    pd.DataFrame(failures, columns=["domain_id", "error"]).to_csv(failure_path, index=False)
    logger.info("Preparation finished. Selected %s domains.", len(selected_domain_ids))


def prepare_from_duration_catalog(
    candidate_catalog: pd.DataFrame,
    logger,
    failures: list[tuple[str, str]],
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    domain_events: dict[str, pd.DataFrame] = {}
    summaries: list[dict] = []
    for domain_id, group in candidate_catalog.groupby("domain_id"):
        meta = group.iloc[0]
        try:
            events = build_domain_events(group)
            if events.empty:
                raise ValueError("Parsed event table is empty")
            domain_events[domain_id] = events
            summary = summarize_domain_events(events, meta["site_id"], meta["band_id"], meta["band_family"])
            summary["n_source_files"] = int(len(group))
            summary["file_order_keys"] = "|".join(group.sort_values("file_order_key")["file_order_key"].astype(str))
            summaries.append(summary)
            logger.info("Prepared duration domain %s with %s events", domain_id, len(events))
        except Exception as exc:  # pragma: no cover
            failures.append((domain_id, str(exc)))
            logger.exception("Failed to parse domain %s", domain_id)
    return pd.DataFrame(summaries), domain_events


def prepare_from_raw_catalog(
    raw_catalog: pd.DataFrame,
    config: dict,
    paths: dict,
    logger,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    raw_candidates = raw_catalog[raw_catalog["status"] == "raw_power_candidate"].copy()
    if raw_candidates.empty:
        raise ValueError("Raw scan found files, but none matched the expected raw power trace schema.")

    raw_cfg = config.get("raw_trace", {})
    max_source_files = raw_cfg.get("max_source_files")
    max_source_files_per_site = raw_cfg.get("max_source_files_per_site")
    if max_source_files:
        raw_candidates = raw_candidates.sort_values(["site_id", "file_order_key"]).head(int(max_source_files)).reset_index(drop=True)
        logger.info("Raw pilot mode enabled. Limiting processing to the first %s source files.", len(raw_candidates))
    elif max_source_files_per_site:
        raw_candidates = (
            raw_candidates.sort_values(["site_id", "file_order_key"])
            .groupby("site_id", group_keys=False)
            .head(int(max_source_files_per_site))
            .reset_index(drop=True)
        )
        logger.info(
            "Raw lightweight mode enabled. Limiting processing to the first %s source files per site (%s total).",
            int(max_source_files_per_site),
            len(raw_candidates),
        )

    threshold_frame, thresholds, domain_meta = estimate_domain_thresholds(
        raw_catalog=raw_candidates,
        selected_band_families=config["selected_band_families"],
        chunk_rows=int(raw_cfg.get("chunk_rows", 2000)),
        sample_rows_per_domain=int(raw_cfg.get("threshold_sample_rows_per_domain", 400)),
        threshold_method=str(raw_cfg.get("threshold_method", "hybrid")),
        threshold_quantile=float(raw_cfg.get("threshold_quantile", 0.98)),
        threshold_mad_k=float(raw_cfg.get("threshold_mad_k", 6.0)),
    )
    if threshold_frame.empty:
        raise RuntimeError("Raw trace fallback found no domains in the selected band families.")
    threshold_frame.to_csv(paths["interim"] / "raw_thresholds.csv", index=False)
    logger.info("Estimated thresholds for %s raw-trace domains", len(threshold_frame))

    temp_event_dir = paths["interim"] / "raw_events"
    if temp_event_dir.exists():
        shutil.rmtree(temp_event_dir)
    summary_frame = build_events_from_raw_files(
        raw_catalog=raw_candidates,
        thresholds=thresholds,
        domain_meta=domain_meta,
        selected_band_families=config["selected_band_families"],
        chunk_rows=int(raw_cfg.get("chunk_rows", 2000)),
        min_busy_run_bins=int(raw_cfg.get("min_busy_run_bins", 2)),
        merge_gap_bins=int(raw_cfg.get("merge_gap_bins", 1)),
        temp_event_dir=temp_event_dir,
    )
    if summary_frame.empty:
        raise RuntimeError("Raw trace fallback could not derive any event tables.")
    summary_frame["n_source_files"] = 0
    summary_frame["file_order_keys"] = ""
    domain_events = {}
    for domain_id in summary_frame["domain_id"]:
        temp_path = temp_event_dir / f"{domain_id}.csv"
        if temp_path.exists():
            domain_events[domain_id] = pd.read_csv(temp_path, parse_dates=["timestamp"])
            logger.info("Prepared raw-trace domain %s with %s events", domain_id, len(domain_events[domain_id]))
    return summary_frame, domain_events


def select_domains(summary_frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    filtered = summary_frame[
        (summary_frame["band_family"].isin(config["selected_band_families"]))
        & (summary_frame["n_events"] >= int(config["min_events_per_domain"]))
    ].copy()
    if filtered.empty:
        return filtered

    selected_parts = []
    for family, group in filtered.groupby("band_family"):
        top_group = group.sort_values("n_events", ascending=False).head(int(config["max_domains_per_family"]))
        selected_parts.append(top_group)
    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sort_values("n_events", ascending=False).head(int(config["target_total_domains_max"]))
    return selected.reset_index(drop=True)


if __name__ == "__main__":
    main()
