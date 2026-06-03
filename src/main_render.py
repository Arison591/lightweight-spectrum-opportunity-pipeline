from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import get_paths, load_config, setup_logger, snapshot_config
from src.viz.plot_domain_stats import plot_idle_duration_histograms
from src.viz.plot_tradeoff import plot_feature_importance, plot_prauc_summary, plot_ru_vs_col
from src.viz.render_tables import load_table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render figures and validate tables from metrics outputs.")
    parser.add_argument("--config", default="configs/lite.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = get_paths(config)
    logger = setup_logger("render", paths["logs"] / "render.log")
    snapshot_config(config, paths["logs"] / "render_config_snapshot.yaml")

    domain_summary = load_table(paths["tables"] / "domain_summary.csv")
    within = load_table(paths["tables"] / "within_domain_results.csv")
    cross_site = load_table(paths["tables"] / "cross_site_results.csv", required=False)
    ablation = load_table(paths["tables"] / "ablation_results.csv", required=False)
    cross_band = load_table(paths["tables"] / "cross_band_results.csv", required=False)

    plot_idle_duration_histograms(
        domain_summary=domain_summary,
        processed_dir=paths["processed"],
        png_path=paths["figures"] / "duration_histograms.png",
        pdf_path=paths["figures"] / "duration_histograms.pdf",
    )
    logger.info("Rendered idle-duration histograms")

    metrics_frames = [within, cross_site]
    if not ablation.empty:
        metrics_frames.append(ablation)
    if not cross_band.empty:
        metrics_frames.append(cross_band)
    plot_prauc_summary(
        within_frame=within,
        cross_site_frame=cross_site,
        cross_band_frame=cross_band,
        png_path=paths["figures"] / "prauc_summary.png",
        pdf_path=paths["figures"] / "prauc_summary.pdf",
    )
    logger.info("Rendered PR-AUC summary plot")

    plot_ru_vs_col(
        metrics_frames=metrics_frames,
        png_path=paths["figures"] / "ru_vs_col.png",
        pdf_path=paths["figures"] / "ru_vs_col.pdf",
    )
    logger.info("Rendered RU vs COL plot")

    feature_importance_path = paths["models"] / "feature_importance_records.csv"
    if feature_importance_path.exists():
        feature_importance = pd.read_csv(feature_importance_path)
        plot_feature_importance(
            feature_importance,
            paths["figures"] / "feature_importance.png",
            paths["figures"] / "feature_importance.pdf",
        )
        logger.info("Rendered feature importance plot")


if __name__ == "__main__":
    main()
