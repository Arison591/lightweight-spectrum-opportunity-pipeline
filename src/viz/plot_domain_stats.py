from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_idle_duration_histograms(
    domain_summary: pd.DataFrame,
    processed_dir: str | Path,
    png_path: str | Path,
    pdf_path: str | Path,
) -> None:
    rows = []
    for row in domain_summary.itertuples(index=False):
        event_path = Path(processed_dir) / f"events_{row.domain_id}.csv"
        if not event_path.exists():
            continue
        events = pd.read_csv(event_path)
        idle = events.loc[events["state"] == 0, ["duration_ms"]].copy()
        idle["domain_id"] = row.domain_id
        idle["band_family"] = row.band_family
        rows.append(idle)

    if not rows:
        raise FileNotFoundError("No processed event files found for histogram rendering")

    plot_df = pd.concat(rows, ignore_index=True)
    plot_df["duration_ms"] = plot_df["duration_ms"].clip(lower=1e-3)
    sns.set_theme(style="whitegrid")
    g = sns.displot(
        data=plot_df,
        x="duration_ms",
        col="domain_id",
        col_wrap=2,
        hue="band_family",
        bins=30,
        stat="density",
        common_norm=False,
        facet_kws={"sharex": False, "sharey": False},
        height=3.2,
        aspect=1.25,
    )
    g.set_axis_labels("Idle duration (ms)", "Density")
    g.figure.suptitle("Idle-Duration Histograms by Domain", y=1.03)
    g.figure.savefig(png_path, dpi=300, bbox_inches="tight")
    g.figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(g.figure)
