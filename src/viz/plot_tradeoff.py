from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


SETTINGS_ORDER = ["within_domain", "cross_site", "cross_band"]
SETTING_LABELS = {
    "within_domain": "Within-domain",
    "cross_site": "Cross-site",
    "cross_band": "Cross-band",
}
METHOD_LABELS = {
    "majority_prior": "Majority/Prior",
    "logreg": "LogReg",
    "random_forest": "Random Forest",
    "xgb_noadapt": "XGB-noAdapt",
    "xgb_calibrated": "XGB+Calibration",
    "xgb_source_selection_calibrated": "Proposed",
    "xgb_no_source_selection": "w/o source selection",
    "xgb_no_calibration": "w/o calibration",
}
METHOD_COLORS = {
    "majority_prior": "#6b6b6b",
    "logreg": "#9c6ade",
    "random_forest": "#2f9e44",
    "xgb_noadapt": "#2f5bea",
    "xgb_calibrated": "#1f77b4",
    "xgb_source_selection_calibrated": "#7b2cbf",
    "xgb_no_source_selection": "#c77d1f",
    "xgb_no_calibration": "#138a7a",
}
METHOD_MARKERS = {
    "majority_prior": "s",
    "logreg": "o",
    "random_forest": "^",
    "xgb_noadapt": "D",
    "xgb_calibrated": "P",
    "xgb_source_selection_calibrated": "X",
    "xgb_no_source_selection": "v",
    "xgb_no_calibration": ">",
}


def _set_publication_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="paper",
        rc={
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#666666",
            "grid.color": "#dddddd",
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.family": "DejaVu Serif",
        },
    )


def plot_prauc_summary(
    within_frame: pd.DataFrame,
    cross_site_frame: pd.DataFrame,
    cross_band_frame: pd.DataFrame,
    png_path: str | Path,
    pdf_path: str | Path,
) -> None:
    setting_frames = {
        "within_domain": within_frame,
        "cross_site": cross_site_frame,
        "cross_band": cross_band_frame,
    }
    selected_methods = {
        "within_domain": ["xgb_noadapt", "xgb_calibrated"],
        "cross_site": ["xgb_noadapt", "xgb_source_selection_calibrated"],
        "cross_band": ["xgb_noadapt", "xgb_source_selection_calibrated"],
    }

    _set_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.9), sharey=True)

    for ax, setting in zip(axes, SETTINGS_ORDER):
        frame = setting_frames[setting]
        if frame.empty:
            ax.axis("off")
            continue
        summary = (
            frame.groupby(["gamma", "method"], as_index=False)["PR_AUC"]
            .mean()
            .rename(columns={"PR_AUC": "mean_prauc"})
        )
        for method in selected_methods[setting]:
            method_df = summary.loc[summary["method"] == method].sort_values("gamma")
            if method_df.empty:
                continue
            color = METHOD_COLORS[method]
            ax.plot(
                method_df["gamma"],
                method_df["mean_prauc"],
                color=color,
                linewidth=1.6,
                marker="o",
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.2,
                label=METHOD_LABELS[method],
                zorder=3,
            )
            ax.scatter(
                method_df["gamma"],
                method_df["mean_prauc"],
                s=38,
                color=color,
                alpha=0.18,
                zorder=2,
            )
        ax.set_title(SETTING_LABELS[setting], fontsize=10, pad=6)
        ax.set_xlabel("Threshold (ms)", fontsize=8)
        ax.set_xticks([5, 10, 20])
        ax.tick_params(axis="both", labelsize=7)
        ax.grid(True, which="major", alpha=0.85)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Mean PR-AUC", fontsize=8)
    ymin = min(
        frame["PR_AUC"].min()
        for frame in [within_frame, cross_site_frame, cross_band_frame]
        if not frame.empty
    )
    ymax = max(
        frame["PR_AUC"].max()
        for frame in [within_frame, cross_site_frame, cross_band_frame]
        if not frame.empty
    )
    pad = 0.04
    axes[0].set_ylim(max(0.0, ymin - pad), min(1.0, ymax + pad))

    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        fancybox=False,
        edgecolor="#cccccc",
        fontsize=7,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_ru_vs_col(
    metrics_frames: list[pd.DataFrame],
    png_path: str | Path,
    pdf_path: str | Path,
) -> None:
    combined = pd.concat([frame for frame in metrics_frames if not frame.empty], ignore_index=True)
    if combined.empty:
        raise ValueError("No metrics available to render RU vs COL plot")

    rows = []
    for _, row in combined.iterrows():
        gamma = int(row["gamma"])
        ru_col = row[f"RU@g{gamma}"]
        col_col = row[f"COL@g{gamma}"]
        rows.append(
            {
                "setting": row["setting"],
                "method": row["method"],
                "gamma": gamma,
                "RU": ru_col,
                "COL": col_col,
                "domain_id": row["domain_id"],
            }
        )
    plot_df = pd.DataFrame(rows)

    _set_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.95), sharex=True, sharey=True)
    gamma_values = [5, 10, 20]
    method_order = [
        method
        for method in [
            "majority_prior",
            "logreg",
            "random_forest",
            "xgb_noadapt",
            "xgb_calibrated",
            "xgb_source_selection_calibrated",
            "xgb_no_source_selection",
            "xgb_no_calibration",
        ]
        if method in plot_df["method"].unique()
    ]

    for ax, gamma in zip(axes, gamma_values):
        gamma_df = plot_df.loc[plot_df["gamma"] == gamma].copy()
        for method in method_order:
            method_df = gamma_df.loc[gamma_df["method"] == method]
            if method_df.empty:
                continue
            color = METHOD_COLORS[method]
            ax.scatter(
                method_df["COL"],
                method_df["RU"],
                s=24,
                color=color,
                alpha=0.34,
                edgecolors="white",
                linewidths=0.25,
                marker=METHOD_MARKERS[method],
                label=METHOD_LABELS[method],
                zorder=2,
            )
            mean_col = method_df["COL"].mean()
            mean_ru = method_df["RU"].mean()
            ax.scatter(
                [mean_col],
                [mean_ru],
                s=72,
                color=color,
                edgecolors="white",
                linewidths=1.0,
                marker=METHOD_MARKERS[method],
                zorder=3,
            )
        ax.set_title(rf"$\gamma={gamma}$ ms", fontsize=10, pad=6)
        ax.set_xlabel("Collision Rate", fontsize=8)
        ax.tick_params(axis="both", labelsize=7)
        ax.grid(True, which="major", alpha=0.85)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Replay Utilization", fontsize=8)
    axes[0].set_xlim(0.0, min(1.0, plot_df["COL"].max() + 0.06))
    axes[0].set_ylim(0.0, min(1.02, plot_df["RU"].max() + 0.04))
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        fancybox=False,
        edgecolor="#cccccc",
        fontsize=6.5,
        bbox_to_anchor=(0.5, 1.05),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    feature_importance_frame: pd.DataFrame,
    png_path: str | Path,
    pdf_path: str | Path,
    top_n: int = 15,
) -> None:
    if feature_importance_frame.empty:
        return
    grouped = (
        feature_importance_frame.groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    _set_publication_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=grouped, x="importance", y="feature", orient="h", ax=ax)
    ax.set_xlabel("Mean importance")
    ax.set_ylabel("Feature")
    ax.set_title("XGBoost Feature Importance")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
