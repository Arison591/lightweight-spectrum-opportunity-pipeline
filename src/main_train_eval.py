from __future__ import annotations

import argparse
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import get_paths, load_config, setup_logger, snapshot_config, write_json
from src.eval.aggregate_results import save_metrics_table
from src.eval.metrics import compute_classification_metrics
from src.eval.replay import compute_replay_metrics
from src.train.baselines import (
    ModelBundle,
    build_majority_baseline,
    fit_logreg,
    fit_random_forest,
    get_feature_columns,
    label_column,
    transform_with_bundle,
)
from src.train.calibration import apply_calibration, fit_isotonic_calibrator
from src.train.source_select import select_topk_sources
from src.train.splits import DomainSplit, temporal_split
from src.train.xgb_models import fit_xgb_grid


MAIN_METHODS_BY_SETTING = {
    "within_domain": ["majority_prior", "logreg", "random_forest", "xgb_noadapt", "xgb_calibrated"],
    "cross_site": ["majority_prior", "logreg", "random_forest", "xgb_noadapt", "xgb_source_selection_calibrated"],
    "cross_band": ["majority_prior", "logreg", "random_forest", "xgb_noadapt", "xgb_source_selection_calibrated"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate lightweight spectrum opportunity models.")
    parser.add_argument("--config", default="configs/lite.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = get_paths(config)
    logger = setup_logger("train_eval", paths["logs"] / "train_eval.log")
    snapshot_config(config, paths["logs"] / "train_eval_config_snapshot.yaml")

    domain_summary_path = paths["processed"] / "domain_summary.csv"
    if not domain_summary_path.exists():
        raise FileNotFoundError("Missing prepared data. Run src/main_prepare.py first.")

    domain_summary = pd.read_csv(domain_summary_path)
    if domain_summary.empty:
        raise ValueError("Prepared domain summary is empty.")

    samples_by_domain = {}
    splits_by_domain = {}
    for row in domain_summary.itertuples(index=False):
        sample_path = paths["processed"] / f"samples_{row.domain_id}.csv"
        event_path = paths["processed"] / f"events_{row.domain_id}.csv"
        if not sample_path.exists() or not event_path.exists():
            logger.warning("Skipping domain %s because processed files are missing", row.domain_id)
            continue
        samples = pd.read_csv(sample_path, parse_dates=["timestamp"])
        if samples.empty:
            logger.warning("Skipping domain %s because sample table is empty", row.domain_id)
            continue
        samples_by_domain[row.domain_id] = samples
        splits_by_domain[row.domain_id] = temporal_split(samples, float(config["support_ratio"]))

    if not samples_by_domain:
        raise RuntimeError("No prepared domain samples available for training.")

    domain_meta = domain_summary.set_index("domain_id").to_dict(orient="index")
    thresholds = [int(gamma) for gamma in config["thresholds_ms"]]
    within_records: list[dict] = []
    cross_site_records: list[dict] = []
    cross_band_records: list[dict] = []
    ablation_records: list[dict] = []
    feature_importance_records: list[dict] = []

    for domain_id in samples_by_domain:
        split = splits_by_domain[domain_id]
        for gamma in thresholds:
            for method in MAIN_METHODS_BY_SETTING["within_domain"]:
                record = run_within_domain_experiment(
                    target_domain=domain_id,
                    gamma=gamma,
                    method=method,
                    split=split,
                    config=config,
                    paths=paths,
                    logger=logger,
                    feature_importance_records=feature_importance_records,
                )
                if record is not None:
                    within_records.append(record)

    domain_ids = list(samples_by_domain.keys())
    for target_domain in domain_ids:
        for gamma in thresholds:
            cross_site_candidates = [
                domain_id
                for domain_id in domain_ids
                if domain_id != target_domain
                and domain_meta[domain_id]["site_id"] != domain_meta[target_domain]["site_id"]
                and domain_meta[domain_id]["band_family"] == domain_meta[target_domain]["band_family"]
            ]
            cross_site_result = run_cross_domain_suite(
                setting="cross_site",
                target_domain=target_domain,
                candidate_domains=cross_site_candidates,
                gamma=gamma,
                samples_by_domain=samples_by_domain,
                domain_meta=domain_meta,
                splits_by_domain=splits_by_domain,
                config=config,
                paths=paths,
                logger=logger,
                feature_importance_records=feature_importance_records,
            )
            cross_site_records.extend(cross_site_result["main"])
            ablation_records.extend(cross_site_result["ablation"])

            cross_band_candidates = [
                domain_id
                for domain_id in domain_ids
                if domain_id != target_domain
                and domain_meta[domain_id]["band_family"] != domain_meta[target_domain]["band_family"]
            ]
            if should_run_cross_band(domain_meta, domain_ids):
                cross_band_result = run_cross_domain_suite(
                    setting="cross_band",
                    target_domain=target_domain,
                    candidate_domains=cross_band_candidates,
                    gamma=gamma,
                    samples_by_domain=samples_by_domain,
                    domain_meta=domain_meta,
                    splits_by_domain=splits_by_domain,
                    config=config,
                    paths=paths,
                    logger=logger,
                    feature_importance_records=feature_importance_records,
                )
                cross_band_records.extend(cross_band_result["main"])
                ablation_records.extend(cross_band_result["ablation"])

    within_frame = save_metrics_table(within_records, paths["tables"] / "within_domain_results.csv")
    within_frame.to_csv(paths["metrics"] / "within_domain_results.csv", index=False)
    cross_site_frame = save_metrics_table(cross_site_records, paths["tables"] / "cross_site_results.csv")
    cross_site_frame.to_csv(paths["metrics"] / "cross_site_results.csv", index=False)
    ablation_frame = save_metrics_table(ablation_records, paths["tables"] / "ablation_results.csv")
    ablation_frame.to_csv(paths["metrics"] / "ablation_results.csv", index=False)
    if cross_band_records:
        cross_band_frame = save_metrics_table(cross_band_records, paths["tables"] / "cross_band_results.csv")
        cross_band_frame.to_csv(paths["metrics"] / "cross_band_results.csv", index=False)

    if feature_importance_records:
        pd.DataFrame(feature_importance_records).to_csv(paths["models"] / "feature_importance_records.csv", index=False)

    logger.info(
        "Training complete: within=%s cross_site=%s ablation=%s cross_band=%s",
        len(within_records),
        len(cross_site_records),
        len(ablation_records),
        len(cross_band_records),
    )


def run_within_domain_experiment(
    target_domain: str,
    gamma: int,
    method: str,
    split: DomainSplit,
    config: dict,
    paths: dict,
    logger,
    feature_importance_records: list[dict],
) -> dict | None:
    if split.train.empty or split.test.empty:
        logger.warning("Skipping within-domain %s g%s for %s due to empty train/test split", method, gamma, target_domain)
        return None

    use_calibration = method == "xgb_calibrated"
    model_bundle = fit_bundle_for_method(
        method=method,
        train_df=split.train,
        val_df=split.val,
        gamma=gamma,
        config=config,
    )
    return finalize_experiment(
        bundle=model_bundle,
        target_domain=target_domain,
        setting="within_domain",
        gamma=gamma,
        method=method,
        eval_val=split.val,
        eval_test=split.test,
        support_df=split.support,
        train_count=len(split.train),
        val_count=len(split.val),
        test_count=len(split.test),
        support_count=len(split.support),
        selected_sources=[target_domain],
        config=config,
        paths=paths,
        logger=logger,
        feature_importance_records=feature_importance_records,
        use_calibration=use_calibration,
        selection_scores={target_domain: 0.0},
    )


def run_cross_domain_suite(
    setting: str,
    target_domain: str,
    candidate_domains: list[str],
    gamma: int,
    samples_by_domain: dict[str, pd.DataFrame],
    domain_meta: dict[str, dict],
    splits_by_domain: dict[str, DomainSplit],
    config: dict,
    paths: dict,
    logger,
    feature_importance_records: list[dict],
) -> dict[str, list[dict]]:
    main_records: list[dict] = []
    ablation_records: list[dict] = []

    if not candidate_domains:
        logger.info("No %s candidates for target domain %s at gamma=%s", setting, target_domain, gamma)
        return {"main": main_records, "ablation": ablation_records}

    source_train, source_val, usable_domains = collect_source_frames(candidate_domains, splits_by_domain)
    target_split = splits_by_domain[target_domain]
    if source_train.empty or target_split.test.empty:
        logger.warning("Skipping %s for %s g%s because source train or target test is empty", setting, target_domain, gamma)
        return {"main": main_records, "ablation": ablation_records}

    target_idle_reference = build_target_idle_reference(target_split)
    source_idle_by_domain = {
        domain_id: build_source_idle_reference(splits_by_domain[domain_id])
        for domain_id in usable_domains
    }
    selected_sources, selection_scores = select_topk_sources(
        candidate_domains=usable_domains,
        target_idle_durations_ms=target_idle_reference,
        source_idle_by_domain=source_idle_by_domain,
        topk=int(config["source_topk"]),
    )

    for method in MAIN_METHODS_BY_SETTING[setting]:
        if method == "xgb_source_selection_calibrated":
            train_df, val_df, train_sources = collect_source_frames(selected_sources, splits_by_domain)
            use_calibration = True
        else:
            train_df, val_df, train_sources = source_train, source_val, usable_domains
            use_calibration = False

        bundle = fit_bundle_for_method(method, train_df, val_df, gamma, config)
        record = finalize_experiment(
            bundle=bundle,
            target_domain=target_domain,
            setting=setting,
            gamma=gamma,
            method=method,
            eval_val=target_split.val,
            eval_test=target_split.test,
            support_df=target_split.support,
            train_count=len(train_df),
            val_count=len(target_split.val),
            test_count=len(target_split.test),
            support_count=len(target_split.support),
            selected_sources=train_sources,
            config=config,
            paths=paths,
            logger=logger,
            feature_importance_records=feature_importance_records,
            use_calibration=use_calibration,
            selection_scores=selection_scores,
        )
        if record is not None:
            main_records.append(record)

    ablation_methods = {
        "xgb_no_source_selection": {"sources": usable_domains, "use_calibration": True},
        "xgb_no_calibration": {"sources": selected_sources, "use_calibration": False},
    }
    for method, method_config in ablation_methods.items():
        train_df, val_df, train_sources = collect_source_frames(method_config["sources"], splits_by_domain)
        bundle = fit_bundle_for_method(method, train_df, val_df, gamma, config)
        record = finalize_experiment(
            bundle=bundle,
            target_domain=target_domain,
            setting=setting,
            gamma=gamma,
            method=method,
            eval_val=target_split.val,
            eval_test=target_split.test,
            support_df=target_split.support,
            train_count=len(train_df),
            val_count=len(target_split.val),
            test_count=len(target_split.test),
            support_count=len(target_split.support),
            selected_sources=train_sources,
            config=config,
            paths=paths,
            logger=logger,
            feature_importance_records=feature_importance_records,
            use_calibration=method_config["use_calibration"],
            selection_scores=selection_scores,
        )
        if record is not None:
            ablation_records.append(record)

    return {"main": main_records, "ablation": ablation_records}


def collect_source_frames(candidate_domains: list[str], splits_by_domain: dict[str, DomainSplit]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train_frames = []
    val_frames = []
    usable = []
    for domain_id in candidate_domains:
        split = splits_by_domain[domain_id]
        if split.train.empty:
            continue
        train_frames.append(split.train)
        if not split.val.empty:
            val_frames.append(split.val)
        usable.append(domain_id)
    train_df = pd.concat(train_frames, ignore_index=True) if train_frames else pd.DataFrame()
    val_df = pd.concat(val_frames, ignore_index=True) if val_frames else pd.DataFrame(columns=train_df.columns if not train_df.empty else None)
    return train_df, val_df, usable


def build_target_idle_reference(split: DomainSplit) -> np.ndarray:
    reference_frames = [frame for frame in [split.train, split.support] if not frame.empty]
    if not reference_frames:
        return np.array([])
    merged = pd.concat(reference_frames, ignore_index=True)
    return merged["next_idle_duration_ms"].astype(float).to_numpy()


def build_source_idle_reference(split: DomainSplit) -> np.ndarray:
    reference_frames = [frame for frame in [split.train, split.val] if not frame.empty]
    if not reference_frames:
        return np.array([])
    merged = pd.concat(reference_frames, ignore_index=True)
    return merged["next_idle_duration_ms"].astype(float).to_numpy()


def should_run_cross_band(domain_meta: dict[str, dict], domain_ids: list[str]) -> bool:
    families = {domain_meta[domain_id]["band_family"] for domain_id in domain_ids}
    return len(domain_ids) >= 4 and len(families) >= 2


def fit_bundle_for_method(method: str, train_df: pd.DataFrame, val_df: pd.DataFrame, gamma: int, config: dict) -> ModelBundle:
    if train_df.empty:
        raise ValueError(f"Cannot train {method} with an empty training frame")
    y_train = train_df[label_column(gamma)].astype(int)
    if method == "majority_prior" or len(y_train.unique()) < 2:
        bundle = build_majority_baseline(train_df, gamma)
        if method != "majority_prior":
            bundle.name = method
            bundle.metadata["fallback"] = "single_class_train"
        return bundle
    if method == "logreg":
        return fit_logreg(train_df, gamma)
    if method == "random_forest":
        return fit_random_forest(train_df, gamma, int(config["random_seed"]))
    if method in {"xgb_noadapt", "xgb_calibrated", "xgb_source_selection_calibrated", "xgb_no_source_selection", "xgb_no_calibration"}:
        effective_val = val_df if not val_df.empty else train_df.iloc[: min(len(train_df), 100)].copy()
        return fit_xgb_grid(
            train_df=train_df,
            val_df=effective_val,
            gamma=gamma,
            xgb_grid=config["xgb_grid"],
            random_seed=int(config["random_seed"]),
            model_name=method,
        )
    raise ValueError(f"Unsupported method: {method}")


def finalize_experiment(
    bundle: ModelBundle,
    target_domain: str,
    setting: str,
    gamma: int,
    method: str,
    eval_val: pd.DataFrame,
    eval_test: pd.DataFrame,
    support_df: pd.DataFrame,
    train_count: int,
    val_count: int,
    test_count: int,
    support_count: int,
    selected_sources: list[str],
    config: dict,
    paths: dict,
    logger,
    feature_importance_records: list[dict],
    use_calibration: bool,
    selection_scores: dict[str, float],
) -> dict | None:
    if eval_test.empty:
        logger.warning("Skipping %s/%s/%s because target test split is empty", setting, target_domain, method)
        return None

    feature_columns = get_feature_columns(eval_test if bundle.preprocessor is None else eval_test)
    support_raw = predict_proba(bundle, support_df, feature_columns) if not support_df.empty else np.array([])
    calibrator = None
    if use_calibration and len(support_raw) > 0:
        calibrator = fit_isotonic_calibrator(support_df[label_column(gamma)].astype(int).to_numpy(), support_raw)

    val_raw = predict_proba(bundle, eval_val, feature_columns) if not eval_val.empty else np.array([])
    test_raw = predict_proba(bundle, eval_test, feature_columns)
    val_calibrated = apply_calibration(calibrator, val_raw) if len(val_raw) else np.array([])
    test_calibrated = apply_calibration(calibrator, test_raw)

    test_y = eval_test[label_column(gamma)].astype(int).to_numpy()
    metrics = compute_classification_metrics(test_y, test_calibrated, threshold=float(config["decision_threshold"]))
    replay = compute_replay_metrics(
        next_idle_duration_ms=eval_test["next_idle_duration_ms"].astype(float).to_numpy(),
        proba=test_calibrated,
        gamma=gamma,
        threshold=float(config["decision_threshold"]),
    )

    pred_path = save_prediction_frame(
        target_domain=target_domain,
        setting=setting,
        gamma=gamma,
        method=method,
        eval_val=eval_val,
        eval_test=eval_test,
        val_raw=val_raw,
        val_calibrated=val_calibrated,
        test_raw=test_raw,
        test_calibrated=test_calibrated,
        paths=paths,
        threshold=float(config["decision_threshold"]),
    )
    save_model_artifact(
        bundle=bundle,
        calibrator=calibrator,
        target_domain=target_domain,
        setting=setting,
        gamma=gamma,
        method=method,
        selected_sources=selected_sources,
        selection_scores=selection_scores,
        paths=paths,
    )
    record_feature_importances(bundle, target_domain, setting, gamma, method, feature_importance_records)

    logger.info("Completed %s %s gamma=%s method=%s", setting, target_domain, gamma, method)
    return {
        "domain_id": target_domain,
        "setting": setting,
        "gamma": gamma,
        "method": method,
        "train_n": train_count,
        "val_n": val_count,
        "test_n": test_count,
        "support_n": support_count,
        "selected_sources": "|".join(selected_sources),
        "prediction_file": str(pred_path),
        **metrics,
        **replay,
    }


def predict_proba(bundle: ModelBundle, frame: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    if frame.empty:
        return np.array([])
    matrices = transform_with_bundle(bundle, [frame], feature_columns)
    proba = bundle.estimator.predict_proba(matrices[0])
    if proba.ndim == 1:
        return proba
    if proba.shape[1] == 1:
        return np.repeat(proba[:, 0], len(frame))
    return proba[:, 1]


def save_prediction_frame(
    target_domain: str,
    setting: str,
    gamma: int,
    method: str,
    eval_val: pd.DataFrame,
    eval_test: pd.DataFrame,
    val_raw: np.ndarray,
    val_calibrated: np.ndarray,
    test_raw: np.ndarray,
    test_calibrated: np.ndarray,
    paths: dict,
    threshold: float,
) -> Path:
    frames = []
    if not eval_val.empty:
        val_frame = eval_val[["domain_id", "next_idle_duration_ms", label_column(gamma)]].copy()
        val_frame["split"] = "val"
        val_frame["setting"] = setting
        val_frame["gamma"] = gamma
        val_frame["method"] = method
        val_frame["proba_raw"] = val_raw
        val_frame["proba_calibrated"] = val_calibrated
        val_frame["y_true"] = val_frame[label_column(gamma)]
        frames.append(val_frame)
    test_frame = eval_test[["domain_id", "next_idle_duration_ms", label_column(gamma)]].copy()
    test_frame["split"] = "test"
    test_frame["setting"] = setting
    test_frame["gamma"] = gamma
    test_frame["method"] = method
    test_frame["proba_raw"] = test_raw
    test_frame["proba_calibrated"] = test_calibrated
    test_frame["y_true"] = test_frame[label_column(gamma)]
    frames.append(test_frame)

    output = pd.concat(frames, ignore_index=True)
    output["next_idle_duration_ms"] = output["next_idle_duration_ms"].astype(float)
    output["decision"] = (output["proba_calibrated"] >= threshold).astype(int)
    output = output[
        [
            "domain_id",
            "setting",
            "gamma",
            "method",
            "split",
            "proba_raw",
            "proba_calibrated",
            "y_true",
            "next_idle_duration_ms",
            "decision",
        ]
    ]
    pred_path = paths["preds"] / f"{setting}__{target_domain}__g{gamma}__{method}.csv"
    output.to_csv(pred_path, index=False)
    return pred_path


def save_model_artifact(
    bundle: ModelBundle,
    calibrator,
    target_domain: str,
    setting: str,
    gamma: int,
    method: str,
    selected_sources: list[str],
    selection_scores: dict[str, float],
    paths: dict,
) -> None:
    model_path = paths["models"] / f"{setting}__{target_domain}__g{gamma}__{method}.pkl"
    metadata_path = paths["models"] / f"{setting}__{target_domain}__g{gamma}__{method}.json"
    with model_path.open("wb") as handle:
        pickle.dump({"bundle": bundle, "calibrator": calibrator}, handle)
    write_json(
        {
            "target_domain": target_domain,
            "setting": setting,
            "gamma": gamma,
            "method": method,
            "selected_sources": selected_sources,
            "selection_scores": selection_scores,
            "bundle_metadata": bundle.metadata,
        },
        metadata_path,
    )


def record_feature_importances(
    bundle: ModelBundle,
    target_domain: str,
    setting: str,
    gamma: int,
    method: str,
    records: list[dict],
) -> None:
    importances = bundle.metadata.get("feature_importances", {})
    for feature, importance in importances.items():
        records.append(
            {
                "target_domain": target_domain,
                "setting": setting,
                "gamma": gamma,
                "method": method,
                "feature": feature,
                "importance": float(importance),
            }
        )


if __name__ == "__main__":
    main()
