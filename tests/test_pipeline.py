from __future__ import annotations

import csv
import logging
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import yaml

from src.main_prepare import main as prepare_main
from src.main_render import main as render_main
from src.main_train_eval import main as train_main


class PipelineSmokeTests(unittest.TestCase):
    def test_prepare_fails_on_empty_raw_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config_path = self._write_config(tmp_path)
            with patch("sys.argv", ["main_prepare", "--config", str(config_path)]):
                with self.assertRaises(FileNotFoundError):
                    prepare_main()
            logging.shutdown()

    def test_end_to_end_smoke_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config_path = self._write_config(tmp_path)
            self._write_mock_duration_files(tmp_path / "raw")

            with patch("sys.argv", ["main_prepare", "--config", str(config_path)]):
                prepare_main()
            with patch("sys.argv", ["main_train_eval", "--config", str(config_path)]):
                train_main()
            with patch("sys.argv", ["main_render", "--config", str(config_path)]):
                render_main()
            logging.shutdown()

            domain_summary = pd.read_csv(tmp_path / "outputs" / "tables" / "domain_summary.csv")
            within_results = pd.read_csv(tmp_path / "outputs" / "tables" / "within_domain_results.csv")
            cross_site_results = pd.read_csv(tmp_path / "outputs" / "tables" / "cross_site_results.csv")

            self.assertGreaterEqual(len(domain_summary), 4)
            self.assertIn("median_busy_duration_ms", domain_summary.columns)
            self.assertIn("median_idle_duration_ms", domain_summary.columns)
            self.assertIn("occupancy_ratio", domain_summary.columns)
            self.assertFalse(within_results.empty)
            self.assertFalse(cross_site_results.empty)
            self.assertTrue((tmp_path / "outputs" / "figures" / "duration_histograms.png").exists())
            self.assertTrue((tmp_path / "outputs" / "figures" / "ru_vs_col.png").exists())

    def _write_config(self, tmp_path: Path) -> Path:
        raw_dir = tmp_path / "raw"
        interim_dir = tmp_path / "interim"
        processed_dir = tmp_path / "processed"
        outputs_dir = tmp_path / "outputs"
        for directory in [raw_dir, interim_dir, processed_dir, outputs_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        config = {
            "selected_band_families": ["cellular uplink", "2.4 GHz ISM", "5 GHz U-NII"],
            "max_domains_per_family": 2,
            "target_total_domains_min": 2,
            "target_total_domains_max": 6,
            "min_events_per_domain": 20,
            "thresholds_ms": [5, 10, 20],
            "history_busy": 5,
            "history_idle": 5,
            "rolling_window": 20,
            "support_ratio": 0.05,
            "source_topk": 2,
            "decision_threshold": 0.5,
            "random_seed": 42,
            "xgb_grid": {
                "max_depth": [3],
                "learning_rate": [0.1],
                "n_estimators": [20],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
                "min_child_weight": [1],
            },
            "paths": {
                "raw_dir": str(raw_dir),
                "interim_dir": str(interim_dir),
                "processed_dir": str(processed_dir),
                "outputs_dir": str(outputs_dir),
            },
        }
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return config_path

    def _write_mock_duration_files(self, raw_dir: Path) -> None:
        files = [
            ("site1_wifi24/session_20260320_part1.csv", "2.4"),
            ("site1_wifi24/session_20260320_part2.csv", "2.4"),
            ("site2_wifi24/session_20260320.csv", "2.4"),
            ("site3_unii/session_20260320.csv", "5"),
            ("site4_uplink/session_20260320.csv", "uplink"),
        ]
        base_time = datetime(2026, 3, 20, 8, 0, 0)
        for rel_path, profile in files:
            path = raw_dir / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["timestamp", "state", "duration_ms"])
                for idx in range(80):
                    state = "busy" if idx % 2 == 0 else "idle"
                    duration = self._duration_for(profile, idx, state)
                    timestamp = base_time + timedelta(milliseconds=idx * 17)
                    writer.writerow([timestamp.isoformat(), state, duration])

    def _duration_for(self, profile: str, idx: int, state: str) -> int:
        if profile == "2.4":
            return 2 + (idx % 5) if state == "busy" else 8 + ((idx * 3) % 25)
        if profile == "5":
            return 3 + (idx % 7) if state == "busy" else 12 + ((idx * 5) % 35)
        return 1 + (idx % 4) if state == "busy" else 6 + ((idx * 2) % 18)


if __name__ == "__main__":
    unittest.main()
