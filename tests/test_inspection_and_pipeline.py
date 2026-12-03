"""Standard-library unit tests for PowerCast inspection, pipeline, metrics, and cooling proxy."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from backend.src.powercast.config import (
    DatasetConfig,
    PathsConfig,
    PowerCastConfig,
    SplitConfig,
    ThresholdsConfig,
    TrainingConfig,
)
from backend.src.powercast.cooling import evaluate_power_cap_and_cooling_proxy
from backend.src.powercast.inspection import inspect_raw_dataset
from backend.src.powercast.metrics import compute_regression_metrics
from backend.src.powercast.models.persistence import PersistenceForecaster
from backend.src.powercast.pipeline import PipelineConfigurationError, run_data_pipeline


def _make_temp_config(
    root: Path,
    *,
    timestamp_column: str | None = None,
    target_column: str | None = None,
    feature_columns: list[str] | None = None,
    schema_verified: bool = False,
    documented_units_verified: bool = False,
    power_cap_limit: float | None = None,
    cooling_activation_threshold: float | None = None,
) -> PowerCastConfig:
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    rep_dir = root / "reports"
    mod_dir = root / "models"
    cfg_path = root / "config" / "powercast.config.json"
    for d in (raw_dir, proc_dir, rep_dir, mod_dir, cfg_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    return PowerCastConfig(
        project_name="PowerCast-Test",
        config_path=cfg_path,
        paths=PathsConfig(
            raw_data_dir=raw_dir,
            processed_data_dir=proc_dir,
            reports_dir=rep_dir,
            models_dir=mod_dir,
        ),
        dataset=DatasetConfig(
            expected_file_count=16,
            timestamp_column=timestamp_column,
            target_column=target_column,
            feature_columns=feature_columns or [],
            schema_verified=schema_verified,
        ),
        split=SplitConfig(
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            sequence_length=4,
            forecast_horizon=1,
            stride=1,
        ),
        training=TrainingConfig(random_seed=42),
        thresholds=ThresholdsConfig(
            documented_units_verified=documented_units_verified,
            power_cap_limit=power_cap_limit,
            cooling_activation_threshold=cooling_activation_threshold,
            power_only_proxy_mode=True,
        ),
    )


class TestPowerCastCore(unittest.TestCase):
    def test_missing_raw_csvs_reported_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(Path(tmp))
            report = inspect_raw_dataset(cfg, write_reports=True)
            self.assertEqual(report["status"], "missing_raw_files")
            self.assertEqual(report["discovered_file_count"], 0)
            self.assertFalse(report["readiness"]["ready_for_pipeline"])
            self.assertTrue((cfg.paths.reports_dir / "data_quality_report.json").exists())

    def test_inspection_and_unverified_pipeline_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(Path(tmp))
            csv_file = cfg.paths.raw_data_dir / "node_01.csv"
            with csv_file.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["ts", "power", "temp"])
                for i in range(40):
                    # Duplicate timestamp at i == 5, missing power at i == 10
                    ts = f"2025-01-01 00:{(5 if i == 6 else i):02d}:00"
                    pwr = "" if i == 10 else f"{100.0 + i * 0.5:.2f}"
                    writer.writerow([ts, pwr, f"{22.0 + i * 0.1:.2f}"])

            report = inspect_raw_dataset(cfg, write_reports=True)
            self.assertEqual(report["status"], "inspected")
            self.assertEqual(report["discovered_file_count"], 1)
            f_rep = report["files"][0]
            self.assertIn("ts", f_rep["candidate_timestamp_columns"])
            self.assertIn("power", f_rep["candidate_numeric_columns"])
            self.assertEqual(f_rep["timestamp_audit"]["duplicate_timestamp_count"], 1)

            # Pipeline must refuse while schema_verified is False
            with self.assertRaises(PipelineConfigurationError):
                run_data_pipeline(cfg)

    def test_chronological_split_and_train_only_scaling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(
                Path(tmp),
                timestamp_column="ts",
                target_column="power",
                feature_columns=["power", "load"],
                schema_verified=True,
            )
            csv_file = cfg.paths.raw_data_dir / "site_a.csv"
            with csv_file.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["ts", "power", "load"])
                for i in range(60):
                    writer.writerow([f"2025-02-01 {i // 60:02d}:{i % 60:02d}:00", 10.0 + i, 0.5 + i * 0.01])

            manifest = run_data_pipeline(cfg)
            self.assertEqual(manifest["status"], "prepared")
            self.assertLess(manifest["splits"]["train"]["end"], manifest["splits"]["val"]["start"])
            self.assertLess(manifest["splits"]["val"]["end"], manifest["splits"]["test"]["start"])

            scaler = json.loads((cfg.paths.processed_data_dir / "scaler_params.json").read_text(encoding="utf-8"))
            self.assertEqual(scaler["fitted_on"], "train_only")
            # Train rows are 10..51 (mean 30.5), whereas full range 10..69 would have mean 39.5
            self.assertLess(scaler["stats"]["power"]["mean"], 35.0)

    def test_persistence_metrics_and_cooling_proxy_labels(self) -> None:
        model = PersistenceForecaster(target_index=0, forecast_horizon=1)
        preds = model.predict_batch([[[10.0, 1.0], [12.5, 1.2]], [[14.0, 1.1], [15.0, 1.3]]])
        self.assertEqual(preds, [[12.5], [15.0]])

        metrics = compute_regression_metrics([12.0, 16.0], [12.5, 15.0])
        self.assertAlmostEqual(float(metrics["mae"]), 0.75, places=6)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(Path(tmp))
            unconfigured = evaluate_power_cap_and_cooling_proxy(cfg)
            self.assertEqual(unconfigured["status"], "unconfigured")

            # Supply predictions + documented thresholds and verify explicit proxy labeling
            pred_csv = cfg.paths.reports_dir / "test_predictions.csv"
            pred_csv.write_text(
                "timestamp,actual,persistence\n"
                "2025-01-01T00:00:00,100.0,105.0\n"
                "2025-01-01T00:01:00,125.0,130.0\n",
                encoding="utf-8",
            )
            sim = evaluate_power_cap_and_cooling_proxy(
                cfg,
                power_cap_override=120.0,
                cooling_threshold_override=102.0,
                model_name="persistence",
            )
            self.assertEqual(sim["status"], "simulated")
            self.assertTrue(sim["is_power_only_proxy"])
            self.assertIn("POWER-ONLY PROXY", sim["simulation_label"])
            self.assertEqual(sim["predicted_cap_breaches"], 1)
            self.assertEqual(sim["predicted_cooling_proxy_events"], 2)

    def test_sampled_fast_inspection_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(Path(tmp))
            csv_file = cfg.paths.raw_data_dir / "large_sim.csv"
            with csv_file.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["timestamp", "power_kw"])
                for i in range(100):
                    writer.writerow([f"2025-03-01 {i // 60:02d}:{i % 60:02d}:00", f"{50.0 + i * 0.1:.2f}"])

            report = inspect_raw_dataset(cfg, write_reports=False, max_rows=25, skip_hash=True)
            self.assertEqual(report["status"], "inspected")
            self.assertEqual(report["total_rows"], 25)
            f_rep = report["files"][0]
            self.assertTrue(f_rep["truncated_at_max_rows"])
            self.assertIsNone(f_rep["sha256"])
            self.assertEqual(f_rep["timestamp_audit"]["parsed_count"], 25)

    def test_multi_file_overlapping_timestamps_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_temp_config(
                Path(tmp),
                timestamp_column="timestamp",
                target_column="power",
                feature_columns=["power"],
                schema_verified=True,
            )
            for fname, offset in (("2.csv", 100.0), ("3.csv", 200.0)):
                p = cfg.paths.raw_data_dir / fname
                with p.open("w", encoding="utf-8", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(["timestamp", "power"])
                    for i in range(40):
                        writer.writerow([f"2025-01-01 {i // 4:02d}:{(i % 4) * 15:02d}:00", f"{offset + i:.2f}"])

            manifest = run_data_pipeline(cfg, skip_hash=True)
            self.assertEqual(manifest["audit"]["raw_files_processed"], 2)
            self.assertEqual(manifest["audit"]["duplicate_timestamps_dropped"], 0)
            self.assertEqual(manifest["audit"]["total_clean_rows"], 80)


if __name__ == "__main__":
    unittest.main()
