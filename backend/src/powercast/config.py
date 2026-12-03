"""Configuration loader and path resolution for PowerCast."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _load_dotenv_if_present() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_project_path(raw_path: str | Path, base_dir: Path = PROJECT_ROOT) -> Path:
    """Resolve relative paths against PROJECT_ROOT without hardcoding machine paths."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


@dataclass
class PathsConfig:
    raw_data_dir: Path
    processed_data_dir: Path
    reports_dir: Path
    models_dir: Path


@dataclass
class DatasetConfig:
    expected_file_count: int = 16
    file_glob: str = "*.csv"
    timestamp_column: str | None = None
    target_column: str | None = None
    feature_columns: list[str] = field(default_factory=list)
    group_column: str | None = None
    expected_sampling_seconds: float | None = None
    target_unit: str | None = None
    timezone: str | None = None
    missing_value_strategy: str = "ffill_then_drop_remaining"
    max_gap_fill_steps: int = 3
    schema_verified: bool = False


@dataclass
class SplitConfig:
    strategy: str = "chronological"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    sequence_length: int = 24
    forecast_horizon: int = 1
    stride: int = 1


@dataclass
class TrainingConfig:
    random_seed: int = 42
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    early_stopping_patience: int = 5
    device: str = "auto"
    models: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class ThresholdsConfig:
    documented_units_verified: bool = False
    power_cap_limit: float | None = None
    power_cap_unit: str | None = None
    cooling_activation_threshold: float | None = None
    cooling_critical_threshold: float | None = None
    thermal_column: str | None = None
    thermal_unit: str | None = None
    power_only_proxy_mode: bool = True
    notes: str = ""


@dataclass
class PowerCastConfig:
    project_name: str
    config_path: Path
    paths: PathsConfig
    dataset: DatasetConfig
    split: SplitConfig
    training: TrainingConfig
    thresholds: ThresholdsConfig
    raw_dict: dict[str, Any] = field(default_factory=dict)


def load_config(config_path: str | Path | None = None) -> PowerCastConfig:
    """Load config/powercast.config.json with environment variable overrides."""
    _load_dotenv_if_present()
    env_cfg = os.environ.get("POWERCAST_CONFIG_PATH")
    resolved_cfg = resolve_project_path(config_path or env_cfg or "config/powercast.config.json")

    if not resolved_cfg.exists():
        raise FileNotFoundError(
            f"Configuration file not found at '{resolved_cfg}'. "
            "Ensure config/powercast.config.json exists or set POWERCAST_CONFIG_PATH."
        )

    data = json.loads(resolved_cfg.read_text(encoding="utf-8"))
    raw_paths = data.get("paths", {})

    raw_data_dir = resolve_project_path(
        os.environ.get("POWERCAST_RAW_DATA_DIR") or raw_paths.get("raw_data_dir", "data/raw")
    )
    processed_data_dir = resolve_project_path(
        os.environ.get("POWERCAST_PROCESSED_DATA_DIR")
        or raw_paths.get("processed_data_dir", "data/processed")
    )
    reports_dir = resolve_project_path(
        os.environ.get("POWERCAST_REPORTS_DIR") or raw_paths.get("reports_dir", "reports")
    )
    models_dir = resolve_project_path(
        os.environ.get("POWERCAST_MODELS_DIR") or raw_paths.get("models_dir", "models")
    )

    ds = data.get("dataset", {})
    sp = data.get("split", {})
    tr = data.get("training", {})
    th = data.get("thresholds", {})

    return PowerCastConfig(
        project_name=data.get("project_name", "PowerCast"),
        config_path=resolved_cfg,
        paths=PathsConfig(
            raw_data_dir=raw_data_dir,
            processed_data_dir=processed_data_dir,
            reports_dir=reports_dir,
            models_dir=models_dir,
        ),
        dataset=DatasetConfig(
            expected_file_count=int(ds.get("expected_file_count", 16)),
            file_glob=str(ds.get("file_glob", "*.csv")),
            timestamp_column=ds.get("timestamp_column"),
            target_column=ds.get("target_column"),
            feature_columns=list(ds.get("feature_columns") or []),
            group_column=ds.get("group_column"),
            expected_sampling_seconds=ds.get("expected_sampling_seconds"),
            target_unit=ds.get("target_unit"),
            timezone=ds.get("timezone"),
            missing_value_strategy=str(ds.get("missing_value_strategy", "ffill_then_drop_remaining")),
            max_gap_fill_steps=int(ds.get("max_gap_fill_steps", 3)),
            schema_verified=bool(ds.get("schema_verified", False)),
        ),
        split=SplitConfig(
            strategy=str(sp.get("strategy", "chronological")),
            train_ratio=float(sp.get("train_ratio", 0.70)),
            val_ratio=float(sp.get("val_ratio", 0.15)),
            test_ratio=float(sp.get("test_ratio", 0.15)),
            sequence_length=int(sp.get("sequence_length", 24)),
            forecast_horizon=int(sp.get("forecast_horizon", 1)),
            stride=int(sp.get("stride", 1)),
        ),
        training=TrainingConfig(
            random_seed=int(tr.get("random_seed", 42)),
            batch_size=int(tr.get("batch_size", 32)),
            epochs=int(tr.get("epochs", 20)),
            learning_rate=float(tr.get("learning_rate", 0.001)),
            weight_decay=float(tr.get("weight_decay", 0.0001)),
            early_stopping_patience=int(tr.get("early_stopping_patience", 5)),
            device=str(tr.get("device", "auto")),
            models=dict(tr.get("models", {})),
        ),
        thresholds=ThresholdsConfig(
            documented_units_verified=bool(th.get("documented_units_verified", False)),
            power_cap_limit=th.get("power_cap_limit"),
            power_cap_unit=th.get("power_cap_unit"),
            cooling_activation_threshold=th.get("cooling_activation_threshold"),
            cooling_critical_threshold=th.get("cooling_critical_threshold"),
            thermal_column=th.get("thermal_column"),
            thermal_unit=th.get("thermal_unit"),
            power_only_proxy_mode=bool(th.get("power_only_proxy_mode", True)),
            notes=str(th.get("notes", "")),
        ),
        raw_dict=data,
    )
