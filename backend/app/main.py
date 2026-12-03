"""FastAPI backend server for PowerCast local VS Code execution."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.src.powercast.config import PROJECT_ROOT, load_config
from backend.src.powercast.cooling import evaluate_power_cap_and_cooling_proxy
from backend.src.powercast.inspection import discover_csv_files, inspect_raw_dataset
from backend.src.powercast.pipeline import PipelineConfigurationError, run_data_pipeline
from backend.src.powercast.trainer import (
    SUPPORTED_MODELS,
    TrainingPreconditionError,
    evaluate_models,
    train_models,
)

app = FastAPI(title="PowerCast Backend API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["Content-Type"],
)


class DatasetUpdatePayload(BaseModel):
    timestamp_column: str | None = None
    target_column: str | None = None
    feature_columns: list[str] = Field(default_factory=list)
    group_column: str | None = None
    expected_sampling_seconds: float | None = None
    target_unit: str | None = None
    schema_verified: bool = False


class ThresholdsUpdatePayload(BaseModel):
    documented_units_verified: bool = False
    power_cap_limit: float | None = None
    power_cap_unit: str | None = None
    cooling_activation_threshold: float | None = None
    cooling_critical_threshold: float | None = None
    thermal_column: str | None = None
    thermal_unit: str | None = None
    power_only_proxy_mode: bool = True


class ConfigUpdateRequest(BaseModel):
    dataset: DatasetUpdatePayload | None = None
    thresholds: ThresholdsUpdatePayload | None = None


class TrainRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["all"])


class CoolingSimRequest(BaseModel):
    power_cap_override: float | None = None
    cooling_threshold_override: float | None = None
    model_name: str | None = None


def _read_json_if_exists(path: Any) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


@app.get("/api/health")
def health() -> dict[str, Any]:
    cfg = load_config()
    csvs = discover_csv_files(cfg.paths.raw_data_dir)
    return {
        "status": "ok",
        "backend": "fastapi",
        "raw_files_discovered": len(csvs),
        "expected_file_count": cfg.dataset.expected_file_count,
        "processed_ready": (cfg.paths.processed_data_dir / "split_manifest.json").exists(),
        "evaluation_ready": (cfg.paths.reports_dir / "evaluation_metrics.json").exists(),
    }


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    cfg = load_config()
    return cfg.raw_dict


@app.put("/api/config")
def update_config(payload: ConfigUpdateRequest) -> dict[str, Any]:
    cfg = load_config()
    updated = dict(cfg.raw_dict)
    if payload.dataset is not None:
        ds = dict(updated.get("dataset", {}))
        ds.update(payload.dataset.model_dump())
        updated["dataset"] = ds
    if payload.thresholds is not None:
        th = dict(updated.get("thresholds", {}))
        th.update(payload.thresholds.model_dump())
        updated["thresholds"] = th
    cfg.config_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    return updated


@app.get("/api/dataset/status")
def dataset_status() -> dict[str, Any]:
    cfg = load_config()
    csv_files = discover_csv_files(cfg.paths.raw_data_dir)
    report = _read_json_if_exists(cfg.paths.reports_dir / "data_quality_report.json")
    manifest = _read_json_if_exists(cfg.paths.processed_data_dir / "split_manifest.json")
    try:
        raw_rel = str(cfg.paths.raw_data_dir.relative_to(PROJECT_ROOT))
    except ValueError:
        raw_rel = str(cfg.paths.raw_data_dir)
    return {
        "raw_data_dir": raw_rel,
        "expected_file_count": cfg.dataset.expected_file_count,
        "discovered_files": [p.name for p in csv_files],
        "discovered_file_count": len(csv_files),
        "inspection_report": report,
        "split_manifest": manifest,
    }


@app.post("/api/dataset/inspect")
def run_inspection() -> dict[str, Any]:
    cfg = load_config()
    return inspect_raw_dataset(cfg, write_reports=True)


@app.post("/api/dataset/prepare")
def run_prepare() -> dict[str, Any]:
    cfg = load_config()
    try:
        return run_data_pipeline(cfg)
    except PipelineConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/status")
def models_status() -> dict[str, Any]:
    cfg = load_config()
    summary = _read_json_if_exists(cfg.paths.models_dir / "training_summary.json")
    artifacts: dict[str, Any] = {}
    for name in SUPPORTED_MODELS:
        art = _read_json_if_exists(cfg.paths.models_dir / name / "artifact.json")
        if art is not None:
            artifacts[name] = art
    return {
        "supported_models": list(SUPPORTED_MODELS),
        "trained_artifacts": artifacts,
        "training_summary": summary,
    }


@app.post("/api/models/train")
def trigger_training(req: TrainRequest) -> dict[str, Any]:
    cfg = load_config()
    try:
        return train_models(model_names=req.models, config=cfg)
    except (TrainingPreconditionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:
    cfg = load_config()
    eval_report = _read_json_if_exists(cfg.paths.reports_dir / "evaluation_metrics.json")
    if eval_report is None:
        return {
            "status": "not_evaluated",
            "message": "No evaluation metrics found yet. Inspect CSVs, prepare splits, train models, and run evaluation.",
            "models": [],
            "preview_series": [],
        }
    return eval_report


@app.post("/api/evaluation/run")
def run_eval() -> dict[str, Any]:
    cfg = load_config()
    try:
        return evaluate_models(cfg)
    except TrainingPreconditionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/cooling/simulate")
def simulate_cooling(req: CoolingSimRequest) -> dict[str, Any]:
    cfg = load_config()
    return evaluate_power_cap_and_cooling_proxy(
        config=cfg,
        power_cap_override=req.power_cap_override,
        cooling_threshold_override=req.cooling_threshold_override,
        model_name=req.model_name,
    )
