"""Configurable cooling and power-cap proxy analysis module."""

from __future__ import annotations

import csv
from typing import Any

from .config import PowerCastConfig, load_config


def evaluate_power_cap_and_cooling_proxy(
    config: PowerCastConfig | None = None,
    power_cap_override: float | None = None,
    cooling_threshold_override: float | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """
    Evaluate predicted/actual power trajectories against configurable caps/thresholds.
    If documented thresholds are unset or prediction files do not exist, returns an explicit
    unconfigured/unavailable status rather than inventing thresholds or sample trajectories.
    """
    cfg = config or load_config()
    th = cfg.thresholds

    power_cap = power_cap_override if power_cap_override is not None else th.power_cap_limit
    cooling_thr = (
        cooling_threshold_override
        if cooling_threshold_override is not None
        else th.cooling_activation_threshold
    )

    missing_reqs: list[str] = []
    if not th.documented_units_verified and power_cap_override is None and cooling_threshold_override is None:
        missing_reqs.append("thresholds.documented_units_verified is false in config/powercast.config.json.")
    if power_cap is None:
        missing_reqs.append("power_cap_limit is unset (supply documented limit in config or UI override).")
    if cooling_thr is None:
        missing_reqs.append("cooling_activation_threshold is unset (supply documented threshold in config or UI override).")

    pred_csv = cfg.paths.reports_dir / "test_predictions.csv"
    if not pred_csv.exists():
        missing_reqs.append("reports/test_predictions.csv is not available (run training and evaluation first).")

    if missing_reqs:
        return {
            "status": "unconfigured",
            "simulation_label": (
                "Power-only proxy simulation (no measured thermal column active)"
                if th.power_only_proxy_mode or not th.thermal_column
                else "Coupled thermal-power simulation"
            ),
            "documented_units_verified": th.documented_units_verified,
            "target_unit": cfg.dataset.target_unit,
            "power_cap_limit": power_cap,
            "cooling_activation_threshold": cooling_thr,
            "blocking_reasons": missing_reqs,
        }

    assert power_cap is not None and cooling_thr is not None

    with pred_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        available_models = [c for c in fieldnames if c not in ("timestamp", "actual")]
        chosen_model = model_name if model_name in available_models else (
            available_models[-1] if available_models else None
        )
        if not chosen_model:
            return {
                "status": "unconfigured",
                "simulation_label": "Power-only proxy simulation",
                "blocking_reasons": ["No model prediction columns found in reports/test_predictions.csv."],
            }

        timestamps: list[str] = []
        actual_vals: list[float] = []
        pred_vals: list[float] = []
        for row in reader:
            timestamps.append(row["timestamp"])
            actual_vals.append(float(row["actual"]))
            pred_vals.append(float(row[chosen_model]))

    actual_cap_breaches = sum(1 for v in actual_vals if v > power_cap)
    pred_cap_breaches = sum(1 for v in pred_vals if v > power_cap)
    true_positives = sum(1 for a, p in zip(actual_vals, pred_vals) if a > power_cap and p > power_cap)
    cooling_triggers_pred = sum(1 for p in pred_vals if p >= cooling_thr)
    cooling_triggers_actual = sum(1 for a in actual_vals if a >= cooling_thr)

    return {
        "status": "simulated",
        "simulation_label": (
            "SIMULATION / POWER-ONLY PROXY — inferred from predicted power without direct thermal sensor verification"
            if th.power_only_proxy_mode or not th.thermal_column
            else "SIMULATION — evaluated using configured thermal & power-cap thresholds"
        ),
        "is_power_only_proxy": bool(th.power_only_proxy_mode or not th.thermal_column),
        "model_evaluated": chosen_model,
        "available_models": available_models,
        "target_unit": cfg.dataset.target_unit or "unverified_unit",
        "power_cap_limit": power_cap,
        "cooling_activation_threshold": cooling_thr,
        "total_steps": len(timestamps),
        "actual_cap_breaches": actual_cap_breaches,
        "predicted_cap_breaches": pred_cap_breaches,
        "cap_breach_detection_hits": true_positives,
        "actual_cooling_proxy_events": cooling_triggers_actual,
        "predicted_cooling_proxy_events": cooling_triggers_pred,
        "preview_series": [
            {
                "timestamp": ts,
                "actual": round(a, 4),
                "predicted": round(p, 4),
                "exceeds_cap": p > power_cap,
                "cooling_proxy_active": p >= cooling_thr,
            }
            for ts, a, p in zip(timestamps[:240], actual_vals[:240], pred_vals[:240])
        ],
    }
