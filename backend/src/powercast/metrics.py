"""Pure-math and numpy-compatible evaluation metrics for PowerCast."""

from __future__ import annotations

import math
from typing import Sequence


def compute_regression_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, MAPE, sMAPE, and R^2 on identical chronological test sequences."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    abs_errors: list[float] = []
    sq_errors: list[float] = []
    ape_vals: list[float] = []
    smape_vals: list[float] = []

    mean_true = sum(y_true) / n
    ss_tot = 0.0
    ss_res = 0.0

    for actual, pred in zip(y_true, y_pred):
        err = pred - actual
        abs_err = abs(err)
        abs_errors.append(abs_err)
        sq_errors.append(err * err)
        ss_res += err * err
        ss_tot += (actual - mean_true) ** 2

        if abs(actual) > 1e-8:
            ape_vals.append((abs_err / abs(actual)) * 100.0)
        denom = abs(actual) + abs(pred)
        if denom > 1e-8:
            smape_vals.append((2.0 * abs_err / denom) * 100.0)

    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(sq_errors) / n)
    mape = (sum(ape_vals) / len(ape_vals)) if ape_vals else None
    smape = (sum(smape_vals) / len(smape_vals)) if smape_vals else None
    r2 = (1.0 - (ss_res / ss_tot)) if ss_tot > 1e-12 else None

    return {
        "sample_count": n,
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "mape_pct": round(mape, 4) if mape is not None else None,
        "smape_pct": round(smape, 4) if smape is not None else None,
        "r2": round(r2, 6) if r2 is not None else None,
    }
