"""Persistence baseline forecaster (no-training chronological benchmark)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class PersistenceForecaster:
    """Predicts future horizon steps using the last observed target value."""

    target_index: int = 0
    forecast_horizon: int = 1

    def predict_sequence(self, window: Sequence[Sequence[float]]) -> list[float]:
        if not window:
            raise ValueError("Input sequence window must not be empty.")
        last_val = float(window[-1][self.target_index])
        return [last_val for _ in range(self.forecast_horizon)]

    def predict_batch(self, windows: Sequence[Sequence[Sequence[float]]]) -> list[list[float]]:
        return [self.predict_sequence(w) for w in windows]
