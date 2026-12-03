"""Pytest tests for PyTorch model architectures and FastAPI endpoints."""

from __future__ import annotations

import pytest


def test_pytorch_model_forward_shapes() -> None:
    torch = pytest.importorskip("torch")
    from backend.src.powercast.models.gru import GRUForecaster
    from backend.src.powercast.models.hybrid import HybridGRUTransformerForecaster
    from backend.src.powercast.models.transformer import TransformerForecaster

    batch_size, seq_len, input_dim, horizon = 4, 24, 5, 1
    x = torch.randn(batch_size, seq_len, input_dim)

    gru = GRUForecaster(input_dim=input_dim, hidden_size=32, num_layers=2, forecast_horizon=horizon)
    trf = TransformerForecaster(input_dim=input_dim, d_model=32, nhead=4, num_layers=2, forecast_horizon=horizon)
    hyb = HybridGRUTransformerForecaster(
        input_dim=input_dim,
        gru_hidden_size=32,
        gru_layers=1,
        d_model=32,
        nhead=4,
        transformer_layers=2,
        forecast_horizon=horizon,
    )

    assert gru(x).shape == (batch_size, horizon)
    assert trf(x).shape == (batch_size, horizon)
    assert hyb(x).shape == (batch_size, horizon)


def test_fastapi_health_and_empty_evaluation() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from backend.app.main import app

    client = TestClient(app)
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    eval_res = client.get("/api/evaluation")
    assert eval_res.status_code == 200
    assert eval_res.json()["status"] in ("not_evaluated", "evaluated")
