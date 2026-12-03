"""Reproducible, memory-efficient training and chronological test-set evaluation for PowerCast."""

from __future__ import annotations

import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import PowerCastConfig, load_config
from .metrics import compute_regression_metrics

SUPPORTED_MODELS = ("persistence", "gru", "transformer", "hybrid_gru_transformer")


class TrainingPreconditionError(RuntimeError):
    """Raised when processed splits or verified config are missing before training."""


def _require_processed_splits(cfg: PowerCastConfig) -> dict[str, Path]:
    if not cfg.dataset.schema_verified or not cfg.dataset.target_column or not cfg.dataset.feature_columns:
        raise TrainingPreconditionError(
            "Dataset schema, target_column, and feature_columns must be verified in config/powercast.config.json "
            "before training can start."
        )

    proc = cfg.paths.processed_data_dir
    required = {
        "train": proc / "train.csv",
        "val": proc / "val.csv",
        "test": proc / "test.csv",
        "scaler": proc / "scaler_params.json",
        "manifest": proc / "split_manifest.json",
    }
    missing = [str(p.name) for p in required.values() if not p.exists()]
    if missing:
        raise TrainingPreconditionError(
            f"Missing prepared dataset files in '{proc}': {missing}. "
            "Run `python -m backend.scripts.prepare_data` after inspecting your raw CSVs."
        )
    return required


def _load_split_flat(
    csv_path: Path,
    feature_columns: list[str],
    target_column: str,
    stats: dict[str, dict[str, float]],
    seq_len: int,
    horizon: int,
    stride: int,
) -> dict[str, Any]:
    """
    Stream a processed split CSV once into flat scaled arrays plus valid window start indices.
    Window start indices strictly respect `series_group` boundaries so windows never cross nodes/files.
    Memory footprint is O(rows * features) float32 (~50 MB per 700k rows) instead of O(rows * seq_len * features).
    """
    means = [stats[col]["mean"] for col in feature_columns]
    stds = [stats[col]["std"] for col in feature_columns]
    t_mean = stats[target_column]["mean"]
    t_std = stats[target_column]["std"]

    timestamps: list[str] = []
    scaled_rows: list[list[float]] = []
    scaled_targets: list[float] = []
    raw_targets: list[float] = []
    group_spans: list[tuple[int, int]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise TrainingPreconditionError(f"Split file '{csv_path}' is empty.")

        ts_idx = header.index("timestamp")
        grp_idx = header.index("series_group") if "series_group" in header else None
        feat_indices = [header.index(col) for col in feature_columns]
        targ_idx = header.index(target_column)

        current_grp: str | None = None
        span_start = 0
        row_i = 0

        for row in reader:
            if not row:
                continue
            grp = row[grp_idx] if grp_idx is not None else "__global__"
            if current_grp is None:
                current_grp = grp
                span_start = 0
            elif grp != current_grp:
                group_spans.append((span_start, row_i))
                current_grp = grp
                span_start = row_i

            timestamps.append(row[ts_idx])
            scaled_rows.append(
                [(float(row[c_i]) - means[j]) / stds[j] for j, c_i in enumerate(feat_indices)]
            )
            raw_t = float(row[targ_idx])
            raw_targets.append(raw_t)
            scaled_targets.append((raw_t - t_mean) / t_std)
            row_i += 1

        if current_grp is not None:
            group_spans.append((span_start, row_i))

    valid_starts: list[int] = []
    step = max(1, stride)
    for g_start, g_end in group_spans:
        limit = g_end - seq_len - horizon + 1
        for start in range(g_start, max(g_start, limit), step):
            valid_starts.append(start)

    return {
        "row_count": len(timestamps),
        "group_count": len(group_spans),
        "timestamps": timestamps,
        "scaled_rows": scaled_rows,
        "scaled_targets": scaled_targets,
        "raw_targets": raw_targets,
        "valid_starts": valid_starts,
    }


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def train_models(
    model_names: list[str] | None = None,
    config: PowerCastConfig | None = None,
    *,
    batch_size_override: int | None = None,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train requested PowerCast models with deterministic seeds and zero-copy window indexing."""
    cfg = config or load_config()
    files = _require_processed_splits(cfg)
    scaler_data = json.loads(files["scaler"].read_text(encoding="utf-8"))
    feature_cols: list[str] = scaler_data["feature_columns"]
    target_col: str = scaler_data["target_column"]
    stats: dict[str, dict[str, float]] = scaler_data["stats"]

    if not model_names or "all" in model_names:
        requested = [
            name
            for name in SUPPORTED_MODELS
            if cfg.training.models.get(name, {}).get("enabled", True)
        ]
    else:
        invalid = [m for m in model_names if m not in SUPPORTED_MODELS]
        if invalid:
            raise ValueError(f"Unsupported model(s): {invalid}. Choose from {SUPPORTED_MODELS}.")
        requested = model_names

    _set_deterministic_seed(cfg.training.random_seed)

    seq_len = cfg.split.sequence_length
    horizon = cfg.split.forecast_horizon
    stride = cfg.split.stride
    batch_size = batch_size_override or cfg.training.batch_size
    epochs = epochs_override or cfg.training.epochs

    print("[train] Loading train.csv and val.csv...", flush=True)
    t_load = time.perf_counter()
    tr_data = _load_split_flat(files["train"], feature_cols, target_col, stats, seq_len, horizon, stride)
    va_data = _load_split_flat(files["val"], feature_cols, target_col, stats, seq_len, horizon, stride)
    print(
        f"[train] Loaded {tr_data['row_count']} train rows ({len(tr_data['valid_starts'])} windows) "
        f"and {va_data['row_count']} val rows ({len(va_data['valid_starts'])} windows) "
        f"across {tr_data['group_count']} series in {time.perf_counter() - t_load:.2f}s",
        flush=True,
    )

    if not tr_data["valid_starts"] or not va_data["valid_starts"]:
        raise TrainingPreconditionError(
            "Insufficient windowed sequences in train or val split for the configured sequence_length/forecast_horizon."
        )

    models_dir = cfg.paths.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    target_idx = feature_cols.index(target_col)
    training_summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": cfg.training.random_seed,
        "target_column": target_col,
        "feature_columns": feature_cols,
        "sequence_length": seq_len,
        "forecast_horizon": horizon,
        "batch_size": batch_size,
        "trained_models": {},
    }

    if "persistence" in requested:
        print("[persistence] Saving baseline artifact...", flush=True)
        p_dir = models_dir / "persistence"
        p_dir.mkdir(parents=True, exist_ok=True)
        p_meta = {
            "model_name": "persistence",
            "target_column": target_col,
            "target_index": target_idx,
            "forecast_horizon": horizon,
            "parameter_count": 0,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (p_dir / "artifact.json").write_text(json.dumps(p_meta, indent=2), encoding="utf-8")
        training_summary["trained_models"]["persistence"] = p_meta

    neural_requested = [m for m in requested if m != "persistence"]
    if neural_requested:
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise TrainingPreconditionError(
                "PyTorch (`torch`) is required to train neural models (GRU, Transformer, Hybrid). "
                "Install Python dependencies via `pip install -r requirements.txt`."
            ) from exc

        from .models.gru import GRUForecaster
        from .models.hybrid import HybridGRUTransformerForecaster
        from .models.transformer import TransformerForecaster

        if cfg.training.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(cfg.training.device)

        x_tr_flat = torch.tensor(tr_data["scaled_rows"], dtype=torch.float32)
        y_tr_flat = torch.tensor(tr_data["scaled_targets"], dtype=torch.float32)
        tr_starts = torch.tensor(tr_data["valid_starts"], dtype=torch.long)

        x_va_flat = torch.tensor(va_data["scaled_rows"], dtype=torch.float32)
        y_va_flat = torch.tensor(va_data["scaled_targets"], dtype=torch.float32)
        va_starts = torch.tensor(va_data["valid_starts"], dtype=torch.long)

        # Free Python lists immediately after tensor conversion
        tr_data.clear()
        va_data.clear()

        x_offsets = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        y_offsets = torch.arange(horizon, dtype=torch.long).unsqueeze(0)

        input_dim = len(feature_cols)
        n_tr = tr_starts.size(0)
        n_va = va_starts.size(0)
        total_tr_batches = max(1, (n_tr + batch_size - 1) // batch_size)
        val_batch_size = max(batch_size, 512)

        for model_name in neural_requested:
            _set_deterministic_seed(cfg.training.random_seed)
            m_cfg = cfg.training.models.get(model_name, {})

            if model_name == "gru":
                model: nn.Module = GRUForecaster(
                    input_dim=input_dim,
                    hidden_size=int(m_cfg.get("hidden_size", 64)),
                    num_layers=int(m_cfg.get("num_layers", 2)),
                    dropout=float(m_cfg.get("dropout", 0.1)),
                    forecast_horizon=horizon,
                )
            elif model_name == "transformer":
                model = TransformerForecaster(
                    input_dim=input_dim,
                    d_model=int(m_cfg.get("d_model", 64)),
                    nhead=int(m_cfg.get("nhead", 4)),
                    num_layers=int(m_cfg.get("num_layers", 2)),
                    dim_feedforward=int(m_cfg.get("dim_feedforward", 128)),
                    dropout=float(m_cfg.get("dropout", 0.1)),
                    forecast_horizon=horizon,
                )
            elif model_name == "hybrid_gru_transformer":
                model = HybridGRUTransformerForecaster(
                    input_dim=input_dim,
                    gru_hidden_size=int(m_cfg.get("gru_hidden_size", 64)),
                    gru_layers=int(m_cfg.get("gru_layers", 1)),
                    d_model=int(m_cfg.get("d_model", 64)),
                    nhead=int(m_cfg.get("nhead", 4)),
                    transformer_layers=int(m_cfg.get("transformer_layers", 2)),
                    dim_feedforward=int(m_cfg.get("dim_feedforward", 128)),
                    dropout=float(m_cfg.get("dropout", 0.1)),
                    forecast_horizon=horizon,
                )
            else:
                raise ValueError(f"Unknown neural model: {model_name}")

            model = model.to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=cfg.training.learning_rate,
                weight_decay=cfg.training.weight_decay,
            )
            criterion = nn.MSELoss()

            print(
                f"[{model_name}] Training on {device} | windows={n_tr} | batch_size={batch_size} | "
                f"batches/epoch={total_tr_batches} | max_epochs={epochs}",
                flush=True,
            )

            best_val_loss = float("inf")
            best_state: dict[str, Any] | None = None
            patience_left = cfg.training.early_stopping_patience
            history: list[dict[str, float]] = []
            start_t = time.perf_counter()

            for epoch in range(1, epochs + 1):
                ep_start = time.perf_counter()
                model.train()
                perm = tr_starts[torch.randperm(n_tr)]
                train_loss_sum = 0.0
                train_count = 0

                for b_idx, pos in enumerate(range(0, n_tr, batch_size), start=1):
                    b_starts = perm[pos : pos + batch_size]
                    bx = x_tr_flat[b_starts.unsqueeze(1) + x_offsets].to(device)
                    by = y_tr_flat[(b_starts + seq_len).unsqueeze(1) + y_offsets].to(device)

                    optimizer.zero_grad()
                    preds = model(bx)
                    loss = criterion(preds, by)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    bs = bx.size(0)
                    train_loss_sum += float(loss.item()) * bs
                    train_count += bs

                    if epoch == 1 and total_tr_batches >= 20 and b_idx % max(1, total_tr_batches // 4) == 0:
                        print(
                            f"  [{model_name}] Epoch 1 batch {b_idx}/{total_tr_batches} "
                            f"({time.perf_counter() - ep_start:.1f}s)",
                            flush=True,
                        )

                model.eval()
                val_loss_sum = 0.0
                val_count = 0
                with torch.no_grad():
                    for pos in range(0, n_va, val_batch_size):
                        b_starts = va_starts[pos : pos + val_batch_size]
                        bx = x_va_flat[b_starts.unsqueeze(1) + x_offsets].to(device)
                        by = y_va_flat[(b_starts + seq_len).unsqueeze(1) + y_offsets].to(device)
                        preds = model(bx)
                        loss = criterion(preds, by)
                        val_loss_sum += float(loss.item()) * bx.size(0)
                        val_count += bx.size(0)

                tr_loss = train_loss_sum / max(1, train_count)
                va_loss = val_loss_sum / max(1, val_count)
                ep_elapsed = time.perf_counter() - ep_start
                history.append({"epoch": epoch, "train_mse": round(tr_loss, 6), "val_mse": round(va_loss, 6)})
                print(
                    f"  [{model_name}] Epoch {epoch}/{epochs} — train_mse={tr_loss:.6f} | "
                    f"val_mse={va_loss:.6f} ({ep_elapsed:.1f}s)",
                    flush=True,
                )

                if va_loss < best_val_loss:
                    best_val_loss = va_loss
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    patience_left = cfg.training.early_stopping_patience
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        print(f"  [{model_name}] Early stopping triggered at epoch {epoch}.", flush=True)
                        break

            elapsed_s = round(time.perf_counter() - start_t, 3)
            param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

            m_dir = models_dir / model_name
            m_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = m_dir / "checkpoint.pt"
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": best_state or model.state_dict(),
                    "model_hyperparams": m_cfg,
                    "input_dim": input_dim,
                    "forecast_horizon": horizon,
                    "sequence_length": seq_len,
                    "feature_columns": feature_cols,
                    "target_column": target_col,
                    "random_seed": cfg.training.random_seed,
                },
                ckpt_path,
            )
            meta = {
                "model_name": model_name,
                "device": str(device),
                "parameter_count": param_count,
                "epochs_completed": len(history),
                "best_val_mse_scaled": round(best_val_loss, 6),
                "training_seconds": elapsed_s,
                "history": history,
                "checkpoint_file": str(ckpt_path.name),
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            (m_dir / "artifact.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            training_summary["trained_models"][model_name] = meta

    (models_dir / "training_summary.json").write_text(json.dumps(training_summary, indent=2), encoding="utf-8")
    return training_summary


def evaluate_models(config: PowerCastConfig | None = None) -> dict[str, Any]:
    """Evaluate all available trained models on the identical chronological test split."""
    cfg = config or load_config()
    files = _require_processed_splits(cfg)
    scaler_data = json.loads(files["scaler"].read_text(encoding="utf-8"))
    manifest = json.loads(files["manifest"].read_text(encoding="utf-8"))
    feature_cols: list[str] = scaler_data["feature_columns"]
    target_col: str = scaler_data["target_column"]
    stats: dict[str, dict[str, float]] = scaler_data["stats"]
    t_mean = stats[target_col]["mean"]
    t_std = stats[target_col]["std"]

    seq_len = cfg.split.sequence_length
    horizon = cfg.split.forecast_horizon
    stride = cfg.split.stride

    print("[evaluate] Loading test.csv...", flush=True)
    te_data = _load_split_flat(files["test"], feature_cols, target_col, stats, seq_len, horizon, stride)
    valid_starts: list[int] = te_data["valid_starts"]
    if not valid_starts:
        raise TrainingPreconditionError("Test split has no valid sequences for evaluation.")

    raw_targets: list[float] = te_data["raw_targets"]
    timestamps: list[str] = te_data["timestamps"]
    y_true = [raw_targets[s + seq_len] for s in valid_starts]
    target_timestamps = [timestamps[s + seq_len] for s in valid_starts]

    models_dir = cfg.paths.models_dir
    reports_dir = cfg.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    predictions_by_model: dict[str, list[float]] = {}

    p_art = models_dir / "persistence" / "artifact.json"
    if p_art.exists():
        print("[evaluate] Evaluating persistence...", flush=True)
        p_preds = [raw_targets[s + seq_len - 1] for s in valid_starts]
        predictions_by_model["persistence"] = p_preds
        metrics = compute_regression_metrics(y_true, p_preds)
        results.append(
            {
                "model_name": "persistence",
                "parameter_count": 0,
                **metrics,
            }
        )

    neural_candidates = ("gru", "transformer", "hybrid_gru_transformer")
    existing_neural = [m for m in neural_candidates if (models_dir / m / "checkpoint.pt").exists()]

    if existing_neural:
        import torch
        from .models.gru import GRUForecaster
        from .models.hybrid import HybridGRUTransformerForecaster
        from .models.transformer import TransformerForecaster

        x_te_flat = torch.tensor(te_data["scaled_rows"], dtype=torch.float32)
        te_starts = torch.tensor(valid_starts, dtype=torch.long)
        x_offsets = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        eval_batch_size = 512

        for model_name in existing_neural:
            print(f"[evaluate] Evaluating {model_name}...", flush=True)
            ckpt = torch.load(models_dir / model_name / "checkpoint.pt", map_location="cpu", weights_only=True)
            m_cfg = ckpt.get("model_hyperparams", {})
            input_dim = int(ckpt["input_dim"])
            m_horizon = int(ckpt["forecast_horizon"])

            if model_name == "gru":
                model = GRUForecaster(
                    input_dim=input_dim,
                    hidden_size=int(m_cfg.get("hidden_size", 64)),
                    num_layers=int(m_cfg.get("num_layers", 2)),
                    dropout=float(m_cfg.get("dropout", 0.1)),
                    forecast_horizon=m_horizon,
                )
            elif model_name == "transformer":
                model = TransformerForecaster(
                    input_dim=input_dim,
                    d_model=int(m_cfg.get("d_model", 64)),
                    nhead=int(m_cfg.get("nhead", 4)),
                    num_layers=int(m_cfg.get("num_layers", 2)),
                    dim_feedforward=int(m_cfg.get("dim_feedforward", 128)),
                    dropout=float(m_cfg.get("dropout", 0.1)),
                    forecast_horizon=m_horizon,
                )
            else:
                model = HybridGRUTransformerForecaster(
                    input_dim=input_dim,
                    gru_hidden_size=int(m_cfg.get("gru_hidden_size", 64)),
                    gru_layers=int(m_cfg.get("gru_layers", 1)),
                    d_model=int(m_cfg.get("d_model", 64)),
                    nhead=int(m_cfg.get("nhead", 4)),
                    transformer_layers=int(m_cfg.get("transformer_layers", 2)),
                    dim_feedforward=int(m_cfg.get("dim_feedforward", 128)),
                    dropout=float(m_cfg.get("dropout", 0.1)),
                    forecast_horizon=m_horizon,
                )

            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            preds_unscaled: list[float] = []
            with torch.no_grad():
                for pos in range(0, te_starts.size(0), eval_batch_size):
                    b_starts = te_starts[pos : pos + eval_batch_size]
                    bx = x_te_flat[b_starts.unsqueeze(1) + x_offsets]
                    pred_scaled = model(bx).numpy()
                    preds_unscaled.extend(float(val * t_std + t_mean) for val in pred_scaled[:, 0])

            predictions_by_model[model_name] = preds_unscaled
            art_meta = json.loads((models_dir / model_name / "artifact.json").read_text(encoding="utf-8"))
            metrics = compute_regression_metrics(y_true, preds_unscaled)
            results.append(
                {
                    "model_name": model_name,
                    "parameter_count": art_meta.get("parameter_count"),
                    "training_seconds": art_meta.get("training_seconds"),
                    **metrics,
                }
            )

    if not results:
        raise TrainingPreconditionError(
            f"No trained model artifacts found in '{models_dir}'. Run `python -m backend.scripts.train --model all` first."
        )

    pred_csv_path = reports_dir / "test_predictions.csv"
    pred_cols = list(predictions_by_model.keys())
    with pred_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp", "actual", *pred_cols])
        for idx, ts in enumerate(target_timestamps):
            writer.writerow([ts, y_true[idx], *[round(predictions_by_model[m][idx], 6) for m in pred_cols]])

    report = {
        "status": "evaluated",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": cfg.training.random_seed,
        "target_column": target_col,
        "target_unit": cfg.dataset.target_unit,
        "sequence_length": cfg.split.sequence_length,
        "forecast_horizon": cfg.split.forecast_horizon,
        "test_split": manifest["splits"]["test"],
        "evaluated_sequences": len(y_true),
        "models": results,
        "predictions_file": "reports/test_predictions.csv",
    }
    (reports_dir / "evaluation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# PowerCast Chronological Test Evaluation",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Target Column:** `{target_col}` (unit: `{cfg.dataset.target_unit or 'unverified'}`)",
        f"- **Test Window Count:** `{len(y_true)}`",
        f"- **Random Seed:** `{cfg.training.random_seed}`",
        "",
        "| Model | MAE | RMSE | MAPE (%) | sMAPE (%) | R^2 | Params |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        md_lines.append(
            f"| {row['model_name']} | {row['mae']} | {row['rmse']} | "
            f"{row['mape_pct'] if row['mape_pct'] is not None else 'n/a'} | "
            f"{row['smape_pct'] if row['smape_pct'] is not None else 'n/a'} | "
            f"{row['r2'] if row['r2'] is not None else 'n/a'} | "
            f"{row.get('parameter_count', 'n/a')} |"
        )
    (reports_dir / "evaluation_metrics.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
