"""CLI command to train PowerCast forecasting models after schema verification."""

from __future__ import annotations

import argparse
import json
import sys

from backend.src.powercast.config import load_config
from backend.src.powercast.trainer import TrainingPreconditionError, train_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Train PowerCast models (persistence, gru, transformer, hybrid_gru_transformer).")
    parser.add_argument(
        "--model",
        nargs="+",
        default=["all"],
        help="Model(s) to train: all | persistence | gru | transformer | hybrid_gru_transformer",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size (e.g. 256)")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument("--config", type=str, default=None, help="Optional path to powercast.config.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        summary = train_models(
            model_names=args.model,
            config=cfg,
            batch_size_override=args.batch_size,
            epochs_override=args.epochs,
        )
    except (TrainingPreconditionError, ValueError) as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
