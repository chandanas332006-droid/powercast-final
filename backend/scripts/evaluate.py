"""CLI command to evaluate trained PowerCast models on the chronological test split."""

from __future__ import annotations

import argparse
import json
import sys

from backend.src.powercast.config import load_config
from backend.src.powercast.trainer import TrainingPreconditionError, evaluate_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained PowerCast models on the chronological test set.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to powercast.config.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        report = evaluate_models(cfg)
    except TrainingPreconditionError as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
