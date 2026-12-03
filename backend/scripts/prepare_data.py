"""CLI command to run validation, cleaning, and chronological splitting."""

from __future__ import annotations

import argparse
import json
import sys

from backend.src.powercast.config import load_config
from backend.src.powercast.pipeline import PipelineConfigurationError, run_data_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare cleaned chronological train/val/test splits in data/processed/.")
    parser.add_argument("--config", type=str, default=None, help="Optional path to powercast.config.json")
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Skip SHA-256 checksum computation on very large CSV files.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        manifest = run_data_pipeline(cfg, skip_hash=args.skip_hash)
    except PipelineConfigurationError as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
