"""CLI command to inspect raw CSV files and generate data_quality_report.{json,md}."""

from __future__ import annotations

import argparse
import json
import sys

from backend.src.powercast.config import load_config
from backend.src.powercast.inspection import inspect_raw_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect raw CSV files in data/raw/ and write data-quality reports."
    )
    parser.add_argument("--config", type=str, default=None, help="Optional path to powercast.config.json")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional per-file row cap for a fast initial schema preview on multi-GB CSVs (e.g. --max-rows 50000).",
    )
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Skip SHA-256 checksum computation to speed up inspection on very large files.",
    )
    parser.add_argument("--no-write", action="store_true", help="Print summary without writing reports/")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-file progress messages")
    args = parser.parse_args()

    cfg = load_config(args.config)
    progress_fn = None if args.quiet else (lambda msg: print(msg, flush=True))

    report = inspect_raw_dataset(
        cfg,
        write_reports=not args.no_write,
        max_rows=args.max_rows,
        skip_hash=args.skip_hash,
        progress_callback=progress_fn,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "discovered_file_count": report["discovered_file_count"],
                "total_rows": report.get("total_rows", 0),
                "message": report["message"],
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "inspected" else 1


if __name__ == "__main__":
    sys.exit(main())
