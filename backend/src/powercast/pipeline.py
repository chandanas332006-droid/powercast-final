"""Data validation, cleaning, missing-value handling, and chronological splitting."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import PowerCastConfig, load_config
from .inspection import (
    detect_timestamp_format,
    discover_csv_files,
    parse_timestamp,
    try_parse_float,
)


class PipelineConfigurationError(ValueError):
    """Raised when dataset schema or CSV files are not yet verified."""


def validate_pipeline_preconditions(cfg: PowerCastConfig) -> list[Path]:
    """Verify CSV files exist and schema/target/features are explicitly verified."""
    csv_files = discover_csv_files(cfg.paths.raw_data_dir)
    if not csv_files:
        raise PipelineConfigurationError(
            f"No CSV files found in '{cfg.paths.raw_data_dir}'. "
            "Place your 16 CSV files there and run `python -m backend.scripts.inspect_data` first."
        )

    errors: list[str] = []
    if not cfg.dataset.schema_verified:
        errors.append("dataset.schema_verified must be set to true in config/powercast.config.json after inspecting your CSVs.")
    if not cfg.dataset.timestamp_column:
        errors.append("dataset.timestamp_column is unset in config/powercast.config.json.")
    if not cfg.dataset.target_column:
        errors.append("dataset.target_column is unset in config/powercast.config.json.")
    if not cfg.dataset.feature_columns:
        errors.append("dataset.feature_columns must contain at least one verified column in config/powercast.config.json.")

    ratio_sum = cfg.split.train_ratio + cfg.split.val_ratio + cfg.split.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        errors.append(f"Split ratios must sum to 1.0 (got {ratio_sum:.4f}).")

    if errors:
        raise PipelineConfigurationError(" ".join(errors))
    return csv_files


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def run_data_pipeline(
    config: PowerCastConfig | None = None,
    *,
    skip_hash: bool = False,
) -> dict[str, Any]:
    """
    Load raw CSVs read-only, validate timestamps, handle missing values per series_group,
    split strictly chronologically by timestamp cutoffs (zero temporal overlap across splits),
    compute train-only normalization stats, and persist cleaned splits to data/processed/.
    """
    cfg = config or load_config()
    csv_files = validate_pipeline_preconditions(cfg)

    ts_col = cfg.dataset.timestamp_column
    target_col = cfg.dataset.target_column
    feature_cols = list(dict.fromkeys(cfg.dataset.feature_columns))
    if target_col not in feature_cols:
        model_input_cols = [target_col] + feature_cols
    else:
        model_input_cols = feature_cols
    group_col = cfg.dataset.group_column

    assert ts_col is not None and target_col is not None

    # Lightweight tuple per row: (dt, source_file, series_group, list_of_float_or_none)
    records: list[tuple[datetime, str, str, list[float | None]]] = []
    unparseable_timestamps = 0
    file_manifests: list[dict[str, Any]] = []

    total_files = len(csv_files)
    for file_idx, csv_path in enumerate(csv_files, start=1):
        t0 = time.perf_counter()
        print(f"[{file_idx}/{total_files}] Loading selected columns from {csv_path.name}...", flush=True)
        file_manifests.append(
            {
                "filename": csv_path.name,
                "size_bytes": csv_path.stat().st_size,
                "sha256": None if skip_hash else _sha256_file(csv_path),
            }
        )
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            sample = fh.read(8192)
            fh.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ","

            reader = csv.reader(fh, delimiter=delimiter)
            try:
                fieldnames = [f.strip() for f in next(reader)]
            except StopIteration:
                continue

            required = {ts_col, target_col, *model_input_cols}
            if group_col:
                required.add(group_col)
            missing_cols = sorted(required - set(fieldnames))
            if missing_cols:
                raise PipelineConfigurationError(
                    f"File '{csv_path.name}' is missing configured columns: {missing_cols}"
                )

            ts_idx = fieldnames.index(ts_col)
            group_idx = fieldnames.index(group_col) if group_col else None
            col_indices = [fieldnames.index(col) for col in model_input_cols]
            preferred_fmt: str | None = None
            loaded_here = 0

            for raw_row in reader:
                if not raw_row:
                    continue
                raw_ts = raw_row[ts_idx].strip() if ts_idx < len(raw_row) else ""
                if preferred_fmt is None and raw_ts:
                    preferred_fmt = detect_timestamp_format([raw_ts])
                dt = parse_timestamp(raw_ts, preferred_fmt=preferred_fmt)
                if dt is None:
                    unparseable_timestamps += 1
                    continue

                grp_val = (
                    raw_row[group_idx].strip()
                    if group_idx is not None and group_idx < len(raw_row) and raw_row[group_idx].strip()
                    else csv_path.stem
                ) if group_col else csv_path.stem

                vals = [
                    try_parse_float(raw_row[c_idx] if c_idx < len(raw_row) else "")
                    for c_idx in col_indices
                ]
                records.append((dt, csv_path.name, grp_val, vals))
                loaded_here += 1

        print(
            f"[{file_idx}/{total_files}] Loaded {loaded_here} rows from {csv_path.name} "
            f"({time.perf_counter() - t0:.2f}s)",
            flush=True,
        )

    if not records:
        raise PipelineConfigurationError("No valid timestamped rows remained after parsing raw CSV files.")

    # Sort chronologically within each series_group and deduplicate (group, timestamp)
    records.sort(key=lambda r: (r[2], r[0], r[1]))
    deduped: list[tuple[datetime, str, str, list[float | None]]] = []
    seen_keys: set[tuple[str, datetime]] = set()
    duplicate_timestamps = 0
    for rec in records:
        key = (rec[2], rec[0])
        if key in seen_keys:
            duplicate_timestamps += 1
            continue
        seen_keys.add(key)
        deduped.append(rec)
    records.clear()

    # Missing value handling per group (bounded forward fill, then drop remaining incomplete rows)
    strategy = cfg.dataset.missing_value_strategy
    max_fill = max(0, cfg.dataset.max_gap_fill_steps)
    filled_count = 0
    dropped_incomplete = 0
    cleaned: list[tuple[datetime, str, str, list[float]]] = []

    n_cols = len(model_input_cols)
    last_vals_by_group: dict[str, list[float | None]] = {}
    gap_steps_by_group: dict[str, list[int]] = {}

    for dt, src_file, grp, vals in deduped:
        last_vals = last_vals_by_group.get(grp)
        if last_vals is None:
            last_vals = [None] * n_cols
            last_vals_by_group[grp] = last_vals
            gap_steps_by_group[grp] = [0] * n_cols
        gap_steps = gap_steps_by_group[grp]

        filled_row: list[float] = []
        row_complete = True
        for j in range(n_cols):
            v = vals[j]
            if v is not None:
                last_vals[j] = v
                gap_steps[j] = 0
                filled_row.append(v)
            elif (
                strategy == "ffill_then_drop_remaining"
                and last_vals[j] is not None
                and gap_steps[j] < max_fill
            ):
                prev_v = last_vals[j]
                assert prev_v is not None
                gap_steps[j] += 1
                filled_count += 1
                filled_row.append(prev_v)
            else:
                row_complete = False
                break

        if row_complete:
            cleaned.append((dt, src_file, grp, filled_row))
        else:
            dropped_incomplete += 1
    deduped.clear()

    n_total = len(cleaned)
    min_required = cfg.split.sequence_length + cfg.split.forecast_horizon + 3
    if n_total < min_required:
        raise PipelineConfigurationError(
            f"Cleaned dataset has only {n_total} complete rows, fewer than required minimum ({min_required}) "
            f"for sequence_length={cfg.split.sequence_length} and forecast_horizon={cfg.split.forecast_horizon}."
        )

    # Strict chronological timestamp-cutoff split across all series
    unique_dts = sorted({r[0] for r in cleaned})
    if len(unique_dts) < 3:
        raise PipelineConfigurationError("Need at least 3 distinct timestamps for train/val/test chronological split.")

    n_dt = len(unique_dts)
    dt_train_end_idx = max(0, int(math.floor(n_dt * cfg.split.train_ratio)) - 1)
    dt_val_end_idx = max(
        dt_train_end_idx + 1,
        int(math.floor(n_dt * (cfg.split.train_ratio + cfg.split.val_ratio))) - 1,
    )
    if dt_val_end_idx >= n_dt - 1:
        dt_val_end_idx = n_dt - 2
        dt_train_end_idx = min(dt_train_end_idx, dt_val_end_idx - 1)

    train_cutoff = unique_dts[dt_train_end_idx]
    val_cutoff = unique_dts[dt_val_end_idx]

    train_rows: list[tuple[datetime, str, str, list[float]]] = []
    val_rows: list[tuple[datetime, str, str, list[float]]] = []
    test_rows: list[tuple[datetime, str, str, list[float]]] = []

    for row in cleaned:
        dt = row[0]
        if dt <= train_cutoff:
            train_rows.append(row)
        elif dt <= val_cutoff:
            val_rows.append(row)
        else:
            test_rows.append(row)
    cleaned.clear()

    if not train_rows or not val_rows or not test_rows:
        raise PipelineConfigurationError(
            f"Chronological split sizes (train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}) are too small."
        )

    # Sort each split deterministically by (series_group, timestamp) so sequences stay contiguous per group
    train_rows.sort(key=lambda r: (r[2], r[0]))
    val_rows.sort(key=lambda r: (r[2], r[0]))
    test_rows.sort(key=lambda r: (r[2], r[0]))

    # Fit z-score scaler exclusively on train_rows (no validation/test leakage)
    scaler_stats: dict[str, dict[str, float]] = {}
    for j, col in enumerate(model_input_cols):
        vals = [r[3][j] for r in train_rows]
        mean_v = statistics.fmean(vals)
        std_v = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        if std_v < 1e-12:
            std_v = 1.0
        scaler_stats[col] = {"mean": mean_v, "std": std_v}

    out_dir = cfg.paths.processed_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    output_columns = ["timestamp", "source_file", "series_group", *model_input_cols]

    def _write_split(filename: str, rows: list[tuple[datetime, str, str, list[float]]]) -> Path:
        target_path = out_dir / filename
        with target_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(output_columns)
            for dt, src_file, grp, vals in rows:
                writer.writerow([dt.isoformat(), src_file, grp, *vals])
        return target_path

    _write_split("train.csv", train_rows)
    _write_split("val.csv", val_rows)
    _write_split("test.csv", test_rows)

    scaler_payload = {
        "fitted_on": "train_only",
        "target_column": target_col,
        "feature_columns": model_input_cols,
        "stats": scaler_stats,
    }
    (out_dir / "scaler_params.json").write_text(json.dumps(scaler_payload, indent=2), encoding="utf-8")

    manifest = {
        "status": "prepared",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_strategy": cfg.split.strategy,
        "timestamp_column": ts_col,
        "target_column": target_col,
        "target_unit": cfg.dataset.target_unit,
        "model_input_columns": model_input_cols,
        "missing_value_strategy": strategy,
        "max_gap_fill_steps": max_fill,
        "audit": {
            "raw_files_processed": len(csv_files),
            "unparseable_timestamps_dropped": unparseable_timestamps,
            "duplicate_timestamps_dropped": duplicate_timestamps,
            "missing_cells_forward_filled": filled_count,
            "incomplete_rows_dropped": dropped_incomplete,
            "total_clean_rows": n_total,
        },
        "splits": {
            "train": {
                "rows": len(train_rows),
                "start": min(r[0] for r in train_rows).isoformat(),
                "end": max(r[0] for r in train_rows).isoformat(),
            },
            "val": {
                "rows": len(val_rows),
                "start": min(r[0] for r in val_rows).isoformat(),
                "end": max(r[0] for r in val_rows).isoformat(),
            },
            "test": {
                "rows": len(test_rows),
                "start": min(r[0] for r in test_rows).isoformat(),
                "end": max(r[0] for r in test_rows).isoformat(),
            },
        },
        "raw_file_hashes": file_manifests,
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
