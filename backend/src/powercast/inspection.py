"""Fast, streaming CSV discovery and data-quality inspection for PowerCast."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import PROJECT_ROOT, PowerCastConfig, load_config

TIMESTAMP_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%Y-%m-%d",
)

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "inf", "-inf"}


def parse_timestamp(value: str, preferred_fmt: str | None = None) -> datetime | None:
    """Attempt to parse common ISO/regional timestamps or epoch seconds."""
    text = value.strip()
    if not text or text.lower() in MISSING_TOKENS:
        return None

    if preferred_fmt == "__iso__":
        try:
            iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
            dt = datetime.fromisoformat(iso_candidate)
            return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt
        except ValueError:
            pass
    elif preferred_fmt is not None and preferred_fmt != "__epoch__":
        try:
            return datetime.strptime(text, preferred_fmt)
        except ValueError:
            pass

    try:
        iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
        dt = datetime.fromisoformat(iso_candidate)
        return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt
    except ValueError:
        pass

    for fmt in TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue

    try:
        num = float(text)
        if 946684800 <= num <= 4102444800:
            return datetime.fromtimestamp(num, tz=timezone.utc).replace(tzinfo=None)
        if 946684800000 <= num <= 4102444800000:
            return datetime.fromtimestamp(num / 1000.0, tz=timezone.utc).replace(tzinfo=None)
    except ValueError:
        pass
    return None


def detect_timestamp_format(samples: list[str]) -> str | None:
    """Detect the dominant timestamp format once on a small sample to avoid repeated exception overhead."""
    for raw in samples:
        text = raw.strip()
        if not text or text.lower() in MISSING_TOKENS:
            continue
        try:
            iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
            datetime.fromisoformat(iso_candidate)
            return "__iso__"
        except ValueError:
            pass
        for fmt in TIMESTAMP_FORMATS:
            try:
                datetime.strptime(text, fmt)
                return fmt
            except ValueError:
                continue
    return None


def try_parse_float(value: str) -> float | None:
    text = value.strip()
    if not text or text.lower() in MISSING_TOKENS:
        return None
    try:
        parsed = float(text)
        return parsed if math.isfinite(parsed) else None
    except ValueError:
        return None


def discover_csv_files(raw_dir: Path) -> list[Path]:
    """Discover all .csv/.CSV files sorted deterministically by filename."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        return []
    files = [
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".csv"
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_encoding_and_delimiter(path: Path) -> tuple[str, str]:
    with path.open("rb") as fh:
        raw_bytes = fh.read(32768)
    encoding = "utf-8-sig"
    sample = ""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            sample = raw_bytes.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            sample = ""
    if not sample:
        sample = raw_bytes.decode("latin-1", errors="replace")
        encoding = "latin-1"

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    return encoding, delimiter


class _RunningNumericStats:
    """Welford online mean/variance/min/max using O(1) memory."""

    __slots__ = ("count", "mean", "m2", "min_val", "max_val")

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_val = math.inf
        self.max_val = -math.inf

    def update(self, val: float) -> None:
        self.count += 1
        if val < self.min_val:
            self.min_val = val
        if val > self.max_val:
            self.max_val = val
        delta = val - self.mean
        self.mean += delta / self.count
        delta2 = val - self.mean
        self.m2 += delta * delta2

    def to_dict(self) -> dict[str, float] | None:
        if self.count == 0:
            return None
        std = math.sqrt(self.m2 / self.count) if self.count > 1 else 0.0
        return {
            "min": round(self.min_val, 6),
            "max": round(self.max_val, 6),
            "mean": round(self.mean, 6),
            "std": round(std, 6),
        }


def _inspect_single_csv(
    path: Path,
    configured_ts_col: str | None,
    *,
    max_rows: int | None = None,
    skip_hash: bool = False,
) -> dict[str, Any]:
    encoding, delimiter = _detect_encoding_and_delimiter(path)
    size_bytes = path.stat().st_size
    sha256 = None if skip_hash else _sha256_file(path)

    with path.open("r", encoding=encoding, newline="") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        try:
            headers = [h.strip() for h in next(reader)]
        except StopIteration:
            return {
                "filename": path.name,
                "size_bytes": size_bytes,
                "sha256": sha256,
                "encoding": encoding,
                "delimiter": delimiter,
                "empty_file": True,
                "row_count": 0,
                "truncated_at_max_rows": False,
                "column_count": 0,
                "columns": [],
                "candidate_timestamp_columns": [],
                "candidate_numeric_columns": [],
                "timestamp_audit": None,
            }

        col_count = len(headers)
        missing_counts = [0] * col_count
        raw_non_null_counts = [0] * col_count
        num_stats = [_RunningNumericStats() for _ in range(col_count)]
        unique_samples: list[set[str]] = [set() for _ in range(col_count)]

        # Type-sniffing buffers (only first 500 rows per column — avoids O(N*M) strptime calls)
        sniff_limit = 500
        sniff_ts_hits = [0] * col_count
        sniff_num_hits = [0] * col_count
        sniff_non_null = [0] * col_count
        sniff_samples: list[list[str]] = [[] for _ in range(col_count)]

        row_count = 0
        malformed_rows = 0
        truncated = False

        # Timestamp tracking initialized once sniff_limit rows are seen (or immediately if configured)
        ts_col_idx: int | None = headers.index(configured_ts_col) if configured_ts_col in headers else None
        ts_fmt_hint: str | None = None
        ts_audit_initialized = ts_col_idx is not None
        ts_parsed_count = 0
        ts_unparseable_count = 0
        ts_duplicates = 0
        ts_non_monotonic = 0
        ts_min_dt: datetime | None = None
        ts_max_dt: datetime | None = None
        ts_prev_dt: datetime | None = None
        ts_seen: set[datetime] = set()
        ts_deltas: list[float] = []
        ts_deferred_buffer: list[str] = []

        def _record_ts(raw_text: str) -> None:
            nonlocal ts_fmt_hint, ts_parsed_count, ts_unparseable_count, ts_duplicates
            nonlocal ts_non_monotonic, ts_min_dt, ts_max_dt, ts_prev_dt
            if ts_fmt_hint is None:
                ts_fmt_hint = detect_timestamp_format([raw_text])
            dt = parse_timestamp(raw_text, preferred_fmt=ts_fmt_hint)
            if dt is None:
                ts_unparseable_count += 1
                return
            ts_parsed_count += 1
            if ts_min_dt is None or dt < ts_min_dt:
                ts_min_dt = dt
            if ts_max_dt is None or dt > ts_max_dt:
                ts_max_dt = dt
            if len(ts_seen) < 250000:
                if dt in ts_seen:
                    ts_duplicates += 1
                ts_seen.add(dt)
            if ts_prev_dt is not None:
                diff = (dt - ts_prev_dt).total_seconds()
                if diff < 0:
                    ts_non_monotonic += 1
                elif diff > 0 and len(ts_deltas) < 250000:
                    ts_deltas.append(diff)
            ts_prev_dt = dt

        for row in reader:
            if not row or all(cell.strip() == "" for cell in row):
                continue
            if max_rows is not None and row_count >= max_rows:
                truncated = True
                break

            row_count += 1
            if len(row) != col_count:
                malformed_rows += 1

            for idx in range(col_count):
                val = row[idx].strip() if idx < len(row) else ""
                if not val or val.lower() in MISSING_TOKENS:
                    missing_counts[idx] += 1
                    continue

                raw_non_null_counts[idx] += 1
                if len(unique_samples[idx]) < 2000:
                    unique_samples[idx].add(val)

                num = try_parse_float(val)
                if num is not None:
                    num_stats[idx].update(num)

                if row_count <= sniff_limit:
                    sniff_non_null[idx] += 1
                    if num is not None:
                        sniff_num_hits[idx] += 1
                    name_hints_time = any(
                        k in headers[idx].lower() for k in ("time", "date", "ts", "stamp", "utc", "hour")
                    )
                    if num is None or name_hints_time:
                        if parse_timestamp(val) is not None:
                            sniff_ts_hits[idx] += 1
                            if len(sniff_samples[idx]) < 20:
                                sniff_samples[idx].append(val)

            if ts_col_idx is not None:
                ts_val = row[ts_col_idx].strip() if ts_col_idx < len(row) else ""
                if ts_val and ts_val.lower() not in MISSING_TOKENS:
                    _record_ts(ts_val)
            elif row_count <= sniff_limit:
                # Buffer early rows briefly until we pick the candidate timestamp column
                ts_deferred_buffer.append(",".join(row))

            if not ts_audit_initialized and row_count == sniff_limit:
                ts_audit_initialized = True
                best_idx = None
                best_ratio = 0.0
                for idx in range(col_count):
                    nn = sniff_non_null[idx]
                    if nn == 0:
                        continue
                    ts_r = sniff_ts_hits[idx] / nn
                    num_r = sniff_num_hits[idx] / nn
                    name_hints_time = any(
                        k in headers[idx].lower() for k in ("time", "date", "ts", "stamp", "utc", "hour")
                    )
                    if ts_r >= 0.85 and (num_r < 0.9 or name_hints_time) and ts_r > best_ratio:
                        best_ratio = ts_r
                        best_idx = idx
                ts_col_idx = best_idx
                if ts_col_idx is not None:
                    ts_fmt_hint = detect_timestamp_format(sniff_samples[ts_col_idx])
                    # Replay buffered first <=500 rows for accurate counts
                    for buffered_line in ts_deferred_buffer:
                        parts = next(csv.reader([buffered_line]))
                        v = parts[ts_col_idx].strip() if ts_col_idx < len(parts) else ""
                        if v and v.lower() not in MISSING_TOKENS:
                            _record_ts(v)
                ts_deferred_buffer.clear()

        # If file had fewer than sniff_limit rows and ts_col_idx was not yet resolved
        if not ts_audit_initialized:
            best_idx = None
            best_ratio = 0.0
            for idx in range(col_count):
                nn = sniff_non_null[idx]
                if nn == 0:
                    continue
                ts_r = sniff_ts_hits[idx] / nn
                num_r = sniff_num_hits[idx] / nn
                name_hints_time = any(
                    k in headers[idx].lower() for k in ("time", "date", "ts", "stamp", "utc", "hour")
                )
                if ts_r >= 0.85 and (num_r < 0.9 or name_hints_time) and ts_r > best_ratio:
                    best_ratio = ts_r
                    best_idx = idx
            ts_col_idx = best_idx
            if ts_col_idx is not None:
                ts_fmt_hint = detect_timestamp_format(sniff_samples[ts_col_idx])
                for buffered_line in ts_deferred_buffer:
                    parts = next(csv.reader([buffered_line]))
                    v = parts[ts_col_idx].strip() if ts_col_idx < len(parts) else ""
                    if v and v.lower() not in MISSING_TOKENS:
                        _record_ts(v)
            ts_deferred_buffer.clear()

    columns_summary: list[dict[str, Any]] = []
    candidate_ts: list[str] = []
    candidate_numeric: list[str] = []

    for idx, name in enumerate(headers):
        non_null = raw_non_null_counts[idx]
        missing = missing_counts[idx]
        missing_pct = round((missing / row_count) * 100.0, 2) if row_count > 0 else 0.0
        stats_dict = num_stats[idx].to_dict()

        sn_nn = sniff_non_null[idx]
        ts_ratio = (sniff_ts_hits[idx] / sn_nn) if sn_nn > 0 else 0.0
        num_ratio = (num_stats[idx].count / non_null) if non_null > 0 else 0.0
        name_hints_time = any(
            k in name.lower() for k in ("time", "date", "ts", "stamp", "utc", "hour")
        )

        inferred_type = "empty"
        if non_null > 0:
            if ts_ratio >= 0.85 and (num_ratio < 0.9 or name_hints_time):
                inferred_type = "timestamp"
                candidate_ts.append(name)
            elif num_ratio >= 0.9:
                inferred_type = "numeric"
                candidate_numeric.append(name)
            else:
                inferred_type = "categorical_or_text"

        columns_summary.append(
            {
                "name": name,
                "inferred_type": inferred_type,
                "non_null_count": non_null,
                "missing_count": missing,
                "missing_pct": missing_pct,
                "unique_count_sampled": len(unique_samples[idx]),
                "numeric_stats": stats_dict,
            }
        )

    ts_audit: dict[str, Any] | None = None
    if ts_col_idx is not None and ts_parsed_count > 0 and ts_min_dt and ts_max_dt:
        median_step = statistics.median(ts_deltas) if ts_deltas else None
        irregular_gaps = (
            sum(1 for d in ts_deltas if median_step and d > median_step * 1.5)
            if median_step
            else 0
        )
        ts_audit = {
            "column": headers[ts_col_idx],
            "parsed_count": ts_parsed_count,
            "unparseable_count": ts_unparseable_count,
            "duplicate_timestamp_count": ts_duplicates,
            "monotonic_increasing": ts_non_monotonic == 0,
            "non_monotonic_transitions": ts_non_monotonic,
            "min_timestamp": ts_min_dt.isoformat(),
            "max_timestamp": ts_max_dt.isoformat(),
            "median_sampling_seconds": round(median_step, 3) if median_step is not None else None,
            "min_sampling_seconds": round(min(ts_deltas), 3) if ts_deltas else None,
            "max_sampling_seconds": round(max(ts_deltas), 3) if ts_deltas else None,
            "irregular_gap_count": irregular_gaps,
        }

    return {
        "filename": path.name,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "encoding": encoding,
        "delimiter": delimiter,
        "empty_file": False,
        "row_count": row_count,
        "truncated_at_max_rows": truncated,
        "malformed_rows": malformed_rows,
        "column_count": col_count,
        "columns": columns_summary,
        "candidate_timestamp_columns": candidate_ts,
        "candidate_numeric_columns": candidate_numeric,
        "timestamp_audit": ts_audit,
    }


def inspect_raw_dataset(
    config: PowerCastConfig | None = None,
    write_reports: bool = True,
    *,
    max_rows: int | None = None,
    skip_hash: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Inspect all CSV files in raw_data_dir and produce an honest data-quality report."""
    cfg = config or load_config()
    raw_dir = cfg.paths.raw_data_dir
    reports_dir = cfg.paths.reports_dir
    csv_files = discover_csv_files(raw_dir)
    generated_at = datetime.now(timezone.utc).isoformat()

    try:
        display_raw_dir = str(raw_dir.relative_to(PROJECT_ROOT))
    except ValueError:
        display_raw_dir = str(raw_dir)

    if not csv_files:
        report: dict[str, Any] = {
            "status": "missing_raw_files",
            "generated_at_utc": generated_at,
            "raw_data_dir": display_raw_dir,
            "expected_file_count": cfg.dataset.expected_file_count,
            "discovered_file_count": 0,
            "message": (
                f"No CSV files found in '{display_raw_dir}'. "
                f"Place your {cfg.dataset.expected_file_count} original CSV files there and run "
                "`python -m backend.scripts.inspect_data`."
            ),
            "files": [],
            "schema_consistency": {
                "identical_headers": False,
                "common_columns": [],
                "union_columns": [],
                "per_file_schema_diff": [],
            },
            "readiness": {
                "ready_for_pipeline": False,
                "blocking_issues": [
                    f"Missing CSV files in {display_raw_dir} (0 discovered, {cfg.dataset.expected_file_count} expected).",
                    "Dataset schema, units, target column, and sampling frequency remain unverified.",
                ],
            },
        }
    else:
        file_reports: list[dict[str, Any]] = []
        total_files = len(csv_files)
        for idx, csv_path in enumerate(csv_files, start=1):
            size_mb = csv_path.stat().st_size / (1024 * 1024)
            if progress_callback:
                progress_callback(f"[{idx}/{total_files}] Inspecting {csv_path.name} ({size_mb:.1f} MB)...")
            t0 = time.perf_counter()
            f_rep = _inspect_single_csv(
                csv_path,
                cfg.dataset.timestamp_column,
                max_rows=max_rows,
                skip_hash=skip_hash,
            )
            elapsed = time.perf_counter() - t0
            if progress_callback:
                progress_callback(
                    f"[{idx}/{total_files}] Done {csv_path.name}: {f_rep['row_count']} rows, "
                    f"{f_rep['column_count']} cols ({elapsed:.2f}s)"
                )
            file_reports.append(f_rep)

        header_sets = [[c["name"] for c in f["columns"]] for f in file_reports]
        first_headers = header_sets[0]
        identical_headers = all(h == first_headers for h in header_sets)

        common_cols = sorted(set.intersection(*(set(h) for h in header_sets))) if header_sets else []
        union_cols = sorted(set.union(*(set(h) for h in header_sets))) if header_sets else []

        diffs: list[dict[str, Any]] = []
        if not identical_headers:
            for f, h in zip(file_reports, header_sets):
                missing_from_file = sorted(set(union_cols) - set(h))
                if missing_from_file:
                    diffs.append({"filename": f["filename"], "missing_columns": missing_from_file})

        blocking: list[str] = []
        if len(csv_files) != cfg.dataset.expected_file_count:
            blocking.append(
                f"Discovered {len(csv_files)} CSV files, expected {cfg.dataset.expected_file_count}."
            )
        if not cfg.dataset.timestamp_column:
            blocking.append("dataset.timestamp_column is unset in config/powercast.config.json.")
        if not cfg.dataset.target_column:
            blocking.append("dataset.target_column is unset in config/powercast.config.json.")
        if not cfg.dataset.feature_columns:
            blocking.append("dataset.feature_columns is empty in config/powercast.config.json.")
        if not cfg.dataset.schema_verified:
            blocking.append("dataset.schema_verified is false in config/powercast.config.json.")

        report = {
            "status": "inspected",
            "generated_at_utc": generated_at,
            "raw_data_dir": display_raw_dir,
            "expected_file_count": cfg.dataset.expected_file_count,
            "discovered_file_count": len(csv_files),
            "inspection_mode": f"sampled_max_{max_rows}_rows_per_file" if max_rows else "full_file",
            "total_rows": sum(f["row_count"] for f in file_reports),
            "message": (
                f"Inspected {len(csv_files)} CSV file(s) in '{display_raw_dir}'."
                + (f" (Sampled up to {max_rows} rows/file.)" if max_rows else "")
                + (
                    f" Note: expected {cfg.dataset.expected_file_count} files."
                    if len(csv_files) != cfg.dataset.expected_file_count
                    else ""
                )
            ),
            "files": file_reports,
            "schema_consistency": {
                "identical_headers": identical_headers,
                "common_columns": common_cols,
                "union_columns": union_cols,
                "per_file_schema_diff": diffs,
            },
            "readiness": {
                "ready_for_pipeline": len(blocking) == 0,
                "blocking_issues": blocking,
            },
        }

    if write_reports:
        reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = reports_dir / "data_quality_report.json"
        md_path = reports_dir / "data_quality_report.md"
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md_path.write_text(render_markdown_report(report), encoding="utf-8")

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a research-ready Markdown summary of the inspection report."""
    lines = [
        "# PowerCast Data Quality Report",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Raw Data Directory:** `{report['raw_data_dir']}`",
        f"- **Files Discovered:** `{report['discovered_file_count']} / {report['expected_file_count']}`",
        f"- **Inspection Mode:** `{report.get('inspection_mode', 'full_file')}`",
        "",
        f"> {report['message']}",
        "",
    ]

    blocking = report.get("readiness", {}).get("blocking_issues", [])
    if blocking:
        lines.append("## Readiness & Blocking Items")
        lines.append("")
        for item in blocking:
            lines.append(f"- {item}")
        lines.append("")

    if report.get("files"):
        lines.append("## Schema Consistency")
        lines.append("")
        sc = report["schema_consistency"]
        lines.append(f"- **Identical Headers Across Files:** `{sc['identical_headers']}`")
        lines.append(f"- **Common Columns ({len(sc['common_columns'])}):** `{', '.join(sc['common_columns'])}`")
        lines.append("")
        lines.append("## Per-File Inspection")
        lines.append("")
        lines.append("| File | Size (MB) | Rows | Cols | Delimiter | Candidate Timestamps | Candidate Numeric | Median Step (s) | Irregular Gaps |")
        lines.append("| --- | ---: | ---: | ---: | :---: | --- | --- | ---: | ---: |")
        for f in report["files"]:
            ts_audit = f.get("timestamp_audit") or {}
            size_mb = round(f["size_bytes"] / (1024 * 1024), 2)
            lines.append(
                f"| {f['filename']} | {size_mb} | {f['row_count']} | {f['column_count']} | `{repr(f['delimiter'])}` | "
                f"{', '.join(f['candidate_timestamp_columns']) or 'none'} | "
                f"{len(f['candidate_numeric_columns'])} cols | "
                f"{ts_audit.get('median_sampling_seconds', 'n/a')} | "
                f"{ts_audit.get('irregular_gap_count', 'n/a')} |"
            )
        lines.append("")

    return "\n".join(lines)
