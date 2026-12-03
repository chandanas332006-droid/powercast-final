"""Package the PowerCast VS Code project into a clean distributable ZIP archive."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXCLUDED_DIRS = {
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".git",
    "dist",
    "build",
    "exports",
}

EXCLUDED_EXTENSIONS = {".pyc", ".pyo", ".zip"}


def build_project_zip(output_path: Path | None = None) -> Path:
    target = output_path or (PROJECT_ROOT / "exports" / "powercast-vscode-project.zip")
    target.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            rel = path.relative_to(PROJECT_ROOT)
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            if path.is_dir():
                continue
            if path.suffix.lower() in EXCLUDED_EXTENSIONS:
                continue
            # Never bundle local .env secrets or user raw CSVs inside the template ZIP
            if rel.name.startswith(".env") and rel.name != ".env.example":
                continue
            if rel.parts[:2] == ("data", "raw") and path.suffix.lower() == ".csv":
                continue
            zf.write(path, arcname=f"powercast/{rel.as_posix()}")

    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a clean PowerCast VS Code project ZIP archive.")
    parser.add_argument("--out", type=str, default=None, help="Output ZIP path")
    args = parser.parse_args()
    out = Path(args.out).resolve() if args.out else None
    zip_path = build_project_zip(out)
    print(str(zip_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
