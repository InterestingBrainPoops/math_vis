"""One-time data setup script — run before fingerprint.py.

Phase 1 (first run):
  - Creates data/ and output/ directories
  - Downloads equations.txt from the equational_theories repo
  - Writes config.toml (without matrix key)

Phase 2 (after placing the implications CSV in data/):
  - Re-run this script to detect the CSV and add the matrix key to config.toml

Uses only stdlib — safe to run before `uv sync`.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

EQUATIONS_URL = (
    "https://raw.githubusercontent.com/teorth/equational_theories"
    "/main/data/equations.txt"
)
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
CONFIG_PATH = Path("config.toml")
EQUATIONS_PATH = DATA_DIR / "equations.txt"


def _download_equations() -> None:
    if EQUATIONS_PATH.exists():
        print(f"[setup] equations.txt already present — skipping download")
        return
    print(f"[setup] downloading equations.txt ...")
    try:
        urllib.request.urlretrieve(EQUATIONS_URL, EQUATIONS_PATH)
        print(f"[setup] saved to {EQUATIONS_PATH}")
    except Exception as exc:
        print(f"[setup] ERROR: download failed: {exc}", file=sys.stderr)
        print(
            f"[setup] Manual fallback: download equations.txt from\n"
            f"        {EQUATIONS_URL}\n"
            f"        and place it at {EQUATIONS_PATH}",
            file=sys.stderr,
        )
        sys.exit(1)


def _find_implications_csv() -> Path | None:
    csvs = sorted(DATA_DIR.glob("*.csv"))
    if not csvs:
        return None
    if len(csvs) > 1:
        print(
            f"[setup] WARNING: multiple CSV files found in data/ — using {csvs[0].name}"
        )
        for p in csvs[1:]:
            print(f"         ignoring: {p.name}")
    return csvs[0]


def _write_config(matrix_path: Path | None) -> None:
    lines = [
        "[pipeline]",
        f'equations = "{EQUATIONS_PATH.as_posix()}"',
        f'output_dir = "{OUTPUT_DIR.as_posix()}"',
    ]
    if matrix_path is not None:
        lines.append(f'matrix = "{matrix_path.as_posix()}"')
    CONFIG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Ensure directories exist
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Phase 1: equations
    _download_equations()

    # Phase 2: implications
    matrix_path = _find_implications_csv()

    # Write config
    _write_config(matrix_path)
    print(f"[setup] wrote {CONFIG_PATH}")

    # Status summary
    print()
    if matrix_path is not None:
        print(f"[setup] OK — equations.txt + {matrix_path.name} found")
        print(f"[setup] config.toml has both equations and matrix paths")
        print(f"[setup] Ready: uv run python fingerprint.py --max-pairs 1000 --balance --export-html output/test.html")
    else:
        print(f"[setup] equations.txt found — matrix not yet present")
        print(f"[setup] Place your implications CSV at:  data/<filename>.csv")
        print(f"[setup] Then re-run:                     uv run python setup_data.py")
        print(f"[setup] Until then you can still use JSONL mode:")
        print(f"[setup]   uv run python fingerprint.py --jsonl data/your_problems.jsonl --balance")


if __name__ == "__main__":
    main()
