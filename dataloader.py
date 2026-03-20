"""Universal problem loader.

Supports two input modes:
  1. JSONL  — existing format (data/normal.jsonl)
  2. Matrix — equations.txt + implication matrix CSV (full ETP dataset)

Both modes emit the same output schema:
  {"id": str, "index": int, "equation1": str, "equation2": str, "answer": bool}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# JSONL loader
# ---------------------------------------------------------------------------

def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    """Load problems from a JSONL file."""
    problems = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            problems.append(json.loads(line))
    return problems


# ---------------------------------------------------------------------------
# Matrix loader
# ---------------------------------------------------------------------------

def _parse_equations(equations_path: Path) -> list[str]:
    """Parse equations.txt → list of equation strings (0-indexed).

    Each line has format: ``N→equation_text`` where ◇ is the binary op.
    We strip the prefix and replace ◇ with * to match pipeline convention.
    """
    equations = []
    with open(equations_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            # strip numeric prefix: "1→x = x" → "x = x"
            if "→" in line:
                _, eq = line.split("→", 1)
            else:
                eq = line
            equations.append(eq.replace("◇", "*"))
    return equations


def load_matrix(
    equations_path: Path,
    matrix_path: Path,
    *,
    limit: int | None = None,
    balance: bool = False,
    skip_self: bool = True,
    shuffle: bool = True,
    seed: int = 42,
) -> list[dict]:
    """Load problems from the full implication matrix.

    The matrix CSV has no header. Cell [i, j] encodes the implication from
    equation i to equation j using values {-4, -3, 3, 4}:
      positive → equation i implies equation j  (answer=True)
      negative → equation i does NOT imply eq j (answer=False)

    Args:
        equations_path: Path to equations.txt (4694 equations, 1-indexed).
        matrix_path:    Path to the implication matrix CSV (4694×4694).
        limit:          Max number of pairs to return. None = all ~22M.
        skip_self:      Skip pairs where i == j (always True, trivial).
        shuffle:        Randomly sample when limit < total pairs.
        seed:           RNG seed for reproducible sampling.
    """
    import pandas as pd

    t0 = time.perf_counter()

    # --- equations ---
    print(f"[dataloader] parsing {equations_path} ...")
    equations = _parse_equations(equations_path)
    n = len(equations)
    print(f"[dataloader] {n} equations loaded")

    # --- matrix ---
    print(f"[dataloader] loading {matrix_path} ({matrix_path.stat().st_size // 1_000_000} MB) ...")
    matrix = pd.read_csv(matrix_path, header=None, dtype=np.int8).to_numpy()
    assert matrix.shape == (n, n), (
        f"Matrix shape {matrix.shape} does not match equation count ({n})"
    )
    print(f"[dataloader] matrix loaded: {matrix.shape}, dtype={matrix.dtype}")

    # --- pair indices ---
    all_i, all_j = np.indices((n, n))
    all_i = all_i.flatten()
    all_j = all_j.flatten()

    if skip_self:
        mask = all_i != all_j
        all_i = all_i[mask]
        all_j = all_j[mask]

    total = len(all_i)

    if shuffle:
        perm = np.random.default_rng(seed).permutation(total)
        all_i = all_i[perm]
        all_j = all_j[perm]

    if limit is not None:
        all_i = all_i[:limit]
        all_j = all_j[:limit]

    # --- build output ---
    answers = matrix[all_i, all_j] > 0

    # --- balanced sampling ---
    if balance:
        rng = np.random.default_rng(seed)
        true_idx = np.where(answers)[0]
        false_idx = np.where(~answers)[0]
        if limit is not None:
            per_class = limit // 2
        else:
            per_class = min(len(true_idx), len(false_idx))
        per_class = min(per_class, len(true_idx), len(false_idx))
        chosen_true = rng.choice(true_idx, size=per_class, replace=False)
        chosen_false = rng.choice(false_idx, size=per_class, replace=False)
        chosen = np.concatenate([chosen_true, chosen_false])
        rng.shuffle(chosen)
        all_i = all_i[chosen]
        all_j = all_j[chosen]
        answers = answers[chosen]

    problems = [
        {
            "id": f"raw_{int(i) + 1:04d}_{int(j) + 1:04d}",
            "index": k,
            "equation1": equations[int(i)],
            "equation2": equations[int(j)],
            "answer": bool(ans),
        }
        for k, (i, j, ans) in enumerate(zip(all_i, all_j, answers), 1)
    ]

    elapsed = time.perf_counter() - t0
    n_true = int(answers.sum())
    n_false = len(answers) - n_true
    print(
        f"[dataloader] {len(problems):,} pairs in {elapsed:.1f}s  "
        f"(true={n_true:,} false={n_false:,}, "
        f"sampled from {total:,} total non-self pairs)"
    )
    return problems


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def load(pcfg: dict, limit: int | None = None) -> list[dict]:
    """Load problems from whichever source is configured.

    Uses matrix mode when ``pcfg`` contains a ``matrix`` key,
    otherwise falls back to JSONL via ``pcfg["input"]``.
    """
    if pcfg.get("matrix"):
        return load_matrix(
            equations_path=Path(pcfg["equations"]),
            matrix_path=Path(pcfg["matrix"]),
            limit=limit,
            balance=pcfg.get("balance", False),
            skip_self=pcfg.get("skip_self", True),
            shuffle=pcfg.get("shuffle", True),
            seed=pcfg.get("sample_seed", 42),
        )
    return load_jsonl(Path(pcfg["input"]), limit=limit)


# ---------------------------------------------------------------------------
# Write helper
# ---------------------------------------------------------------------------

def write_jsonl(problems: list[dict], path: Path) -> None:
    """Write problems to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# CLI — export balanced (or unbalanced) JSONL datasets
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import tomllib

    parser = argparse.ArgumentParser(
        description="Export JSONL dataset from implication matrix",
    )
    parser.add_argument("--config", default="config.toml", help="Path to config.toml")
    parser.add_argument("--balance", action="store_true", help="50/50 TRUE/FALSE balance")
    parser.add_argument("--limit", type=int, default=None, help="Max problems to export")
    parser.add_argument("--output", "-o", required=True, help="Output JSONL path")
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    pcfg = cfg["pipeline"]

    problems = load_matrix(
        equations_path=Path(pcfg["equations"]),
        matrix_path=Path(pcfg["matrix"]),
        limit=args.limit,
        balance=args.balance,
        skip_self=pcfg.get("skip_self", True),
        shuffle=pcfg.get("shuffle", True),
        seed=pcfg.get("sample_seed", 42),
    )

    out = Path(args.output)
    write_jsonl(problems, out)
    n_true = sum(1 for p in problems if p["answer"])
    n_false = len(problems) - n_true
    print(f"[dataloader] wrote {len(problems):,} problems to {out}")
    print(f"[dataloader] TRUE={n_true:,}  FALSE={n_false:,}")
