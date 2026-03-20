# math-vis

Interactive 3D visualizer for the [Equational Theories Project](https://teorth.github.io/equational_theories/) (ETP) 22M implication dataset.

Maps each equation pair into a 300-dim fingerprint vector (150-magma binary tests × 2 equations), reduces to 3D with UMAP/PaCMAP, clusters with HDBSCAN, and renders an interactive scatter plot — either in a native vispy viewer or as a self-contained HTML file.

---

## Setup

**1. Install uv**

Follow the instructions at https://docs.astral.sh/uv/getting-started/installation/

**2. Clone the repo**

```bash
git clone <repo-url>
cd math-vis
```

**3. Install dependencies**

```bash
uv sync
```

**4. Download equations and write config**

```bash
uv run python setup_data.py
```

This downloads `equations.txt` (~500 KB) from the equational_theories repo and writes `config.toml`.

---

## Adding the Implications File

go to `https://teorth.github.io/equational_theories/implications/`

Download the item from this button
![alt text](image.png)

<!-- USER: add your download/install instructions for the implications file here -->

Place the file in `data/`

Then run:

```bash
uv run python setup_data.py
```

The script will detect the CSV, add the `matrix` key to `config.toml`, and confirm you are ready for matrix mode.

> **Note:** Any `.csv` file placed in `data/` is auto-detected. If you have multiple CSVs, the script warns and uses the first one alphabetically.

---

## Native Viewer vs HTML Export

| Mode | Command | Result |
|------|---------|--------|
| Native viewer | `uv run python fingerprint.py` | Opens interactive vispy/PyQt6 window |
| HTML export | `uv run python fingerprint.py --export-html output/vis.html` | Writes self-contained HTML file |

The HTML export is sharable and viewable in any browser with no Python required. The native viewer supports live key controls (see [Controls](#controls-native-viewer)).

---

## Quick Start — Export HTML



1,000 pairs from the matrix (requires implications file):

```bash
uv run python fingerprint.py --max-pairs 1000 --balance --export-html output/vis_1000.html
```

**1,000,000-pair dataset, UMAP fitted on 100k samples:**

```bash
uv run python fingerprint.py --max-pairs 1000000 --fit-sample 100000 --balance --export-html output/vis_1M.html
```

---

## Caching — What Gets Saved and When

All intermediate results are written to `output/` and reused on subsequent runs. Stages are skipped automatically if their output files already exist.

| File | Stage | Notes |
|------|-------|-------|
| `output/magmas_n150_seed42.npz` | 1 — magmas | seconds |
| `output/eq_fingerprints.npy` | 1 — fingerprints | seconds |
| `output/fp_umap_50d.npy` | 2 — UMAP 50d (memmap) | slow — hours for full 22M |
| `output/fp_umap_3d.npy` | 2 — UMAP 3d | included with stage 2 |
| `output/fp_hamming.npy` | 2 — Hamming distances | included with stage 2 |
| `output/fp_answers.npy` | 2 — pair answers | included with stage 2 |
| `output/fp_cluster_labels.npy` | 3 — HDBSCAN labels | minutes |
| `output/fp_boundary_scores.npy` | 3 — boundary scores | included with stage 3 |

**Re-runs without waiting:** Once stage 2 and 3 caches exist, you can freely re-run with different `--subsample`, `--balance`, `--color`, `--export-html`, or display options — those only touch the final rendering step (seconds).

**Force recompute:** Pass `--rebuild` to ignore all caches and rerun every stage.

**JSONL mode caches** are keyed by filename, magma count, seed, reducer, and max-problems — stored under `output/jsonl_cache/`. Changing any of those parameters recomputes automatically; re-running the same command hits cache immediately.

---

## Using `fingerprint.py`

```
uv run python fingerprint.py [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--config PATH` | `config.toml` | Path to config file |
| `--jsonl PATH` | — | Use JSONL input instead of matrix mode |
| `--reducer` | `umap` | Dimensionality reducer: `umap` or `pacmap` |
| `--n-magmas N` | `150` | Number of random magmas for fingerprinting |
| `--max-pairs N` | all | Max pairs to load from matrix |
| `--fit-sample N` | `500000` | Pairs used to fit the UMAP/PaCMAP model |
| `--subsample F` | `1.0` | Fraction of pairs to display (0–1) |
| `--balance` | off | 50/50 TRUE/FALSE sampling |
| `--color MODE` | `answer` | Initial color mode: `answer`, `cluster`, `boundary`, `hamming` |
| `--export-html PATH` | — | Write self-contained HTML instead of opening viewer |
| `--rebuild` | off | Ignore all caches and recompute every stage |
| `--max-problems N` | all | (JSONL mode) Max problems to load |

### Controls — Native Viewer

| Key | Action |
|-----|--------|
| `1` / `2` / `3` / `4` | Switch color mode (Answer / Cluster / Boundary / Hamming) |
| `T` | Cycle filter: all / true-only / false-only pairs |
| `+` / `-` | Point size up / down |
| `R` | Reset camera |
| `S` | Save screenshot → `output/plots/fp_viewer_screenshot.png` |
| `Q` / `Esc` | Quit |

---

## Using `dataloader.py`

Export a JSONL subset from the implication matrix (requires implications file):

```bash
uv run python dataloader.py --output data/subset.jsonl --limit 50000 --balance
uv run python dataloader.py --output data/balanced.jsonl --limit 10000 --balance
```

| Flag | Description |
|------|-------------|
| `--config PATH` | Path to config.toml (default: `config.toml`) |
| `--output / -o PATH` | Output JSONL path (required) |
| `--limit N` | Max problems to export |
| `--balance` | 50/50 TRUE/FALSE balance |

---

## How the System Works

### Magma-Based Fingerprinting

Equation strings can't be compared directly — `x*y = y*x` and `x*(y*z) = (x*y)*z` look nothing alike syntactically but both fail on a random non-commutative magma.

Instead, each equation is evaluated against 150 random finite magmas (binary operation tables over sets of size 2–4). The result is a 150-bit binary vector: 1 if the equation holds on that magma, 0 if it doesn't. Two equations are algebraically similar if and only if their fingerprints overlap significantly. This maps abstract algebra into measurable geometry.

### From Fingerprints to Pairs

For each pair (eq1, eq2), the two 150-bit fingerprints are concatenated into a single 300-dimensional feature vector. The full dataset has ~22M pairs (4694² minus self-pairs).

Stage 2 fits UMAP or PaCMAP on a subsample (default 500k pairs) and transforms all pairs:
- **50-dim output** feeds HDBSCAN for clustering
- **3-dim output** is what you see in the viewer

Stage 3 runs HDBSCAN on the 50-dim space to find dense algebraic clusters. Pairs labeled −1 are noise (no cluster assigned).

### Display and Interpretation

Four color modes are available (keys `1`–`4` in the native viewer):

| Mode | Key | Meaning |
|------|-----|---------|
| **Answer** | `1` | Green = eq1 implies eq2; Red = does not imply |
| **Cluster** | `2` | Tab20 palette — HDBSCAN cluster membership |
| **Boundary** | `3` | Inferno scale — bright = near cluster edge (ambiguous) |
| **Hamming** | `4` | Viridis scale — dark = fingerprints are similar (algebraically close) |

The filter key `T` lets you isolate true implications, false implications, or show all pairs — useful for inspecting the geometry of each class separately.
