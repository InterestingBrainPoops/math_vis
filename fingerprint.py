"""Algebraic fingerprinting pipeline for the ETP 22M problem space.

Maps equational theory problem pairs into a 3D space using model-theoretic
semantics: each equation is evaluated against 150 random finite magmas to
produce a binary fingerprint. Two equations are similar iff they hold on
similar sets of magmas.

Two modes:
  Matrix mode (default) — operates on all ~22M pairs from the implication matrix
  JSONL mode (--jsonl)  — operates on a JSONL problem file (fast proof-of-concept)

Pipeline (all stages cache to output/ and skip on re-run):
  Stage 1 — Fingerprint equations × magmas → (N_eq, N_magmas) uint8
  Stage 2 — Build pair features lazily + UMAP/PaCMAP (50d cluster, 3d viz)
  Stage 3 — HDBSCAN on 50-dim (or 3d for small N) coords
  Stage 4 — Native vispy 3D viewer (color: answer / cluster / boundary / hamming)

Usage:
    uv run python fingerprint.py --balance                                         # full 22M matrix run
    uv run python fingerprint.py --jsonl data/normal.jsonl --balance               # 1K JSONL proof-of-concept
    uv run python fingerprint.py --jsonl data/normal.jsonl --max-problems 1000 --balance --reducer pacmap
    uv run python fingerprint.py --subsample 0.1 --balance                         # quick viewer (cached)
    uv run python fingerprint.py --n-magmas 200 --balance --rebuild                # more magmas, recompute
    uv run python fingerprint.py --jsonl data/normal.jsonl --balance --export-html output/fp.html

Controls:
    1 / 2 / 3 / 4   Switch color mode (Answer / Cluster / Boundary / Hamming)
    + / -           Point size up / down
    R               Reset camera
    S               Save screenshot → output/plots/fp_viewer_screenshot.png
    Q / Esc         Quit
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# AST nodes
# ---------------------------------------------------------------------------

class Var:
    __slots__ = ("name",)
    def __init__(self, name: str) -> None:
        self.name = name


class Op:
    __slots__ = ("left", "right")
    def __init__(self, left, right) -> None:
        self.left = left
        self.right = right


# ---------------------------------------------------------------------------
# Parser  (recursive descent, handles left-assoc * with parens)
#
# Grammar:
#   equation → expr '=' expr
#   expr     → atom ('*' atom)*      (left-associative)
#   atom     → var | '(' expr ')'
#   var      → [a-z]
# ---------------------------------------------------------------------------

def _parse_expr(tokens: list[str], pos: int):
    node, pos = _parse_atom(tokens, pos)
    while pos < len(tokens) and tokens[pos] == "*":
        pos += 1
        right, pos = _parse_atom(tokens, pos)
        node = Op(node, right)
    return node, pos


def _parse_atom(tokens: list[str], pos: int):
    tok = tokens[pos]
    if tok == "(":
        pos += 1
        node, pos = _parse_expr(tokens, pos)
        assert tokens[pos] == ")", f"expected ')' at position {pos}"
        return node, pos + 1
    assert tok.isalpha() and tok.islower(), f"expected variable at {pos}, got {tok!r}"
    return Var(tok), pos + 1


def _collect_vars(node) -> set[str]:
    if isinstance(node, Var):
        return {node.name}
    return _collect_vars(node.left) | _collect_vars(node.right)


def parse_equation(eq_str: str):
    """Parse 'lhs = rhs' → (lhs_ast, rhs_ast, sorted_variable_names)."""
    tokens = [c for c in eq_str if not c.isspace()]
    eq_pos = tokens.index("=")
    lhs, _ = _parse_expr(tokens[:eq_pos], 0)
    rhs, _ = _parse_expr(tokens[eq_pos + 1:], 0)
    vars_ = sorted(_collect_vars(lhs) | _collect_vars(rhs))
    return lhs, rhs, vars_


# ---------------------------------------------------------------------------
# Evaluation (vectorized over all variable assignments)
# ---------------------------------------------------------------------------

def _eval_node(node, var_idx: dict, assignments: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Evaluate AST node for all assignments → (N,) int array."""
    if isinstance(node, Var):
        return assignments[:, var_idx[node.name]]
    left  = _eval_node(node.left,  var_idx, assignments, table)
    right = _eval_node(node.right, var_idx, assignments, table)
    return table[left, right]   # numpy fancy indexing


def evaluate(lhs, rhs, vars_: list[str], table: np.ndarray) -> bool:
    """True iff the equation holds for ALL variable assignments in this magma."""
    s = table.shape[0]
    k = len(vars_)
    # all s^k assignments — shape (s^k, k)
    assignments = np.array(
        list(itertools.product(range(s), repeat=k)), dtype=np.intp
    )
    var_idx = {v: i for i, v in enumerate(vars_)}
    lhs_vals = _eval_node(lhs, var_idx, assignments, table)
    rhs_vals = _eval_node(rhs, var_idx, assignments, table)
    return bool(np.all(lhs_vals == rhs_vals))


# ---------------------------------------------------------------------------
# Magma generation / persistence
# ---------------------------------------------------------------------------

def _generate_or_load_magmas(
    n_magmas: int,
    seed: int,
    cache_path: Path | None = None,
) -> list[np.ndarray]:
    """Return n_magmas random magmas, loading from disk cache if available.

    Cache file: output/magmas_n<N>_seed<S>.npz
    If cache_path is None, magmas are generated fresh every call.
    """
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        n = int(data["n"])
        magmas = [data[f"m{i}"].astype(np.intp) for i in range(n)]
        sizes = [m.shape[0] for m in magmas]
        print(f"[magmas] loaded {n} cached magmas from {cache_path.name}  "
              f"(sizes 2×{sizes.count(2)}  3×{sizes.count(3)}  4×{sizes.count(4)})")
        return magmas

    rng = np.random.default_rng(seed)
    counts = [n_magmas // 3 + (1 if i < n_magmas % 3 else 0) for i in range(3)]
    magmas: list[np.ndarray] = []
    for cnt, size in zip(counts, [2, 3, 4]):
        for _ in range(cnt):
            magmas.append(rng.integers(0, size, size=(size, size)).astype(np.intp))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, n=np.array(len(magmas)),
                 **{f"m{i}": m for i, m in enumerate(magmas)})
        print(f"[magmas] generated {len(magmas)} magmas → {cache_path.name}  "
              f"({counts[0]}×size2  {counts[1]}×size3  {counts[2]}×size4)")
    else:
        print(f"[magmas] generated {len(magmas)} magmas (no cache)  "
              f"({counts[0]}×size2  {counts[1]}×size3  {counts[2]}×size4)")
    return magmas


# ---------------------------------------------------------------------------
# Stage 1 — Equation fingerprinting
# ---------------------------------------------------------------------------

def stage1_fingerprint(
    equations_path: Path,
    n_magmas: int,
    seed: int,
    cache_path: Path,
    magmas_cache_path: Path | None = None,
) -> np.ndarray:
    """Fingerprint each equation against n_magmas random magmas.

    Returns (n_equations, n_magmas) uint8 — 1 if equation holds, 0 otherwise.
    """
    if cache_path.exists():
        print(f"[s1] loading cached fingerprints from {cache_path}")
        return np.load(cache_path)

    # ── parse equations ──────────────────────────────────────────────────
    from dataloader import _parse_equations
    eq_strings = _parse_equations(equations_path)
    n_eq = len(eq_strings)
    print(f"[s1] parsing {n_eq} equations ...")
    parsed = [parse_equation(eq) for eq in tqdm(eq_strings, desc="  parsing")]

    # ── generate / load magmas ───────────────────────────────────────────
    magmas = _generate_or_load_magmas(n_magmas, seed, magmas_cache_path)
    actual_m = len(magmas)

    # ── evaluate ─────────────────────────────────────────────────────────
    fp = np.zeros((n_eq, actual_m), dtype=np.uint8)
    print(f"[s1] fingerprinting {n_eq} equations × {actual_m} magmas ...")
    for i, (lhs, rhs, vars_) in enumerate(tqdm(parsed, desc="  equations")):
        for j, table in enumerate(magmas):
            if evaluate(lhs, rhs, vars_, table):
                fp[i, j] = 1

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, fp)
    print(f"[s1] saved {cache_path}  ({fp.nbytes / 1_000:.0f} KB, shape {fp.shape})")
    return fp


# ---------------------------------------------------------------------------
# Stage 2 — Pair features + UMAP (50d cluster, 3d viz)
# ---------------------------------------------------------------------------

def stage2_umap(
    eq_fp: np.ndarray,
    matrix: np.ndarray,
    fit_sample: int,
    seed: int,
    path_50d: Path,
    path_3d: Path,
    path_hamming: Path,
    path_answers: Path,
    rebuild: bool,
    max_pairs: int | None = None,
    reducer_type: str = "umap",
):
    """Build pair indices, fit reducer on subsample, transform all pairs lazily.

    reducer_type: "umap" or "pacmap"
    Returns (eq1_idx, eq2_idx, answers, coords_3d, hamming).
    """
    n_eq = matrix.shape[0]
    n_fp = eq_fp.shape[1]      # number of magmas (feature dim per equation)

    # ── pair indices ──────────────────────────────────────────────────────
    print(f"[s2] building pair indices for {n_eq}×{n_eq} matrix ...")
    t0 = time.perf_counter()
    ii, jj = np.indices((n_eq, n_eq), dtype=np.int32)
    mask = ii.ravel() != jj.ravel()
    eq1_idx = ii.ravel()[mask]
    eq2_idx = jj.ravel()[mask]
    del ii, jj, mask
    answers = (matrix[eq1_idx, eq2_idx] > 0)
    n = len(eq1_idx)
    print(f"[s2] {n:,} pairs  ({time.perf_counter() - t0:.1f}s)")

    if max_pairs is not None and max_pairs < n:
        rng_sub = np.random.default_rng(seed + 99)
        keep = rng_sub.choice(n, size=max_pairs, replace=False)
        keep.sort()
        eq1_idx = eq1_idx[keep]
        eq2_idx = eq2_idx[keep]
        answers = answers[keep]
        n = len(keep)
        print(f"[s2] random sample: {n:,} pairs")

    # cache answers alongside coords so they always match on reload
    if path_3d.exists() and path_hamming.exists() and path_answers.exists() and not rebuild:
        print(f"[s2] loading cached 3d + hamming ...")
        coords_3d = np.load(path_3d)
        hamming   = np.load(path_hamming)
        answers   = np.load(path_answers)
        return eq1_idx, eq2_idx, answers, coords_3d, hamming

    # ── build fit subsample ───────────────────────────────────────────────
    rng = np.random.default_rng(seed)
    actual_fit = min(fit_sample, n)
    fit_idx = rng.choice(n, size=actual_fit, replace=False)
    fit_idx.sort()
    print(f"[s2] building fit features ({actual_fit:,} pairs x {2*n_fp} dims) ...")
    fit_fp = np.hstack([
        eq_fp[eq1_idx[fit_idx]].astype(np.float32),
        eq_fp[eq2_idx[fit_idx]].astype(np.float32),
    ])   # (actual_fit, 2*n_fp)

    # ── fit reducers ──────────────────────────────────────────────────────
    cluster_dims = min(50, 2 * n_fp - 1)   # PCA inside PaCMAP requires n_components < feature_dim
    if reducer_type == "pacmap":
        import pacmap
        n_nb = min(10, actual_fit - 1)
        reducer_cluster = pacmap.PaCMAP(n_components=cluster_dims, n_neighbors=n_nb, distance="angular", verbose=True)
        reducer_viz     = pacmap.PaCMAP(n_components=3,  n_neighbors=n_nb, distance="angular", verbose=True)
        print(f"[s2] fitting PaCMAP-cluster (50d) on {actual_fit:,} pairs ...")
        t0 = time.perf_counter()
        reducer_cluster.fit_transform(fit_fp)
        print(f"[s2] cluster fit done  ({time.perf_counter() - t0:.1f}s)")
        print(f"[s2] fitting PaCMAP-viz (3d) on {actual_fit:,} pairs ...")
        t0 = time.perf_counter()
        reducer_viz.fit_transform(fit_fp)
        print(f"[s2] viz fit done  ({time.perf_counter() - t0:.1f}s)")
    else:
        import umap as umap_lib
        reducer_cluster = umap_lib.UMAP(
            n_components=50, min_dist=0.0, metric="cosine",
            n_neighbors=15, n_jobs=-1, n_epochs=200, verbose=True,
        )
        reducer_viz = umap_lib.UMAP(
            n_components=3, min_dist=0.05, metric="cosine",
            n_neighbors=15, n_jobs=-1, n_epochs=200, verbose=True,
        )
        print(f"[s2] fitting UMAP-cluster (50d) on {actual_fit:,} pairs ...")
        t0 = time.perf_counter()
        reducer_cluster.fit(fit_fp)
        print(f"[s2] cluster fit done  ({time.perf_counter() - t0:.1f}s)")
        print(f"[s2] fitting UMAP-viz (3d) on {actual_fit:,} pairs ...")
        t0 = time.perf_counter()
        reducer_viz.fit(fit_fp)
        print(f"[s2] viz fit done  ({time.perf_counter() - t0:.1f}s)")

    # ── transform all pairs in 8 chunks ──────────────────────────────────
    # Use memmap for 50d (4.4 GB) so we never hold it all in RAM at once.
    n_chunks = 8
    chunk_size = max(1, (n + n_chunks - 1) // n_chunks)

    actual_cluster_dims = cluster_dims if reducer_type == "pacmap" else 50
    path_50d.parent.mkdir(parents=True, exist_ok=True)
    coords_50d_mm = np.lib.format.open_memmap(
        path_50d, mode="w+", dtype=np.float32, shape=(n, actual_cluster_dims)
    )
    coords_3d = np.empty((n, 3), dtype=np.float32)
    hamming   = np.empty(n, dtype=np.float32)

    print(f"[s2] transforming {n:,} pairs in {n_chunks} chunks ({reducer_type}) ...")
    t0 = time.perf_counter()
    for k, start in enumerate(range(0, n, chunk_size)):
        end = min(start + chunk_size, n)
        print(f"  chunk {k+1}/{n_chunks}: [{start:,} - {end:,}]  "
              f"({time.perf_counter() - t0:.0f}s elapsed)")
        chunk_fp = np.hstack([
            eq_fp[eq1_idx[start:end]].astype(np.float32),
            eq_fp[eq2_idx[start:end]].astype(np.float32),
        ])
        if reducer_type == "pacmap":
            coords_50d_mm[start:end] = reducer_cluster.transform(chunk_fp, basis=fit_fp)
            coords_3d[start:end]     = reducer_viz.transform(chunk_fp, basis=fit_fp)
        else:
            coords_50d_mm[start:end] = reducer_cluster.transform(chunk_fp)
            coords_3d[start:end]     = reducer_viz.transform(chunk_fp)
        hamming[start:end] = (
            eq_fp[eq1_idx[start:end]] != eq_fp[eq2_idx[start:end]]
        ).sum(axis=1).astype(np.float32)
    print(f"[s2] transform done  ({time.perf_counter() - t0:.1f}s)")

    del coords_50d_mm   # flush memmap to disk
    path_3d.parent.mkdir(parents=True, exist_ok=True)
    np.save(path_3d, coords_3d)
    np.save(path_hamming, hamming)
    np.save(path_answers, answers)
    print(f"[s2] cached {path_3d.name}  +  {path_hamming.name}  +  {path_answers.name}")

    return eq1_idx, eq2_idx, answers, coords_3d, hamming


# ---------------------------------------------------------------------------
# Stage 3 — HDBSCAN on 50-dim coords
# ---------------------------------------------------------------------------

def stage3_hdbscan(
    path_50d: Path,
    path_labels: Path,
    path_boundary: Path,
    rebuild: bool,
    min_cluster_size: int = 500,
    min_samples: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster the 50-dim UMAP coords with HDBSCAN.

    Returns (labels, boundary_scores).
    labels:          int32, -1 = noise
    boundary_scores: float32, 0 = definite cluster member, 1 = ambiguous
    """
    if path_labels.exists() and path_boundary.exists() and not rebuild:
        print(f"[s3] loading cached cluster labels + boundary scores ...")
        return np.load(path_labels), np.load(path_boundary)

    import hdbscan as hdbscan_lib

    print(f"[s3] loading 50-dim coords from {path_50d} ...")
    coords_50d = np.load(path_50d)   # (N, 50) float32 — may be large
    n = len(coords_50d)
    print(f"[s3] HDBSCAN on {n:,} × 50  "
          f"(min_cluster_size={min_cluster_size}, min_samples={min_samples}) ...")
    print(f"[s3] note: for N=22M this may take 30–90 min")

    t0 = time.perf_counter()
    clusterer = hdbscan_lib.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    labels = clusterer.fit_predict(coords_50d).astype(np.int32)
    del coords_50d
    print(f"[s3] HDBSCAN done  ({time.perf_counter() - t0:.1f}s)")

    n_clusters = int(labels.max()) + 1
    n_noise    = int((labels == -1).sum())
    print(f"[s3] {n_clusters} clusters  |  noise={n_noise / n:.1%} ({n_noise:,}/{n:,})")
    if n_clusters > 0:
        sizes = np.bincount(labels[labels >= 0], minlength=n_clusters)
        top5  = np.argsort(sizes)[::-1][:5]
        print(f"[s3] top-5 cluster sizes: {[int(sizes[i]) for i in top5]}")

    # boundary score: 1 - strength of assignment (0 = definite, 1 = ambiguous)
    boundary = (1.0 - clusterer.probabilities_).astype(np.float32)

    path_labels.parent.mkdir(parents=True, exist_ok=True)
    np.save(path_labels, labels)
    np.save(path_boundary, boundary)
    print(f"[s3] cached labels + boundary scores")

    return labels, boundary


# ---------------------------------------------------------------------------
# Stage 4 — Color helpers + vispy viewer
# ---------------------------------------------------------------------------

def answer_colors(answers: np.ndarray) -> np.ndarray:
    """TRUE → green, FALSE → red, RGBA float32."""
    colors = np.empty((len(answers), 4), dtype=np.float32)
    colors[ answers] = [0.10, 0.85, 0.35, 0.55]
    colors[~answers] = [0.90, 0.20, 0.15, 0.55]
    return colors


def scalar_colors(values: np.ndarray, cmap: str = "viridis") -> np.ndarray:
    """Map scalar values → RGBA float32 via a vispy colormap."""
    from vispy.color import get_colormap
    cm = get_colormap(cmap)
    vmin, vmax = float(values.min()), float(values.max())
    normed = (values - vmin) / max(vmax - vmin, 1e-9)
    rgba = cm[normed.astype(np.float32)].rgba.astype(np.float32)
    rgba[:, 3] = 0.55
    return rgba


def _rgba_to_hex(rgba: np.ndarray) -> list[str]:
    """Convert (N,4) float32 RGBA [0,1] → list of '#rrggbbaa' hex strings."""
    u8 = (rgba * 255).clip(0, 255).astype(np.uint8)
    return ['#{:02x}{:02x}{:02x}{:02x}'.format(r, g, b, a) for r, g, b, a in u8]


def cluster_colors(labels: np.ndarray) -> np.ndarray:
    """HDBSCAN cluster labels → RGBA float32.  Noise (-1) → transparent gray."""
    import matplotlib.pyplot as plt
    n_clusters = int(labels.max()) + 1
    n_clusters = max(n_clusters, 1)
    cmap   = plt.get_cmap("tab20", n_clusters)
    # build a palette array then vectorized-index into it
    palette = np.array([cmap(c / max(n_clusters - 1, 1)) for c in range(n_clusters)],
                       dtype=np.float32)
    rgba = np.empty((len(labels), 4), dtype=np.float32)
    valid = labels >= 0
    rgba[valid]  = palette[labels[valid]]
    rgba[valid, 3] = 0.55
    rgba[~valid] = [0.5, 0.5, 0.5, 0.25]   # noise = dim gray
    return rgba


def launch_fp(
    positions: np.ndarray,
    color_arrays: dict[str, np.ndarray],
    answers: np.ndarray,
    *,
    initial_mode: str = "answer",
    plots_dir: Path | None = None,
) -> None:
    """Open the native vispy 3D scatter window with keys 1–4 for color modes."""
    import vispy
    vispy.use("PyQt6")
    from vispy import app, scene

    # pre-compute per-filter masks (bool arrays into the full N positions)
    _filters = ["both", "true", "false"]
    _masks   = {
        "both":  np.ones(len(positions), dtype=bool),
        "true":  answers.astype(bool),
        "false": ~answers.astype(bool),
    }

    N     = len(positions)
    modes = list(color_arrays.keys())
    state = {
        "mode":   initial_mode if initial_mode in modes else modes[0],
        "size":   1.5,
        "filter": "both",   # cycles: both → true → false → both
    }

    canvas = scene.SceneCanvas(
        title=(
            f"ETP Fingerprint Space — {N:,} pairs  |  "
            "1-4=color  T=filter  +/-=size  R=reset  S=screenshot  Q=quit"
        ),
        size=(1600, 1000),
        bgcolor="#0d0d14",
        show=True,
    )
    view = canvas.central_widget.add_view()
    view.camera = scene.cameras.TurntableCamera(fov=45, distance=6, elevation=20, azimuth=30)

    scatter = scene.visuals.Markers(antialias=0)
    view.add(scatter)

    mode_labels = {m: m.replace("_", " ").title() for m in modes}
    legend = scene.visuals.Text(
        "",
        color="white",
        font_size=11,
        anchor_x="left",
        anchor_y="top",
        parent=canvas.scene,
    )
    legend.transform = scene.transforms.STTransform(translate=(10, 20))

    def _update():
        mask = _masks[state["filter"]]
        pts  = positions[mask]
        cols = color_arrays[state["mode"]][mask]
        scatter.set_data(pts, face_color=cols, size=state["size"], edge_width=0)
        n_shown = int(mask.sum())
        legend.text = (
            f"Color: {mode_labels[state['mode']]}  |  "
            f"Filter: {state['filter']}  |  "
            f"{n_shown:,} / {N:,} points  |  size={state['size']:.1f}"
        )
        canvas.update()

    _update()

    @canvas.events.key_press.connect
    def on_key(event):
        key = event.key.name if hasattr(event.key, "name") else str(event.key)
        changed = True
        if   key == "1" and len(modes) >= 1:
            state["mode"] = modes[0]
        elif key == "2" and len(modes) >= 2:
            state["mode"] = modes[1]
        elif key == "3" and len(modes) >= 3:
            state["mode"] = modes[2]
        elif key == "4" and len(modes) >= 4:
            state["mode"] = modes[3]
        elif key == "T":
            idx = _filters.index(state["filter"])
            state["filter"] = _filters[(idx + 1) % len(_filters)]
            print(f"[viewer] filter -> {state['filter']}")
        elif key in ("+", "="):
            state["size"] = min(state["size"] + 0.5, 8.0)
        elif key == "-":
            state["size"] = max(state["size"] - 0.5, 0.5)
        elif key == "R":
            view.camera.reset()
            changed = False
        elif key == "S":
            out = (plots_dir or Path(".")) / "fp_viewer_screenshot.png"
            canvas.update()
            img = canvas.render()
            import imageio
            imageio.imwrite(str(out), img)
            print(f"[viewer] screenshot → {out}")
            changed = False
        elif key in ("Q", "Escape"):
            app.quit()
            return
        else:
            changed = False
        if changed:
            _update()

    print(f"\n[viewer] window open — {N:,} points")
    print(f"  1/2/3/4 -> color mode ({' / '.join(modes)})")
    print(f"  T       -> filter (both / true only / false only)")
    print(f"  + / -   -> point size  |  R -> reset camera  |  S -> screenshot  |  Q -> quit\n")
    app.run()


# ---------------------------------------------------------------------------
# HTML export
# ---------------------------------------------------------------------------

def export_html(
    positions: np.ndarray,               # (N, 3) float32
    color_arrays: dict[str, np.ndarray], # keys: answer, cluster, boundary
    answers: np.ndarray,                 # (N,) bool
    out_path: Path,
) -> None:
    """Export an interactive self-contained HTML viewer for the fingerprint space."""
    import json

    N = len(positions)
    if N > 500_000:
        print(f"[export_html] warning: {N:,} points → large file; consider --subsample")

    print(f"[export_html] serialising {N:,} points ...")
    pos_r     = np.round(positions, 4)
    x_js      = json.dumps(pos_r[:, 0].tolist())
    y_js      = json.dumps(pos_r[:, 1].tolist())
    z_js      = json.dumps(pos_r[:, 2].tolist())
    ans_js    = json.dumps(answers.tolist())
    colors_js = json.dumps({k: _rgba_to_hex(v) for k, v in color_arrays.items()})

    n_true  = int(answers.sum())
    n_false = N - n_true
    title      = f"ETP Fingerprint Space \u2014 {N:,} pairs"
    stats_init = f"{N:,} / {N:,} ({n_true:,} true, {n_false:,} false)"

    # Template uses PLACEHOLDER tokens so we avoid f-string escaping of CSS/JS braces.
    template = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>TITLE_PLACEHOLDER</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0d0d14; color: #ccc; font-family: monospace; font-size: 13px;
       display: flex; flex-direction: column; height: 100vh; }
#docs { padding: 10px 16px; background: #131320; border-bottom: 1px solid #2a2a40; line-height: 1.6; }
#docs h2 { font-size: 14px; color: #aaf; margin-bottom: 4px; }
#docs p { color: #999; font-size: 12px; }
#controls { display: flex; align-items: center; gap: 8px; padding: 8px 12px;
            background: #0d0d14; border-bottom: 1px solid #2a2a40; flex-wrap: wrap; }
button { background: #1e1e30; color: #aaa; border: 1px solid #3a3a55; padding: 4px 12px;
         cursor: pointer; border-radius: 3px; font-size: 12px; font-family: monospace; }
button:hover { background: #2a2a44; color: #eee; }
button.active { background: #3a3a70; color: #ddf; border-color: #7070cc; }
.sep { color: #444; padding: 0 4px; }
#stats { margin-left: auto; color: #778; font-size: 11px; }
#plot { flex: 1; }
</style>
</head>
<body>
<div id="docs">
  <h2>TITLE_PLACEHOLDER</h2>
  <p>
    Each point is an ordered equation pair (eq1, eq2) from the ETP problem space.
    The 3 axes are UMAP projections of 300-dim binary fingerprint vectors
    (each equation evaluated against 150 random finite magmas).
    Two equations are similar iff they hold on similar sets of magmas.
  </p>
  <p>
    <strong>Filter:</strong> All = all pairs &nbsp;|&nbsp;
    TRUE = pairs where eq1 &rarr; eq2 holds &nbsp;|&nbsp;
    FALSE = pairs where it does not hold.<br>
    <strong>Color &rarr; Answer:</strong> green = TRUE, red = FALSE &nbsp;|&nbsp;
    <strong>Color &rarr; Cluster:</strong> HDBSCAN cluster ID (gray = noise) &nbsp;|&nbsp;
    <strong>Color &rarr; Boundary:</strong> dark = definite cluster member, bright = ambiguous boundary point
  </p>
</div>
<div id="controls">
  <button id="filter-both"  class="active" onclick="applyFilter('both',  currentColor)">All pairs</button>
  <button id="filter-true"           onclick="applyFilter('true',  currentColor)">TRUE only</button>
  <button id="filter-false"          onclick="applyFilter('false', currentColor)">FALSE only</button>
  <span class="sep">|</span>
  <button id="color-answer"  class="active" onclick="setColor('answer')">Answer</button>
  <button id="color-cluster"         onclick="setColor('cluster')">Cluster</button>
  <button id="color-boundary"        onclick="setColor('boundary')">Boundary</button>
  <span id="stats">STATS_PLACEHOLDER</span>
</div>
<div id="plot"></div>
<script>
const X=X_PLACEHOLDER;
const Y=Y_PLACEHOLDER;
const Z=Z_PLACEHOLDER;
const ANS=ANS_PLACEHOLDER;
const COLORS=COLORS_PLACEHOLDER;

let currentFilter='both';
let currentColor='answer';

const layout={
  paper_bgcolor:'#0d0d14',
  scene:{
    bgcolor:'#13131f',
    xaxis:{color:'#555',title:'UMAP-1'},
    yaxis:{color:'#555',title:'UMAP-2'},
    zaxis:{color:'#555',title:'UMAP-3'}
  },
  font:{color:'#ccc',family:'monospace'},
  margin:{l:0,r:0,t:0,b:0}
};

const config={responsive:true};

function getIndices(filter){
  if(filter==='both') return null;
  const target=filter==='true';
  const idx=[];
  for(let i=0;i<ANS.length;i++){
    if(ANS[i]===target) idx.push(i);
  }
  return idx;
}

function updateStats(indices){
  const total=ANS.length;
  const shown=indices?indices.length:total;
  const nTrue=indices?indices.filter(i=>ANS[i]).length:ANS.filter(Boolean).length;
  const nFalse=shown-nTrue;
  document.getElementById('stats').textContent=
    shown.toLocaleString()+' / '+total.toLocaleString()+
    ' ('+nTrue.toLocaleString()+' true, '+nFalse.toLocaleString()+' false)';
}

function updateButtons(){
  ['both','true','false'].forEach(f=>{
    document.getElementById('filter-'+f).classList.toggle('active',f===currentFilter);
  });
  ['answer','cluster','boundary'].forEach(c=>{
    document.getElementById('color-'+c).classList.toggle('active',c===currentColor);
  });
}

function applyFilter(filter,color){
  currentFilter=filter;
  currentColor=color;
  const indices=getIndices(filter);
  let x,y,z,colors;
  if(indices===null){
    x=X;y=Y;z=Z;colors=COLORS[color];
  }else{
    x=indices.map(i=>X[i]);
    y=indices.map(i=>Y[i]);
    z=indices.map(i=>Z[i]);
    colors=indices.map(i=>COLORS[color][i]);
  }
  Plotly.react('plot',[{
    type:'scatter3d',mode:'markers',
    x,y,z,
    marker:{color:colors,size:2,opacity:0.7,line:{width:0}}
  }],layout,config);
  updateStats(indices);
  updateButtons();
}

function setColor(color){
  currentColor=color;
  const indices=getIndices(currentFilter);
  const colors=indices?indices.map(i=>COLORS[color][i]):COLORS[color];
  Plotly.restyle('plot',{'marker.color':[colors]});
  updateButtons();
}

applyFilter('both','answer');
</script>
</body>
</html>
"""

    html = (template
        .replace('TITLE_PLACEHOLDER', title)
        .replace('STATS_PLACEHOLDER', stats_init)
        .replace('X_PLACEHOLDER', x_js)
        .replace('Y_PLACEHOLDER', y_js)
        .replace('Z_PLACEHOLDER', z_js)
        .replace('ANS_PLACEHOLDER', ans_js)
        .replace('COLORS_PLACEHOLDER', colors_js)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding='utf-8')
    print(f"[export_html] written \u2192 {out_path}  ({out_path.stat().st_size / 1_000:.0f} KB)")


# ---------------------------------------------------------------------------
# JSONL mode — fast proof-of-concept on a small problem file
# ---------------------------------------------------------------------------

def run_jsonl(
    jsonl_path: Path,
    max_problems: int | None,
    n_magmas: int,
    seed: int,
    reducer_type: str,
    cache_dir: Path | None = None,
    rebuild: bool = False,
    magmas_cache_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fingerprint + embed all problems in a JSONL file.

    Returns (coords_3d, answers, labels, boundary, hamming) — one row per problem.
    Fast enough for tens-of-thousands of problems in a few minutes.

    Results are cached under cache_dir/<stem>_mag<N>_seed<S>_<reducer>[_n<max>]/:
      fingerprints.npz  — eq_fp, eq1_ids, eq2_ids, answers, hamming
      coords_3d.npy     — 3-D embedding
      clustering.npz    — labels, boundary
    """
    import json
    import hdbscan as hdbscan_lib

    # ── cache paths ───────────────────────────────────────────────────────
    if cache_dir is not None:
        tag = f"{jsonl_path.stem}_mag{n_magmas}_seed{seed}_{reducer_type}"
        if max_problems is not None:
            tag += f"_n{max_problems}"
        run_cache = cache_dir / tag
        run_cache.mkdir(parents=True, exist_ok=True)
        cache_fp_path      = run_cache / "fingerprints.npz"
        cache_3d_path      = run_cache / "coords_3d.npy"
        cache_cluster_path = run_cache / "clustering.npz"
        print(f"[jsonl] cache dir: {run_cache}")
    else:
        cache_fp_path = cache_3d_path = cache_cluster_path = None

    # ── load problems ─────────────────────────────────────────────────────
    problems = []
    with open(jsonl_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_problems is not None and i >= max_problems:
                break
            problems.append(json.loads(line))
    n = len(problems)
    print(f"[jsonl] {n} problems loaded from {jsonl_path.name}")

    # ── stage 1: fingerprints ─────────────────────────────────────────────
    if cache_fp_path is not None and cache_fp_path.exists() and not rebuild:
        print(f"[jsonl] loading cached fingerprints from {cache_fp_path.name} ...")
        data    = np.load(cache_fp_path)
        eq_fp   = data["eq_fp"]
        eq1_ids = data["eq1_ids"]
        eq2_ids = data["eq2_ids"]
        answers = data["answers"].astype(bool)
        hamming = data["hamming"]
    else:
        # ── collect unique equations ──────────────────────────────────────
        eq_index: dict[str, int] = {}
        for p in problems:
            for eq in (p["equation1"], p["equation2"]):
                if eq not in eq_index:
                    eq_index[eq] = len(eq_index)
        eq_strings = list(eq_index.keys())
        print(f"[jsonl] {len(eq_strings)} unique equations")

        # ── generate / load magmas ────────────────────────────────────────
        magmas = _generate_or_load_magmas(n_magmas, seed, magmas_cache_path)
        actual_m = len(magmas)

        # ── fingerprint unique equations ──────────────────────────────────
        print(f"[jsonl] fingerprinting {len(eq_strings)} equations × {actual_m} magmas ...")
        parsed = [parse_equation(eq) for eq in tqdm(eq_strings, desc="  parsing")]
        eq_fp = np.zeros((len(eq_strings), actual_m), dtype=np.uint8)
        for i, (lhs, rhs, vars_) in enumerate(tqdm(parsed, desc="  fingerprinting")):
            for j, table in enumerate(magmas):
                if evaluate(lhs, rhs, vars_, table):
                    eq_fp[i, j] = 1

        eq1_ids = np.array([eq_index[p["equation1"]] for p in problems], dtype=np.int32)
        eq2_ids = np.array([eq_index[p["equation2"]] for p in problems], dtype=np.int32)
        answers = np.array([p["answer"] for p in problems], dtype=bool)
        hamming = (eq_fp[eq1_ids] != eq_fp[eq2_ids]).sum(axis=1).astype(np.float32)

        if cache_fp_path is not None:
            np.savez(cache_fp_path, eq_fp=eq_fp, eq1_ids=eq1_ids, eq2_ids=eq2_ids,
                     answers=answers, hamming=hamming)
            print(f"[jsonl] cached fingerprints → {cache_fp_path.name}")

    pair_fp = np.hstack([
        eq_fp[eq1_ids].astype(np.float32),
        eq_fp[eq2_ids].astype(np.float32),
    ])   # (n, 2*actual_m)

    # ── stage 2: embedding ────────────────────────────────────────────────
    if cache_3d_path is not None and cache_3d_path.exists() and not rebuild:
        print(f"[jsonl] loading cached embedding from {cache_3d_path.name} ...")
        coords_3d = np.load(cache_3d_path)
    else:
        print(f"[jsonl] embedding {n} pairs -> 3D using {reducer_type} ...")
        t0 = time.perf_counter()
        if reducer_type == "pacmap":
            import pacmap
            n_neighbors = min(10, n - 1)
            reducer = pacmap.PaCMAP(n_components=3, n_neighbors=n_neighbors, distance="angular", verbose=True)
            coords_3d = reducer.fit_transform(pair_fp).astype(np.float32)
        else:
            import umap as umap_lib
            n_neighbors = min(15, n - 1)
            reducer = umap_lib.UMAP(
                n_components=3, min_dist=0.05, metric="cosine",
                n_neighbors=n_neighbors, n_jobs=-1, n_epochs=200, verbose=True,
            )
            coords_3d = reducer.fit_transform(pair_fp).astype(np.float32)
        print(f"[jsonl] embedding done  ({time.perf_counter() - t0:.1f}s)")

        if cache_3d_path is not None:
            np.save(cache_3d_path, coords_3d)
            print(f"[jsonl] cached embedding → {cache_3d_path.name}")

    # ── stage 3: clustering ───────────────────────────────────────────────
    if cache_cluster_path is not None and cache_cluster_path.exists() and not rebuild:
        print(f"[jsonl] loading cached clustering from {cache_cluster_path.name} ...")
        data     = np.load(cache_cluster_path)
        labels   = data["labels"].astype(np.int32)
        boundary = data["boundary"].astype(np.float32)
    else:
        min_cs = max(5, n // 50)
        print(f"[jsonl] HDBSCAN (min_cluster_size={min_cs}) ...")
        clusterer = hdbscan_lib.HDBSCAN(min_cluster_size=min_cs, min_samples=3)
        labels   = clusterer.fit_predict(coords_3d).astype(np.int32)
        boundary = (1.0 - clusterer.probabilities_).astype(np.float32)

        if cache_cluster_path is not None:
            np.savez(cache_cluster_path, labels=labels, boundary=boundary)
            print(f"[jsonl] cached clustering → {cache_cluster_path.name}")

    n_clusters = int(labels.max()) + 1
    n_noise    = int((labels == -1).sum())
    print(f"[jsonl] {n_clusters} clusters  |  noise={n_noise/n:.1%}  ({n_noise}/{n})")

    return coords_3d, answers, labels, boundary, hamming


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import tomllib

    parser = argparse.ArgumentParser(
        description="Algebraic fingerprinting — ETP 22M problem space mapping"
    )
    parser.add_argument("--config",       type=Path, default=Path("config.toml"))
    # JSONL mode
    parser.add_argument("--jsonl",        type=Path, default=None,
                        help="Path to JSONL problem file (enables fast proof-of-concept mode)")
    parser.add_argument("--max-problems", type=int,  default=None,
                        help="Max problems to load from JSONL (default: all)")
    # Matrix mode
    parser.add_argument("--fit-sample",  type=int,  default=500_000,
                        help="Pairs to fit UMAP on in matrix mode (default: 500000)")
    parser.add_argument("--max-pairs",   type=int,  default=None,
                        help="Cap total pairs in matrix mode (smoke-testing; omit for full 22M)")
    parser.add_argument("--subsample",   type=float, default=None,
                        help="Fraction of pairs to display (e.g. 0.1)")
    # Shared
    parser.add_argument("--reducer",     default="umap", choices=["umap", "pacmap"],
                        help="Dimensionality reduction backend (default: umap)")
    parser.add_argument("--n-magmas",    type=int,  default=150,
                        help="Number of random magmas (default: 150 = 50×{2,3,4})")
    parser.add_argument("--rebuild",     action="store_true",
                        help="Recompute all stages even if cached")
    parser.add_argument("--seed",        type=int,  default=42)
    parser.add_argument("--balance",     action="store_true",
                        help="Undersample majority class at display time for a 50/50 TRUE/FALSE split")
    parser.add_argument("--color",       default="answer",
                        choices=["answer", "cluster", "boundary", "fp_hamming"],
                        help="Initial color mode")
    parser.add_argument("--export-html", type=Path, default=None, metavar="PATH",
                        help="Write interactive HTML file instead of opening the vispy viewer")
    args = parser.parse_args()

    cfg = {}
    if args.config.exists():
        with open(args.config, "rb") as f:
            cfg = tomllib.load(f)
    pcfg = cfg.get("pipeline", {})

    equations_path = Path(pcfg.get("equations", "data/equations.txt"))
    matrix_path    = Path(pcfg.get("matrix",    "data/export_raw_implications_3_16_2026.csv"))
    output_dir     = Path(pcfg.get("output_dir", "output"))
    plots_dir      = output_dir / "plots"

    cache_magmas   = output_dir / f"magmas_n{args.n_magmas}_seed{args.seed}.npz"
    cache_fp       = output_dir / "eq_fingerprints.npy"
    cache_50d      = output_dir / "fp_umap_50d.npy"
    cache_3d       = output_dir / "fp_umap_3d.npy"
    cache_hamming  = output_dir / "fp_hamming.npy"
    cache_answers  = output_dir / "fp_answers.npy"
    cache_labels   = output_dir / "fp_cluster_labels.npy"
    cache_boundary = output_dir / "fp_boundary_scores.npy"

    t_total = time.perf_counter()

    # ── JSONL mode: fast proof-of-concept ─────────────────────────────────
    if args.jsonl is not None:
        if not args.jsonl.exists():
            print(f"error: {args.jsonl} not found"); return
        coords_3d, answers, labels, boundary, hamming = run_jsonl(
            jsonl_path=args.jsonl,
            max_problems=args.max_problems,
            n_magmas=args.n_magmas,
            seed=args.seed,
            reducer_type=args.reducer,
            cache_dir=output_dir / "jsonl_cache",
            rebuild=args.rebuild,
            magmas_cache_path=cache_magmas,
        )
        positions  = coords_3d
        d_answers  = answers
        d_labels   = labels
        d_boundary = boundary
        d_hamming  = hamming

    # ── Matrix mode: full 22M pairs ───────────────────────────────────────
    else:
        if not equations_path.exists():
            print(f"error: {equations_path} not found"); return
        if not matrix_path.exists():
            print(f"error: {matrix_path} not found"); return

        import pandas as pd

        # Stage 1: fingerprint equations
        eq_fp = stage1_fingerprint(
            equations_path, args.n_magmas, args.seed, cache_fp,
            magmas_cache_path=cache_magmas,
        )
        n_fp = eq_fp.shape[1]
        print(f"[main] fingerprints: {eq_fp.shape}  ({eq_fp.nbytes / 1_000:.0f} KB)  "
              f"pair feature dim: {2 * n_fp}")

        # Load matrix
        print(f"[main] loading matrix {matrix_path.name} ...")
        matrix = pd.read_csv(matrix_path, header=None, dtype=np.int8).to_numpy()
        print(f"[main] matrix: {matrix.shape}")

        # Stage 2: pair features + UMAP
        eq1_idx, eq2_idx, answers, coords_3d, hamming = stage2_umap(
            eq_fp, matrix,
            fit_sample=args.fit_sample,
            seed=args.seed,
            path_50d=cache_50d,
            path_3d=cache_3d,
            path_hamming=cache_hamming,
            path_answers=cache_answers,
            rebuild=args.rebuild,
            max_pairs=args.max_pairs,
            reducer_type=args.reducer,
        )

        # Stage 3: HDBSCAN
        labels, boundary = stage3_hdbscan(
            path_50d=cache_50d,
            path_labels=cache_labels,
            path_boundary=cache_boundary,
            rebuild=args.rebuild,
        )

        # Subsample for display
        N_full    = len(coords_3d)
        positions = coords_3d
        d_answers  = answers
        d_labels   = labels
        d_boundary = boundary
        d_hamming  = hamming

        if args.subsample and args.subsample < 1.0:
            rng  = np.random.default_rng(args.seed + 1)
            keep = rng.choice(N_full, size=int(N_full * args.subsample), replace=False)
            keep.sort()
            positions  = coords_3d[keep]
            d_answers  = answers[keep]
            d_labels   = labels[keep]
            d_boundary = boundary[keep]
            d_hamming  = hamming[keep]
            print(f"[main] displaying {len(positions):,} / {N_full:,} "
                  f"({args.subsample:.0%} subsample)")

    # ── Balance display (optional) ────────────────────────────────────────
    if args.balance:
        rng_bal   = np.random.default_rng(args.seed + 2)
        true_idx  = np.where(d_answers)[0]
        false_idx = np.where(~d_answers)[0]
        n_keep    = min(len(true_idx), len(false_idx))
        keep = np.concatenate([
            rng_bal.choice(true_idx,  size=n_keep, replace=False),
            rng_bal.choice(false_idx, size=n_keep, replace=False),
        ])
        keep.sort()
        positions  = positions[keep]
        d_answers  = d_answers[keep]
        d_labels   = d_labels[keep]
        d_boundary = d_boundary[keep]
        d_hamming  = d_hamming[keep]
        print(f"[main] balanced display: {n_keep:,} TRUE + {n_keep:,} FALSE = {2*n_keep:,} points")

    # ── Color arrays ──────────────────────────────────────────────────────
    print("[main] building color arrays ...")
    color_arrays = {
        "answer":     answer_colors(d_answers),
        "cluster":    cluster_colors(d_labels),
        "boundary":   scalar_colors(d_boundary, "inferno"),
        "fp_hamming": scalar_colors(d_hamming,  "viridis"),
    }

    n_true  = int(d_answers.sum())
    n_false = len(d_answers) - n_true
    print(f"[main] displaying {len(positions):,} points  |  "
          f"TRUE={n_true:,} ({n_true/len(d_answers):.1%})  "
          f"FALSE={n_false:,} ({n_false/len(d_answers):.1%})")
    print(f"[main] ready in {time.perf_counter() - t_total:.1f}s")
    plots_dir.mkdir(parents=True, exist_ok=True)
    if args.export_html is not None:
        export_color_arrays = {k: color_arrays[k] for k in ("answer", "cluster", "boundary")}
        export_html(positions, export_color_arrays, d_answers, args.export_html)
    else:
        print("[main] opening viewer ...")
        launch_fp(positions, color_arrays, d_answers, initial_mode=args.color, plots_dir=plots_dir)


if __name__ == "__main__":
    main()
