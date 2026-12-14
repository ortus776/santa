"""Simple plotting helpers for convergence curves, boxplots, tree packings, and GIFs."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

BASE_TREE = np.array(
    [
        [0.0, 0.8],
        [0.125, 0.5],
        [0.0625, 0.5],
        [0.2, 0.25],
        [0.1, 0.25],
        [0.35, 0.0],
        [0.075, 0.0],
        [0.075, -0.2],
        [-0.075, -0.2],
        [-0.075, 0.0],
        [-0.35, 0.0],
        [-0.1, 0.25],
        [-0.2, 0.25],
        [-0.0625, 0.5],
        [-0.125, 0.5],
    ],
    dtype=float,
)
TREE_AREA = 0.245625


def transformed_tree(x: float, y: float, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array([[c, -s], [s, c]])
    return BASE_TREE @ rot.T + np.array([x, y])


def plot_convergence(
    history_df: pd.DataFrame,
    x_col: str = "eval",
    group_col: str = "algo",
    log_y: bool = True,
    title: str = "Convergence",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot median convergence curve with interquartile range (25%-75%) across seeds."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.2))

    valid_df = history_df[history_df["best_val"] >= 0].copy()
    x_max = valid_df[x_col].max()
    grid = np.linspace(valid_df[x_col].min(), x_max, 80)

    for label, grp in valid_df.groupby(group_col):
        curves = []
        for _, seed_df in grp.groupby("seed"):
            s = seed_df.sort_values(x_col)
            y_interp = np.interp(grid, s[x_col].values, s["best_val"].values)
            curves.append(y_interp)
        arr = np.vstack(curves)
        med = np.median(arr, axis=0)
        q25 = np.percentile(arr, 25, axis=0)
        q75 = np.percentile(arr, 75, axis=0)
        line, = ax.plot(grid, med, label=label, linewidth=2)
        ax.fill_between(grid, q25, q75, color=line.get_color(), alpha=0.18)

    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel("Evaluations" if x_col == "eval" else "Time (ms)")
    ax.set_ylabel("Best value")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_packing(
    packing_df: pd.DataFrame,
    title: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Render packed Christmas trees and their minimal bounding square."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.5))

    n = len(packing_df)
    polys = [transformed_tree(r.x, r.y, r.deg) for r in packing_df.itertuples(index=False)]
    all_pts = np.vstack(polys)
    min_x, min_y = all_pts.min(axis=0)
    max_x, max_y = all_pts.max(axis=0)
    side = max(max_x - min_x, max_y - min_y)
    cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    score = (side * side) / n
    density = (n * TREE_AREA) / (side * side)

    # Bounding square
    sq = patches.Rectangle(
        (cx - side / 2, cy - side / 2),
        side,
        side,
        fill=False,
        edgecolor="#b71c1c",
        linewidth=1.8,
        linestyle="--",
    )
    ax.add_patch(sq)

    cmap = plt.get_cmap("viridis")
    for idx, poly in enumerate(polys):
        color = cmap(0.18 + 0.65 * (idx / max(1, n - 1)))
        patch = patches.Polygon(
            poly, closed=True, facecolor=color, edgecolor="#1b3a1b", linewidth=0.8, alpha=0.85
        )
        ax.add_patch(patch)

    pad = 0.08 * side
    ax.set_xlim(cx - side / 2 - pad, cx + side / 2 + pad)
    ax.set_ylim(cy - side / 2 - pad, cy + side / 2 + pad)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)
    header = title or f"N = {n}"
    ax.set_title(f"{header}\ns = {side:.4f} | s²/N = {score:.4f} | density = {100*density:.1f}%")
    return ax


def make_packing_gif(frames_csv: str | Path, gif_path: str | Path, fps: int = 8) -> Path:
    """Render a GIF animation of SA optimization from saved frames CSV."""
    df = pd.read_csv(frames_csv)
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    images: list[Image.Image] = []
    fig, ax = plt.subplots(figsize=(5, 5), dpi=110)

    for frame_id, grp in df.groupby("frame"):
        ax.clear()
        ev = int(grp["eval"].iloc[0])
        plot_packing(grp[["x", "y", "deg"]], title=f"SA step {ev:,}", ax=ax)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        images.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    plt.close(fig)
    if images:
        # Hold the final frame slightly longer
        durations = [int(1000 / fps)] * (len(images) - 1) + [1500]
        images[0].save(gif_path, save_all=True, append_images=images[1:], duration=durations, loop=0)
    return gif_path
