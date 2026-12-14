"""Smooth 10 FPS desktop live viewer comparing SA base vs SA + 180-deg flip,
with optional ~1-minute presentation GIF export rendered after the run.

Usage:
    C:/miniconda3/envs/jupyter-venv/python.exe python/live_sa_window.py --n 30 --sec 900 --dt 0.1 --flip 0.08 --gif results/figures/sa_race.gif
"""

from __future__ import annotations

import argparse
import subprocess
import threading
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from PIL import Image

import plotting
import runner

BASE_TREE = plotting.BASE_TREE  # (15, 2)
TREE_AREA = plotting.TREE_AREA


def transform_all(poses: np.ndarray) -> np.ndarray:
    """Vectorized transform of N poses (x, y, deg) -> (N, 15, 2) vertices."""
    rad = np.deg2rad(poses[:, 2])
    c, s = np.cos(rad), np.sin(rad)
    rot = np.stack([np.stack([c, s], axis=-1), np.stack([-s, c], axis=-1)], axis=1)  # (N, 2, 2)
    return np.einsum("vk,nkl->nvl", BASE_TREE, rot) + poses[:, None, :2]


def reader_loop(proc: subprocess.Popen, n: int, slot: dict, lock: threading.Lock) -> None:
    assert proc.stdout is not None
    need = 6 + 3 * n
    for line in proc.stdout:
        parts = line.split()
        if len(parts) < need:
            continue
        tag = parts[0]
        if tag not in ("LIVE", "BEST"):
            continue
        evals = int(parts[1])
        t_s = float(parts[2]) / 1000.0
        best_sc = float(parts[4])
        temp = float(parts[5])
        poses = np.fromiter((float(v) for v in parts[6:need]), dtype=float, count=3 * n).reshape(n, 3)
        with lock:
            slot["evals"] = evals
            slot["t_s"] = t_s
            slot["best_score"] = best_sc
            slot["temp"] = temp
            if tag == "LIVE":
                slot["live"] = poses
                slot["hist_t"].append(t_s)
                slot["hist_best"].append(best_sc)
            else:
                slot["best"] = poses
    proc.wait()
    with lock:
        slot["done"] = True


def build_artists(fig: Figure, n: int, flip_prob: float) -> dict:
    """Create reusable Matplotlib artists ONCE (zero flicker, fast redraw)."""
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.55, 0.8], hspace=0.28, wspace=0.18)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    cmap = plt.get_cmap("viridis")
    colors = [cmap(0.18 + 0.65 * (i / max(1, n - 1))) for i in range(n)]
    init_verts = np.zeros((n, 15, 2))

    panels = {}
    for key, ax, label in [
        ("base", ax_l, "SA base (flip = 0)"),
        ("flip", ax_r, f"SA + 180° flip (flip = {flip_prob})"),
    ]:
        coll = PolyCollection(init_verts, facecolors=colors, edgecolors="#1b3a1b", linewidths=0.7, alpha=0.86)
        sq = patches.Rectangle((-1, -1), 2, 2, fill=False, edgecolor="#b71c1c", lw=1.8, ls="--")
        ax.add_collection(coll)
        ax.add_patch(sq)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        title = ax.set_title(f"{label}\nstarting...")
        panels[key] = {"ax": ax, "coll": coll, "sq": sq, "title": title, "label": label, "lim": 2.0}

    line_b, = ax_c.plot([], [], color="#1f77b4", lw=2, label="SA base")
    line_f, = ax_c.plot([], [], color="#d62728", lw=2, label=f"SA + flip ({flip_prob})")
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Best valid s² / N")
    ax_c.grid(True, alpha=0.3)
    leg = ax_c.legend(loc="upper right")
    curve_title = ax_c.set_title(f"Live race (N = {n})")
    return {"panels": panels, "ax_c": ax_c, "line_b": line_b, "line_f": line_f, "leg": leg, "curve_title": curve_title}


def apply_frame(art: dict, snap: dict, n: int, mode: str, total_sec: float, force_best: bool = False) -> None:
    for key in ("base", "flip"):
        s = snap[key]
        p = art["panels"][key]
        poses = s["best"] if (force_best or mode == "best" or s["done"]) else s["live"]
        if poses is None:
            continue
        verts = transform_all(poses)
        pts = verts.reshape(-1, 2)
        min_x, min_y = pts.min(axis=0)
        max_x, max_y = pts.max(axis=0)
        side = max(max_x - min_x, max_y - min_y)
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
        score = (side * side) / n
        dens = 100.0 * (n * TREE_AREA) / (side * side)

        p["coll"].set_verts(verts)
        p["sq"].set_xy((cx - side / 2, cy - side / 2))
        p["sq"].set_width(side)
        p["sq"].set_height(side)

        target_half = 0.58 * side
        if abs(target_half - p["lim"]) > 0.04 * p["lim"] or p["lim"] == 2.0:
            p["lim"] = target_half
            p["ax"].set_xlim(cx - target_half, cx + target_half)
            p["ax"].set_ylim(cy - target_half, cy + target_half)

        p["title"].set_text(
            f"{p['label']}  |  best={s['best_score']:.4f}  (cur={score:.4f}, {dens:.1f}%)\n"
            f"evals={s['evals']:,}  |  T={s['temp']:.2e}"
        )

    sb, sf = snap["base"], snap["flip"]
    if sb["hist_t"]:
        art["line_b"].set_data(sb["hist_t"], sb["hist_best"])
    if sf["hist_t"]:
        art["line_f"].set_data(sf["hist_t"], sf["hist_best"])

    all_t = sb["hist_t"] + sf["hist_t"]
    all_y = sb["hist_best"] + sf["hist_best"]
    if all_t:
        art["ax_c"].set_xlim(0.0, max(5.0, max(all_t) * 1.03))
        ymin, ymax = min(all_y), max(all_y)
        pad = max(0.005, 0.08 * (ymax - ymin))
        art["ax_c"].set_ylim(ymin - pad, ymax + pad)
        art["leg"].get_texts()[0].set_text(f"SA base: {sb['best_score']:.4f}")
        art["leg"].get_texts()[1].set_text(f"SA + flip: {sf['best_score']:.4f}")
        el = max(sb["t_s"], sf["t_s"])
        status = "DONE" if (force_best or (sb["done"] and sf["done"])) else f"{el:.1f}s / {total_sec:.0f}s"
        art["curve_title"].set_text(f"Live SA race (N = {n}, mode = {mode}) — {status}")


def export_gif(
    snapshots: list[dict],
    full_hist: dict,
    gif_path: Path,
    n: int,
    flip_prob: float,
    mode: str,
    total_sec: float,
    gif_sec: float,
    gif_fps: float,
) -> None:
    if not snapshots:
        return
    target_n = max(2, int(round(gif_sec * gif_fps)))
    if len(snapshots) > target_n:
        idx = np.unique(np.linspace(0, len(snapshots) - 1, target_n, dtype=int))
        chosen = [snapshots[i] for i in idx]
    else:
        chosen = snapshots

    fig = Figure(figsize=(11.0, 7.2), dpi=85)
    canvas = FigureCanvasAgg(fig)
    art = build_artists(fig, n, flip_prob)

    imgs: list[Image.Image] = []
    print(f"Rendering {len(chosen)} frames to {gif_path} ...")
    for i, rec in enumerate(chosen):
        snap = {}
        for k in ("base", "flip"):
            s = rec[k]
            hn = s["hist_len"]
            snap[k] = {
                **s,
                "hist_t": full_hist[k]["t"][:hn],
                "hist_best": full_hist[k]["best"][:hn],
            }
        apply_frame(art, snap, n, mode, total_sec, force_best=(i == len(chosen) - 1))
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        imgs.append(Image.fromarray(rgba[:, :, :3]).quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frame_ms = max(80, min(1000, int(round(1000.0 * gif_sec / len(imgs)))))
    durations = [frame_ms] * (len(imgs) - 1) + [2000]
    imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=durations, loop=0, optimize=True)
    total_dur = (frame_ms * (len(imgs) - 1) + 2000) / 1000.0
    size_mb = gif_path.stat().st_size / (1024 * 1024)
    print(f"Saved GIF: {gif_path} ({len(imgs)} frames, ~{total_dur:.1f}s, {size_mb:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live 10 FPS SA base vs SA + 180-deg flip viewer")
    ap.add_argument("--n", type=int, default=30, help="Number of Christmas trees")
    ap.add_argument("--sec", type=float, default=900.0, help="Duration in seconds (900 = 15 min)")
    ap.add_argument("--flip", type=float, default=0.08, help="180-deg flip probability for right panel")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (same for both)")
    ap.add_argument("--sa_t0", type=float, default=0.08, help="Initial SA temperature")
    ap.add_argument("--dt", type=float, default=0.1, help="Refresh interval in seconds (default 0.1)")
    ap.add_argument("--mode", choices=["current", "best"], default="current", help="Show boiling current state or best")
    ap.add_argument("--gif", type=str, default="", help="Optional output GIF path (rendered after run)")
    ap.add_argument("--gif_sec", type=float, default=60.0, help="Target GIF duration in seconds (default 60)")
    ap.add_argument("--gif_fps", type=float, default=4.0, help="GIF frames per second (default 4 -> 240 frames)")
    args = ap.parse_args()

    exe = runner.find_binary("opt_bench.exe")
    out_dir = runner.RESULTS_DIR / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    live_ms = max(50.0, args.dt * 1000.0)

    def spawn(key: str, flip_prob: float) -> subprocess.Popen:
        cmd = [
            str(exe), "santa",
            "--n", str(args.n), "--algo", "sa", "--runs", "1", "--threads", "1",
            "--max_time_ms", str(args.sec * 1000.0),
            "--seed", str(args.seed),
            "--sa_t0", str(args.sa_t0),
            "--flip_prob", str(flip_prob),
            "--live_ms", str(live_ms),
            "--out", str(out_dir / f"win_n{args.n}_{key}"),
        ]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    def new_slot() -> dict:
        return {
            "evals": 0, "t_s": 0.0, "best_score": np.nan, "temp": np.nan,
            "live": None, "best": None, "hist_t": [], "hist_best": [], "done": False,
        }

    state = {"base": new_slot(), "flip": new_slot()}
    lock = threading.Lock()
    procs = {"base": spawn("base", 0.0), "flip": spawn("flip", args.flip)}
    for k in ("base", "flip"):
        threading.Thread(target=reader_loop, args=(procs[k], args.n, state[k], lock), daemon=True).start()

    fig = plt.figure(figsize=(12.5, 8.2))
    art = build_artists(fig, args.n, args.flip)

    # Lightweight pose snapshots recorded in RAM (zero slowdown to 10 FPS live window)
    snapshots: list[dict] = []
    sample_step_s = max(args.dt, min(0.5, args.sec / max(10.0, args.gif_sec * args.gif_fps)))
    next_sample_s = 0.0

    def record_snapshot(snap: dict) -> None:
        snapshots.append(
            {
                k: {
                    "evals": snap[k]["evals"],
                    "t_s": snap[k]["t_s"],
                    "best_score": snap[k]["best_score"],
                    "temp": snap[k]["temp"],
                    "live": None if snap[k]["live"] is None else snap[k]["live"].copy(),
                    "best": None if snap[k]["best"] is None else snap[k]["best"].copy(),
                    "done": snap[k]["done"],
                    "hist_len": len(snap[k]["hist_t"]),
                }
                for k in ("base", "flip")
            }
        )

    def stop_procs(*_) -> None:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()

    fig.canvas.mpl_connect("close_event", stop_procs)

    def update(_frame):
        nonlocal next_sample_s
        with lock:
            snap = {
                k: {**v, "hist_t": list(v["hist_t"]), "hist_best": list(v["hist_best"])}
                for k, v in state.items()
            }
        apply_frame(art, snap, args.n, args.mode, args.sec)

        if args.gif and (snap["base"]["live"] is not None or snap["flip"]["live"] is not None):
            el = max(snap["base"]["t_s"], snap["flip"]["t_s"])
            if el >= next_sample_s or (snap["base"]["done"] and snap["flip"]["done"]):
                record_snapshot(snap)
                next_sample_s = el + sample_step_s

        if snap["base"]["done"] and snap["flip"]["done"]:
            anim.event_source.stop()

    anim = FuncAnimation(fig, update, interval=int(args.dt * 1000), cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop_procs()
        for p in procs.values():
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
        with lock:
            full_hist = {
                k: {"t": list(state[k]["hist_t"]), "best": list(state[k]["hist_best"])}
                for k in ("base", "flip")
            }
            final_snap = {
                k: {**state[k], "hist_t": full_hist[k]["t"], "hist_best": full_hist[k]["best"]}
                for k in ("base", "flip")
            }
            for key in ("base", "flip"):
                if state[key]["best"] is not None:
                    df = pd.DataFrame(state[key]["best"], columns=["x", "y", "deg"])
                    path = out_dir / f"win_n{args.n}_{key}_best.csv"
                    df.to_csv(path, index=False)
                    print(f"[{key}] evals={state[key]['evals']:,} best={state[key]['best_score']:.5f} -> {path}")

        if args.gif:
            if final_snap["base"]["best"] is not None or final_snap["flip"]["best"] is not None:
                record_snapshot(final_snap)
            export_gif(
                snapshots, full_hist, Path(args.gif),
                args.n, args.flip, args.mode, args.sec, args.gif_sec, args.gif_fps,
            )


if __name__ == "__main__":
    main()
