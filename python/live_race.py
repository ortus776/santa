"""Live side-by-side SA race viewer (SA base vs SA + 180-deg flip) for Jupyter."""

from __future__ import annotations

import io
import subprocess
import threading
import time
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import plotting
import runner


def _parse_frame_line(line: str, n: int):
    parts = line.strip().split()
    if len(parts) < 6 + 3 * n:
        return None
    tag = parts[0]
    if tag not in ("LIVE", "BEST"):
        return None
    evals = int(parts[1])
    time_s = float(parts[2]) / 1000.0
    cur_score = float(parts[3])
    best_score = float(parts[4])
    temp = float(parts[5])
    vals = np.array([float(v) for v in parts[6 : 6 + 3 * n]]).reshape(n, 3)
    df = pd.DataFrame(vals, columns=["x", "y", "deg"])
    return tag, evals, time_s, cur_score, best_score, temp, df


def _reader_thread(proc: subprocess.Popen, n: int, slot: dict, lock: threading.Lock):
    assert proc.stdout is not None
    for line in proc.stdout:
        parsed = _parse_frame_line(line, n)
        if parsed is None:
            continue
        tag, evals, time_s, cur_score, best_score, temp, df = parsed
        with lock:
            slot["evals"] = evals
            slot["time_s"] = time_s
            slot["cur_score"] = cur_score
            slot["best_score"] = best_score
            slot["temp"] = temp
            if tag == "LIVE":
                slot["live_df"] = df
                slot["hist_t"].append(time_s)
                slot["hist_best"].append(best_score)
            else:
                slot["best_df"] = df
    proc.wait()
    with lock:
        slot["done"] = True


def _draw_dashboard(fig, gs, state: dict, n: int, flip_prob: float, show_mode: str, duration_sec: float):
    fig.clear()
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    specs = [
        ("base", ax_l, "SA base (flip = 0)"),
        ("flip", ax_r, f"SA + 180° flip (flip = {flip_prob})"),
    ]
    for key, ax, label in specs:
        s = state[key]
        df = s["best_df"] if (show_mode == "best" or s["done"]) else s["live_df"]
        if df is not None:
            hdr = (
                f"{label}\n"
                f"evals={s['evals']:,} | T={s['temp']:.2e} | best={s['best_score']:.4f}"
            )
            plotting.plot_packing(df, title=hdr, ax=ax)
        else:
            ax.set_title(f"{label} (starting...)")
            ax.axis("off")

    for key, color, label in [
        ("base", "#1f77b4", "SA base (flip=0)"),
        ("flip", "#d62728", f"SA + flip ({flip_prob})"),
    ]:
        s = state[key]
        if s["hist_t"]:
            ax_c.plot(s["hist_t"], s["hist_best"], color=color, linewidth=2, label=f"{label}: {s['best_score']:.4f}")

    elapsed = max(state["base"]["time_s"], state["flip"]["time_s"])
    ax_c.set_xlabel("Elapsed time (s)")
    ax_c.set_ylabel("Best valid s² / N")
    ax_c.set_title(f"Live race (N = {n}) — {elapsed:.1f}s / {duration_sec:.0f}s  [mode: {show_mode}]")
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(loc="upper right")
    fig.tight_layout()


def run_live_race(
    n: int = 30,
    duration_sec: float = 60.0,
    flip_prob: float = 0.08,
    seed: int = 42,
    refresh_sec: float = 0.5,
    show_mode: str = "current",
    save_gif_path: str | Path | None = None,
    gif_max_frames: int = 80,
    extra_params: dict | None = None,
    in_notebook: bool = True,
) -> dict:
    """Run SA base and SA + 180-deg flip side-by-side with live Matplotlib updates."""
    exe = runner.find_binary("opt_bench.exe")
    out_dir = runner.RESULTS_DIR / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    live_ms = max(150.0, refresh_sec * 1000.0)

    def spawn(key: str, fp: float) -> subprocess.Popen:
        cmd = [
            str(exe), "santa",
            "--n", str(n),
            "--algo", "sa",
            "--runs", "1",
            "--threads", "1",
            "--max_time_ms", str(duration_sec * 1000.0),
            "--seed", str(seed),
            "--flip_prob", str(fp),
            "--live_ms", str(live_ms),
            "--out", str(out_dir / f"n{n}_{key}"),
        ]
        if extra_params:
            for k, v in extra_params.items():
                cmd.extend([f"--{k}", str(v)])
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)

    def empty_slot():
        return {
            "evals": 0, "time_s": 0.0, "cur_score": np.nan, "best_score": np.nan,
            "temp": np.nan, "live_df": None, "best_df": None,
            "hist_t": [], "hist_best": [], "done": False,
        }

    state = {"base": empty_slot(), "flip": empty_slot()}
    lock = threading.Lock()
    p_base = spawn("base", 0.0)
    p_flip = spawn("flip", flip_prob)

    t1 = threading.Thread(target=_reader_thread, args=(p_base, n, state["base"], lock), daemon=True)
    t2 = threading.Thread(target=_reader_thread, args=(p_flip, n, state["flip"], lock), daemon=True)
    t1.start()
    t2.start()

    if in_notebook:
        from IPython.display import clear_output, display

    fig = plt.figure(figsize=(12, 8.2), dpi=100)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.5, 0.85])
    gif_images: list[Image.Image] = []
    gif_step_s = max(refresh_sec, duration_sec / max(1, gif_max_frames))
    next_gif_t = 0.0

    def capture_gif_frame():
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        gif_images.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    try:
        while True:
            time.sleep(refresh_sec)
            with lock:
                snap = {
                    k: {**v, "hist_t": list(v["hist_t"]), "hist_best": list(v["hist_best"])}
                    for k, v in state.items()
                }
            both_done = snap["base"]["done"] and snap["flip"]["done"]

            if snap["base"]["live_df"] is not None or snap["flip"]["live_df"] is not None:
                _draw_dashboard(fig, gs, snap, n, flip_prob, show_mode, duration_sec)
                if in_notebook:
                    clear_output(wait=True)
                    display(fig)
                if save_gif_path is not None:
                    el = max(snap["base"]["time_s"], snap["flip"]["time_s"])
                    if el >= next_gif_t or both_done:
                        capture_gif_frame()
                        next_gif_t = el + gif_step_s

            if both_done:
                break
    except KeyboardInterrupt:
        print("Остановлено пользователем — сохраняю лучшие найденные упаковки...")
    finally:
        for proc in (p_base, p_flip):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        plt.close(fig)

    with lock:
        res_base = state["base"]["best_df"]
        res_flip = state["flip"]["best_df"]
        summary = {
            k: {
                "evals": state[k]["evals"],
                "time_s": state[k]["time_s"],
                "best_score": state[k]["best_score"],
            }
            for k in ("base", "flip")
        }

    if res_base is not None:
        res_base.to_csv(out_dir / f"n{n}_base_live_best.csv", index=False)
    if res_flip is not None:
        res_flip.to_csv(out_dir / f"n{n}_flip_live_best.csv", index=False)

    if save_gif_path is not None and gif_images:
        gif_path = Path(save_gif_path)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        durations = [160] * (len(gif_images) - 1) + [1800]
        gif_images[0].save(
            gif_path, save_all=True, append_images=gif_images[1:], duration=durations, loop=0
        )

    return {"base_df": res_base, "flip_df": res_flip, "summary": summary}
