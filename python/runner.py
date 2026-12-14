"""Thin Python wrapper to call the C++ `opt_bench` executable and load CSV outputs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def find_binary(name: str = "opt_bench.exe") -> Path:
    candidates = [
        ROOT / "build" / name,
        ROOT / "build" / "Release" / name,
        ROOT / "build" / name.replace(".exe", ""),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find {name} in build/. Build the C++ project first.")


def _call_cli(args: list[str]) -> None:
    exe = find_binary("opt_bench.exe")
    res = subprocess.run([str(exe), *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"opt_bench failed:\n{res.stderr}\n{res.stdout}")


def run_bench(
    problem: str,
    dim: int,
    algo: str,
    runs: int = 20,
    max_evals: int = 20000,
    max_time_ms: float = 0.0,
    seed: int = 42,
    tag: str = "",
    extra_params: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    suffix = f"_{tag}" if tag else ""
    out_prefix = RESULTS_DIR / "bench" / f"{problem}_d{dim}_{algo}{suffix}"
    cmd = [
        "bench",
        "--problem", problem,
        "--dim", str(dim),
        "--algo", algo,
        "--runs", str(runs),
        "--max_evals", str(max_evals),
        "--max_time_ms", str(max_time_ms),
        "--seed", str(seed),
        "--out", str(out_prefix),
    ]
    if extra_params:
        for k, v in extra_params.items():
            cmd.extend([f"--{k}", str(v)])
    _call_cli(cmd)
    return (
        pd.read_csv(f"{out_prefix}_summary.csv"),
        pd.read_csv(f"{out_prefix}_history.csv"),
    )


def run_santa(
    n: int,
    algo: str,
    runs: int = 20,
    max_time_ms: float = 500.0,
    max_evals: int = 0,
    seed: int = 42,
    tag: str = "",
    frames_out: str | Path | None = None,
    extra_params: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    suffix = f"_{tag}" if tag else ""
    out_prefix = RESULTS_DIR / "santa" / f"n{n}_{algo}{suffix}"
    cmd = [
        "santa",
        "--n", str(n),
        "--algo", algo,
        "--runs", str(runs),
        "--max_evals", str(max_evals),
        "--max_time_ms", str(max_time_ms),
        "--seed", str(seed),
        "--out", str(out_prefix),
    ]
    if frames_out is not None:
        cmd.extend(["--frames_out", str(frames_out)])
    if extra_params:
        for k, v in extra_params.items():
            cmd.extend([f"--{k}", str(v)])
    _call_cli(cmd)
    return (
        pd.read_csv(f"{out_prefix}_summary.csv"),
        pd.read_csv(f"{out_prefix}_history.csv"),
        pd.read_csv(f"{out_prefix}_best_packing.csv"),
    )
