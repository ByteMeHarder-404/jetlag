"""Entry point for the ALOHA benchmark on a hosted GPU (Kaggle or Colab).

    python scripts/run_aloha.py --episodes 10

It configures headless rendering, checks the GPU and the packages, runs the
sweep and renders the figure. Output goes to whichever directory survives a
session on the host it is running on.

``MUJOCO_GL`` must be set before anything imports mujoco, which is why this is
a script run as a subprocess rather than a cell in a notebook that may already
have imported it.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Headless EGL rendering. Must happen before mujoco is imported anywhere.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
REPO = Path(__file__).resolve().parent.parent


def default_paths() -> tuple[Path, Path]:
    """(output directory, Hugging Face cache) for whichever host this is.

    The checkpoint is large and the hosts differ in which directory survives a
    session, so the cache follows the output rather than landing in a home
    directory that gets wiped.
    """
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/results"), Path("/kaggle/working/.hf")
    if Path("/content").exists():
        return Path("/content/results"), Path("/content/.hf")
    return REPO / "benchmarks" / "results", Path.home() / ".cache" / "huggingface"


DEFAULT_OUT, _DEFAULT_HF = default_paths()
os.environ.setdefault("HF_HOME", str(_DEFAULT_HF))


def check_environment() -> None:
    """Fail early and loudly rather than part-way through a long sweep."""
    print("=" * 70)
    try:
        import torch

        print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  device: {torch.cuda.get_device_name(0)}")
        else:
            print("  WARNING: no GPU. ACT on CPU is slow; expect hours, not minutes.")
    except ImportError:
        sys.exit("torch is missing. Run the install cell first (see kaggle/README.md).")

    missing = []
    for module in ("lerobot", "gym_aloha", "gymnasium", "mujoco"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        sys.exit(f"missing packages: {missing}. Run the install cell first.")

    # Prove rendering works before spending GPU minutes on the sweep.
    import gym_aloha  # noqa: F401
    import gymnasium as gym

    env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos")
    obs, _ = env.reset(seed=0)
    pixels = obs["pixels"]["top"] if isinstance(obs.get("pixels"), dict) else None
    print(f"env ok  action_space={env.action_space.shape}")
    print(f"  state: {obs['agent_pos'].shape}  image: {None if pixels is None else pixels.shape}")
    env.close()
    print("=" * 70, flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--latencies-ms", type=float, nargs="+", default=[0, 50, 100, 200, 300, 500])
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--skip-checks", action="store_true")
    args = p.parse_args()

    if not args.skip_checks:
        check_environment()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "aloha_sweep.csv"

    sweep = [
        sys.executable, str(REPO / "benchmarks" / "run.py"),
        "--backend", "aloha",
        "--episodes", str(args.episodes),
        "--k", str(args.k),
        "--window", str(args.window),
        "--latencies-ms", *[str(x) for x in args.latencies_ms],
        "--out", str(csv_path),
    ]
    print("running:", " ".join(sweep), flush=True)
    result = subprocess.run(sweep, cwd=REPO, check=False)
    if result.returncode != 0:
        return result.returncode

    plot = [
        sys.executable, str(REPO / "benchmarks" / "plot.py"),
        "--csv", str(csv_path),
        "--out-dir", str(out_dir),
        "--name", "aloha_latency_sweep",
    ]
    print("running:", " ".join(plot), flush=True)
    subprocess.run(plot, cwd=REPO, check=False)

    print(f"\nresults in {out_dir}:")
    for path in sorted(out_dir.iterdir()):
        print(f"  {path.name}  ({path.stat().st_size / 1024:.0f} KB)")
    print("\nDownload the CSV, the PNGs and the .md table, then commit them to the repo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
