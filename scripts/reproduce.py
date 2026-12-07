"""Reproduce the committed gripper benchmark with one command, and check it.

    pip install -e ".[sim,plot]"
    python scripts/reproduce.py              # full: 4000 episodes, ~10 min on a laptop CPU
    python scripts/reproduce.py --episodes 10  # a fast partial check
    python scripts/reproduce.py --quick      # mock backend, seconds, no MuJoCo (what CI runs)

The full run uses the exact configuration recorded in
``benchmarks/results/gripper_sweep_n200.meta.json``, writes to ignored scratch
paths so it never overwrites the committed result, then compares every episode
it ran against the committed CSV: success must match exactly, and jerk and seam
to a relative 1e-6. Reproducing a figure that nobody compared against the
original proves only that the script ran.

No network and no API key are needed. The ALOHA benchmark is not reproduced
here: it needs a GPU-hours budget and a Hugging Face download, so it lives in
``kaggle/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COMMITTED = REPO / "benchmarks" / "results" / "gripper_sweep_n200.csv"
META = COMMITTED.with_suffix(".meta.json")
SCRATCH_CSV = REPO / "benchmarks" / "results" / "scratch_gripper_reproduced.csv"
FIGURES = REPO / "outputs" / "reproduced"
TITLE = "Floating gripper pick: stitching strategy vs inference latency"
COMPARED = ("jerk", "mean_boundary_jump")


def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def sweep_command(meta: dict, episodes: int, out: Path) -> list[str]:
    cmd = [
        sys.executable, "benchmarks/run.py", "--backend", meta["backend"],
        "--latencies-ms", *[f"{x:g}" for x in meta["latencies_ms"]],
        "--episodes", str(episodes), "--seed0", str(meta["seed0"]),
        "--k", str(meta["k"]), "--window", str(meta["window"]),
        "--horizon", str(meta["horizon"]), "--noise", str(meta["noise"]),
        "--out", str(out),
    ]
    if meta.get("max_ticks"):
        cmd += ["--max-ticks", str(meta["max_ticks"])]
    if meta.get("guard") is not None:
        cmd += ["--guard", str(meta["guard"])]
    return cmd


def load(path: Path) -> dict[tuple, dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return {
            (r["strategy"], float(r["latency_ms"]), int(r["seed"])): r
            for r in csv.DictReader(fh)
        }


def compare(reproduced: Path) -> int:
    """Episode-by-episode comparison. Returns the number of mismatching episodes."""
    ours, theirs = load(reproduced), load(COMMITTED)
    missing = [key for key in ours if key not in theirs]
    if missing:
        print(f"{len(missing)} reproduced episodes have no committed counterpart, "
              f"e.g. {missing[0]}")
        return len(missing)

    bad = []
    for key, row in ours.items():
        ref = theirs[key]
        if row["success"] != ref["success"]:
            bad.append((key, "success", ref["success"], row["success"]))
            continue
        for field in COMPARED:
            a, b = float(ref[field]), float(row[field])
            if not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12):
                bad.append((key, field, a, b))
                break

    print()
    print(f"compared {len(ours)} episodes against {COMMITTED.name}: "
          f"{len(ours) - len(bad)} identical, {len(bad)} different")
    for key, field, expected, got in bad[:10]:
        print(f"  {key}: {field} committed {expected}, reproduced {got}")
    if bad:
        print("Differences across machines can come from MuJoCo or NumPy builds rather")
        print("than the code; on the machine that made the committed CSV there should be none.")
    return len(bad)


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--episodes", type=int, default=None,
                   help="seeds per cell; default is the committed run's 200")
    p.add_argument("--quick", action="store_true",
                   help="mock backend, tiny grid; exercises the pipeline without MuJoCo")
    args = p.parse_args()

    if args.quick:
        out = REPO / "benchmarks" / "results" / "scratch_quick.csv"
        run([sys.executable, "benchmarks/run.py", "--backend", "mock",
             "--latencies-ms", "0", "100", "--episodes", "3", "--out", str(out)])
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("matplotlib not installed; skipping the plot step")
            return 0
        run([sys.executable, "benchmarks/plot.py", "--csv", str(out),
             "--out-dir", str(FIGURES), "--name", "quick", "--title", "quick check"])
        return 0

    meta = json.loads(META.read_text(encoding="utf-8"))
    episodes = args.episodes or meta["episodes"]
    run(sweep_command(meta, episodes, SCRATCH_CSV))
    run([sys.executable, "benchmarks/plot.py", "--csv", str(SCRATCH_CSV),
         "--out-dir", str(FIGURES), "--name", "gripper_sweep", "--title", TITLE])
    print(f"figure and table in {FIGURES}")
    return 1 if compare(SCRATCH_CSV) else 0


if __name__ == "__main__":
    raise SystemExit(main())
