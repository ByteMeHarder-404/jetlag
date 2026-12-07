"""Kaggle kernel: the ALOHA latency benchmark, end to end.

Pushed with ``kaggle kernels push -p kaggle/kernel``. It expects the project
attached as the dataset ``jetlag`` (one archive of the repo), a GPU, and
internet for pip and the Hugging Face checkpoint.

Order matters: a two-episode sanity run goes first, and the full sweep only
starts if that exits cleanly. A wiring problem then costs a minute of GPU time
instead of the whole session.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

WORK = pathlib.Path("/kaggle/working")
REPO = WORK / "jetlag"
CONTROL_EPISODES = int(os.environ.get("JETLAG_CONTROL_EPISODES", "100"))

# Run the strategy sweep on CPU instead of the control. Set when the GPU weekly
# quota is spent: the sweep needs no GPU, only time. Kaggle gives no way to pass
# an environment variable to a kernel, so this is edited in the file and pushed.
CPU_SWEEP = False

# What this session is for. "grid" is the benchmark. "video" renders the README
# video and runs the profiler on CPU, which needs no GPU quota. Like CPU_SWEEP,
# this is edited in a copy at push time, never in the committed file; see
# kaggle/README.md.
MODE = "grid"

# The 0-1000 ms curve and the jitter runs (MODE "curve" / "jitter"), on CPU.
# Seeds 200-249: disjoint from the n=20 sweep (0-19) and the GPU grid (100-149).
# The jitter runs share the curve's seeds, so every jittered cell has a
# constant-latency twin on the very same episodes.
CURVE_SEED0 = 200
CURVE_EPISODES = 50
# Coarse to fine: a session cut short still spans the whole range, just more
# sparsely, instead of covering 0-500 ms finely and 600-1000 ms not at all.
CURVE_LATENCIES_MS = (0, 1000, 500, 200, 800, 300, 700, 100, 600, 400, 900)
# Edited in the push-time copy to split the strategies across parallel sessions.
CURVE_STRATEGIES = ("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend")
JITTER_MEANS_MS = (500, 200)
JITTER_CVS = (1.0, 0.5)
CPU_DEADLINE_S = 11 * 3600  # CPU sessions also end at 12 h

# MODE "cells": an explicit list of (label, run.py arguments, output name), set
# in the push-time copy. Lets a new experiment run without new kernel code; it
# is gated on the lazy-render check like every other CPU mode.
CUSTOM_CELLS: list = []

# MODE "pusht": Diffusion Policy on Push-T, the second learned policy. Cells as
# in CUSTOM_CELLS, set in the push-time copy. No render gate (Push-T has no lazy
# path); the validation cell (receding horizon k = 8 at 0 ms, LeRobot's own
# protocol, seeds 0-99) must reproduce the published 65.4% before the grid runs.
PUSHT_CELLS: list = []
CPU_LATENCIES_MS = (0, 200, 500)
CPU_EPISODES = 20

# The GPU grid. 50 fresh seeds per cell, starting at 100 so they do not overlap
# the n=20 sweep already in the repo: identical configuration, disjoint seeds,
# so the two can be pooled into n=70 rather than one replacing the other.
GRID_EPISODES = 50
GRID_SEED0 = 100
GRID_LATENCIES_MS = (0, 500, 200)  # most informative first; a cut-off run loses the last
GRID_STRATEGIES = ("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend")
# Stop *starting* cells after this much wall clock. Kaggle kills the session at
# 12 h, and a kill risks the output not being saved at all; one cell is ~45 min,
# so over two hours of headroom costs little and keeps the session's end clean.
DEADLINE_S = 9.5 * 3600

STARTED = time.time()


def sh(cmd: str) -> int:
    print(f"\n>> {cmd}", flush=True)
    return subprocess.run(cmd, shell=True).returncode


def locate_project() -> None:
    """Put the repo at /kaggle/working/jetlag whatever shape the dataset took.

    Kaggle sometimes extracts an uploaded archive and sometimes leaves it as a
    file, and the mount path has changed between platform versions. So: look
    for an archive first, then for an already-extracted pyproject.toml.
    """
    inputs = pathlib.Path("/kaggle/input")
    shutil.rmtree(REPO, ignore_errors=True)
    archives = [p for p in inputs.rglob("*.zip") if "jetlag" in p.name]
    if archives:
        staging = WORK / "_extracted"
        shutil.rmtree(staging, ignore_errors=True)
        with zipfile.ZipFile(archives[0]) as zf:
            zf.extractall(staging)
        root = next(p.parent for p in staging.rglob("pyproject.toml"))
        shutil.move(str(root), str(REPO))
    else:
        root = next(p.parent for p in inputs.rglob("pyproject.toml"))
        shutil.copytree(root, REPO)

    if not (REPO / "jetlag" / "__init__.py").exists():
        sys.exit(f"project not found under {REPO}: {sorted(p.name for p in REPO.iterdir())}")
    print(f"project at {REPO} (from {root})", flush=True)


LABMAZE_STUB = pathlib.Path("/tmp/labmaze_stub")

STUB_INIT = (
    "raise ImportError('labmaze is a stand-in here: the real package has no "
    "wheel for this Python, so maze arenas are unavailable.')\n"
)

STUB_PYPROJECT = """\
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "labmaze"
version = "1.0.6"

[tool.setuptools]
packages = ["labmaze"]
"""


def install_labmaze_stub() -> None:
    """Install an empty package named labmaze so pip's resolver is satisfied.

    dm_control declares labmaze as a requirement. labmaze ships no wheel for
    Python 3.13 and cannot be built without Bazel, and pip installs nothing at
    all when one build fails. Only dm_control's maze arenas import labmaze, and
    ALOHA never loads them.

    Skipping the dependency by hand was tried first and was worse: installing
    packages one at a time bypasses the resolver, which then paired the newest
    dm_control (needs mujoco >= 4.0.1) with the mujoco < 3.9 that gym-aloha
    pins. With a stand-in for the one unbuildable package, pip can resolve
    everything else together and pick versions that actually agree.
    """
    package = LABMAZE_STUB / "labmaze"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(STUB_INIT)
    (LABMAZE_STUB / "pyproject.toml").write_text(STUB_PYPROJECT)
    sh(f"pip install -q {LABMAZE_STUB}")


def install_dependencies() -> None:
    """lerobot and gym-aloha, resolved together."""
    sh("python --version")
    install_labmaze_stub()
    # The [dataset] extra supplies `av`, which lerobot's policy modules import.
    sh('pip install -q "lerobot[dataset]" gym-aloha')
    packages = "mujoco|dm.control|gym.aloha|lerobot|gymnasium|torch|numpy"
    sh(f"pip list 2>/dev/null | grep -i -E '^({packages}) '")
    check = (
        "import mujoco, lerobot, dm_control, gym_aloha; "
        "print('imports ok: mujoco', mujoco.__version__)"
    )
    sh(f'python -c "{check}"')


def cleanup() -> None:
    """Leave only results in the output. The repo copy and caches are noise,
    and they make the output slow to download."""
    shutil.rmtree(REPO, ignore_errors=True)
    shutil.rmtree(WORK / "_extracted", ignore_errors=True)
    shutil.rmtree(WORK / ".hf", ignore_errors=True)


def pick_renderer() -> None:
    """Choose a MuJoCo GL backend that works on this machine.

    EGL needs a GPU device. A CPU-only session has none, so fall back to
    OSMesa software rendering, which is slow but enough for a wiring check.
    """
    probe = (
        "import mujoco; m = mujoco.MjModel.from_xml_string("
        "'<mujoco><worldbody><geom size=\\'.1\\'/></worldbody></mujoco>'); "
        "r = mujoco.Renderer(m, 48, 64); r.update_scene(mujoco.MjData(m)); "
        "print('render ok', r.render().shape)"
    )
    for backend in ("egl", "osmesa"):
        if backend == "osmesa":
            sh("apt-get install -y -qq libosmesa6 libosmesa6-dev > /dev/null 2>&1")
        env = f"MUJOCO_GL={backend} PYOPENGL_PLATFORM={backend}"
        if sh(f'{env} python -c "{probe}"') == 0:
            os.environ["MUJOCO_GL"] = backend
            os.environ["PYOPENGL_PLATFORM"] = backend
            print(f"renderer: {backend}", flush=True)
            return
    print("no working GL backend found; the sanity run will say so")


def cpu_sweep() -> int:
    """The strategy sweep without a GPU: slower, and split so it survives a kill.

    The control run measured ~84 s per episode on a Kaggle CPU with OSMesa
    software rendering. The cost is dominated by rendering a 480x640 frame every
    tick, which a GPU would help with and ACT inference, which it would help
    with less. So a CPU session cannot do the whole grid, but it can do a useful
    slice of it inside the 12-hour limit.

    **One invocation per latency, each writing its own CSV.** ``benchmarks/run.py``
    flushes every row as it goes, so a killed run keeps its finished episodes, but
    its ``.meta.json`` is written only at the end and a half-filled cell is easy
    to mistake for a whole one. Split this way, every complete file is a
    complete, self-describing cell.
    """
    results = WORK / "results"
    codes = []
    for latency in CPU_LATENCIES_MS:
        codes.append(
            sh(
                f"cd {REPO} && python benchmarks/run.py --backend aloha "
                f"--latencies-ms {latency} --episodes {CPU_EPISODES} "
                f"--out {results}/aloha_sweep_{int(latency)}ms.csv"
            )
        )
        print(f"=== {latency} ms done (exit {codes[-1]}) ===", flush=True)
    print()
    print(f"CPU sweep: {len(CPU_LATENCIES_MS)} latencies x {CPU_EPISODES} episodes per strategy.")
    print("n per cell is small; treat success differences as indicative, not established.")
    return max(codes) if codes else 0


def gpu_grid() -> int:
    """The n=50 grid, one invocation per (latency, strategy) cell.

    One cell per CSV for the same reason the CPU sweep split by latency: a cell
    with a ``.meta.json`` beside it is known complete, and one without is the
    cell the session limit cut short. Rows are flushed per episode, so even that
    one keeps what it finished.

    Latencies run most-informative first, so a short session still yields whole
    latencies rather than a grid with holes in it.
    """
    results = WORK / "results"
    codes = []
    cells = [(lat, strat) for lat in GRID_LATENCIES_MS for strat in GRID_STRATEGIES]
    for i, (latency, strategy) in enumerate(cells, 1):
        elapsed = time.time() - STARTED
        if elapsed > DEADLINE_S:
            print()
            print(f"=== {elapsed / 3600:.1f} h elapsed; stopping before cell "
                  f"{i}/{len(cells)} ({strategy} @ {latency} ms). "
                  f"{len(codes)} cells written. ===", flush=True)
            break
        print()
        print(f"=== cell {i}/{len(cells)}: {strategy} @ {latency} ms "
              f"({elapsed / 3600:.1f} h elapsed) ===", flush=True)
        codes.append(
            sh(
                f"cd {REPO} && python benchmarks/run.py --backend aloha "
                f"--strategies {strategy} --latencies-ms {latency} "
                f"--episodes {GRID_EPISODES} --seed0 {GRID_SEED0} "
                f"--out {results}/aloha_grid_{strategy}_{int(latency)}ms.csv"
            )
        )
    print()
    print(f"GPU grid: {len(codes)}/{len(cells)} cells at {GRID_EPISODES} episodes, "
          f"seeds {GRID_SEED0}..{GRID_SEED0 + GRID_EPISODES - 1}.")
    print("Disjoint from the n=20 sweep in the repo, same configuration, so pool them.")
    return max(codes) if codes else 0


def lazy_render_gate() -> bool:
    """Lazy rendering must reproduce eager rendering and the committed sweep exactly.

    Every result before 2026-11-21 was made with gym-aloha rendering three
    cameras per tick. The curve and jitter runs render one camera on demand,
    ~10x faster. They only start if the two give identical actions.
    """
    return sh(f"cd {REPO} && python scripts/check_lazy_render.py") == 0


def run_cells(cells, deadline_s: float, backend: str = "aloha") -> int:
    """Run (label, extra args, out name) cells in order, one CSV each, until the deadline."""
    results = WORK / "results"
    codes = []
    for i, (label, extra, name) in enumerate(cells, 1):
        elapsed = time.time() - STARTED
        if elapsed > deadline_s:
            print()
            print(f"=== {elapsed / 3600:.1f} h elapsed; stopping before cell {i}/{len(cells)} "
                  f"({label}). {len(codes)} cells written. ===", flush=True)
            break
        print()
        print(f"=== cell {i}/{len(cells)}: {label} ({elapsed / 3600:.1f} h elapsed) ===",
              flush=True)
        codes.append(
            sh(f"cd {REPO} && python benchmarks/run.py --backend {backend} {extra} "
               f"--out {results}/{name}.csv")
        )
    return max(codes) if codes else 0


PUSHT_PUBLISHED = 0.654  # eval_info.json of the pinned checkpoint, 500 episodes


def pusht_admitted(csv_path: pathlib.Path) -> bool:
    """The validation check: the Wilson 95% interval of the
    success rate must contain the checkpoint's published rate."""
    import csv  # noqa: PLC0415
    import math  # noqa: PLC0415

    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    n, k = len(rows), sum(int(r["success"]) for r in rows)
    if n == 0:
        return False
    z, p = 1.959964, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    lo, hi = centre - half, centre + half
    print(f"admission: {k}/{n} = {p:.3f}, Wilson [{lo:.3f}, {hi:.3f}], "
          f"published {PUSHT_PUBLISHED}", flush=True)
    return lo <= PUSHT_PUBLISHED <= hi


def latency_curve() -> int:
    if not lazy_render_gate():
        print("LAZY RENDER GATE FAILED: curve not run.")
        return 1
    cells = [
        (f"{strategy} @ {lat} ms",
         f"--strategies {strategy} --latencies-ms {lat} "
         f"--episodes {CURVE_EPISODES} --seed0 {CURVE_SEED0}",
         f"aloha_curve_{strategy}_{lat}ms")
        for lat in CURVE_LATENCIES_MS for strategy in CURVE_STRATEGIES
    ]
    return run_cells(cells, CPU_DEADLINE_S)


def latency_jitter() -> int:
    if not lazy_render_gate():
        print("LAZY RENDER GATE FAILED: jitter not run.")
        return 1
    cells = [
        (f"{strategy} @ {mean} ms, cv {cv}",
         f"--strategies {strategy} --latencies-ms {mean} --latency-cv {cv} "
         f"--episodes {CURVE_EPISODES} --seed0 {CURVE_SEED0}",
         f"aloha_jitter_{strategy}_{mean}ms_cv{cv:g}")
        for mean in JITTER_MEANS_MS for cv in JITTER_CVS for strategy in CURVE_STRATEGIES
    ]
    return run_cells(cells, CPU_DEADLINE_S)


def video_and_profile() -> int:
    """The README video, then the rendering profile, on CPU.

    The video replays the benchmark's own seed and checks each strategy's
    outcome against the committed sweep, so a video that does not show the
    benchmark's episode is reported rather than published.
    """
    out = WORK / "video"
    rc = sh(f"cd {REPO} && python scripts/make_video.py --out-dir {out}")
    sh(f"cd {REPO} && python scripts/profile_aloha.py --ticks 400 --k 20")
    return rc


def main() -> int:
    has_gpu = sh("nvidia-smi") == 0
    locate_project()
    install_dependencies()
    pick_renderer()

    # The offline suite needs no GPU. If it fails here the upload is broken and
    # nothing after it is worth the GPU time.
    if sh(f"cd {REPO} && python -m pytest -q -x 2>&1 | tail -5") != 0:
        print("offline tests failed; continuing, since the benchmark path is separate")

    if MODE == "pusht":
        sh('pip install -q "lerobot[dataset,diffusion]" gym-pusht')
        probe = "import gym_pusht, lerobot; print('pusht imports ok', lerobot.__version__)"
        sh(f'python -c "{probe}"')
        # Admission first: if the policy is not reproduced, the grid cannot be
        # reported, so it is not run (decided 2026-12-07).
        admission = [c for c in PUSHT_CELLS if c[2].startswith("pusht_admission")]
        rest = [c for c in PUSHT_CELLS if c not in admission]
        if admission:
            rc = run_cells(admission, CPU_DEADLINE_S, backend="pusht")
            if rc != 0 or not pusht_admitted(WORK / "results" / f"{admission[0][2]}.csv"):
                print("PUSHT ADMISSION FAILED: grid not run.")
                return 1
        return run_cells(rest, CPU_DEADLINE_S, backend="pusht")
    if MODE == "cells":
        if not lazy_render_gate():
            print("LAZY RENDER GATE FAILED: cells not run.")
            return 1
        return run_cells(CUSTOM_CELLS, CPU_DEADLINE_S)
    if MODE == "curve":
        return latency_curve()
    if MODE == "jitter":
        return latency_jitter()

    if MODE == "video":
        sh("pip install -q imageio-ffmpeg")
        return video_and_profile()

    if not has_gpu and CPU_SWEEP:
        return cpu_sweep()

    if not has_gpu:
        # Open loop at zero latency is exactly how the checkpoint was evaluated
        # upstream (n_action_steps = 100, no ensembling), and it is reported
        # there at 83% success. If this comes back far from that, the policy is
        # being driven wrongly and every other number on the page is meaningless.
        sh(f"cd {REPO} && python scripts/diagnose_aloha.py --episodes 2")
        rc = sh(
            f"cd {REPO} && python benchmarks/run.py --backend aloha "
            f"--strategies open_loop --latencies-ms 0 --episodes {CONTROL_EPISODES} "
            f"--out {WORK}/results-control/aloha_control.csv"
        )
        print()
        print("CONTROL: open loop at 0 ms latency. Compare with the published 83%.")
        print("Far below it means the wiring is wrong, not that strategies differ.")
        return rc

    # Cheap checks first, in increasing order of cost. Each one can invalidate
    # everything after it, and the grid is nine hours.
    sh(f"cd {REPO} && python scripts/diagnose_aloha.py --episodes 2")
    sh(f"cd {REPO} && python scripts/profile_aloha.py --ticks 400 --k 20")
    smoke = sh(
        f"cd {REPO} && python scripts/run_aloha.py --episodes 2 --latencies-ms 0 200 "
        f"--out-dir {WORK}/results-smoke"
    )
    if smoke != 0:
        print()
        print(f"SANITY RUN FAILED (exit {smoke}). Full grid skipped.")
        return smoke
    return gpu_grid()


if __name__ == "__main__":
    try:
        code = main()
    finally:
        cleanup()
    print(f"\nkernel finished with exit code {code}")
    # Exit 0 either way: a non-zero exit makes Kaggle discard the output files,
    # and the partial results and logs are exactly what a failed run needs.
