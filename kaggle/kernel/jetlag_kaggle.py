"""Kaggle kernel: the ALOHA latency benchmark, end to end.

Pushed with ``kaggle kernels push -p kaggle/kernel``. It expects the project
attached as the dataset ``jetlag`` (one archive of the repo), a GPU, and
internet for pip and the Hugging Face checkpoint.

Order matters: a two-episode sanity run goes first, and the full sweep only
starts if that exits cleanly. A wiring problem then costs a minute of GPU time
instead of the whole session.
"""

import json
import os
import pathlib
import shutil
import signal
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

# MODE "traces": measure built-in latency traces. Each item is (preset, catalog
# name); "{hw}" in the name becomes the machine (t4, p100, cpu). Empty means the
# default: ACT on ALOHA and Diffusion Policy on Push-T. SmolVLA is measured in
# MODE "libero", because LIBERO's MuJoCo pin conflicts with gym-aloha.
TRACE_JOBS: list = []
DEFAULT_TRACE_JOBS = [("aloha", "act-aloha-{hw}"), ("pusht", "diffusion-pusht-{hw}")]

# MODE "libero": the reference run with LeRobot's own evaluator, then jetlag on
# fresh seeds, then a SmolVLA trace. Settings match jetlag's LiberoEnv
# (plan: notes, 2026-12-22). Fixed here, not in the push-time copy.
SMOLVLA_LIBERO = "lerobot/smolvla_libero"
SMOLVLA_LIBERO_REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
LIBERO_REFERENCE_SEED = 1000
LIBERO_READMIT_SEEDS = range(100, 200)
# Attempt 3, after the initial-state fix (fixed 2026-12-28). Runs only
# if scripts/libero_parity.py (MODE "libero_parity") or
# scripts/libero_followup.py (MODE "libero_followup") says GO, or directly with
# MODE "libero_admit3" (plan fixed 2026-12-28, after the follow-up). Same rule,
# same 2026-12-27 reference.
LIBERO_READMIT3_SEEDS = range(300, 400)
# The 2026-12-27 lerobot-eval reference, as published with libero/v1's validation evidence.
LIBERO_REFERENCE_DIR = "benchmarks/results/libero/validation/libero_reference"

# MODE "libero_grid1" / "libero_grid2": the libero/v1 grid (constant 0, 200, 500 ms) and the
# SmolVLA trace experiment, split by seed across two parallel sessions. Each session runs every
# cell on its half of seeds 200-249 (plan fixed 2026-12-18, rechecked 2026-12-28). Validation
# is already done (benchmarks/results/libero/validation), so it is not rerun.
LIBERO_GRID_HALVES = {"libero_grid1": range(200, 225), "libero_grid2": range(225, 250)}
LIBERO_GRID_STRATEGIES = ("receding_horizon", "open_loop", "temporal_ensemble",
                          "latency_aware_blend")
# Primary latencies first, then the trace experiment, then 200 ms.
LIBERO_GRID_ORDER = (0, 500, "trace", 200)
LIBERO_TRACE = "smolvla-libero-t4"
LIBERO_TRACE_MEAN_MS = 542  # the trace's mean; a label only, the trace is replayed as measured
LIBERO_BLOCK = 5  # seeds per process: a block cut short loses at most this many episodes
LIBERO_RUN = "python benchmarks/run.py --backend libero --device cuda"
# Kaggle ends a session at 12 h and a killed session may lose its output, so the kernel stops
# itself just short of that: a block still running at LIBERO_STOP_S is killed, and no block
# starts unless it has LIBERO_BLOCK_GUARD_S left (five failed episodes take about 9 min).
LIBERO_STOP_S = 11 * 3600 + 50 * 60
LIBERO_BLOCK_GUARD_S = 12 * 60
LIBERO_MAX_CONSECUTIVE_FAILURES = 3

# MODE "videos": the Push-T and LIBERO videos. Each benchmark's own command with its
# published settings, plus --frames for the candidate episodes that
# `scripts/make_video.py --choose pusht|libero` picks (rule fixed 2026-12-29, before any
# video was made). make_video.py writes a video only for a candidate whose four outcomes
# all match the published run.
VIDEO_STRATEGIES = LIBERO_GRID_STRATEGIES
VIDEO_PUSHT_SEEDS = (235, 201, 248)
VIDEO_LIBERO_SEEDS = (202, 221, 226)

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

# Kaggle's own log has come back empty from several sessions, so everything the
# kernel and its commands print is also written here, in the output.
LOG = WORK / "results" / "kernel_run.log"


class _Tee:
    def __init__(self, stream, path: pathlib.Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream, self.file = stream, open(path, "a", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def sh(cmd: str) -> int:
    print(f"\n>> {cmd}", flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    # pipefail keeps the command's exit code through the tee.
    tee = ["bash", "-o", "pipefail", "-c", f"( {cmd} ) 2>&1 | tee -a {LOG}"]
    return subprocess.run(tee).returncode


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


def hardware() -> tuple[str, str]:
    """(full name, short tag) of the accelerator, or of the CPU."""
    out = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True,
                         capture_output=True, text=True)
    name = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    if name:
        tag = next((t for t in ("t4", "p100", "l4", "a100", "v100") if t in name.lower()), "gpu")
        return name, tag
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        cpu = "CPU"
    return f"CPU ({cpu})", "cpu"


def copy_traces_out() -> None:
    """The repo copy is deleted at the end of the session; keep the traces."""
    src = REPO / "jetlag" / "data" / "traces"
    dst = WORK / "results" / "traces"
    dst.mkdir(parents=True, exist_ok=True)
    for path in src.glob("*"):
        shutil.copy2(path, dst / path.name)
    print(f"traces copied to {dst}: {sorted(p.name for p in dst.glob('*'))}")


def record_trace(preset: str, name: str, has_gpu: bool) -> int:
    full, tag = hardware()
    device = "cuda" if has_gpu else "cpu"
    return sh(
        f"cd {REPO} && python scripts/record_builtin_trace.py --preset {preset} "
        f"--name {name.format(hw=tag)} --hardware \"{full}\" --device {device}"
    )


def record_traces(has_gpu: bool) -> int:
    """Time predict() for each job and write catalog entries, then copy them out."""
    sh('pip install -q "lerobot[dataset,diffusion]" gym-pusht')
    rc = 0
    for preset, name in (TRACE_JOBS or DEFAULT_TRACE_JOBS):
        rc = record_trace(preset, name, has_gpu) or rc
    copy_traces_out()
    return rc


def install_libero() -> None:
    """LeRobot's LIBERO extra, and not gym-aloha.

    The LIBERO extra pins MuJoCo 3.3, while gym-aloha's dm-control wants 3.8.
    Installing both leaves an environment that satisfies neither, so this mode
    installs only what LIBERO needs.
    """
    sh("python --version")
    # SmolVLM's processor imports num2words and lerobot[libero] does not install it.
    # Pinned to the version the 2026-12-27 lerobot-eval reference ran on.
    sh('pip install -q "lerobot[libero]==0.7.1" num2words')
    sh("pip list | grep -i -E '^(mujoco|lerobot|gymnasium|torch|numpy|robosuite|hf-libero) '")


def libero_reference(results: pathlib.Path) -> int:
    """LeRobot's own evaluator on the pinned checkpoint: the admission reference.

    Same settings as jetlag's LiberoEnv: spatial suite, 220 steps, 20 Hz,
    relative control, 256 px cameras, fixed initial states, replan every 10.
    The camera rename flag is not documented, so ``--help`` is logged and the
    run is retried without it if the flag is refused.
    """
    out = results / "libero_reference"
    out.mkdir(parents=True, exist_ok=True)
    fetch = ("from huggingface_hub import snapshot_download; "
             f"print(snapshot_download('{SMOLVLA_LIBERO}', revision='{SMOLVLA_LIBERO_REVISION}'))")
    got = subprocess.run(["python", "-c", fetch], capture_output=True, text=True)
    if got.returncode != 0:
        print(got.stderr[-2000:])
        print("REFERENCE: checkpoint download failed.")
        return 1
    policy_dir = got.stdout.strip().splitlines()[-1]
    sh("lerobot-eval --help > " + str(out / "lerobot_eval_help.txt"))
    base = (
        f"lerobot-eval --policy.path={policy_dir} --policy.device=cuda "
        "--policy.n_action_steps=10 --env.type=libero --env.task=libero_spatial "
        "--env.control_mode=relative --env.init_states=true --env.episode_length=220 "
        "--env.fps=20 --env.observation_height=256 --env.observation_width=256 "
        "--eval.n_episodes=10 --eval.batch_size=1 --env.max_parallel_tasks=1 "
        f"--seed={LIBERO_REFERENCE_SEED} --output_dir={out}/eval"
    )
    rename = ("--rename_map='{\"observation.images.image\": \"observation.images.camera1\", "
              "\"observation.images.image2\": \"observation.images.camera2\"}'")
    for variant, cmd in (("with rename_map", f"{base} {rename}"), ("without rename_map", base)):
        print(f"REFERENCE: lerobot-eval {variant}", flush=True)
        rc = sh(f"{cmd} 2>&1 | tee {out}/stdout_{variant.replace(' ', '_')}.txt")
        if rc == 0:
            (out / "variant.txt").write_text(variant + "\n")
            return 0
        shutil.rmtree(out / "eval", ignore_errors=True)
    print("REFERENCE FAILED: no lerobot-eval number, so nothing can be admitted.")
    return 1


def libero_session() -> int:
    """SmolVLA on LIBERO-Spatial: reference, jetlag on fresh seeds, then a trace.

    The first admission (seeds 0-99, against the paper's 0.90) was abandoned:
    that number does not describe this checkpoint. The decision is made later,
    off Kaggle, by scripts/analyze_libero_admission.py; this kernel only writes
    the episodes and prints the script's verdict for convenience.
    """
    probe = (
        "import lerobot; print('lerobot', lerobot.__version__); "
        "from lerobot.envs.configs import LiberoEnvConfig; "
        "from lerobot.envs.factory import make_task_env; "
        "import lerobot.sim.integrations.libero; "
        "print('libero import ok', make_task_env.__name__, LiberoEnvConfig.__name__)"
    )
    if sh(f'python -c "{probe}"') != 0:
        print("LIBERO IMPORT FAILED.")
        return 1
    results = WORK / "results"
    results.mkdir(parents=True, exist_ok=True)
    common = (
        f"cd {REPO} && python benchmarks/run.py --backend libero --device cuda "
        f"--strategies receding_horizon --k 10 --window 10 --latencies-ms 0"
    )
    first = LIBERO_READMIT_SEEDS.start
    if sh(f"{common} --episodes 1 --seed0 {first} --out {results / 'libero_smoke.csv'}") != 0:
        print("LIBERO SMOKE FAILED: nothing else run.")
        return 1
    libero_reference(results)
    for start in range(first, LIBERO_READMIT_SEEDS.stop, 10):
        if time.time() - STARTED > 9.5 * 3600:
            print(f"deadline reached before seeds {start}-{LIBERO_READMIT_SEEDS.stop - 1}")
            break
        print(f"jetlag seeds {start}-{start + 9}", flush=True)
        if sh(f"{common} --episodes 10 --seed0 {start} "
              f"--out {results / f'libero_readmit_s{start}.csv'}") != 0:
            print(f"JETLAG CHUNK FAILED at seed {start}")
            break
    record_trace("libero", "smolvla-libero-{hw}", has_gpu=True)
    copy_traces_out()
    sh(f"cd {REPO} && python scripts/analyze_libero_admission.py {results} "
       "--seeds 100-199 --pattern 'libero_readmit_s*.csv'")
    return 0


def libero_parity_session() -> int:
    """The action check, then (only on GO) admission attempt 3 on seeds 300-399."""
    results = WORK / "results"
    results.mkdir(parents=True, exist_ok=True)
    go = sh(f"cd {REPO} && python scripts/libero_parity.py {results / 'parity'}") == 0
    if not go:
        print("PARITY NO-GO: attempt 3 not run (plan fixed 2026-12-28).")
        return 0
    return libero_admission3(results)


def libero_followup_session() -> int:
    """The D2 follow-up, then (only on GO) admission attempt 3 on seeds 300-399."""
    results = WORK / "results"
    results.mkdir(parents=True, exist_ok=True)
    go = sh(f"cd {REPO} && python scripts/libero_followup.py {results / 'followup'}") == 0
    if not go:
        print("FOLLOWUP NO-GO: attempt 3 not run (plan fixed 2026-12-28).")
        return 0
    return libero_admission3(results)


def libero_admission3(results: pathlib.Path) -> int:
    """Admission attempt 3: jetlag on seeds 300-399 against the 2026-12-27 reference."""
    common = (
        f"cd {REPO} && python benchmarks/run.py --backend libero --device cuda "
        f"--strategies receding_horizon --k 10 --window 10 --latencies-ms 0"
    )
    seeds = LIBERO_READMIT3_SEEDS
    for start in range(seeds.start, seeds.stop, 10):
        if time.time() - STARTED > 10.5 * 3600:
            print(f"deadline reached before seeds {start}-{seeds.stop - 1}")
            break
        print(f"jetlag seeds {start}-{start + 9}", flush=True)
        if sh(f"{common} --episodes 10 --seed0 {start} "
              f"--out {results / f'libero_readmit3_s{start}.csv'}") != 0:
            print(f"JETLAG CHUNK FAILED at seed {start}")
            break
    sh(f"cd {REPO} && python scripts/analyze_libero_admission.py {results} "
       f"--reference {REPO / LIBERO_REFERENCE_DIR} --seeds {seeds.start}-{seeds.stop - 1} "
       f"--pattern 'libero_readmit3_s*.csv'")
    return 0


def videos_session() -> int:
    """Rerun the chosen Push-T and LIBERO episodes as published, keeping frames; then videos."""
    results = WORK / "results"
    frames, rerun, out = results / "video_frames", results / "video_rerun", results / "video"
    # Push-T as published: LeRobot 0.7.0, one batched process per strategy over all 50 seeds
    # (batching changes float rounding, so the batch has to be the same). gym-pusht's own
    # 680 px view, not the policy's 96 px input.
    sh('pip install -q "lerobot[dataset,diffusion]==0.7.0" gym-pusht imageio-ffmpeg')
    seeds = " ".join(map(str, VIDEO_PUSHT_SEEDS))
    for s in VIDEO_STRATEGIES:
        sh(f"cd {REPO} && python benchmarks/run.py --backend pusht --batch --strategies {s} "
           f"--k 8 --window 8 --latencies-ms 500 --episodes 50 --seed0 200 "
           f"--out {rerun / 'pusht' / f'pusht_{s}_500ms.csv'} --frames {frames / 'pusht'} "
           f"--frames-seeds {seeds} --frames-source render")
    sh(f"cd {REPO} && python scripts/make_video.py --backend pusht "
       f"--from-frames {frames / 'pusht'} --seeds {seeds} --rerun {rerun / 'pusht'} "
       f"--out-dir {out}")
    # LIBERO as published: LeRobot 0.7.1, unbatched, five seeds per process in one
    # environment. The chosen seed's block is replayed from its start, so the environment has
    # the same reset history it had in the published run.
    install_libero()
    sh("pip install -q imageio-ffmpeg")
    pick_renderer()
    for seed in VIDEO_LIBERO_SEEDS:
        start = 200 + (seed - 200) // LIBERO_BLOCK * LIBERO_BLOCK
        for s in VIDEO_STRATEGIES:
            sh(f"cd {REPO} && {LIBERO_RUN} --strategies {s} --k 10 --window 10 "
               f"--latencies-ms 500 --episodes {seed - start + 1} --seed0 {start} "
               f"--out {rerun / 'libero' / f'libero_{s}_s{start}_to_s{seed}.csv'} "
               f"--frames {frames / 'libero'} --frames-seeds {seed}")
        if sh(f"cd {REPO} && python scripts/make_video.py --backend libero "
              f"--from-frames {frames / 'libero'} --seeds {seed} "
              f"--rerun {rerun / 'libero'} --out-dir {out}") == 0:
            break
    return 0


def sh_until(cmd: str, stop_at: float) -> int | None:
    """sh(), but the command is killed if it is still running at ``stop_at`` (epoch seconds).

    Returns the exit code, or None if it was killed.
    """
    print(f"\n>> {cmd}", flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    tee = ["bash", "-o", "pipefail", "-c", f"( {cmd} ) 2>&1 | tee -a {LOG}"]
    proc = subprocess.Popen(tee, start_new_session=True)
    try:
        return proc.wait(timeout=max(1.0, stop_at - time.time()))
    except subprocess.TimeoutExpired:
        killpg = getattr(os, "killpg", None)
        if killpg is not None:
            killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
        return None


def libero_grid_jobs(seeds: range) -> list[tuple[str, str]]:
    """(name, run.py arguments) per block, in the order they run."""
    jobs = []
    for latency in LIBERO_GRID_ORDER:
        for start in range(seeds.start, seeds.stop, LIBERO_BLOCK):
            n = min(LIBERO_BLOCK, seeds.stop - start)
            for strategy in LIBERO_GRID_STRATEGIES:
                if latency == "trace":
                    name = f"libero_trace_{strategy}_s{start}"
                    extra = (f"--latencies-ms {LIBERO_TRACE_MEAN_MS} "
                             f"--latency-model trace:builtin={LIBERO_TRACE},mode=sequential")
                else:
                    name = f"libero_v1_{strategy}_{latency}ms_s{start}"
                    extra = f"--latencies-ms {latency}"
                jobs.append((name, f"--strategies {strategy} --k 10 --window 10 {extra} "
                                   f"--episodes {n} --seed0 {start}"))
    return jobs


def libero_grid_session(seeds: range) -> int:
    """The libero/v1 grid and the trace experiment on ``seeds``, block by block, until done or
    the stop time. Writes libero_grid_status.json listing finished, failed and remaining blocks.
    """
    results = WORK / "results"
    (results / "libero").mkdir(parents=True, exist_ok=True)
    (results / "libero_trace").mkdir(parents=True, exist_ok=True)
    stop_at = STARTED + LIBERO_STOP_S
    jobs = libero_grid_jobs(seeds)
    status: dict = {"seeds": [seeds.start, seeds.stop - 1], "done": [], "failed": [],
                    "killed": [], "not_started": []}
    consecutive = 0
    for i, (name, args) in enumerate(jobs):
        if time.time() + LIBERO_BLOCK_GUARD_S > stop_at:
            print(f"STOP TIME: {len(jobs) - i} blocks left for a follow-up session")
            status["not_started"] = [n for n, _ in jobs[i:]]
            break
        if consecutive >= LIBERO_MAX_CONSECUTIVE_FAILURES:
            print(f"{consecutive} blocks failed in a row; stopping")
            status["not_started"] = [n for n, _ in jobs[i:]]
            break
        folder = results / ("libero_trace" if name.startswith("libero_trace") else "libero")
        out = folder / f"{name}.csv"
        print(f"[{i + 1}/{len(jobs)}] {name}  ({(time.time() - STARTED) / 3600:.2f} h)",
              flush=True)
        rc = sh_until(f"cd {REPO} && {LIBERO_RUN} {args} --out {out}", stop_at)
        if rc is None:
            print(f"KILLED at the stop time: {name}")
            out.unlink(missing_ok=True)
            status["killed"].append(name)
            status["not_started"] = [n for n, _ in jobs[i + 1:]]
            break
        if rc != 0:
            print(f"BLOCK FAILED: {name}")
            out.unlink(missing_ok=True)
            status["failed"].append(name)
            consecutive += 1
            continue
        consecutive = 0
        status["done"].append(name)
    status["hours"] = round((time.time() - STARTED) / 3600, 2)
    (results / "libero_grid_status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(f"LIBERO GRID: {len(status['done'])}/{len(jobs)} blocks done, "
          f"{len(status['failed'])} failed, {len(status['killed'])} killed, "
          f"{len(status['not_started'])} not started")
    return 0


def main() -> int:
    has_gpu = sh("nvidia-smi") == 0
    locate_project()
    if MODE == "videos":
        if not has_gpu:
            print("The videos rerun GPU benchmarks; they need a GPU.")
            return 1
        return videos_session()
    if MODE in LIBERO_GRID_HALVES:
        if not has_gpu:
            print("The LIBERO grid needs a GPU.")
            return 1
        install_libero()
        pick_renderer()
        return libero_grid_session(LIBERO_GRID_HALVES[MODE])
    if MODE in ("libero_parity", "libero_followup", "libero_admit3"):
        if not has_gpu:
            print("The LIBERO checks need a GPU (the admission after them runs SmolVLA).")
            return 1
        install_libero()
        pick_renderer()
        if MODE == "libero_admit3":
            results = WORK / "results"
            results.mkdir(parents=True, exist_ok=True)
            return libero_admission3(results)
        if MODE == "libero_followup":
            return libero_followup_session()
        return libero_parity_session()
    if MODE == "libero":
        if not has_gpu:
            print("The LIBERO session needs a GPU.")
            return 1
        install_libero()
        pick_renderer()
        return libero_session()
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

    if MODE == "traces":
        return record_traces(has_gpu)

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
    sys.stdout = _Tee(sys.stdout, LOG)
    try:
        code = main()
    finally:
        cleanup()
    print(f"\nkernel finished with exit code {code}")
    # Exit 0 either way: a non-zero exit makes Kaggle discard the output files,
    # and the partial results and logs are exactly what a failed run needs.
