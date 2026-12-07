"""Side-by-side video of the stitching strategies on one episode.

    python scripts/make_video.py                    # ALOHA, 500 ms, seed 8, all four strategies
    python scripts/make_video.py --backend mock     # no MuJoCo or GPU: checks the pipeline only

Every strategy runs the same seed through ``rollout_env`` - the exact code path
the benchmark uses - with the environment wrapped to keep the camera frame each
observation already carries. So the video costs no extra rendering, shows what
the policy actually saw, and its outcomes can be checked against the benchmark
CSV: if a strategy succeeds here but failed in the sweep for this seed, the
video is not showing the benchmark, and the script says so.

**Why seed 8.** At 500 ms receding horizon fails on 16 of 20 seeds, so a failing
episode is the typical case, not a cherry-pick. Among those, seed 8 has a
receding-horizon jerk (30682) near the median rather than the extreme, and
blending and ensembling succeed on it. The caption should say all of this.

Writes ``<name>.gif`` (inline in a README) and, if ``imageio-ffmpeg`` is
available, ``<name>.mp4`` (smaller, sharper, for linking).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag import EuclideanSpace, Executor  # noqa: E402
from jetlag.sim import rollout_env, ticks_for_ms  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SWEEP_CSV = REPO / "benchmarks" / "results" / "aloha_sweep_n20.csv"
LABELS = {
    "open_loop": "open loop",
    "receding_horizon": "receding horizon",
    "temporal_ensemble": "temporal ensemble",
    "latency_aware_blend": "latency-aware blend",
}


class FrameTap:
    """Delegates to an environment and keeps the image of every observation."""

    def __init__(self, env):
        self.env = env
        self.frames: list[np.ndarray] = []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, seed=None):
        self.frames = []
        obs = self.env.reset(seed=seed)
        self._keep(obs)
        return obs

    def step(self, action):
        obs, done, info = self.env.step(action)
        self._keep(obs)
        return obs, done, info

    @property
    def success(self):
        return self.env.success

    def _keep(self, obs):
        if obs.image is not None:
            self.frames.append(np.asarray(obs.image, dtype=np.uint8).copy())


def build(backend: str, k: int, window: int):
    sys.path.insert(0, str(REPO / "benchmarks"))
    from run import build_strategies  # noqa: PLC0415 - the benchmark's own definitions

    strategies = build_strategies(k, window, guard=None)
    if backend == "mock":
        from jetlag.backends.scripted import GoalReachingBackend  # noqa: PLC0415
        from jetlag.sim import MockAlohaEnv  # noqa: PLC0415

        env = MockAlohaEnv(max_steps=120)

        def policy_for(seed):
            return GoalReachingBackend(
                goal=MockAlohaEnv.target_for(seed, env.action_dim), horizon=100,
                approach_ticks=50, noise=0.15, seed=seed, rate_hz=env.rate_hz,
            )

        return env, policy_for, strategies

    from jetlag.backends.lerobot_act import LeRobotACTBackend  # noqa: PLC0415
    from jetlag.sim import AlohaEnv  # noqa: PLC0415

    env = AlohaEnv()
    policy = LeRobotACTBackend(
        policy_path="lerobot/act_aloha_sim_transfer_cube_human", rate_hz=env.rate_hz
    )
    return env, (lambda seed: policy), strategies


def expected_outcomes(latency_ms: float, seed: int) -> dict[str, int]:
    """What the committed sweep recorded for this cell, if it has it."""
    if not SWEEP_CSV.exists():
        return {}
    with SWEEP_CSV.open(newline="", encoding="utf-8") as fh:
        return {
            r["strategy"]: int(r["success"])
            for r in csv.DictReader(fh)
            if float(r["latency_ms"]) == latency_ms and int(r["seed"]) == seed
        }


GREEN, ORANGE, GREY = (27, 175, 122), (235, 104, 52), (200, 200, 190)
BAR, TEXT = (20, 20, 20), (240, 240, 236)


def _font(px: int):
    """A scalable font where Pillow has one (>= 10.1); the bitmap default
    collapses word spacing at small sizes."""
    from PIL import ImageFont  # noqa: PLC0415

    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def panel(frame: np.ndarray, title: str, status: str, ok: bool | None, size: tuple[int, int]):
    from PIL import Image, ImageDraw  # noqa: PLC0415

    height, width = size
    img = Image.fromarray(frame).convert("RGB").resize((width, height), Image.BILINEAR)
    draw = ImageDraw.Draw(img)
    bar = max(18, height // 10)
    font = _font(max(11, bar - 7))
    draw.rectangle([0, 0, width, bar], fill=BAR)
    draw.text((6, bar // 2), title, fill=TEXT, font=font, anchor="lm")
    if status:
        colour = GREY if ok is None else (GREEN if ok else ORANGE)
        draw.rectangle([0, height - bar, width, height], fill=BAR)
        draw.text((6, height - bar // 2), status, fill=colour, font=font, anchor="lm")
    # A frame in the bar colour separates the tiles without changing their size,
    # which has to stay a multiple of 16 for the video codec.
    draw.rectangle([0, 0, width - 1, height - 1], outline=BAR, width=2)
    return np.asarray(img)


def compose(runs, size, every, hold=0):
    """Tile the runs 2-across. A finished episode holds its last frame.

    The final index is always included, whatever ``every`` is: otherwise an
    episode that runs to the time limit is never shown finished, and its
    FAILED label - the thing the video exists to show - never appears. The
    last composite is then repeated ``hold`` times so it can be read before
    the loop restarts.
    """
    length = max(len(r["frames"]) for r in runs)
    cols = 2
    rows = (len(runs) + cols - 1) // cols
    indices = list(range(0, length, every))
    if indices[-1] != length - 1:
        indices.append(length - 1)
    out = []
    for i in indices:
        tiles = []
        for r in runs:
            j = min(i, len(r["frames"]) - 1)
            if i >= len(r["frames"]) - 1:
                word = "SUCCESS" if r["success"] else "FAILED"
                status, ok = f"{word} at tick {r['n_ticks']}", r["success"]
            else:
                status, ok = f"tick {i}", None
            tiles.append(panel(r["frames"][j], r["title"], status, ok, size))
        while len(tiles) < rows * cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = [np.concatenate(tiles[c * cols:(c + 1) * cols], axis=1) for c in range(rows)]
        out.append(np.concatenate(grid, axis=0))
    out.extend([out[-1]] * hold)
    return out


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--backend", choices=["aloha", "mock"], default="aloha")
    p.add_argument("--latency-ms", type=float, default=500.0)
    p.add_argument("--seed", type=int, default=8)
    p.add_argument("--strategies", nargs="*", default=list(LABELS))
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--every", type=int, default=3, help="keep every n-th tick")
    p.add_argument("--panel", type=int, nargs=2, default=[192, 256], metavar=("H", "W"))
    p.add_argument("--out-dir", default=str(REPO / "outputs" / "video"))
    p.add_argument("--name", default=None)
    args = p.parse_args()

    env, policy_for, strategies = build(args.backend, args.k, args.window)
    tap = FrameTap(env)
    ticks = ticks_for_ms(args.latency_ms, env.rate_hz)
    expected = expected_outcomes(args.latency_ms, args.seed) if args.backend == "aloha" else {}

    runs, mismatches = [], []
    for name in args.strategies:
        executor = Executor(
            policy_for(args.seed), strategies[name](), latency=ticks, space=EuclideanSpace()
        )
        result = rollout_env(executor, tap, seed=args.seed)
        runs.append({
            "title": f"{LABELS[name]} @ {args.latency_ms:g} ms",
            "frames": list(tap.frames),
            "success": bool(result.success),
            "n_ticks": result.n_ticks,
        })
        note = ""
        if name in expected:
            agrees = expected[name] == int(result.success)
            note = "matches the sweep" if agrees else f"sweep recorded {expected[name]}: MISMATCH"
            if not agrees:
                mismatches.append(name)
        print(
            f"{name:<20} success={int(result.success)} ticks={result.n_ticks} "
            f"frames={len(tap.frames)} {note}",
            flush=True,
        )

    fps = env.rate_hz / args.every  # real time
    frames = compose(runs, tuple(args.panel), args.every, hold=int(round(2 * fps)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{args.backend}_{int(args.latency_ms)}ms_seed{args.seed}"

    from PIL import Image  # noqa: PLC0415

    gif = out_dir / f"{name}.gif"
    images = [Image.fromarray(f) for f in frames]
    images[0].save(
        gif, save_all=True, append_images=images[1:], loop=0,
        duration=int(round(1000 / fps)), optimize=True,
    )
    print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB, {len(frames)} frames, {fps:g} fps)")
    try:
        import imageio.v3 as iio  # noqa: PLC0415

        mp4 = out_dir / f"{name}.mp4"
        iio.imwrite(mp4, np.stack(frames), fps=fps, codec="libx264")
        print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")
    except Exception as exc:  # optional output; the GIF is the deliverable
        print(f"no mp4 ({type(exc).__name__}: {exc})")

    env.close()
    if mismatches:
        print(
            f"WARNING: {mismatches} differ from the committed sweep for seed {args.seed}; "
            "this video does not show the benchmark's episode."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
