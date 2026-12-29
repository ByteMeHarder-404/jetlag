"""Sweep strategies against inference latency and write one row per episode.

Two modes:

* ``--backend mock`` — no MuJoCo, no GPU, no downloads. Runs in seconds and
  exercises every line of the harness. Use it to check the sweep before paying
  for the real one.
* ``--backend aloha`` — LeRobot ACT on ``gym_aloha/AlohaTransferCube-v0``. This
  is the real benchmark, intended for Kaggle; see ``kaggle/``.

Latencies are given in milliseconds and converted to ticks through the
environment's control rate, because that is the only way the number means
anything: at ALOHA's 50 Hz, 100 ms is 5 ticks.

Output is a tidy CSV, one row per (strategy, latency, seed), so the plotting
step needs no knowledge of how the sweep was run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag import (  # noqa: E402
    EuclideanSpace,
    Executor,
    LatencyAwareBlend,
    LeRobotAlignedMerge,
    OpenLoop,
    RecedingHorizon,
    TemporalEnsemble,
    __version__,  # noqa: E402
)
from jetlag.latency import LognormalLatency, parse_model  # noqa: E402
from jetlag.metrics import summarize  # noqa: E402
from jetlag.results import EPISODE_FIELDS, machine  # noqa: E402
from jetlag.sim import rollout_env, ticks_for_ms  # noqa: E402

FIELDS = EPISODE_FIELDS  # one definition of the CSV columns, in jetlag.results


class FrameTap:
    """Delegates to an environment and keeps one RGB frame per tick, for videos.

    ``source="obs"`` keeps the camera image each observation already carries (what the
    policy saw); ``"render"`` asks the environment for its own, usually larger, view.
    Neither changes the episode. Frames are shrunk to at most ``size`` pixels on the longer
    side as they are taken, so a long episode stays small in memory.
    """

    def __init__(self, env, source: str = "obs", size: int | None = 256):
        self.env, self.source, self.size = env, source, size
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
        frame = self.env.render() if self.source == "render" else obs.image
        if frame is None:
            return
        frame = np.asarray(frame, dtype=np.uint8)
        if self.size and max(frame.shape[:2]) > self.size:
            from PIL import Image  # noqa: PLC0415 - only when frames are kept

            h, w = frame.shape[:2]
            scale = self.size / max(h, w)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            frame = np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR))
        self.frames.append(frame.copy())


def run_episode(executor, env, seed, frames_to=None, source="obs", size=256, rate_hz=None):
    """``rollout_env``, and if ``frames_to`` is a path, the episode's frames saved there."""
    if frames_to is None:
        return rollout_env(executor, env, seed=seed)
    tap = FrameTap(env, source, size)
    result = rollout_env(executor, tap, seed=seed)
    if not tap.frames:  # the episode stands; only its video is lost
        print(f"    no frames for seed {seed} (source {source!r})", flush=True)
        return result
    Path(frames_to).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(frames_to, frames=np.stack(tap.frames), success=int(result.success),
                        n_ticks=int(result.n_ticks), rate_hz=float(rate_hz or env.rate_hz),
                        seed=int(seed))
    return result


def parse_delay(text: str | None) -> int | tuple[int, int]:
    """``"5"`` is a fixed 5-tick wait; ``"0:10"`` a uniform random wait in 0..10."""
    if not text:
        return 0
    if ":" in text:
        low, high = text.split(":")
        return (int(low), int(high))
    return int(text)


def build_strategies(
    k: int,
    window: int,
    guard: float | None,
    request_delay: int | tuple[int, int] = 0,
    blend_steps: int = 10,
    blend_weight: float = 0.5,
) -> dict:
    """The strategies, all sharing one replan interval so k is not a confound.

    Each entry takes the episode seed, which seeds any random request delay so
    an episode is reproducible. With the default arguments every strategy is
    exactly what produced the committed results.
    """
    rd = request_delay
    return {
        "open_loop": lambda seed=None: OpenLoop(),
        "receding_horizon": lambda seed=None: RecedingHorizon(k=k, request_delay=rd, seed=seed),
        "temporal_ensemble": lambda seed=None: TemporalEnsemble(
            k=k, m=0.1, guard=guard, request_delay=rd, seed=seed
        ),
        "latency_aware_blend": lambda seed=None: LatencyAwareBlend(
            k=k, window=window, request_delay=rd, seed=seed
        ),
        # Not in the default set: run with --strategies lerobot_aligned.
        "lerobot_aligned": lambda seed=None: LeRobotAlignedMerge(
            k=k, blend_steps=blend_steps, blend_weight=blend_weight, request_delay=rd, seed=seed
        ),
    }


DEFAULT_STRATEGIES = ["open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"]


def make_env_and_backend(args):
    """Returns (env, make_backend, label, metric_dims), from jetlag.presets.

    The presets are the single definition of each environment and policy, shared
    with the tuner. ``--horizon``/``--noise`` apply to the scripted presets and
    are passed through as given, so a committed run's meta.json replays exactly.
    """
    from jetlag.presets import preset  # noqa: PLC0415

    built = preset(
        args.backend,
        max_ticks=args.max_ticks,
        horizon=args.horizon,
        noise=args.noise,
        policy=args.policy,
        task=args.task,
        device=args.device,
    )
    return built.env, built.backend_for, built.name, built.metric_dims, built


def run_cell_batched(built, make_strategy, seeds, latency_for, space, executor_options,
                     frames_for=lambda seed: None, frames_source="obs", frames_size=256):
    """All seeds of one cell at once, policy calls batched (``--batch``).

    Each episode gets its own environment, executor and episode backend; only
    the network is shared. Returns (result, wall seconds) per seed, in order.
    """
    from jetlag.sim.batch import BatchCoordinator  # noqa: PLC0415

    coordinator = BatchCoordinator(built.shared.predict_batch)

    def job(seed):
        env = built.make_env()
        executor = Executor(coordinator.wrap(built.shared.episode(seed)), make_strategy(seed),
                            latency_ms=latency_for(seed), space=space, **executor_options)
        t0 = time.perf_counter()
        result = run_episode(executor, env, seed, frames_for(seed), frames_source, frames_size)
        env.close()
        return result, time.perf_counter() - t0

    out = coordinator.run([lambda s=s: job(s) for s in seeds])
    sizes = coordinator.batch_sizes
    print(f"    {len(sizes)} batched calls, mean batch {np.mean(sizes):.1f}", flush=True)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["mock", "gripper", "aloha", "pusht", "libero"],
                   default="mock")
    p.add_argument("--policy", default=None, help="default: the preset's checkpoint")
    p.add_argument("--task", default=None, help="default: the preset's task")
    p.add_argument("--device", default=None, help="cuda / cpu; default auto")
    p.add_argument(
        "--latencies-ms",
        type=float,
        nargs="+",
        default=[0, 50, 100, 200, 300, 500],
        help="inference round-trip times to simulate",
    )
    p.add_argument(
        "--latency-cv",
        type=float,
        default=0.0,
        help="spread of per-request latency (std / mean, lognormal); 0 is constant",
    )
    p.add_argument("--episodes", type=int, default=10, help="seeds per cell")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--k", type=int, default=20, help="ticks between replans")
    p.add_argument("--window", type=int, default=20, help="crossfade length in ticks")
    p.add_argument("--guard", type=float, default=None, help="ensemble disagreement guard")
    p.add_argument("--horizon", type=int, default=100, help="chunk length (mock backend)")
    p.add_argument("--noise", type=float, default=0.15, help="chunk noise (mock backend)")
    p.add_argument("--max-ticks", type=int, default=None)
    p.add_argument("--strategies", nargs="*", default=None,
                   help="subset to run; lerobot_aligned is available but not run by default")
    p.add_argument("--request-delay", default=None,
                   help='extra wait before each request: "5" fixed, "0:10" uniform random')
    p.add_argument("--blend-steps", type=int, default=10, help="lerobot_aligned blend_steps")
    p.add_argument("--blend-weight", type=float, default=0.5,
                   help="lerobot_aligned blend_weight (LeRobot's default is 0.5)")
    p.add_argument("--batch", action="store_true",
                   help="run a cell's episodes side by side and batch the policy calls "
                        "(aloha, pusht and libero)")
    p.add_argument("--latency-model", default=None, metavar="SPEC",
                   help='correlated or measured latency, e.g. "ar1:cv=0.5,rho=0.8", '
                        '"two_state:slow_x=4", "trace:path=t.csv,mode=block"; its mean is '
                        "each --latencies-ms value (see jetlag.latency.parse_model)")
    p.add_argument("--inflight", choices=["wait", "supersede", "cancel"], default="wait",
                   help="what happens to a request due while another is pending")
    p.add_argument("--max-inflight", type=int, default=None,
                   help="most pending requests under supersede (default 2)")
    p.add_argument("--servers", type=int, default=None,
                   help="requests that compute at once (default: all; 1 = one GPU, queue)")
    p.add_argument("--frames", default=None, metavar="DIR",
                   help="save the camera frames of the --frames-seeds episodes here, one .npz "
                        "per episode, for scripts/make_video.py; the episodes are unchanged")
    p.add_argument("--frames-seeds", type=int, nargs="+", default=None)
    p.add_argument("--frames-source", choices=["obs", "render"], default="obs",
                   help="obs: the image the policy saw; render: the environment's own view")
    p.add_argument("--frames-size", type=int, default=256,
                   help="longest side of a saved frame, in pixels")
    p.add_argument("--out", default="benchmarks/results/sweep.csv")
    args = p.parse_args()
    if args.frames and not args.frames_seeds:
        p.error("--frames needs --frames-seeds")
    if args.latency_model and args.latency_cv > 0:
        p.error("give --latency-cv or --latency-model, not both")

    env, make_backend, label, metric_dims, built = make_env_and_backend(args)
    if args.batch and built.shared is None:
        raise SystemExit(f"--batch is not available for the {label} preset")
    delay = parse_delay(args.request_delay)
    strategies = build_strategies(
        args.k, args.window, args.guard, delay, args.blend_steps, args.blend_weight
    )
    if args.strategies is None:
        strategies = {n: strategies[n] for n in DEFAULT_STRATEGIES}
    if args.strategies:
        missing = set(args.strategies) - set(strategies)
        if missing:
            raise SystemExit(f"unknown strategies: {sorted(missing)}")
        strategies = {n: strategies[n] for n in args.strategies}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    space = EuclideanSpace()
    rows = []
    executor_options = {"rate_hz": env.rate_hz, "inflight": args.inflight,
                        "max_inflight": args.max_inflight, "servers": args.servers}

    n_cells = len(args.latencies_ms) * len(strategies) * args.episodes
    print(
        f"backend={label} rate={env.rate_hz:g} Hz  k={args.k} window={args.window}  "
        f"{n_cells} episodes -> {out_path}",
        flush=True,
    )

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()

        for latency_ms in args.latencies_ms:
            ticks = ticks_for_ms(latency_ms, env.rate_hz)
            for name, make_strategy in strategies.items():
                models = {}

                def latency_for(seed, latency_ms=latency_ms, models=models):
                    # Variable latency is drawn per request, seeded by the episode,
                    # so strategies on one seed face the same delays.
                    if args.latency_model:
                        models[seed] = parse_model(args.latency_model, latency_ms, seed,
                                                   env.rate_hz)
                        return models[seed]
                    if args.latency_cv > 0:
                        models[seed] = LognormalLatency(
                            latency_ms, args.latency_cv, env.rate_hz, seed)
                        return models[seed]
                    return latency_ms

                seeds = [args.seed0 + i for i in range(args.episodes)]

                def frames_for(seed, name=name, latency_ms=latency_ms):
                    if not args.frames or seed not in args.frames_seeds:
                        return None
                    return Path(args.frames) / f"{name}_{latency_ms:g}ms_s{seed}.npz"

                if args.batch:
                    outcomes = run_cell_batched(built, make_strategy, seeds, latency_for, space,
                                                executor_options, frames_for,
                                                args.frames_source, args.frames_size)
                else:
                    outcomes = []
                    for seed in seeds:
                        t0 = time.perf_counter()
                        executor = Executor(make_backend(seed), make_strategy(seed),
                                            latency_ms=latency_for(seed), space=space,
                                            **executor_options)
                        result = run_episode(executor, env, seed, frames_for(seed),
                                             args.frames_source, args.frames_size)
                        outcomes.append((result, time.perf_counter() - t0))
                for seed, (result, wall) in zip(seeds, outcomes, strict=True):
                    model = models.get(seed)
                    metrics = summarize(result.log, space, dims=metric_dims)
                    row = {
                        "backend": label,
                        "strategy": name,
                        "k": args.k,
                        "window": args.window,
                        "latency_ms": latency_ms,
                        "latency_ticks": ticks,
                        "latency_cv": args.latency_cv,
                        "request_delay": args.request_delay or "0",
                        "blend_steps": args.blend_steps if name == "lerobot_aligned" else "",
                        "blend_weight": args.blend_weight if name == "lerobot_aligned" else "",
                        "realized_latency_ms": (
                            round(model.realized_mean_ms, 3) if model else latency_ms
                        ),
                        "inflight": args.inflight,
                        "max_inflight": ((args.max_inflight or 2)
                                         if args.inflight == "supersede" else ""),
                        "servers": args.servers if args.servers is not None else "",
                        "latency_model": model.describe() if args.latency_model else "",
                        "overhead_ms": 0.0,
                        "seed": seed,
                        "success": int(result.success),
                        "wall_s": round(wall, 3),
                        **{
                            key: value
                            for key, value in asdict(metrics).items()
                            if key in FIELDS
                        },
                    }
                    writer.writerow(row)
                    rows.append(row)
                    fh.flush()

                cell = [r for r in rows if r["strategy"] == name and r["latency_ms"] == latency_ms]
                print(
                    f"  {latency_ms:6.0f} ms ({ticks:3d} ticks)  {name:<20}"
                    f" success={np.mean([r['success'] for r in cell]):.2f}"
                    f"  jerk={np.mean([r['jerk'] for r in cell]):10.2f}"
                    f"  seam={np.mean([r['mean_boundary_jump'] for r in cell]):.5f}"
                    f"  stalls={np.mean([r['n_stalls'] for r in cell]):.1f}",
                    flush=True,
                )

    meta = out_path.with_suffix(".meta.json")
    meta.write_text(json.dumps({"jetlag": __version__, **vars(args), "machine": machine()},
                               indent=2, default=str),
                    encoding="utf-8")
    env.close()
    print(f"\nwrote {len(rows)} rows to {out_path}\nconfig in {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
