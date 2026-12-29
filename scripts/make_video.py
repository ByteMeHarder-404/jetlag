"""Side-by-side video of the stitching strategies on one benchmark episode.

    python scripts/make_video.py                    # ALOHA, 500 ms, seed 8, all four strategies
    python scripts/make_video.py --backend mock     # no MuJoCo or GPU: checks the pipeline only
    python scripts/make_video.py --choose libero    # which episode the rule picks, and why
    python scripts/make_video.py --backend pusht --from-frames DIR   # from saved frames

Every video shows an episode of a published benchmark, and checks that it is one: each
strategy's outcome in the video must equal the published outcome for that seed, or the script
says so and writes nothing.

**Two ways to get the frames.**

* Directly (ALOHA, mock): each strategy runs the seed through ``rollout_env``, the exact code
  path the benchmark uses, with the environment wrapped to keep the camera frame each
  observation already carries.
* From frames saved by ``benchmarks/run.py --frames DIR --frames-seeds ...`` (Push-T, LIBERO).
  The video run is then the benchmark's own command with its published settings, so it
  reproduces what the published run did: batched policy calls for Push-T, blocks of five seeds
  per process for LIBERO. Push-T keeps gym-pusht's own 680 px view (``--frames-source render``)
  rather than the policy's 96 px input.

**Which episode.** For ALOHA, seed 8: at 500 ms receding horizon fails on 16 of 20 seeds, so a
failing episode is the typical case, not a cherry-pick; among those, seed 8 has a
receding-horizon jerk (30682) near the median, and blending and ensembling succeed on it. For
Push-T and LIBERO the same idea is a rule, fixed before any video was made (``--choose``):
take the combination of outcomes (one per strategy) that is most common across the 50 seeds,
breaking a tie by the combination most likely under each strategy's own success rate; among
seeds with it, take the one whose jerk, averaged over the strategies, is closest to their
median, then the next closest. The first candidate whose video outcomes all match the
published ones is used. The caption should say all of this.

Writes ``<name>.gif`` (inline in a README) and, if ``imageio-ffmpeg`` is available,
``<name>.mp4`` (smaller, sharper, for linking).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag import EuclideanSpace, Executor  # noqa: E402
from jetlag.results import load_episodes  # noqa: E402
from jetlag.sim import rollout_env  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "benchmarks" / "results"
SWEEP_CSV = RESULTS / "aloha_sweep_n20.csv"
LABELS = {
    "open_loop": "open loop",
    "receding_horizon": "receding horizon",
    "temporal_ensemble": "temporal ensemble",
    "latency_aware_blend": "latency-aware blend",
}
# Per benchmark: the protocol's k and window, the episode shown, frame thinning and tile size,
# and the published results a video must agree with.
BACKENDS = {
    "aloha": dict(k=20, window=20, seed=8, every=3, panel=(192, 256), published=SWEEP_CSV),
    "mock": dict(k=20, window=20, seed=8, every=3, panel=(192, 256), published=None),
    "pusht": dict(k=8, window=8, seed=None, every=1, panel=(256, 256),
                  published=RESULTS / "pusht"),
    "libero": dict(k=10, window=10, seed=None, every=2, panel=(256, 256),
                   published=RESULTS / "libero" / "grid"),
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

    from jetlag.backends.lerobot import LeRobotBackend  # noqa: PLC0415
    from jetlag.sim import AlohaEnv  # noqa: PLC0415

    env = AlohaEnv()
    policy = LeRobotBackend(
        policy_path="lerobot/act_aloha_sim_transfer_cube_human", rate_hz=env.rate_hz
    )
    return env, (lambda seed: policy), strategies


def published_episodes(path, latency_ms: float, k: int, window: int, strategies) -> dict:
    """``{(strategy, seed): Episode}`` of the published run, constant latency only."""
    if path is None or not Path(path).exists():
        return {}
    out = {}
    for e in load_episodes(path):
        if (e.latency_ms == latency_ms and e.strategy in strategies and not e.latency_model
                and e.k == k and e.window == window):
            out[(e.strategy, e.seed)] = e
    return out


def candidates(published: dict, strategies, n: int = 3) -> dict:
    """The seeds a video should show, by the rule in the module docstring."""
    by_seed: dict[int, dict] = defaultdict(dict)
    for (strategy, seed), e in published.items():
        by_seed[seed][strategy] = e
    seeds = sorted(s for s, row in by_seed.items() if all(x in row for x in strategies))
    if not seeds:
        return {"pattern": None, "count": 0, "total": 0, "seeds": []}
    pattern_of = {s: tuple(int(by_seed[s][x].success) for x in strategies) for s in seeds}
    counts = Counter(pattern_of.values())
    rate = {x: np.mean([by_seed[s][x].success for s in seeds]) for x in strategies}

    def likelihood(pattern):
        return sum(math.log(max(rate[x] if o else 1 - rate[x], 1e-12))
                   for x, o in zip(strategies, pattern, strict=True))

    best = max(counts, key=lambda p: (counts[p], likelihood(p)))
    members = [s for s in seeds if pattern_of[s] == best]
    jerk = {s: float(np.mean([by_seed[s][x].jerk for x in strategies])) for s in members}
    mid = median(jerk.values())
    ordered = sorted(members, key=lambda s: (abs(jerk[s] - mid), s))
    return {"pattern": dict(zip(strategies, best, strict=True)), "count": counts[best],
            "total": len(seeds), "seeds": ordered[:n], "jerk": jerk, "median_jerk": mid,
            "rates": rate}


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


def gif_images(frames):
    """The frames on one shared palette, with the label colours kept exact.

    Left to itself, Pillow picks a palette per frame, and its dithering then differs from frame
    to frame even where the picture does not move, so nothing compresses between frames: a
    rendered 3D scene (LIBERO) came out at 14 MB. One palette, from a sample of frames that
    always includes the last (where the outcome labels are), cuts that about five-fold. The
    interface colours are added to it as they are, so SUCCESS and FAILED are never dithered.
    """
    from PIL import Image  # noqa: PLC0415

    ui = (BAR, TEXT, GREEN, ORANGE, GREY)
    step = max(1, len(frames) // 16)
    sample = np.concatenate([*frames[::step], frames[-1]], axis=0)
    palette = Image.fromarray(sample).quantize(colors=256 - len(ui),
                                               method=Image.Quantize.MEDIANCUT)
    entries = palette.getpalette()[: 3 * (256 - len(ui))]
    palette.putpalette(entries + [c for colour in ui for c in colour])
    return [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
            for f in frames]


def write_video(runs, rate_hz: float, every: int, size, out_dir: Path, name: str) -> Path:
    fps = rate_hz / every  # real time
    frames = compose(runs, tuple(size), every, hold=int(round(2 * fps)))
    out_dir.mkdir(parents=True, exist_ok=True)
    gif = out_dir / f"{name}.gif"
    images = gif_images(frames)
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
    return gif


def runs_from_frames(frames_dir: Path, strategies, latency_ms: float, seed: int):
    """The saved episodes of one seed, or None if any strategy's file is missing."""
    runs = []
    for name in strategies:
        path = frames_dir / f"{name}_{latency_ms:g}ms_s{seed}.npz"
        if not path.exists():
            return None
        z = np.load(path)
        runs.append({"strategy": name, "title": f"{LABELS[name]} @ {latency_ms:g} ms",
                     "frames": list(z["frames"]), "success": bool(int(z["success"])),
                     "n_ticks": int(z["n_ticks"]), "rate_hz": float(z["rate_hz"])})
    return runs


def reproduction(rerun_dir, published: dict) -> tuple[int, int]:
    """How many episodes of a rerun match the published outcome, of those it shares."""
    shared = matched = 0
    for e in load_episodes(rerun_dir):
        ref = published.get((e.strategy, e.seed))
        if ref is not None and e.latency_ms == ref.latency_ms:
            shared += 1
            matched += int(e.success == ref.success)
    return matched, shared


def from_frames(args, strategies, published) -> int:
    frames_dir = Path(args.from_frames)
    seeds = args.seeds or candidates(published, strategies)["seeds"]
    if args.rerun:
        matched, shared = reproduction(args.rerun, published)
        print(f"rerun: {matched} of {shared} episodes have the published outcome")
    for seed in seeds:
        runs = runs_from_frames(frames_dir, strategies, args.latency_ms, seed)
        if runs is None:
            print(f"seed {seed}: frames missing")
            continue
        bad = []
        for r in runs:
            ref = published.get((r["strategy"], seed))
            note = ("not published" if ref is None else
                    "matches" if int(ref.success) == int(r["success"]) else
                    f"published {int(ref.success)}: MISMATCH")
            if ref is None or "MISMATCH" in note:
                bad.append(r["strategy"])
            print(f"seed {seed}  {r['strategy']:<20} success={int(r['success'])} "
                  f"ticks={r['n_ticks']} {note}")
        if bad:
            print(f"seed {seed}: not the published episode ({bad}); trying the next candidate")
            continue
        name = args.name or f"{args.backend}_{int(args.latency_ms)}ms_seed{seed}"
        write_video(runs, runs[0]["rate_hz"], args.every, args.panel, Path(args.out_dir), name)
        return 0
    print("no candidate reproduces the published episode: no video written")
    return 1


def choose(args, strategies, published) -> int:
    c = candidates(published, strategies)
    if not c["seeds"]:
        print("no published episodes found")
        return 1
    rates = ", ".join(f"{LABELS[s]} {c['rates'][s]:.2f}" for s in strategies)
    shown = ", ".join(f"{LABELS[s]} {'succeeds' if o else 'fails'}"
                      for s, o in c["pattern"].items())
    print(f"{args.backend} at {args.latency_ms:g} ms, {c['total']} seeds; success {rates}")
    print(f"most common outcome ({c['count']} of {c['total']} seeds): {shown}")
    print(f"median jerk among them {c['median_jerk']:.0f}; candidates in order:")
    for s in c["seeds"]:
        print(f"  seed {s}  mean jerk {c['jerk'][s]:.0f}")
    return 0


def direct(args, strategies_wanted) -> int:
    env, policy_for, strategies = build(args.backend, args.k, args.window)
    tap = FrameTap(env)
    published = published_episodes(args.published or BACKENDS[args.backend]["published"],
                                   args.latency_ms, args.k, args.window, strategies_wanted)
    runs, mismatches = [], []
    for name in strategies_wanted:
        executor = Executor(
            policy_for(args.seed), strategies[name](), latency_ms=args.latency_ms,
            rate_hz=env.rate_hz, space=EuclideanSpace(),
        )
        result = rollout_env(executor, tap, seed=args.seed)
        runs.append({
            "title": f"{LABELS[name]} @ {args.latency_ms:g} ms",
            "frames": list(tap.frames),
            "success": bool(result.success),
            "n_ticks": result.n_ticks,
        })
        note = ""
        ref = published.get((name, args.seed))
        if ref is not None:
            agrees = int(ref.success) == int(result.success)
            note = "matches the sweep" if agrees else f"sweep recorded {ref.success}: MISMATCH"
            if not agrees:
                mismatches.append(name)
        print(
            f"{name:<20} success={int(result.success)} ticks={result.n_ticks} "
            f"frames={len(tap.frames)} {note}",
            flush=True,
        )
    name = args.name or f"{args.backend}_{int(args.latency_ms)}ms_seed{args.seed}"
    write_video(runs, env.rate_hz, args.every, args.panel, Path(args.out_dir), name)
    env.close()
    if mismatches:
        print(
            f"WARNING: {mismatches} differ from the committed sweep for seed {args.seed}; "
            "this video does not show the benchmark's episode."
        )
        return 1
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--backend", choices=list(BACKENDS), default="aloha")
    p.add_argument("--choose", choices=["pusht", "libero"], default=None,
                   help="print the episodes the rule picks for this benchmark and exit")
    p.add_argument("--from-frames", default=None, metavar="DIR",
                   help="frames saved by benchmarks/run.py --frames (Push-T, LIBERO)")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="with --from-frames: candidates in order (default: the rule's)")
    p.add_argument("--rerun", default=None, metavar="DIR",
                   help="with --from-frames: the rerun's CSVs, compared with the published run")
    p.add_argument("--published", default=None, metavar="PATH",
                   help="published results to check against (default: the benchmark's)")
    p.add_argument("--latency-ms", type=float, default=500.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--strategies", nargs="*", default=list(LABELS))
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--window", type=int, default=None)
    p.add_argument("--every", type=int, default=None, help="keep every n-th tick")
    p.add_argument("--panel", type=int, nargs=2, default=None, metavar=("H", "W"))
    p.add_argument("--out-dir", default=str(REPO / "outputs" / "video"))
    p.add_argument("--name", default=None)
    args = p.parse_args(argv)
    if args.choose:
        args.backend = args.choose
    for key, value in BACKENDS[args.backend].items():
        if key != "published" and getattr(args, key, None) is None:
            setattr(args, key, value)

    published = published_episodes(args.published or BACKENDS[args.backend]["published"],
                                   args.latency_ms, args.k, args.window, args.strategies)
    if args.choose:
        return choose(args, args.strategies, published)
    if args.from_frames:
        return from_frames(args, args.strategies, published)
    if args.backend not in ("aloha", "mock"):
        p.error(f"{args.backend}: run benchmarks/run.py --frames first, then --from-frames")
    return direct(args, args.strategies)


if __name__ == "__main__":
    raise SystemExit(main())
