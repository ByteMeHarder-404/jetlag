"""Where does an ALOHA benchmark episode actually spend its time?

An episode costs about as much on a GPU machine as on a CPU-only one, which
suggests the cost is MuJoCo rendering a 480x640 frame on every one of the 400
ticks rather than the 4-20 policy queries; low GPU utilisation is also
consistent with EGL silently falling back to software rendering. This script
measures where the time goes.

Three numbers:

* ``predict``  - time inside the ACT backend, and how often it is called.
* ``env.step`` - with ``obs_type='pixels_agent_pos'``, the config the benchmark
  runs. Rendering happens inside ``step``: gym-aloha's ``TransferCubeTask``
  renders three 480x640 cameras (top, angle, front_close) on every tick and
  gym-aloha keeps only ``top``.
* ``render``   - those three renders timed directly on the same physics and
  multiplied out. Timed directly because there is nothing to subtract against:
  gym-aloha's ``obs_type='state'`` raises ``NotImplementedError``.

``env.step - render`` is physics plus bookkeeping.

Not a sampling profiler: wall-clock around three boundaries is what the decision
needs, and it cannot be misread the way a flat profile of C extensions can.

    python scripts/profile_aloha.py [--ticks 400] [--k 20]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag.backends.lerobot_act import LeRobotACTBackend  # noqa: E402
from jetlag.sim import AlohaEnv  # noqa: E402


def line(name: str, total: float, calls: int, episode: float) -> None:
    per = (total / calls * 1000.0) if calls else float("nan")
    print(f"  {name:<24} {total:7.2f} s  {100 * total / episode:5.1f}%  "
          f"{calls:5d} calls  {per:7.2f} ms/call")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ticks", type=int, default=400)
    p.add_argument("--k", type=int, default=20, help="ticks between policy queries")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default="lerobot/act_aloha_sim_transfer_cube_human")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '<unset>')} "
          f"PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM', '<unset>')}")

    env = AlohaEnv()
    backend = LeRobotACTBackend(policy_path=args.policy, device=args.device,
                                rate_hz=env.rate_hz)
    print(f"device={backend.device} horizon={backend.horizon} ticks={args.ticks} k={args.k}")

    # Pass 1: the real thing. Executor logic is deliberately not involved — the
    # question is about env and policy cost, and a fixed replan-every-k schedule
    # exercises both exactly as the sweep does.
    t_predict = t_step = 0.0
    n_predict = 0
    actions: list[np.ndarray] = []
    obs = env.reset(seed=args.seed)
    chunk = None
    t0 = time.perf_counter()
    for tick in range(args.ticks):
        if tick % args.k == 0 or chunk is None:
            t = time.perf_counter()
            chunk = backend.predict(obs)
            t_predict += time.perf_counter() - t
            n_predict += 1
            offset = 0
        action = chunk[min(offset, len(chunk) - 1)]
        offset += 1
        actions.append(np.asarray(action, dtype=np.float32).copy())
        t = time.perf_counter()
        obs, done, _ = env.step(action)
        t_step += time.perf_counter() - t
        if done:
            break
    episode = time.perf_counter() - t0
    n_ticks = len(actions)
    env.close()

    # Pass 2: what rendering costs, timed directly. gym-aloha has no pixel-free
    # mode to compare against (obs_type="state" raises NotImplementedError), so
    # render the cameras its task renders every tick - top, angle, front_close,
    # all 480x640, in TransferCubeTask.get_observation - and multiply out.
    try:
        physics = env.env.unwrapped._env.physics
        cameras = ("top", "angle", "front_close")
        reps = 30
        t = time.perf_counter()
        for _ in range(reps):
            for camera in cameras:
                physics.render(height=480, width=640, camera_id=camera)
        per_render = (time.perf_counter() - t) / (reps * len(cameras))
        t_render_est = per_render * len(cameras) * n_ticks
        print(f"one 480x640 render: {1000 * per_render:.2f} ms; "
              f"{len(cameras)} cameras x {n_ticks} ticks per episode")
    except Exception as exc:
        print(f"direct render timing unavailable ({type(exc).__name__}: {exc})")
        t_render_est = float("nan")
    t_bare = t_step - t_render_est

    env.close()
    render = t_render_est
    other = episode - t_predict - t_step

    print(f"\nepisode: {episode:.2f} s over {n_ticks} ticks "
          f"({1000 * episode / n_ticks:.1f} ms/tick)\n")
    line("policy predict", t_predict, n_predict, episode)
    line("env.step (with pixels)", t_step, n_ticks, episode)
    line("  of which rendering", render, n_ticks, episode)
    line("  of which the rest", t_bare, n_ticks, episode)
    line("everything else", other, n_ticks, episode)

    print()
    if t_predict > 0:
        print(f"rendering / inference ratio: {render / t_predict:.1f}x")
    # One camera, only on ticks where the policy is queried.
    lazy = render * n_predict / (3 * max(n_ticks, 1))
    print(f"an episode that rendered only the top camera, only when the policy is queried, "
          f"would cost about {episode - render + lazy:.1f} s instead of {episode:.1f} s.")
    print("That saving is an upper bound: it assumes the renders not taken are free,")
    print("and it does not say the benchmark should stop rendering - success is")
    print("judged by the simulator, but the policy only sees frames when queried.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
