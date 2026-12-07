"""Is the ACT policy being driven in-distribution?

A policy fed wrongly scaled inputs does not crash. It returns confident,
plausible-looking actions that are subtly wrong, and the only visible symptom
is a success rate lower than the paper's. This script checks the inputs and
outputs against the statistics stored inside the checkpoint itself, so a
scaling or layout mistake shows up as a number rather than as a hunch.

    python scripts/diagnose_aloha.py [--episodes 2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag.backends.lerobot_act import LeRobotACTBackend  # noqa: E402
from jetlag.sim import AlohaEnv  # noqa: E402


def describe(name: str, values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> None:
    """Report values as z-scores against the checkpoint's own statistics."""
    z = (values - mean) / (std + 1e-8)
    print(f"  {name:<28} z-score mean {z.mean():+6.2f}  sd {z.std():5.2f}  "
          f"|z|>3: {100.0 * (np.abs(z) > 3).mean():5.1f}%  max|z| {np.abs(z).max():6.1f}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--policy", default="lerobot/act_aloha_sim_transfer_cube_human")
    args = p.parse_args()

    env = AlohaEnv()
    backend = LeRobotACTBackend(policy_path=args.policy, rate_hz=env.rate_hz)
    print(f"manual_normalization={backend.manual_normalization} "
          f"stats_for={sorted(backend.stats)}")

    state_mean, state_std = (t.cpu().numpy() for t in backend.stats[backend.state_key])
    act_mean, act_std = (t.cpu().numpy() for t in backend.stats["action"])
    img_mean, img_std = (t.cpu().numpy() for t in backend.stats[backend.image_key])
    print(f"  checkpoint image mean {img_mean.ravel()} std {img_std.ravel()}")

    states, chunks = [], []
    for ep in range(args.episodes):
        obs = env.reset(seed=ep)
        for tick in range(0, 300, 25):
            states.append(obs.state.copy())
            chunk = backend.predict(obs)
            chunks.append(chunk)
            for _ in range(25):
                obs, done, _ = env.step(chunk[min(tick % 100, 99)])
                if done:
                    break
            if done:
                break

    states_a = np.stack(states)
    chunks_a = np.concatenate(chunks, axis=0)
    print(f"\n{len(states)} observations, {len(chunks)} chunks\n")
    print("In-distribution check (z-scores should sit near 0 with sd near 1):")
    describe("observed state", states_a, state_mean, state_std)
    describe("predicted action", chunks_a, act_mean, act_std)

    # An action chunk should move smoothly, and start near where the robot is.
    first_gap = np.abs(chunks_a[0] - states_a[0]).max()
    step = np.abs(np.diff(np.stack(chunks), axis=1)).mean()
    print(f"\n  first action vs current state, max |diff|: {first_gap:.4f} rad")
    print(f"  mean |step| within a chunk:               {step:.4f} rad")
    print("  (ACT predicts absolute joint targets, so the first action should be"
          " close to the current state, and steps should be small.)")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
