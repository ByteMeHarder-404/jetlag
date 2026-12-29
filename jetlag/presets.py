"""Ready-made (environment, policy) pairs, for the tuner and the benchmarks.

Each preset returns a :class:`Preset`: an environment, a ``backend_for(seed)``
factory, and the action columns to measure smoothness on. The same code backs
``benchmarks/run.py`` and :func:`jetlag.tune.tune`, so a preset run through
either produces the same episodes.

* ``mock`` - no MuJoCo, no GPU: a goal-reaching stand-in. Seconds.
* ``gripper`` - a floating gripper picking a cube in MuJoCo, scripted policy.
  Needs ``mujoco``. The defaults are the committed benchmark's configuration.
* ``aloha`` - LeRobot ACT on gym-aloha cube transfer. Needs ``lerobot`` and
  ``gym-aloha``, and a GPU or patience.
* ``pusht`` - LeRobot Diffusion Policy on gym-pusht. Needs ``lerobot >= 0.7``
  and ``gym-pusht``. 10 Hz, so one tick is 100 ms.
* ``libero`` - SmolVLA on LIBERO-Spatial. Needs LeRobot's LIBERO extra.
  20 Hz, ten tasks, chunk 50. Seed ``s`` is task ``s % 10``, trial ``s // 10``.

Heavy imports happen inside each function, so importing this module costs
nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Preset", "preset", "PRESETS"]

PRESETS = ("mock", "gripper", "aloha", "pusht", "libero")


@dataclass
class Preset:
    name: str
    env: Any
    backend_for: Callable[[int], Any]
    metric_dims: Sequence[int] | None = None
    defaults: dict = field(default_factory=dict)
    """Suggested strategy settings (k, window) for this preset."""
    make_env: Callable[[], Any] | None = None
    """A fresh environment, for running episodes side by side (batched presets only)."""
    shared: Any = None
    """The shared policy, with ``episode(seed)`` and ``predict_batch``, if it can batch."""


def preset(
    name: str,
    *,
    max_ticks: int | None = None,
    horizon: int | None = None,
    noise: float | None = None,
    policy: str | None = None,
    task: str | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> Preset:
    """Build a preset. ``None`` arguments take the preset's own default."""
    if name == "pusht":
        return _pusht(max_ticks, policy or "lerobot/diffusion_pusht",
                      task or "gym_pusht/PushT-v0", device, verbose)
    if name == "mock":
        return _mock(max_ticks, horizon if horizon is not None else 100,
                     noise if noise is not None else 0.15)
    if name == "gripper":
        return _gripper(max_ticks, horizon if horizon is not None else 40,
                        noise if noise is not None else 0.03)
    if name == "aloha":
        return _aloha(max_ticks, policy or "lerobot/act_aloha_sim_transfer_cube_human",
                      task or "gym_aloha/AlohaTransferCube-v0", device, verbose)
    if name == "libero":
        return _libero(max_ticks, policy or "lerobot/smolvla_libero",
                       task or "libero_spatial", device, verbose)
    raise ValueError(f"unknown preset {name!r}; choose from {PRESETS}")


def _mock(max_ticks, horizon, noise) -> Preset:
    from .backends.scripted import GoalReachingBackend  # noqa: PLC0415
    from .sim import MockAlohaEnv  # noqa: PLC0415

    env = MockAlohaEnv(max_steps=max_ticks or 300)

    def backend_for(seed: int):
        # The environment redraws its target from the episode seed, so the
        # stand-in policy has to be told this episode's goal. Reusing one goal
        # across seeds would make every episode but the first fail for a reason
        # that has nothing to do with the strategy.
        return GoalReachingBackend(
            goal=MockAlohaEnv.target_for(seed, env.action_dim),
            horizon=horizon,
            approach_ticks=horizon // 2,
            noise=noise,
            seed=seed,
            rate_hz=env.rate_hz,
        )

    return Preset("mock", env, backend_for, None, {"k": 20, "window": 20})


def _gripper(max_ticks, horizon, noise) -> Preset:
    from .backends.scripted import ScriptedBackend  # noqa: PLC0415
    from .sim import FloatingGripperEnv  # noqa: PLC0415
    from .sim.gripper import pick_path  # noqa: PLC0415

    env = FloatingGripperEnv(max_steps=max_ticks or 200)

    def backend_for(seed: int):
        # The cube is placed from the episode seed, so the reference pick has to
        # be built for that episode. Resetting here is safe: the rollout resets
        # again with the same seed, deterministically.
        env.reset(seed=seed)
        cube_x = float(env.data.qpos[env._cube_qpos + 0])
        cube_y = float(env.data.qpos[env._cube_qpos + 1])
        return ScriptedBackend(
            pick_path(cube_x, cube_y),
            horizon=horizon,
            noise=noise,
            seed=seed,
            rate_hz=env.rate_hz,
            # Position only. Perturbing the gripper channel would make it open
            # and close at random, which is a different experiment.
            noise_dims=[0, 1, 2],
        )

    # The pose action mixes position with a gripper channel that steps once per
    # episode; smoothness is measured on position. See metrics.jerk.
    return Preset("gripper", env, backend_for, [0, 1, 2], {"k": 15, "window": 15})


def _aloha(max_ticks, policy_path, task, device, verbose) -> Preset:
    from .backends.lerobot import LeRobotBackend  # noqa: PLC0415
    from .sim import AlohaEnv  # noqa: PLC0415

    env = AlohaEnv(task=task, max_steps=max_ticks)
    policy = LeRobotBackend(policy_path=policy_path, device=device, rate_hz=env.rate_hz)
    if verbose:
        print(
            f"loaded {policy_path}: horizon={policy.horizon} "
            f"action_dim={policy.action_dim} device={policy.device}",
            flush=True,
        )
    # ACT is deterministic, so a batched forward matches one-at-a-time calls
    # up to float rounding. The weights are loaded once and shared.
    return Preset("aloha", env, lambda seed: policy, None, {"k": 20, "window": 20},
                  make_env=lambda: AlohaEnv(task=task, max_steps=max_ticks), shared=policy)


def _pusht(max_ticks, policy_path, task, device, verbose) -> Preset:
    from .backends.lerobot import LeRobotBackend  # noqa: PLC0415
    from .sim import PushTEnv  # noqa: PLC0415

    env = PushTEnv(task=task, max_steps=max_ticks)
    policy = LeRobotBackend(policy_path=policy_path, device=device, rate_hz=env.rate_hz)
    if verbose:
        print(
            f"loaded {policy_path}: horizon={policy.horizon} "
            f"action_dim={policy.action_dim} device={policy.device}",
            flush=True,
        )

    def backend_for(seed: int):
        # One policy, reseeded per episode: its sampling noise then depends on
        # the episode seed alone, so strategies are paired on the same draws.
        policy.seed(seed)
        return policy

    # k = 8 is LeRobot's n_action_steps for this checkpoint: its own protocol.
    return Preset("pusht", env, backend_for, None, {"k": 8, "window": 8},
                  make_env=lambda: PushTEnv(task=task, max_steps=max_ticks), shared=policy)


def _libero(max_ticks, policy_path, task, device, verbose) -> Preset:
    from .backends.lerobot import LeRobotBackend  # noqa: PLC0415
    from .sim import LiberoEnv  # noqa: PLC0415

    env = LiberoEnv(suite=task, max_steps=max_ticks)
    policy = LeRobotBackend(policy_path=policy_path, device=device, rate_hz=env.rate_hz)
    if verbose:
        print(
            f"loaded {policy_path}: horizon={policy.horizon} "
            f"action_dim={policy.action_dim} device={policy.device} suite={task}",
            flush=True,
        )

    def backend_for(seed: int):
        policy.seed(seed)
        return policy

    # k = 10 executes the checkpoint's n_action_steps, which is how it was
    # meant to be run: the whole chunk of 50 is a different, much weaker policy.
    return Preset("libero", env, backend_for, None, {"k": 10, "window": 10},
                  make_env=lambda: LiberoEnv(suite=task, max_steps=max_ticks), shared=policy)
