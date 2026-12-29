"""Simulation side: the rollout loop, latency injection, and environments.

The environments, for different jobs:

* :class:`MockAlohaEnv` — ALOHA's shapes, no MuJoCo, no GPU. Carries the test
  suite so the harness is verifiable anywhere.
* :class:`AlohaEnv` — gym-aloha, where ACT is competent and task success
  means something. :class:`PushTEnv` — gym-pusht, for Diffusion Policy.
* :class:`GymnasiumEnv` — any Gymnasium environment, given an observation
  mapping. :class:`LiberoEnv` — LIBERO, one suite, task chosen by the seed.
* :class:`FloatingGripperEnv` — a pose-driven gripper for PokeBot's 8-D output,
  needing no arm and no inverse kinematics.

Importing this module never imports MuJoCo; the environments that need it load
it when constructed.
"""

from .env import AlohaEnv, ChunkEnv, LazyFrame, MockAlohaEnv, PushTEnv, ticks_for_ms
from .gripper import FloatingGripperEnv, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz
from .gymnasium import GymnasiumEnv
from .latency import (
    AR1Lognormal,
    LatencyModel,
    LognormalLatency,
    TraceLatency,
    TwoStateLatency,
    load_trace,
)
from .libero import LiberoEnv
from .rollout import EpisodeResult, rollout, rollout_env

__all__ = [
    "rollout",
    "rollout_env",
    "EpisodeResult",
    "ChunkEnv",
    "MockAlohaEnv",
    "AlohaEnv",
    "PushTEnv",
    "GymnasiumEnv",
    "LiberoEnv",
    "ticks_for_ms",
    "LazyFrame",
    "LatencyModel",
    "LognormalLatency",
    "AR1Lognormal",
    "TwoStateLatency",
    "TraceLatency",
    "load_trace",
    "FloatingGripperEnv",
    "quat_xyzw_to_wxyz",
    "quat_wxyz_to_xyzw",
]
