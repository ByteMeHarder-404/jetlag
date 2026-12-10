"""A scripted backend with known ground truth, for tests and strategy debugging.

This backend exists so that the executor can be tested exactly. It follows a
reference path that the test also knows, so "did the executor put the right
action on the right tick?" has a precise answer, with no model and no network.

It can also reproduce the two failure modes that make chunk stitching hard:

* **noise** — successive chunks disagree slightly, so naive switching is jerky;
* **mode flips** — a later chunk commits to a *different valid* plan (going left
  round an obstacle rather than right). Averaging two such chunks produces a
  path that belongs to neither, which is the case temporal ensembling gets
  wrong and the reason a disagreement guard is worth having.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..types import Observation
from .base import Backend

__all__ = [
    "ScriptedBackend",
    "GoalReachingBackend",
    "line_path",
    "circle_path",
    "fork_paths",
]

PathFn = Callable[[np.ndarray], np.ndarray]


def line_path(start: Sequence[float], velocity: Sequence[float], rate_hz: float = 30.0) -> PathFn:
    """Straight line: position at tick ``t`` is ``start + velocity * t / rate``."""
    start_a = np.asarray(start, dtype=float)
    vel_a = np.asarray(velocity, dtype=float)

    def path(ticks: np.ndarray) -> np.ndarray:
        secs = np.asarray(ticks, dtype=float)[:, None] / rate_hz
        return start_a[None, :] + secs * vel_a[None, :]

    return path


def circle_path(
    centre: Sequence[float], radius: float, period_s: float = 4.0, rate_hz: float = 30.0
) -> PathFn:
    """Circle in the first two dimensions; any further dimensions stay at the centre."""
    centre_a = np.asarray(centre, dtype=float)

    def path(ticks: np.ndarray) -> np.ndarray:
        phase = 2.0 * np.pi * np.asarray(ticks, dtype=float) / (period_s * rate_hz)
        out = np.repeat(centre_a[None, :], len(phase), axis=0)
        out[:, 0] += radius * np.cos(phase)
        out[:, 1] += radius * np.sin(phase)
        return out

    return path


def fork_paths(
    start: Sequence[float], rate_hz: float = 30.0, spread: float = 1.0
) -> list[PathFn]:
    """Two equally good plans that separate over time: the mode-flip test case.

    Both leave ``start`` moving along +x at 1 unit/s; one drifts to +y and the
    other to -y at ``spread`` units/s. They agree at the moment of the fork and
    disagree more the further ahead you look, which is exactly the structure
    that makes averaging chunks dangerous.
    """
    start_a = np.asarray(start, dtype=float)

    def make(sign: float) -> PathFn:
        def path(ticks: np.ndarray) -> np.ndarray:
            secs = np.asarray(ticks, dtype=float) / rate_hz
            out = np.repeat(start_a[None, :], len(secs), axis=0)
            out[:, 0] += secs
            out[:, 1] += sign * spread * secs
            return out

        return path

    return [make(+1.0), make(-1.0)]


class ScriptedBackend(Backend):
    """Returns the reference path from ``obs.tick`` forward, with optional noise.

    Args:
        paths: One or more reference paths, each mapping an array of ticks to an
            ``(N, D)`` array of actions. With more than one, the backend may
            switch between them (see ``flip_prob``).
        horizon: Actions per chunk.
        noise: Scale of the per-chunk deviation from the reference path.

            One deviation direction is drawn **per chunk**, not per tick, so
            each chunk is a smooth plan that differs from its neighbours. That
            is how real chunk policies behave, and it matters for measurement:
            with per-tick noise the smoothness metrics would be dominated by
            jitter *inside* chunks and would say nothing about the seams
            *between* them, which is what this library is about.
        flip_prob: Probability per call of switching to a different path.
        seed: Seed for noise and flips. The same seed gives the same episode.
        ramp_noise: If true, the deviation grows linearly with lead time, from
            0 at index 0 to ``noise`` at the last index: an uncertainty cone
            that is tight about the next step and wide a second out. Successive
            chunks then agree about the present and disagree about the future,
            which is the structure that makes stitching hard.
        jitter: Optional i.i.d. per-tick noise on top, default off. Models a
            policy whose individual actions are themselves ragged.
        noise_dims: Which action columns receive noise. ``None`` means all.
            For a pose action it is usually wrong to perturb every column:
            noise on the gripper channel makes it open and close at random,
            which is a different experiment from the one being run.
    """

    def __init__(
        self,
        paths: PathFn | Sequence[PathFn],
        horizon: int = 16,
        noise: float = 0.0,
        flip_prob: float = 0.0,
        seed: int = 0,
        ramp_noise: bool = True,
        rate_hz: float = 30.0,
        jitter: float = 0.0,
        noise_dims: Sequence[int] | None = None,
    ):
        self.paths: list[PathFn] = [paths] if callable(paths) else list(paths)
        if not self.paths:
            raise ValueError("need at least one reference path")
        self.horizon = int(horizon)
        self.noise = float(noise)
        self.flip_prob = float(flip_prob)
        self.seed = int(seed)
        self.ramp_noise = bool(ramp_noise)
        self.rate_hz = float(rate_hz)
        self.jitter = float(jitter)
        self.noise_dims = None if noise_dims is None else np.asarray(noise_dims, dtype=int)
        self.action_dim = int(np.asarray(self.paths[0](np.array([0]))).shape[1])
        self.mode = 0
        self.n_calls = 0
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        """Restart the episode: same seed, same sequence of noise and flips."""
        self._rng = np.random.default_rng(self.seed)
        self.mode = 0
        self.n_calls = 0

    def reference(self, ticks: np.ndarray, mode: int | None = None) -> np.ndarray:
        """The noiseless ground-truth path, for computing tracking error."""
        return np.asarray(self.paths[self.mode if mode is None else mode](ticks), dtype=float)

    def predict(self, obs: Observation) -> np.ndarray:
        self.n_calls += 1
        if len(self.paths) > 1 and self.flip_prob > 0.0:
            if self._rng.random() < self.flip_prob:
                others = [i for i in range(len(self.paths)) if i != self.mode]
                self.mode = int(self._rng.choice(others))
        ticks = obs.tick + np.arange(self.horizon)
        actions = self.reference(ticks)
        if self.noise > 0.0:
            # One direction per chunk: the plan is smooth, but it is not the
            # same plan the previous call produced.
            direction = self._rng.normal(0.0, 1.0, (1, self.action_dim))
            if self.noise_dims is not None:
                mask = np.zeros((1, self.action_dim))
                mask[0, self.noise_dims] = 1.0
                direction = direction * mask
            if self.ramp_noise and self.horizon > 1:
                ramp = (np.arange(self.horizon) / (self.horizon - 1))[:, None]
            else:
                ramp = np.ones((self.horizon, 1))
            actions = actions + self.noise * ramp * direction
        if self.jitter > 0.0:
            actions = actions + self._rng.normal(0.0, self.jitter, actions.shape)
        return self._check(actions)


class GoalReachingBackend(Backend):
    """A closed-loop stand-in policy: steer from wherever you are toward a goal.

    Unlike :class:`ScriptedBackend`, this one actually reads ``obs.state``, so
    it reacts to where the robot ended up — which is what makes it a usable
    partner for a real environment and a real test of the executor's feedback
    loop. It pairs with :class:`~jetlag.sim.env.MockAlohaEnv` to exercise
    the whole benchmark harness without MuJoCo or a GPU.

    Args:
        goal: Target configuration, shape ``(D,)``.
        horizon: Chunk length.
        approach_ticks: Ticks the plan allows for covering the remaining
            distance. ``None`` uses the full horizon.

            Note that the easing restarts from the current state on every call,
            so replanning more often makes the approach *slower*. That is a
            quirk of this stand-in, not of any strategy, and it is why the mock
            environment's success numbers should not be compared across
            strategies. Real success numbers come from the ALOHA benchmark.
        noise: Per-chunk deviation, ramped with lead time, as in
            :class:`ScriptedBackend`.
        seed: Seed for the deviation.
    """

    def __init__(
        self,
        goal: Sequence[float] | np.ndarray,
        horizon: int = 100,
        approach_ticks: int | None = None,
        noise: float = 0.0,
        seed: int = 0,
        rate_hz: float = 50.0,
    ):
        self.goal = np.asarray(goal, dtype=float)
        self.horizon = int(horizon)
        self.action_dim = int(self.goal.shape[0])
        self.approach_ticks = int(approach_ticks or horizon)
        self.noise = float(noise)
        self.seed = int(seed)
        self.rate_hz = float(rate_hz)
        self.n_calls = 0
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.n_calls = 0

    def predict(self, obs: Observation) -> np.ndarray:
        self.n_calls += 1
        state = np.asarray(obs.state, dtype=float).ravel()
        if state.shape != self.goal.shape:
            raise ValueError(f"state {state.shape} does not match goal {self.goal.shape}")

        # Ease from the current state to the goal, then hold.
        frac = np.clip(np.arange(self.horizon) / max(1, self.approach_ticks - 1), 0.0, 1.0)
        frac = frac * frac * (3.0 - 2.0 * frac)
        actions = state[None, :] + frac[:, None] * (self.goal - state)[None, :]

        if self.noise > 0.0:
            ramp = (np.arange(self.horizon) / max(1, self.horizon - 1))[:, None]
            actions = actions + self.noise * ramp * self._rng.normal(
                0.0, 1.0, (1, self.action_dim)
            )
        return self._check(actions)
