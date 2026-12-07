"""Adapters that sit between a backend and the executor.

A backend can be right about *motion* and wrong about *place*. Poke-Aurora
returns absolute flange poses in its own calibrated task frame — a frame we do
not have, and cannot recover from the outside. Executed literally, a perfectly
good chunk sends the hand to a location that means nothing in our scene.

:class:`RebaseToState` keeps the chunk's shape and discards its origin: the
first action is pinned to where the robot actually is, and every later action
is offset by the same transform. This is exactly the "compare actions in
relative terms, as deltas from the current state" conclusion the API notes
reached, implemented once rather than scattered through callers.
"""

from __future__ import annotations

import numpy as np

from ..types import Observation
from .base import Backend

__all__ = ["RebaseToState", "quat_mul", "quat_conj"]


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse, for unit quaternions) in ``xyzw`` order."""
    q = np.asarray(q, dtype=float)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product in ``xyzw`` order: the rotation ``b`` then ``a``."""
    ax, ay, az, aw = np.asarray(a, dtype=float)
    bx, by, bz, bw = np.asarray(b, dtype=float)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


class RebaseToState(Backend):
    """Re-anchor each predicted chunk so it starts where the robot is.

    For an 8-D pose ``[x, y, z, qx, qy, qz, qw, gripper]``:

    * **Position** is shifted by ``state[:3] - chunk[0][:3]``, so the chunk's
      displacements are preserved and its origin is discarded.
    * **Rotation** is rotated by ``q_state * inv(q_chunk[0])``, the rotational
      equivalent of the same idea.
    * **Gripper** is passed through untouched. It is already an absolute,
      well-defined quantity — 0 closed, 1 open — with no frame to be wrong
      about, and rebasing it would destroy the one command that was correct.

    The chunk's *shape* is what survives, which is the part a model in an
    unknown frame can still be trusted about.

    Args:
        inner: Backend whose chunks need re-anchoring.
        rebase_position: Shift positions.
        rebase_rotation: Rotate orientations.
        quat_slice: Which columns hold the quaternion, ``xyzw``.
    """

    def __init__(
        self,
        inner: Backend,
        rebase_position: bool = True,
        rebase_rotation: bool = True,
        quat_slice: slice = slice(3, 7),
    ):
        self.inner = inner
        self.rebase_position = bool(rebase_position)
        self.rebase_rotation = bool(rebase_rotation)
        self.quat_slice = quat_slice
        self.horizon = int(getattr(inner, "horizon", 0))
        self.action_dim = int(getattr(inner, "action_dim", 0))
        self.rate_hz = float(getattr(inner, "rate_hz", 30.0))

    def observe(self, obs: Observation) -> None:
        self.inner.observe(obs)

    def reset(self) -> None:
        self.inner.reset()

    def close(self) -> None:
        self.inner.close()

    def predict(self, obs: Observation) -> np.ndarray:
        actions = np.asarray(self.inner.predict(obs), dtype=float).copy()
        state = np.asarray(obs.state, dtype=float).ravel()
        if actions.shape[1] != state.shape[0]:
            raise ValueError(
                f"state width {state.shape[0]} does not match action width {actions.shape[1]}; "
                "RebaseToState expects the policy to predict in the state's layout"
            )

        self.horizon, self.action_dim = int(actions.shape[0]), int(actions.shape[1])
        first = actions[0].copy()

        if self.rebase_position:
            actions[:, 0:3] += state[0:3] - first[0:3]

        if self.rebase_rotation:
            q_state = state[self.quat_slice]
            q_first = first[self.quat_slice]
            norm = float(np.linalg.norm(q_first))
            if norm < 1e-8:
                raise ValueError("first predicted quaternion has zero norm")
            delta = quat_mul(q_state, quat_conj(q_first / norm))
            for i in range(actions.shape[0]):
                q = quat_mul(delta, actions[i, self.quat_slice])
                actions[i, self.quat_slice] = q / np.linalg.norm(q)

        return actions

    def __repr__(self) -> str:
        return f"RebaseToState({self.inner!r})"
