"""Action spaces: how to blend, average and measure distance between actions.

Every stitching strategy has to combine two or more actions. For most action
spaces that is a plain weighted average. For a 6-DoF pose it is not: averaging
two unit quaternions componentwise gives something that is not a rotation, and
the two quaternions ``q`` and ``-q`` are the same rotation, so the naive average
of equivalent inputs can even cancel to zero.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

__all__ = ["ActionSpace", "EuclideanSpace", "PoseSpace", "slerp", "quat_mean"]


def _normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n == 0.0:
        raise ValueError("cannot normalize a zero quaternion")
    return q / n


def slerp(q0: np.ndarray, q1: np.ndarray, w: float) -> np.ndarray:
    """Spherical linear interpolation, ``w=0`` gives ``q0`` and ``w=1`` gives ``q1``.

    Sign is aligned first, so the interpolation always takes the short way round.
    Layout (xyzw or wxyz) does not matter as long as it is consistent.
    """
    q0 = _normalize(np.asarray(q0, dtype=float))
    q1 = _normalize(np.asarray(q1, dtype=float))
    d = float(np.dot(q0, q1))
    if d < 0.0:  # q and -q are the same rotation; pick the near one
        q1 = -q1
        d = -d
    if d > 0.9995:  # almost parallel: lerp is numerically safer than sin(theta)/theta
        return _normalize(q0 + w * (q1 - q0))
    theta = float(np.arccos(np.clip(d, -1.0, 1.0)))
    s = float(np.sin(theta))
    return (np.sin((1.0 - w) * theta) * q0 + np.sin(w * theta) * q1) / s


def quat_mean(quats: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted average of unit quaternions (Markley's eigenvector method).

    The average is the dominant eigenvector of ``sum_i w_i q_i q_i^T``, which is
    invariant to the sign of each input. The result's sign is then aligned to
    the first input so that successive calls do not flip.
    """
    quats = np.atleast_2d(np.asarray(quats, dtype=float))
    weights = np.asarray(weights, dtype=float)
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    m = (weights[:, None, None] * np.einsum("ij,ik->ijk", quats, quats)).sum(axis=0)
    _, eigvecs = np.linalg.eigh(m)  # ascending; last column is dominant
    q = eigvecs[:, -1]
    if float(np.dot(q, quats[0])) < 0.0:
        q = -q
    return _normalize(q)


class ActionSpace(ABC):
    """How to combine and compare actions of a given layout."""

    @abstractmethod
    def blend(self, a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
        """Interpolate: ``w=0`` returns ``a``, ``w=1`` returns ``b``."""

    @abstractmethod
    def mean(self, actions: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Weighted average of ``(N, D)`` actions. Weights need not be normalized."""

    @abstractmethod
    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Scalar distance between two actions, used by the metrics."""


class EuclideanSpace(ActionSpace):
    """Plain vector actions: linear interpolation and Euclidean distance."""

    def blend(self, a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
        return (1.0 - w) * np.asarray(a, dtype=float) + w * np.asarray(b, dtype=float)

    def mean(self, actions: np.ndarray, weights: np.ndarray) -> np.ndarray:
        actions = np.atleast_2d(np.asarray(actions, dtype=float))
        weights = np.asarray(weights, dtype=float)
        total = float(weights.sum())
        if total == 0.0:
            raise ValueError("weights sum to zero")
        return (weights[:, None] * actions).sum(axis=0) / total

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


class PoseSpace(ActionSpace):
    """Actions containing a rigid-body rotation among ordinary vector dimensions.

    The default layout is PokeBot's: ``[x, y, z, qx, qy, qz, qw, gripper]``.

    Args:
        quat_slice: Which four columns hold the quaternion.
        rot_weight: Metres per radian, used to put rotation error on the same
            scale as position error in :meth:`distance`. 0.1 means a 1 rad error
            counts like 10 cm.
    """

    def __init__(self, quat_slice: slice = slice(3, 7), rot_weight: float = 0.1):
        if quat_slice.stop - quat_slice.start != 4:
            raise ValueError("quat_slice must select exactly 4 columns")
        self.quat_slice = quat_slice
        self.rot_weight = float(rot_weight)

    def _split(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(a, dtype=float)
        mask = np.ones(a.shape[-1], dtype=bool)
        mask[self.quat_slice] = False
        return a[..., mask], a[..., self.quat_slice]

    def _join(self, lin: np.ndarray, quat: np.ndarray, width: int) -> np.ndarray:
        out = np.empty(width, dtype=float)
        mask = np.ones(width, dtype=bool)
        mask[self.quat_slice] = False
        out[mask] = lin
        out[self.quat_slice] = quat
        return out

    def blend(self, a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        lin_a, q_a = self._split(a)
        lin_b, q_b = self._split(b)
        return self._join((1.0 - w) * lin_a + w * lin_b, slerp(q_a, q_b, w), a.shape[-1])

    def mean(self, actions: np.ndarray, weights: np.ndarray) -> np.ndarray:
        actions = np.atleast_2d(np.asarray(actions, dtype=float))
        weights = np.asarray(weights, dtype=float)
        total = float(weights.sum())
        if total == 0.0:
            raise ValueError("weights sum to zero")
        lin, quats = self._split(actions)
        lin_mean = (weights[:, None] * lin).sum(axis=0) / total
        return self._join(lin_mean, quat_mean(quats, weights), actions.shape[-1])

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        lin_a, q_a = self._split(a)
        lin_b, q_b = self._split(b)
        lin_d = float(np.linalg.norm(lin_a - lin_b))
        dot = abs(float(np.dot(_normalize(q_a), _normalize(q_b))))
        angle = 2.0 * float(np.arccos(np.clip(dot, -1.0, 1.0)))
        return float(np.hypot(lin_d, self.rot_weight * angle))
