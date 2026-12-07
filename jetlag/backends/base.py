"""The backend interface: observation in, action chunk out.

Everything the executor needs from a policy is one method. A scripted path, a
local PyTorch checkpoint and a production HTTP API all fit behind it, which is
what lets development and testing happen without a network or a GPU.

Backends return a plain ``(H, D)`` array. The executor stamps it with the tick
it was computed from and the tick it arrived, because only the executor knows
the clock.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Observation

__all__ = ["Backend"]


class Backend(ABC):
    """A policy that predicts a sequence of future actions."""

    #: Number of actions returned per call.
    horizon: int
    #: Width of one action.
    action_dim: int
    #: Control rate the actions are meant to be executed at.
    rate_hz: float = 30.0

    @abstractmethod
    def predict(self, obs: Observation) -> np.ndarray:
        """Predict ``(horizon, action_dim)`` future actions from one observation.

        Implementations must not mutate ``obs``. The first returned action is
        meant for ``obs.tick``, not for whenever this call happens to return.
        """

    def observe(self, obs: Observation) -> None:
        """See the observation of every tick, whether or not a chunk is requested.

        The executor calls this once per tick, before deciding whether to call
        :meth:`predict`. Policies that condition on a short history (Diffusion
        Policy uses the last two observations) keep it here; a backend that
        reads only the current observation ignores it. Default: nothing to do.
        """

    def reset(self) -> None:
        """Clear any per-episode state. Default: nothing to do."""

    def close(self) -> None:
        """Release resources (sessions, sockets). Default: nothing to do."""

    def _check(self, actions: np.ndarray) -> np.ndarray:
        """Validate a prediction against the declared shape. For subclasses."""
        actions = np.asarray(actions, dtype=float)
        expected = (self.horizon, self.action_dim)
        if actions.shape != expected:
            raise ValueError(
                f"{type(self).__name__} returned {actions.shape}, expected {expected}"
            )
        if not np.isfinite(actions).all():
            raise ValueError(f"{type(self).__name__} returned non-finite actions")
        return actions
