"""Run many episodes at once and answer their policy calls in batches.

A large policy on a GPU costs about the same for 50 inputs as for one, so a
benchmark that runs episodes one after another wastes almost all of it. This
module runs each episode in its own thread, with its own environment and
executor, unchanged. Each episode's backend is a proxy: when an episode asks for
a chunk, it blocks. When **every** live episode is blocked on a request, the
requests go to the policy as one batch and every episode resumes.

The rule "fire when all live episodes are waiting" makes the batches
deterministic. Which requests go together depends only on each episode's own
trajectory (when it next requests, when it ends), not on how the operating
system schedules threads. Results per episode therefore do not depend on
thread timing. They can differ from a one-at-a-time run only by the float
rounding of batched arithmetic.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np

from ..backends.base import Backend
from ..types import Observation

__all__ = ["BatchCoordinator"]

T = TypeVar("T")


class _Proxy(Backend):
    """What one episode's executor sees: the episode backend, with ``predict``
    routed through the coordinator."""

    def __init__(self, coordinator: BatchCoordinator, inner: Any):
        self._coordinator = coordinator
        self.inner = inner
        self.horizon = int(inner.horizon)
        self.action_dim = int(inner.action_dim)
        self.rate_hz = float(getattr(inner, "rate_hz", 30.0))

    def observe(self, obs: Observation) -> None:
        self.inner.observe(obs)

    def reset(self) -> None:
        self.inner.reset()

    def predict(self, obs: Observation) -> np.ndarray:
        self.inner.observe(obs)  # no-op if already shown this tick
        return self._check(self._coordinator._request(self.inner))


class BatchCoordinator:
    """Batches the policy calls of episodes running in parallel.

    Args:
        predict_batch: Takes a list of episode backends, each holding its own
            observation history and random state, and returns one chunk per
            episode, in order.
    """

    def __init__(self, predict_batch: Callable[[list[Any]], Sequence[np.ndarray]]):
        self._predict_batch = predict_batch
        self._cv = threading.Condition()
        self._live = 0
        self._waiting: list[tuple[int, Any]] = []
        self._results: dict[int, np.ndarray] = {}
        self._error: BaseException | None = None
        self._next_id = 0
        self.batch_sizes: list[int] = []

    def wrap(self, inner: Any) -> Backend:
        """A backend for one episode: ``inner`` with batched ``predict``."""
        return _Proxy(self, inner)

    # -- called from episode threads -------------------------------------------

    def _request(self, inner: Any) -> np.ndarray:
        with self._cv:
            rid = self._next_id
            self._next_id += 1
            self._waiting.append((rid, inner))
            self._maybe_fire()
            while rid not in self._results and self._error is None:
                self._cv.wait()
            if self._error is not None:
                raise RuntimeError("batched prediction failed") from self._error
            return self._results.pop(rid)

    def _maybe_fire(self) -> None:
        """Run the batch if every live episode is waiting. Lock held."""
        if not self._waiting or len(self._waiting) < self._live:
            return
        batch, self._waiting = self._waiting, []
        try:
            chunks = list(self._predict_batch([inner for _, inner in batch]))
            if len(chunks) != len(batch):
                raise ValueError(f"predict_batch returned {len(chunks)} chunks for {len(batch)}")
        except BaseException as exc:  # wake everyone rather than deadlock
            self._error = exc
            self._cv.notify_all()
            return
        self.batch_sizes.append(len(batch))
        for (rid, _), chunk in zip(batch, chunks, strict=True):
            self._results[rid] = chunk
        self._cv.notify_all()

    # -- called from the main thread -------------------------------------------

    def run(self, jobs: Sequence[Callable[[], T]]) -> list[T]:
        """Run each job (one episode) in its own thread; return results in order.

        Each job must take its backend from :meth:`wrap`. An exception in any
        job is re-raised here after all threads have stopped.
        """
        results: list[Any] = [None] * len(jobs)
        errors: list[BaseException] = []
        with self._cv:
            self._live = len(jobs)
            self._error = None

        def runner(i: int, job: Callable[[], T]) -> None:
            try:
                results[i] = job()
            except BaseException as exc:
                errors.append(exc)
                with self._cv:  # a dead episode must not leave the others waiting
                    self._error = self._error or exc
                    self._cv.notify_all()
            finally:
                with self._cv:
                    self._live -= 1
                    self._maybe_fire()

        threads = [threading.Thread(target=runner, args=(i, job), daemon=True)
                   for i, job in enumerate(jobs)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if errors:
            raise errors[0]
        return results
