"""Recording, replay, and a call budget that survives the process.

A metered API changes how you develop against it. Every careless re-run costs
something that cannot be bought back, and a free technical preview can be
withdrawn without notice — so a demo that only works while the preview lasts is
not a demo. Both problems have the same answer: call the API once, keep what it
said, and serve everything afterwards from disk.

:class:`RecordedBackend` wraps any backend to do that. :class:`CallBudget`
refuses to let the wrapped backend spend more than it is allowed, and persists
the count to disk, because a budget that resets when the process restarts is
not a budget.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..types import Observation
from .base import Backend

__all__ = ["RecordedBackend", "CallBudget", "BudgetExhausted", "ReplayMiss"]


class BudgetExhausted(RuntimeError):
    """Raised instead of making a call that would exceed the budget."""


class ReplayMiss(KeyError):
    """Raised when replay has no recorded answer for a request."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    """Write via a temporary file so an interrupted write cannot corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class CallBudget:
    """A persistent cap on how many calls a backend may make.

    The count lives in a JSON file and is written after every call, so it holds
    across processes, crashes and sessions. It is deliberately pessimistic: a
    call that fails still counts, because a failed request may well have been
    metered on the far side, and guessing in the optimistic direction is how
    budgets get overspent.

    Args:
        limit: Total calls allowed, ever, for this file.
        path: Where to persist. Defaults to ``recordings/pokebot/budget.json``.
        name: Label stored in the file, for when more than one budget exists.
    """

    def __init__(
        self,
        limit: int,
        path: str | Path = "recordings/pokebot/budget.json",
        name: str = "pokebot",
    ):
        self.path = Path(path)
        self.name = name
        self.limit = int(limit)
        state = self._load()
        self.used = int(state.get("used", 0))
        self.log: list[dict] = list(state.get("log", []))
        # An existing file's limit wins, so a smaller default cannot silently
        # widen a cap that was set deliberately somewhere else.
        if "limit" in state:
            self.limit = min(self.limit, int(state["limit"]))

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A damaged budget file must not read as "no calls used yet".
            raise RuntimeError(
                f"budget file {self.path} is unreadable. Refusing to continue: "
                "treating it as empty would silently reset the cap. Fix or "
                "delete it deliberately."
            ) from None

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def check(self, n: int = 1) -> None:
        """Raise if ``n`` more calls would exceed the budget."""
        if self.used + n > self.limit:
            raise BudgetExhausted(
                f"{self.name}: {self.used}/{self.limit} calls used, "
                f"{self.remaining} remaining; refusing {n} more."
            )

    def record(self, n: int = 1, **meta: Any) -> None:
        """Count ``n`` calls and persist immediately."""
        self.used += n
        entry = {"at": _utc_now(), "n": n, **meta}
        self.log.append(entry)
        _atomic_write(
            self.path,
            json.dumps(
                {
                    "name": self.name,
                    "limit": self.limit,
                    "used": self.used,
                    "remaining": self.remaining,
                    "log": self.log,
                },
                indent=2,
            ),
        )

    def __repr__(self) -> str:
        return f"CallBudget({self.name}: {self.used}/{self.limit} used)"


def observation_key(obs: Observation, decimals: int = 6) -> str:
    """A stable hash of an observation, used to look up a recorded answer.

    State is rounded before hashing. Exact float bytes would make the key
    depend on arithmetic that can differ between machines or library versions,
    and a cache that misses for invisible reasons is worse than no cache.
    """
    hasher = hashlib.sha256()
    state = np.round(np.asarray(obs.state, dtype=float), decimals)
    hasher.update(np.ascontiguousarray(state).tobytes())
    if obs.image is not None:
        hasher.update(np.ascontiguousarray(np.asarray(obs.image)).tobytes())
    if obs.instruction:
        hasher.update(obs.instruction.encode("utf-8"))
    return hasher.hexdigest()[:32]


class RecordedBackend(Backend):
    """Wraps a backend to record its answers, or to replay them from disk.

    Modes:

    * ``"record"`` — call the inner backend, save the answer, pass it through.
    * ``"replay"`` — never call the inner backend; serve from disk. The inner
      backend may be ``None``, which is the point: a replay works on a machine
      with no API key and no network.
    * ``"cache"`` — serve from disk when the observation has been seen,
      otherwise call and record. Useful while developing against a metered API.

    Matching (``match``):

    * ``"observation"`` — look up by a hash of the observation. Gives real
      caching, and is correct when the same observation recurs.
    * ``"sequence"`` — serve recorded answers in the order they were made,
      ignoring the observation. Robust: it reproduces a recorded episode
      exactly even if the environment is not bit-identical. The right choice
      for a demo, the wrong one for a cache.

    Args:
        inner: Backend to wrap. May be ``None`` in replay mode.
        path: Directory holding ``manifest.json`` and the saved chunks.
        mode: ``"record"``, ``"replay"`` or ``"cache"``.
        match: ``"observation"`` or ``"sequence"``.
        budget: Optional :class:`CallBudget`, consulted before each real call.
    """

    def __init__(
        self,
        inner: Backend | None,
        path: str | Path,
        mode: str = "record",
        match: str = "observation",
        budget: CallBudget | None = None,
    ):
        if mode not in ("record", "replay", "cache"):
            raise ValueError(f"mode must be record, replay or cache; got {mode!r}")
        if match not in ("observation", "sequence"):
            raise ValueError(f"match must be observation or sequence; got {match!r}")
        if inner is None and mode != "replay":
            raise ValueError(f"mode {mode!r} needs an inner backend")

        self.inner = inner
        self.path = Path(path)
        self.mode = mode
        self.match = match
        self.budget = budget
        self.n_served = 0
        self.n_called = 0
        self._cursor = 0

        self.entries: list[dict] = []
        self._by_key: dict[str, dict] = {}
        self.manifest: dict = {}
        if self.path.exists():
            self._load_manifest()
        elif mode == "replay":
            raise FileNotFoundError(
                f"no recording at {self.path}. Record one first, or point at an existing directory."
            )

        if inner is not None:
            self.horizon = int(getattr(inner, "horizon", 0))
            self.action_dim = int(getattr(inner, "action_dim", 0))
            self.rate_hz = float(getattr(inner, "rate_hz", 30.0))
        else:
            self.horizon = int(self.manifest.get("horizon", 0))
            self.action_dim = int(self.manifest.get("action_dim", 0))
            self.rate_hz = float(self.manifest.get("rate_hz", 30.0))

    # -- manifest ------------------------------------------------------------

    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            if self.mode == "replay":
                raise FileNotFoundError(f"no manifest at {self.manifest_path}")
            return
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.entries = list(self.manifest.get("entries", []))
        self._by_key = {e["key"]: e for e in self.entries}

    def _save_manifest(self) -> None:
        self.manifest.update(
            {
                "backend": type(self.inner).__name__ if self.inner else "unknown",
                "horizon": self.horizon,
                "action_dim": self.action_dim,
                "rate_hz": self.rate_hz,
                "updated": _utc_now(),
                "entries": self.entries,
            }
        )
        _atomic_write(self.manifest_path, json.dumps(self.manifest, indent=2))

    # -- storage -------------------------------------------------------------

    def _chunk_path(self, seq: int) -> Path:
        return self.path / "chunks" / f"{seq:05d}.npy"

    def _store(self, obs: Observation, actions: np.ndarray, latency_ms: float, meta: dict) -> dict:
        seq = len(self.entries)
        target = self._chunk_path(seq)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, actions)
        entry = {
            "seq": seq,
            "key": observation_key(obs),
            "tick": int(obs.tick),
            "at": _utc_now(),
            "latency_ms": round(float(latency_ms), 2),
            "file": str(target.relative_to(self.path)).replace("\\", "/"),
            **meta,
        }
        self.entries.append(entry)
        self._by_key[entry["key"]] = entry
        self._save_manifest()
        return entry

    def _load_chunk(self, entry: dict) -> np.ndarray:
        return np.load(self.path / entry["file"])

    def _lookup(self, obs: Observation) -> dict | None:
        if self.match == "sequence":
            if self._cursor < len(self.entries):
                return self.entries[self._cursor]
            return None
        return self._by_key.get(observation_key(obs))

    # -- the recorded latency distribution -----------------------------------

    def latencies_ms(self) -> np.ndarray:
        """Measured round-trip times from the recording.

        Lets a benchmark replay the delays an API actually produced, instead of
        assuming a tidy constant.
        """
        return np.array(
            [e["latency_ms"] for e in self.entries if e.get("latency_ms") is not None],
            dtype=float,
        )

    # -- Backend -------------------------------------------------------------

    def observe(self, obs: Observation) -> None:
        if self.inner is not None and self.mode != "replay":
            self.inner.observe(obs)

    def reset(self) -> None:
        self._cursor = 0
        if self.inner is not None and self.mode != "replay":
            self.inner.reset()

    def close(self) -> None:
        if self.inner is not None:
            self.inner.close()

    def predict(self, obs: Observation) -> np.ndarray:
        entry = self._lookup(obs) if self.mode in ("replay", "cache") else None

        if entry is not None:
            self.n_served += 1
            self._cursor += 1
            actions = self._load_chunk(entry)
            if not self.horizon:
                self.horizon, self.action_dim = actions.shape
            return actions

        if self.mode == "replay":
            raise ReplayMiss(
                f"no recorded answer for tick {obs.tick} in {self.path} "
                f"(match={self.match!r}, {len(self.entries)} entries, cursor {self._cursor}). "
                "If the environment is not reproducible bit for bit, record with "
                "match='sequence' and replay the episode in order."
            )

        if self.budget is not None:
            self.budget.check()

        assert self.inner is not None, "recording needs a backend to record from"
        started = time.perf_counter()
        status = "error"
        try:
            actions = np.asarray(self.inner.predict(obs), dtype=float)
            status = "ok"
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if self.budget is not None:
                # Counted even on failure: a request that errored may still
                # have been metered, and guessing optimistically overspends.
                self.budget.record(status=status, tick=int(obs.tick))

        self.n_called += 1
        self.horizon, self.action_dim = int(actions.shape[0]), int(actions.shape[1])
        self._store(obs, actions, elapsed_ms, {"status": status})
        self._cursor += 1
        return actions

    def __repr__(self) -> str:
        return (
            f"RecordedBackend(mode={self.mode!r}, match={self.match!r}, "
            f"entries={len(self.entries)}, served={self.n_served}, called={self.n_called})"
        )
