"""Benchmark results on disk: one row per episode, one manifest per run.

A run is a directory (or a single CSV) of episodes. Every episode is one row
with the columns in :data:`EPISODE_FIELDS`; every run directory carries a
``manifest.json`` saying what produced it: jetlag version, protocol, policy and
checkpoint revision, seeds, machine. A result is only comparable to another if
both say what they are, so the manifest is written before the first episode.

Reading::

    from jetlag.results import load_episodes
    episodes = load_episodes("benchmarks/results/pusht")
    print(len(episodes), episodes[0].strategy, episodes[0].success)

:func:`load_episodes` accepts files, directories and globs, and reads every
layout jetlag has written since 0.1.0: columns added later (``latency_cv``,
``request_delay``, ``blend_steps``...) take the value that was implied before
they existed.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import platform
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

__all__ = [
    "SCHEMA",
    "EPISODE_FIELDS",
    "Episode",
    "Manifest",
    "ResultsError",
    "EpisodeWriter",
    "load_episodes",
    "read_manifest",
    "write_manifest",
    "machine",
]

SCHEMA = "jetlag.results/1"
"""Version of the on-disk format. Bumped only when a column changes meaning."""

EPISODE_FIELDS = [
    "backend",
    "strategy",
    "k",
    "window",
    "latency_ms",
    "latency_ticks",
    "latency_cv",
    "realized_latency_ms",
    "request_delay",
    "blend_steps",
    "blend_weight",
    "seed",
    "success",
    "n_ticks",
    "n_requests",
    "n_switches",
    "n_stalls",
    "jerk",
    "mean_boundary_jump",
    "max_boundary_jump",
    "wall_s",
    # Added in 0.3.0; older files read them as the defaults below.
    "inflight",
    "max_inflight",
    "servers",
    "latency_model",
    "overhead_ms",
    "effective_latency_ms",
    "mean_action_age_ms",
    "n_wasted",
]
"""CSV columns, in order. The same columns ``benchmarks/run.py`` writes."""

_REQUIRED = ("backend", "strategy", "latency_ms", "seed", "success")


class ResultsError(ValueError):
    """A results file that cannot be read as episodes, or results that disagree."""


# --------------------------------------------------------------------------- episodes


def _int(text: Any) -> int | None:
    if text is None or text == "":
        return None
    return int(float(text))


def _float(text: Any) -> float:
    if text is None or text == "":
        return math.nan
    return float(text)


@dataclass(frozen=True, eq=False)
class Episode:
    """One episode: the conditions it ran under and what happened.

    Smoothness metrics are as defined in :mod:`jetlag.metrics`: ``jerk`` is the
    RMS third difference of the executed actions times rate cubed;
    ``mean_boundary_jump`` (the "seam") is the mean deviation from constant
    velocity at the ticks where a new chunk took over.
    """

    backend: str
    strategy: str
    latency_ms: float
    seed: int
    success: bool
    k: int | None = None
    window: int | None = None
    latency_ticks: int | None = None
    latency_cv: float = 0.0
    realized_latency_ms: float = math.nan
    request_delay: str = "0"
    blend_steps: int | None = None
    blend_weight: float | None = None
    n_ticks: int | None = None
    n_requests: int | None = None
    n_switches: int | None = None
    n_stalls: int | None = None
    jerk: float = math.nan
    mean_boundary_jump: float = math.nan
    max_boundary_jump: float = math.nan
    wall_s: float = math.nan
    inflight: str = "wait"
    max_inflight: int | None = None
    servers: int | None = None
    latency_model: str = ""
    """Empty for constant latency (with ``latency_cv`` for the lognormal runs
    before 0.3.0); otherwise the model's label, e.g. ``ar1(mean=300,cv=0.5,rho=0.8)``."""
    overhead_ms: float = 0.0
    effective_latency_ms: float = math.nan
    mean_action_age_ms: float = math.nan
    n_wasted: int | None = None
    source: str = field(default="", compare=False)
    """The file this episode was read from (empty if created in memory)."""

    def _values(self) -> tuple:
        # NaN marks a missing measurement; two missing values are equal.
        return tuple("nan" if isinstance(v, float) and math.isnan(v) else v
                     for f in fields(self) if f.compare for v in (getattr(self, f.name),))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Episode):
            return NotImplemented
        return self._values() == other._values()

    def __hash__(self) -> int:
        return hash(self._values())

    @property
    def seam(self) -> float:
        """Alias for ``mean_boundary_jump``."""
        return self.mean_boundary_jump

    @property
    def outcome(self) -> tuple:
        """What must agree if the same episode is read from two files."""
        return (self.success, self.n_ticks)

    @classmethod
    def from_row(cls, row: dict, source: str = "") -> Episode:
        missing = [c for c in _REQUIRED if c not in row]
        if missing:
            raise ResultsError(f"{source or 'row'}: missing columns {missing}")
        latency_ms = float(row["latency_ms"])
        realized = row.get("realized_latency_ms")
        blend_weight = row.get("blend_weight")
        return cls(
            backend=row["backend"],
            strategy=row["strategy"],
            latency_ms=latency_ms,
            seed=int(row["seed"]),
            success=bool(int(float(row["success"]))),
            k=_int(row.get("k")),
            window=_int(row.get("window")),
            latency_ticks=_int(row.get("latency_ticks")),
            latency_cv=_float(row.get("latency_cv") or 0.0),
            realized_latency_ms=_float(realized) if realized not in (None, "") else latency_ms,
            request_delay=str(row.get("request_delay") or "0"),
            blend_steps=_int(row.get("blend_steps")),
            blend_weight=None if blend_weight in (None, "") else float(blend_weight),
            n_ticks=_int(row.get("n_ticks")),
            n_requests=_int(row.get("n_requests")),
            n_switches=_int(row.get("n_switches")),
            n_stalls=_int(row.get("n_stalls")),
            jerk=_float(row.get("jerk")),
            mean_boundary_jump=_float(row.get("mean_boundary_jump")),
            max_boundary_jump=_float(row.get("max_boundary_jump")),
            wall_s=_float(row.get("wall_s")),
            inflight=str(row.get("inflight") or "wait"),
            max_inflight=_int(row.get("max_inflight")),
            servers=_int(row.get("servers")),
            latency_model=str(row.get("latency_model") or ""),
            overhead_ms=_float(row.get("overhead_ms") or 0.0),
            effective_latency_ms=_float(row.get("effective_latency_ms")),
            mean_action_age_ms=_float(row.get("mean_action_age_ms")),
            n_wasted=_int(row.get("n_wasted")),
            source=source,
        )

    def to_row(self) -> dict:
        """The episode as a CSV row with :data:`EPISODE_FIELDS` columns."""
        out = {}
        for name in EPISODE_FIELDS:
            value = getattr(self, name)
            if name == "success":
                value = int(value)
            elif value is None or (isinstance(value, float) and math.isnan(value)):
                value = ""
            out[name] = value
        return out


def _expand(paths: str | Path | Iterable[str | Path]) -> list[Path]:
    if isinstance(paths, str | Path):
        paths = [paths]
    out: list[Path] = []
    for item in paths:
        p = Path(item)
        if p.is_dir():
            out += sorted(p.rglob("*.csv"))
        elif p.is_file():
            out.append(p)
        else:
            matches = sorted(Path(m) for m in glob.glob(str(item), recursive=True))
            if not matches:
                raise ResultsError(f"no results at {item}")
            for m in matches:
                out += sorted(m.rglob("*.csv")) if m.is_dir() else [m]
    seen: set[Path] = set()
    unique = []
    for p in out:
        if p.resolve() not in seen:
            seen.add(p.resolve())
            unique.append(p)
    return unique


def _read_csv(path: Path) -> Iterator[Episode]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        missing = [c for c in _REQUIRED if c not in header]
        if missing:
            raise ResultsError(f"{path}: not an episode file (missing columns {missing})")
        for row in reader:
            # Notes and partially written last lines are skipped, not guessed at.
            seed = (row.get("seed") or "").strip()
            if not seed or seed.startswith("#") or row.get("success") in (None, ""):
                continue
            yield Episode.from_row(row, source=str(path))


def load_episodes(
    paths: str | Path | Iterable[str | Path], *, dedupe: bool = True
) -> list[Episode]:
    """Read episodes from CSV files, directories (searched recursively) or globs.

    With ``dedupe``, an episode that appears in several files (same backend,
    strategy, conditions and seed) is kept once if every copy has the same
    outcome, and raises :class:`ResultsError` if the copies disagree, since that
    means two different runs are being mixed.
    """
    episodes: list[Episode] = []
    for path in _expand(paths):
        episodes += list(_read_csv(path))
    if not dedupe:
        return episodes
    kept: dict[tuple, Episode] = {}
    for ep in episodes:
        key = (ep.backend, ep.strategy, ep.k, ep.window, ep.latency_ms, ep.latency_cv,
               ep.request_delay, ep.blend_steps, ep.blend_weight, ep.inflight,
               ep.max_inflight, ep.servers, ep.latency_model, ep.overhead_ms, ep.seed)
        if key in kept:
            if kept[key].outcome != ep.outcome:
                raise ResultsError(
                    f"seed {ep.seed}, {ep.strategy} at {ep.latency_ms:g} ms differs between "
                    f"{kept[key].source} and {ep.source}: these are different runs; "
                    "load them separately")
            continue
        kept[key] = ep
    return list(kept.values())


class EpisodeWriter:
    """Append episodes to a CSV, flushing each row so a killed run keeps its work."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=EPISODE_FIELDS)
        self._writer.writeheader()

    def write(self, episode: Episode) -> None:
        self._writer.writerow(episode.to_row())
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> EpisodeWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------- manifest


def machine() -> dict:
    """Where a result came from: Python, OS, CPU and the versions of the packages
    that change numbers. Long contact-rich episodes amplify float differences
    between CPU types, so a result that must be reproduced exactly has to say
    what it ran on."""
    info: dict[str, Any] = {"python": platform.python_version(),
                            "platform": platform.platform()}
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            info["cpu"] = next(
                (line.split(":", 1)[1].strip() for line in fh if line.startswith("model name")),
                None,
            )
    except OSError:
        info["cpu"] = platform.processor() or platform.machine()
    for package in ("numpy", "torch", "mujoco", "lerobot", "gym_aloha", "gym_pusht"):
        try:
            module = __import__(package)
            info[package] = getattr(module, "__version__", "?")
        except ImportError:
            pass
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


@dataclass
class Manifest:
    """What produced a run. Written as ``manifest.json`` in the run directory."""

    protocol: str | None = None
    """Name of the :mod:`jetlag.bench` protocol, e.g. ``"pusht/v1"``; None for ad hoc runs."""
    preset: str | None = None
    policy: str | None = None
    policy_revision: str | None = None
    task: str | None = None
    rate_hz: float | None = None
    strategies: dict = field(default_factory=dict)
    """Strategy name -> how it was built (class and parameters, or import path)."""
    latencies_ms: list = field(default_factory=list)
    seeds: list = field(default_factory=list)
    admission: dict | None = None
    notes: str = ""
    schema: str = SCHEMA
    jetlag: str = ""
    created_utc: str = ""
    machine: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    """Anything else; legacy ``.meta.json`` contents are kept here when read."""

    def stamp(self) -> Manifest:
        """Fill in version, time and machine. Called when the run starts."""
        from . import __version__  # noqa: PLC0415

        self.jetlag = __version__
        self.created_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.machine = machine()
        return self


def write_manifest(path: str | Path, manifest: Manifest) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(manifest), indent=2, default=str) + "\n",
                    encoding="utf-8", newline="\n")
    return path


def read_manifest(path: str | Path) -> Manifest:
    """Read a ``manifest.json``, or a legacy ``*.meta.json`` from ``benchmarks/run.py``.

    Legacy files have no schema key; their contents are mapped where the meaning
    is clear and kept whole in ``extra``.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema", "").startswith("jetlag.results/"):
        known = {f.name for f in fields(Manifest)}
        return Manifest(**{k: v for k, v in data.items() if k in known})
    seeds = []
    if "seed0" in data and "episodes" in data:
        seeds = list(range(int(data["seed0"]), int(data["seed0"]) + int(data["episodes"])))
    return Manifest(
        preset=data.get("backend"),
        policy=data.get("policy"),
        task=data.get("task"),
        strategies={name: {} for name in data.get("strategies") or []},
        latencies_ms=list(data.get("latencies_ms") or []),
        seeds=seeds,
        schema="legacy",
        jetlag=str(data.get("jetlag", "")),
        machine=data.get("machine") or {},
        extra=data,
    )
