"""Benchmark protocols: the same experiment, run the same way, by anyone.

A :class:`Protocol` fixes everything that decides a number: environment and
checkpoint, replan interval, latency grid, seeds, the validation check that
must pass first, and the statistical tests. ``jetlag-bench v1`` is the set of
protocols in :data:`PROTOCOLS`; a protocol's name carries its version
(``pusht/v1``), and a published protocol never changes. A fix that would change
its numbers becomes ``/v2``.

Benchmark a new execution method against the baselines::

    from jetlag import bench
    from my_method import MyStrategy

    bench.run("pusht/v1", "results/mine",
              strategies={"mine": lambda seed: MyStrategy(k=8)})

then ``jetlag report results/mine --protocol pusht/v1``. Episodes already on
disk are reused, so the baselines can come from the published results and a
killed run resumes where it stopped.

From the command line: ``jetlag bench list``, ``jetlag bench show pusht/v1``,
``jetlag bench run pusht/v1 --out results/mine --strategy mine=my_method:factory``.
"""

from __future__ import annotations

import importlib
import inspect
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analysis import wilson
from .executor.core import Executor
from .executor.pose import EuclideanSpace
from .executor.strategies import (
    LatencyAwareBlend,
    LeRobotAlignedMerge,
    OpenLoop,
    RecedingHorizon,
    Strategy,
    TemporalEnsemble,
)
from .metrics import summarize
from .results import (
    Episode,
    EpisodeWriter,
    Manifest,
    load_episodes,
    read_manifest,
    write_manifest,
)

__all__ = [
    "SUITE",
    "Admission",
    "Protocol",
    "PROTOCOLS",
    "AdmissionFailed",
    "get",
    "baseline",
    "load_strategy",
    "run",
]

SUITE = "jetlag-bench v1"

BASELINES = ("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend",
             "lerobot_aligned")
"""Strategy names jetlag builds itself. Any other name in a run is a challenger."""


class AdmissionFailed(RuntimeError):
    """The policy did not reproduce its published success; nothing may be compared."""


@dataclass(frozen=True)
class Admission:
    """The check a policy must pass before any comparison is reported.

    ``strategy`` at ``latency_ms`` on ``seeds`` (the protocol the checkpoint
    was published with) must give a Wilson 95% interval containing
    ``published``.
    """

    strategy: str
    latency_ms: float
    seeds: range
    published: float
    source: str

    def check(self, k: int, n: int) -> tuple[bool, tuple[float, float]]:
        lo, hi = wilson(k, n)
        return (n > 0 and lo <= self.published <= hi), (lo, hi)


@dataclass(frozen=True)
class Protocol:
    """One benchmark, fully specified. See the module docstring."""

    name: str
    description: str
    preset: str
    policy: str
    policy_revision: str
    task: str
    k: int
    window: int
    strategies: tuple[str, ...]
    """Baselines run under this protocol, in report order."""
    latencies_ms: tuple[float, ...]
    seeds: range
    admission: Admission | None
    primary_latencies: tuple[float, ...]
    """Pairwise tests among :attr:`main` are run at these latencies."""
    main: tuple[str, ...]
    threshold: str = "tau"
    """Which L_max is primary: ``"tau"`` (absolute) or ``"tau_rel"``."""
    tau: float = 0.80
    tau_rel: float = 0.90
    secondary: tuple[tuple[str, tuple[str, ...]], ...] = ()
    """``(strategy, (against, ...))``: compared at every latency, its own Holm family."""
    blend_steps: int = 10
    blend_weight: float = 0.5
    bootstrap: int = 2000
    inflight: str = "wait"
    """How requests in flight are handled; see :class:`~jetlag.Executor`."""
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    def baseline(self, name: str, seed: int) -> Strategy:
        """Build baseline ``name`` with this protocol's settings."""
        return baseline(name, seed, k=self.k, window=self.window,
                        blend_steps=self.blend_steps, blend_weight=self.blend_weight)

    def accepts(self, ep: Episode) -> bool:
        """Whether an episode on disk was run under this protocol.

        Baselines must match the protocol's settings exactly. Challengers are
        only held to the conditions every strategy shares (environment,
        constant latency, no request delay), since their own parameters are
        theirs to choose.
        """
        if ep.backend != self.preset or ep.latency_cv != 0.0 or ep.request_delay != "0":
            return False
        if ep.inflight != self.inflight or ep.latency_model or ep.servers is not None:
            return False
        if ep.strategy not in BASELINES:
            return True
        if ep.strategy not in self.strategies and not (
            self.admission and ep.strategy == self.admission.strategy
        ):
            return False
        if ep.k is not None and ep.k != self.k:
            return False
        if ep.window is not None and ep.window != self.window:
            return False
        if ep.strategy == "lerobot_aligned" and (
            ep.blend_steps != self.blend_steps or ep.blend_weight != self.blend_weight
        ):
            return False
        return True

    def describe(self) -> str:
        lines = [f"{self.name} ({SUITE})", "", self.description, "",
                 f"preset          {self.preset}",
                 f"policy          {self.policy} @ {self.policy_revision[:12]}",
                 f"task            {self.task}",
                 f"replan k        {self.k} ticks, blend window {self.window}",
                 f"strategies      {', '.join(self.strategies)}",
                 *([f"LeRobot merge   blend_steps {self.blend_steps}, blend_weight "
                    f"{self.blend_weight}"] if "lerobot_aligned" in self.strategies else []),
                 f"latencies       {', '.join(f'{x:g}' for x in self.latencies_ms)} ms",
                 f"seeds           {self.seeds.start}-{self.seeds.stop - 1} "
                 f"({len(self.seeds)} per cell, paired)"]
        if self.admission:
            a = self.admission
            lines.append(f"admission       {a.strategy} at {a.latency_ms:g} ms, seeds "
                         f"{a.seeds.start}-{a.seeds.stop - 1}: Wilson 95% must contain "
                         f"{a.published} ({a.source})")
        lines += [f"primary tests   pairwise among {', '.join(self.main)} at "
                  f"{', '.join(f'{x:g}' for x in self.primary_latencies)} ms; exact McNemar, "
                  "Holm",
                  f"L_max           primary threshold {self.threshold} "
                  f"(tau {self.tau}, tau_rel {self.tau_rel} x own 0 ms success)"]
        for s, against in self.secondary:
            lines.append(f"secondary       {s} vs {', '.join(against)} at every latency, Holm")
        lines.append("challengers     each vs every main strategy at the primary latencies, Holm")
        return "\n".join(lines)


def baseline(name: str, seed: int | None = None, *, k: int = 20, window: int = 20,
             blend_steps: int = 10, blend_weight: float = 0.5) -> Strategy:
    """A baseline strategy by name, as every published result built it."""
    if name == "open_loop":
        return OpenLoop()
    if name == "receding_horizon":
        return RecedingHorizon(k=k, seed=seed)
    if name == "temporal_ensemble":
        return TemporalEnsemble(k=k, m=0.1, seed=seed)
    if name == "latency_aware_blend":
        return LatencyAwareBlend(k=k, window=window, seed=seed)
    if name == "lerobot_aligned":
        return LeRobotAlignedMerge(k=k, blend_steps=blend_steps, blend_weight=blend_weight,
                                   seed=seed)
    raise ValueError(f"unknown baseline {name!r}; choose from {BASELINES}")


# --------------------------------------------------------------------------- jetlag-bench v1

_ALOHA = Protocol(
    name="aloha-transfer-cube/v1",
    description=("ACT on ALOHA cube transfer (MuJoCo), 50 Hz, chunk 100. Success: gym-aloha's "
                 "staged reward reaches its maximum."),
    preset="aloha",
    policy="lerobot/act_aloha_sim_transfer_cube_human",
    policy_revision="ba73b2766f1371cdc133ca4efb97eb090d744625",
    task="gym_aloha/AlohaTransferCube-v0",
    k=20,
    window=20,
    strategies=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"),
    latencies_ms=tuple(float(x) for x in range(0, 1001, 100)),
    seeds=range(200, 250),
    admission=Admission("open_loop", 0.0, range(0, 100), 0.83,
                        "model card: 83.0% over 500 episodes"),
    primary_latencies=(0.0, 200.0, 500.0),
    main=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"),
    threshold="tau",
)

_PUSHT = Protocol(
    name="pusht/v1",
    description=("Diffusion Policy on Push-T, 10 Hz (one tick = 100 ms), chunk 15, k = 8 "
                 "(LeRobot's own replan interval). Success: block covers > 95% of the goal."),
    preset="pusht",
    policy="lerobot/diffusion_pusht",
    policy_revision="046fc281b07dcb97b191aaf3d48b457347f3dabe",
    task="gym_pusht/PushT-v0",
    k=8,
    window=8,
    strategies=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend",
                "lerobot_aligned"),
    latencies_ms=tuple(float(x) for x in range(0, 701, 100)),
    seeds=range(200, 250),
    admission=Admission("receding_horizon", 0.0, range(0, 100), 0.654,
                        "Diffusion Policy paper / LeRobot model card: 65.4%"),
    primary_latencies=(0.0, 200.0, 500.0),
    main=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"),
    threshold="tau_rel",
    secondary=(("lerobot_aligned", ("latency_aware_blend", "receding_horizon")),),
    blend_steps=8,
    blend_weight=0.5,
)

_MOCK = Protocol(
    name="mock/v1",
    description=("A goal-reaching stand-in with ALOHA's shapes. No MuJoCo, no GPU, seconds to "
                 "run. For trying the workflow and for tests; its numbers mean nothing."),
    preset="mock",
    policy="scripted goal-reaching",
    policy_revision="-",
    task="mock",
    k=20,
    window=20,
    strategies=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"),
    latencies_ms=(0.0, 200.0, 500.0),
    seeds=range(0, 10),
    admission=None,
    primary_latencies=(0.0, 500.0),
    main=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"),
    threshold="tau",
    bootstrap=200,
)

LIBERO_REFERENCE: float = 0.90
"""SmolVLA's LIBERO-Spatial success as measured by LeRobot's own evaluator
(``lerobot-eval``, LeRobot 0.7.1) on the pinned checkpoint: 90/100, ten episodes
per task, same horizon, rate and control mode. No published number describes
this checkpoint, so the reference is measured, not quoted. jetlag's driver
scored 90/100 on ``libero/v1``'s validation seeds (two-sided Fisher exact
p = 1 against the reference)."""


def _libero_protocol(reference: float) -> Protocol:
    return Protocol(
        name="libero/v1",
        description=("SmolVLA on LIBERO-Spatial (MuJoCo, 20 Hz), chunk 50, k = 10. Ten tasks; "
                     "seed s is task s % 10 and trial s // 10. Success: the suite's own check."),
        preset="libero",
        policy="lerobot/smolvla_libero",
        policy_revision="1611e7bf8e0769ca05e39c7604fdee32a96dd82d",
        task="libero_spatial",
        k=10,
        window=10,
        strategies=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"),
        latencies_ms=(0.0, 200.0, 500.0),
        seeds=range(200, 250),
        admission=Admission(
            "receding_horizon", 0.0, range(300, 400), reference,
            "lerobot-eval (LeRobot 0.7.1) on the pinned checkpoint: 90/100, "
            "10 episodes per task, same horizon, rate and control mode",
        ),
        primary_latencies=(0.0, 500.0),
        main=("open_loop", "receding_horizon", "temporal_ensemble", "latency_aware_blend"),
        threshold="tau",
    )


_LIBERO = _libero_protocol(LIBERO_REFERENCE)

_REGISTERED = [_ALOHA, _PUSHT, _LIBERO, _MOCK]

PROTOCOLS: dict[str, Protocol] = {p.name: p for p in _REGISTERED}
"""Every protocol in jetlag-bench v1, by name."""


def get(name: str | Protocol) -> Protocol:
    if isinstance(name, Protocol):
        return name
    try:
        return PROTOCOLS[name]
    except KeyError:
        raise ValueError(f"unknown protocol {name!r}; choose from {sorted(PROTOCOLS)}") from None


def load_strategy(spec: str) -> Callable[[int], Strategy]:
    """``"package.module:attr"`` -> a ``seed -> Strategy`` factory.

    ``attr`` is a callable taking the episode seed (and, if it has a parameter
    named ``protocol``, the :class:`Protocol`, to read ``k`` and friends from), or
    a :class:`Strategy` subclass taking no required arguments.
    """
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"strategy spec {spec!r} must look like 'module:attr'")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    if inspect.isclass(obj) and issubclass(obj, Strategy):
        cls = obj
        return lambda seed: cls()
    if not callable(obj):
        raise TypeError(f"{spec} is not callable")
    return obj


# --------------------------------------------------------------------------- runner


def _baseline_factory(protocol: Protocol, name: str) -> Callable[[int], Strategy]:
    def make(seed: int) -> Strategy:
        return protocol.baseline(name, seed)

    return make


def _cell_name(strategy: str, latency_ms: float, seeds: Sequence[int] | None = None) -> str:
    """One file per cell; a run over part of the seeds gets its own file, so runs
    split across machines never overwrite each other."""
    part = f"_s{min(seeds)}-{max(seeds)}" if seeds else ""
    return f"{strategy}_{latency_ms:g}ms{part}.csv"


def _episode(built, strategy_name, latency_ms, ticks, seed, outcome, protocol, space):
    result, wall, overhead_ms = outcome
    m = summarize(result.log, space, dims=built.metric_dims)
    is_aligned = strategy_name == "lerobot_aligned"
    return Episode(
        backend=protocol.preset, strategy=strategy_name, latency_ms=float(latency_ms),
        seed=seed, success=bool(result.success), k=protocol.k, window=protocol.window,
        latency_ticks=ticks, latency_cv=0.0, realized_latency_ms=float(latency_ms),
        request_delay="0",
        blend_steps=protocol.blend_steps if is_aligned else None,
        blend_weight=protocol.blend_weight if is_aligned else None,
        n_ticks=m.n_ticks, n_requests=m.n_requests, n_switches=m.n_switches,
        n_stalls=m.n_stalls, jerk=m.jerk, mean_boundary_jump=m.mean_boundary_jump,
        max_boundary_jump=m.max_boundary_jump, wall_s=round(wall, 3),
        inflight=protocol.inflight, overhead_ms=overhead_ms,
        effective_latency_ms=m.effective_latency_ms, mean_action_age_ms=m.mean_action_age_ms,
        n_wasted=m.n_wasted,
    )


def _run_seeds(built, make_strategy, seeds, latency_ms, rate, inflight, batch):
    """(result, wall seconds, charged overhead ms) per seed, in order."""
    from .sim.rollout import rollout_env  # noqa: PLC0415

    space = EuclideanSpace()

    def executor_for(backend, strategy):
        return Executor(backend, strategy, latency_ms=latency_ms, rate_hz=rate, space=space,
                        inflight=inflight)

    if not batch:
        out = []
        for seed in seeds:
            t0 = time.perf_counter()
            strategy = make_strategy(seed)
            executor = executor_for(built.backend_for(seed), strategy)
            result = rollout_env(executor, built.env, seed=seed)
            out.append((result, time.perf_counter() - t0, float(strategy.overhead_ms)))
        return out

    from .sim.batch import BatchCoordinator  # noqa: PLC0415

    coordinator = BatchCoordinator(built.shared.predict_batch)

    def job(seed):
        env = built.make_env()
        strategy = make_strategy(seed)
        executor = executor_for(coordinator.wrap(built.shared.episode(seed)), strategy)
        t0 = time.perf_counter()
        result = rollout_env(executor, env, seed=seed)
        env.close()
        return result, time.perf_counter() - t0, float(strategy.overhead_ms)

    return coordinator.run([lambda s=s: job(s) for s in seeds])


def _done(path: Path, seeds: Sequence[int]) -> bool:
    if not path.exists():
        return False
    try:
        have = {ep.seed for ep in load_episodes(path)}
    except Exception:  # noqa: BLE001 - a half-written file is simply redone
        return False
    return set(seeds) <= have


def _describe_strategy(name: str, factory: Callable, protocol: Protocol) -> dict:
    if name in BASELINES:
        s = protocol.baseline(name, 0)
        # Constructor settings only: not the seed, not counters kept while running.
        params = {k: v for k, v in vars(s).items()
                  if not k.startswith(("_", "n_")) and k != "seed"
                  and isinstance(v, int | float | str | bool)}
        return {"class": type(s).__name__, "params": params}
    spec = getattr(factory, "jetlag_spec", None)
    if spec:
        return {"challenger": spec}
    module = getattr(factory, "__module__", "?")
    qualname = getattr(factory, "__qualname__", repr(factory))
    return {"challenger": f"{module}:{qualname}"}


def run(
    protocol: str | Protocol,
    out_dir: str | Path,
    *,
    strategies: dict[str, Callable[[int], Strategy]] | None = None,
    baselines: Sequence[str] | None = None,
    latencies_ms: Sequence[float] | None = None,
    seeds: Sequence[int] | None = None,
    skip_admission: bool = False,
    batch: bool | None = None,
    device: str | None = None,
    progress: Callable[[str], None] | None = print,
    preset_override: Any = None,
) -> Path:
    """Run a protocol (or part of it) into ``out_dir``. Returns ``out_dir``.

    Args:
        protocol: A name from :data:`PROTOCOLS` or a :class:`Protocol`.
        out_dir: Directory for one CSV per (strategy, latency) cell, the
            admission cell, and ``manifest.json``. Cells already complete there
            are skipped, so a run can be resumed or extended.
        strategies: Challengers: ``name -> (seed -> Strategy)``. Names must not
            clash with the baselines.
        baselines: Which baselines to run. Default all of the protocol's; pass
            ``[]`` to run only challengers (and compare against published
            baseline results by reporting both directories together).
        latencies_ms: A subset of the protocol's latencies, to split a run
            across machines. Values outside the protocol are refused.
        seeds: A subset of the protocol's seeds, likewise.
        skip_admission: Run without the validation check. The manifest records
            it and the report marks every result provisional.
        batch: Run a cell's episodes side by side with batched policy calls.
            Default: whenever the preset supports it.
        device: ``"cuda"`` / ``"cpu"`` for learned policies; default auto.
        progress: Called with one line per finished cell; ``None`` for quiet.
        preset_override: A ready :class:`~jetlag.presets.Preset` to use instead
            of building ``protocol.preset`` (tests, custom hardware setups).
    """
    protocol = get(protocol)
    challengers = dict(strategies or {})
    clash = set(challengers) & set(BASELINES)
    if clash:
        raise ValueError(f"challenger names clash with baselines: {sorted(clash)}")
    chosen = list(protocol.strategies if baselines is None else baselines)
    unknown = set(chosen) - set(protocol.strategies)
    if unknown:
        raise ValueError(f"{sorted(unknown)} are not baselines of {protocol.name}")
    lats = [float(x) for x in (protocol.latencies_ms if latencies_ms is None else latencies_ms)]
    bad = [x for x in lats if x not in protocol.latencies_ms]
    if bad:
        raise ValueError(f"latencies {bad} are not in {protocol.name}'s grid")
    run_seeds = list(protocol.seeds if seeds is None else seeds)
    if set(run_seeds) - set(protocol.seeds):
        raise ValueError(f"seeds outside {protocol.name}'s seeds "
                         f"{protocol.seeds.start}-{protocol.seeds.stop - 1}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda _line: None)

    if preset_override is not None:
        built = preset_override
    else:
        from .presets import preset  # noqa: PLC0415

        built = preset(protocol.preset, device=device, verbose=progress is not None)
    use_batch = (built.shared is not None) if batch is None else batch
    if use_batch and built.shared is None:
        raise ValueError(f"the {protocol.preset} preset cannot batch")
    rate = float(built.env.rate_hz)

    factories: dict[str, Callable[[int], Strategy]] = {
        name: _baseline_factory(protocol, name) for name in chosen}
    factories.update(challengers)

    manifest_path = out / "manifest.json"
    previous = read_manifest(manifest_path) if manifest_path.exists() else None
    if previous is not None and previous.protocol not in (None, protocol.name):
        raise ValueError(f"{out} holds a {previous.protocol} run, not {protocol.name}")
    manifest = Manifest(
        protocol=protocol.name, preset=protocol.preset, policy=protocol.policy,
        policy_revision=getattr(built.shared or built.backend_for(protocol.seeds[0]),
                                "revision", None) or protocol.policy_revision,
        task=protocol.task, rate_hz=rate,
        strategies={**(previous.strategies if previous else {}),
                    **{n: _describe_strategy(n, f, protocol) for n, f in factories.items()}},
        latencies_ms=sorted(set(lats) | set(previous.latencies_ms if previous else [])),
        seeds=sorted(set(run_seeds) | set(previous.seeds if previous else [])),
        admission={"skipped": True} if skip_admission else None,
        extra={"suite": SUITE, "batch": use_batch},
    ).stamp()

    from .sim.env import ticks_for_ms  # noqa: PLC0415

    def run_cell(name, factory, latency_ms, cell_seeds, path):
        ticks = ticks_for_ms(latency_ms, rate)
        t0 = time.perf_counter()
        outcomes = _run_seeds(built, factory, cell_seeds, latency_ms, rate, protocol.inflight,
                              use_batch)
        episodes = []
        with EpisodeWriter(path) as writer:
            for seed, outcome in zip(cell_seeds, outcomes, strict=True):
                ep = _episode(built, name, latency_ms, ticks, seed, outcome, protocol,
                              EuclideanSpace())
                writer.write(ep)
                episodes.append(ep)
        rate_ = sum(e.success for e in episodes) / len(episodes)
        say(f"{latency_ms:6g} ms  {name:<24} success {rate_:.2f}  "
            f"({len(episodes)} episodes, {time.perf_counter() - t0:.0f} s)")
        return episodes

    write_manifest(manifest_path, manifest)

    if protocol.admission and not skip_admission:
        a = protocol.admission
        path = out / f"admission_{_cell_name(a.strategy, a.latency_ms)}"
        if _done(path, a.seeds):
            episodes = [e for e in load_episodes(path) if e.seed in a.seeds]
        else:
            say(f"admission: {a.strategy} at {a.latency_ms:g} ms on seeds "
                f"{a.seeds.start}-{a.seeds.stop - 1}")
            episodes = run_cell(a.strategy, lambda seed: protocol.baseline(a.strategy, seed),
                                a.latency_ms, list(a.seeds), path)
        k = sum(e.success for e in episodes)
        ok, (lo, hi) = a.check(k, len(episodes))
        manifest.admission = {"k": k, "n": len(episodes), "interval": [lo, hi],
                              "published": a.published, "passed": ok}
        write_manifest(manifest_path, manifest)
        if not ok:
            raise AdmissionFailed(
                f"{protocol.name}: {a.strategy} at {a.latency_ms:g} ms scored {k}/{len(episodes)}"
                f" [{lo:.2f}, {hi:.2f}], which does not contain the published {a.published}. "
                "The policy, environment or harness differs from the published setup; no "
                "comparison would mean anything until that is fixed.")
        say(f"admission passed: {k}/{len(episodes)} [{lo:.2f}, {hi:.2f}] "
            f"contains {a.published}")

    for latency_ms in lats:
        for name, factory in factories.items():
            path = out / _cell_name(name, latency_ms,
                                    None if run_seeds == list(protocol.seeds) else run_seeds)
            if _done(path, run_seeds):
                say(f"{latency_ms:6g} ms  {name:<24} already done")
                continue
            run_cell(name, factory, latency_ms, run_seeds, path)

    built.env.close()
    return out
