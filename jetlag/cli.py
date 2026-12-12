"""The ``jetlag`` command.

    jetlag bench list                      protocols in jetlag-bench v1
    jetlag bench show pusht/v1             everything a protocol fixes
    jetlag bench run pusht/v1 --out DIR    run it (admission first; resumable)
    jetlag report DIR... --protocol NAME   its pre-specified analysis
    jetlag tune --preset gripper --target 300
    jetlag measure --preset pusht --out trace.csv   time your policy, save a trace
    jetlag plot tolerance results/                  graphs from results or a trace

``python -m jetlag`` is the same command.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

__all__ = ["main"]


def _bench(argv: Sequence[str]) -> int:
    from . import bench  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="jetlag bench",
                                 description="Run a jetlag-bench protocol.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list protocols")
    show = sub.add_parser("show", help="print what a protocol fixes")
    show.add_argument("protocol")
    run = sub.add_parser("run", help="run a protocol, or part of it")
    run.add_argument("protocol")
    run.add_argument("--out", required=True, help="results directory (resumable)")
    run.add_argument("--strategy", action="append", default=[], metavar="NAME=MODULE:ATTR",
                     help="a challenger: ATTR(seed) -> Strategy; repeatable")
    run.add_argument("--baselines", nargs="*", default=None,
                     help="baselines to run (default all; give none to run challengers only)")
    run.add_argument("--latencies-ms", type=float, nargs="+", default=None)
    run.add_argument("--seeds", default=None, metavar="FIRST-LAST",
                     help="part of the protocol's seeds, to split a run across machines")
    run.add_argument("--skip-admission", action="store_true",
                     help="skip validation; the report marks results provisional")
    run.add_argument("--device", default=None)
    run.add_argument("--no-batch", action="store_true")
    args = ap.parse_args(argv)

    if args.command == "list":
        for name, p in bench.PROTOCOLS.items():
            print(f"{name:<26} {p.description.split('.')[0]}")
        return 0
    if args.command == "show":
        print(bench.get(args.protocol).describe())
        return 0

    protocol = bench.get(args.protocol)
    challengers = {}
    for spec in args.strategy:
        name, sep, target = spec.partition("=")
        if not sep:
            ap.error(f"--strategy {spec!r}: expected NAME=MODULE:ATTR")
        bound = _bind_protocol(bench.load_strategy(target), protocol)
        bound.jetlag_spec = target  # recorded in the manifest
        challengers[name] = bound
    seeds = None
    if args.seeds:
        first, _, last = args.seeds.partition("-")
        seeds = range(int(first), int(last or first) + 1)
    try:
        bench.run(protocol, args.out, strategies=challengers, baselines=args.baselines,
                  latencies_ms=args.latencies_ms, seeds=seeds,
                  skip_admission=args.skip_admission, device=args.device,
                  batch=False if args.no_batch else None)
    except bench.AdmissionFailed as exc:
        print(f"ADMISSION FAILED: {exc}", file=sys.stderr)
        return 2
    print(f"\ndone. Analyse with: jetlag report {args.out} --protocol {protocol.name}")
    return 0


def _bind_protocol(factory, protocol):
    """Pass the protocol to factories that ask for it (a ``protocol`` parameter)."""
    import inspect  # noqa: PLC0415

    try:
        wants = "protocol" in inspect.signature(factory).parameters
    except (TypeError, ValueError):
        wants = False
    if wants:
        return lambda seed: factory(seed, protocol=protocol)
    return lambda seed: factory(seed)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if argv[0] in ("-V", "--version"):
        from . import __version__  # noqa: PLC0415

        print(f"jetlag {__version__}")
        return 0
    command, rest = argv[0], argv[1:]
    if command == "bench":
        return _bench(rest)
    if command == "report":
        from .report import main as report_main  # noqa: PLC0415

        return report_main(rest)
    if command == "tune":
        from .tune import main as tune_main  # noqa: PLC0415

        return tune_main(rest)
    if command == "measure":
        from .measure import main as measure_main  # noqa: PLC0415

        return measure_main(rest)
    if command == "plot":
        from .plot import main as plot_main  # noqa: PLC0415

        return plot_main(rest)
    print(f"jetlag: unknown command {command!r}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
