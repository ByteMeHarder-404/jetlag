"""Benchmark your own execution method against the baselines, the way a paper would.

    python examples/03_benchmark_your_method.py

Uses the ``mock/v1`` protocol, which runs in seconds without a simulator. For a
real result, change the protocol to ``pusht/v1`` or ``aloha-transfer-cube/v1``
(GPU recommended) and keep everything else.
"""

from __future__ import annotations

from pathlib import Path

from jetlag import LatencyAwareBlend, bench
from jetlag.report import analyze
from jetlag.results import load_episodes

OUT = Path("jetlag_example_out") / "bench"


class MyMethod(LatencyAwareBlend):
    """Your method. Here: blending with a shorter window.

    If your method computes more than the baselines on each request (an extra
    network pass, sampling several chunks), declare it. It is added to every
    request's latency, so the comparison is fair.
    """

    overhead_ms = 20.0


def factory(seed: int, protocol: bench.Protocol) -> MyMethod:
    return MyMethod(k=protocol.k, window=protocol.window // 2)


def main() -> None:
    protocol = bench.get("mock/v1")
    print(protocol.describe(), "\n")
    # Runs the validation check, then every baseline and your method on the same seeds.
    # Rerunning resumes: finished cells are skipped.
    bench.run(protocol, OUT, strategies={"my_method": lambda seed: factory(seed, protocol)},
              progress=None)
    report = analyze(protocol, load_episodes(OUT))
    print(report.to_markdown())
    (OUT / "report.md").write_text(report.to_markdown(), encoding="utf-8")


if __name__ == "__main__":
    main()
