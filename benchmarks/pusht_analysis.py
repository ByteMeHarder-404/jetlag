"""Push-T (Diffusion Policy) benchmark analysis: ``pusht/v1``.

    python benchmarks/pusht_analysis.py

The same as ``jetlag report benchmarks/results/pusht --protocol pusht/v1``,
plus the styled light and dark figures used in the README. Tests and
thresholds are those of the protocol (``jetlag bench show pusht/v1``), fixed
before any Push-T episode was run.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from latency_tolerance import plot  # noqa: E402

from jetlag.report import analyze  # noqa: E402
from jetlag.results import load_episodes  # noqa: E402


def main() -> int:
    report = analyze("pusht/v1", load_episodes(HERE / "results" / "pusht"))
    text = report.to_markdown()
    out = HERE / "figures" / "pusht.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"wrote {out}")
    if not report.admitted:
        print("Validation failed or missing: per the protocol, no figure is drawn.")
        return 1
    try:
        n = len(report.protocol.seeds)
        plot(report.tolerances, HERE / "figures", "pusht_latency_tolerance",
             title=f"Diffusion Policy on Push-T, n = {n} per point", relative=True)
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
