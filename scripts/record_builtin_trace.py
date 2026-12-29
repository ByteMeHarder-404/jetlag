"""Measure a preset's policy and add the trace to the built-in catalog.

    python scripts/record_builtin_trace.py --preset aloha --name act-aloha-t4 \\
        --hardware "NVIDIA T4"

The catalog entry records the hardware, the device and the versions, because a
latency from another machine is a different number. Commit the CSV and
``catalog.json`` this writes under ``jetlag/data/traces/``.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jetlag.measure import measure  # noqa: E402
from jetlag.presets import preset  # noqa: E402
from jetlag.traces import write_trace  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", required=True, choices=["aloha", "pusht", "libero"])
    parser.add_argument("--name", required=True, help="catalog name, e.g. act-aloha-t4")
    parser.add_argument("--hardware", required=True, help='machine, e.g. "NVIDIA T4" or "CPU"')
    parser.add_argument("--device", default=None)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args(argv)

    built = preset(args.preset, device=args.device, verbose=True)
    backend = built.backend_for(0)
    result = measure(backend, env=built.env, n=args.n, warmup=args.warmup, label=args.name)
    print(result.summary())
    meta = {
        "policy": getattr(backend, "policy_path", args.preset),
        "revision": getattr(backend, "revision", "") or "",
        "hardware": args.hardware,
        "device": args.device or str(getattr(backend, "device", "")),
        "python": platform.python_version(),
        "n": result.n,
        "mean_ms": round(result.mean_ms, 3),
    }
    try:
        import lerobot  # noqa: PLC0415

        meta["lerobot"] = getattr(lerobot, "__version__", "")
    except ImportError:
        meta["lerobot"] = ""
    path = write_trace(args.name, result.samples_ms, meta)
    print(f"wrote {path}")
    built.env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
