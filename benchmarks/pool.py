"""Concatenate sweep CSVs into one, refusing to pool runs that disagree.

Episodes from separate runs may be pooled only if they were produced by the
same experiment. Two ways that silently fails:

* **A different configuration.** A run at ``k=10`` and one at ``k=20`` are
  different experiments; averaging them produces a number describing neither.
* **Repeated seeds.** The same seed in two files is the same episode twice.
  Counting it twice does not add information, it just narrows the confidence
  interval that says how much information there is.

Both are checked and both are fatal, because the failure is invisible in the
output: a pooled CSV looks exactly as trustworthy either way.

    python benchmarks/pool.py --out benchmarks/results/aloha_pooled.csv a.csv b.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

# Columns that describe the experiment rather than its outcome. Equal across
# every pooled file, or the files are not measuring the same thing.
CONFIG_FIELDS = ("backend", "k", "window")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--common-columns",
        action="store_true",
        help="pool files with different columns on the columns they all share "
        "(e.g. older runs without the latency_cv column); config columns must be shared",
    )
    p.add_argument(
        "--latencies-ms",
        type=float,
        nargs="*",
        default=None,
        help="keep only these latencies (to pool the cells a sweep shares with a curve)",
    )
    p.add_argument(
        "--allow-duplicate-seeds",
        action="store_true",
        help="pool anyway, for the case where the repetition is deliberate",
    )
    args = p.parse_args()

    rows: list[dict] = []
    fieldnames: list[str] | None = None
    configs: dict[tuple, list[str]] = defaultdict(list)
    seen: dict[tuple, list[str]] = defaultdict(list)

    for name in args.inputs:
        path = Path(name)
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            columns = list(reader.fieldnames or [])
            if fieldnames is None:
                fieldnames = columns
            elif columns != fieldnames:
                if not args.common_columns:
                    raise SystemExit(f"{path}: different columns from the first file "
                                     "(--common-columns pools on the shared ones)")
                fieldnames = [c for c in fieldnames if c in columns]
            file_rows = list(reader)
            # Rows with a latency spread are a different experiment from
            # constant latency, whatever their mean.
            file_rows = [r for r in file_rows if float(r.get("latency_cv") or 0.0) == 0.0]
            if args.latencies_ms is not None:
                keep = set(args.latencies_ms)
                file_rows = [r for r in file_rows if float(r["latency_ms"]) in keep]
        if not file_rows:
            print(f"  {path.name}: empty, skipped")
            continue
        configs[tuple(file_rows[0].get(f) for f in CONFIG_FIELDS)].append(path.name)
        for row in file_rows:
            seen[(row["strategy"], row["latency_ms"], row["seed"])].append(path.name)
        rows += file_rows
        print(f"  {path.name}: {len(file_rows)} rows")

    missing = [f for f in CONFIG_FIELDS if fieldnames is not None and f not in fieldnames]
    if missing:
        raise SystemExit(f"configuration columns {missing} are not shared by every file")

    if len(configs) > 1:
        print("\nrefusing to pool: these files ran different experiments", file=sys.stderr)
        for config, names in configs.items():
            described = dict(zip(CONFIG_FIELDS, config, strict=True))
            print(f"  {described}  <- {', '.join(names)}", file=sys.stderr)
        return 1

    duplicates = {k: v for k, v in seen.items() if len(v) > 1}
    if duplicates and not args.allow_duplicate_seeds:
        print(f"\nrefusing to pool: {len(duplicates)} (strategy, latency, seed) cells "
              "appear more than once", file=sys.stderr)
        for (strategy, latency, seed), names in list(duplicates.items())[:5]:
            print(f"  {strategy} @ {latency} ms seed {seed}: {', '.join(names)}", file=sys.stderr)
        print("  the same episode counted twice narrows the interval without "
              "adding evidence", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames or [], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[tuple, int] = defaultdict(int)
    for row in rows:
        counts[(row["strategy"], float(row["latency_ms"]))] += 1
    print()
    print(f"wrote {out}: {len(rows)} episodes, {len(counts)} cells")
    sizes = sorted(set(counts.values()))
    if len(sizes) > 1:
        print(f"cells are uneven ({min(sizes)}-{max(sizes)} episodes); "
              "intervals differ between cells and the plot will not say so")
    else:
        print(f"n = {sizes[0]} per cell")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
