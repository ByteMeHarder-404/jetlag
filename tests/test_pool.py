"""The pooling guard is the only thing standing between two runs and a wrong n.

Worth tests of its own: every failure it catches produces a pooled CSV that
looks perfectly normal, so nothing downstream will notice.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "benchmarks" / "pool.py"

FIELDS = ["backend", "strategy", "k", "window", "latency_ms", "seed", "success"]


def write(path: Path, seeds, k="20", strategy="open_loop") -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for seed in seeds:
            writer.writerow({
                "backend": "aloha", "strategy": strategy, "k": k, "window": "20",
                "latency_ms": "0.0", "seed": str(seed), "success": "1",
            })
    return path


def run(out: Path, *inputs: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(POOL), "--out", str(out), *[str(p) for p in inputs]],
        capture_output=True, text=True,
    )


def test_pools_disjoint_seeds(tmp_path):
    a = write(tmp_path / "a.csv", range(0, 20))
    b = write(tmp_path / "b.csv", range(100, 150))
    out = tmp_path / "pooled.csv"
    result = run(out, a, b)
    assert result.returncode == 0, result.stderr
    with out.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 70
    assert len({row["seed"] for row in rows}) == 70
    assert "n = 70 per cell" in result.stdout


def test_refuses_repeated_seeds(tmp_path):
    a = write(tmp_path / "a.csv", range(0, 20))
    b = write(tmp_path / "b.csv", range(10, 30))  # 10..19 overlap
    out = tmp_path / "pooled.csv"
    result = run(out, a, b)
    assert result.returncode == 1
    assert "appear more than once" in result.stderr
    assert not out.exists(), "a refused pool must not leave a file behind"


def test_refuses_different_configuration(tmp_path):
    a = write(tmp_path / "a.csv", range(0, 20), k="20")
    b = write(tmp_path / "b.csv", range(100, 120), k="10")
    result = run(tmp_path / "pooled.csv", a, b)
    assert result.returncode == 1
    assert "different experiments" in result.stderr


def test_common_columns_pools_old_and_new_and_drops_jitter(tmp_path):
    """A newer run adds latency_cv; pooling on shared columns works, the
    jittered rows are excluded (a different experiment), and config is still
    checked."""
    old = write(tmp_path / "old.csv", range(0, 20))
    new = tmp_path / "new.csv"
    with new.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS + ["latency_cv"])
        w.writeheader()
        for seed in range(200, 250):
            w.writerow({"backend": "aloha", "strategy": "open_loop", "k": "20", "window": "20",
                        "latency_ms": "0.0", "seed": str(seed), "success": "1",
                        "latency_cv": "0.0"})
        for seed in range(300, 310):  # jittered: must not be pooled with constant latency
            w.writerow({"backend": "aloha", "strategy": "open_loop", "k": "20", "window": "20",
                        "latency_ms": "0.0", "seed": str(seed), "success": "0",
                        "latency_cv": "1.0"})
    out = tmp_path / "pooled.csv"
    refused = run(out, old, new)
    assert refused.returncode != 0 and "different columns" in (refused.stdout + refused.stderr)
    result = subprocess.run(
        [sys.executable, str(POOL), "--common-columns", "--out", str(out), str(old), str(new)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    with out.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 70
    assert all(int(r["seed"]) < 300 for r in rows)
