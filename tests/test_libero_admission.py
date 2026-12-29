"""The LIBERO admission rule (scripts/analyze_libero_admission.py), on fake outputs."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_libero_admission.py"
spec = importlib.util.spec_from_file_location("analyze_libero_admission", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)


def write_jetlag(results: Path, failures: set[int]) -> None:
    results.mkdir(parents=True, exist_ok=True)
    for start in range(300, 400, 10):
        with open(results / f"validation_s{start}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["strategy", "latency_ms", "seed", "success"])
            w.writeheader()
            for seed in range(start, start + 10):
                w.writerow({"strategy": "receding_horizon", "latency_ms": "0.0", "seed": seed,
                            "success": int(seed not in failures)})


def write_reference(results: Path, successes: int, n: int = 100) -> None:
    ref = results / "libero_reference"
    ref.mkdir(parents=True)
    episodes = [{"episode_ix": i, "success": i < successes} for i in range(n)]
    (ref / "eval_info.json").write_text(json.dumps({"per_episode": episodes}), encoding="utf-8")


def test_fisher_matches_known_values():
    assert abs(mod.fisher_two_sided(99, 100, 90, 100) - 0.009658) < 1e-5
    assert abs(mod.fisher_two_sided(3, 10, 7, 10) - 0.178895) < 1e-5


def test_close_rates_are_admitted(tmp_path, capsys):
    write_jetlag(tmp_path, failures={305, 350})
    write_reference(tmp_path, successes=97)
    assert mod.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "ADMITTED" in out and "LIBERO_REFERENCE = 0.97" in out


def test_far_rates_are_not_admitted(tmp_path, capsys):
    write_jetlag(tmp_path, failures=set())
    write_reference(tmp_path, successes=85)
    assert mod.main([str(tmp_path)]) == 1
    assert "NOT ADMITTED" in capsys.readouterr().out


def test_no_reference_means_no_admission(tmp_path, capsys):
    write_jetlag(tmp_path, failures=set())
    assert mod.main([str(tmp_path)]) == 1
    assert "no reference" in capsys.readouterr().out


def test_reference_read_from_summary_counts(tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "x.json").write_text(json.dumps({"overall": {"pc_success": 96.0, "n_episodes": 100}}))
    assert mod.reference_counts(ref)[:2] == (96, 100)
