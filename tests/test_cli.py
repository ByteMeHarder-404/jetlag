"""The ``jetlag`` command."""

from __future__ import annotations

import json
from pathlib import Path

from jetlag import __version__
from jetlag.cli import main
from jetlag.results import read_manifest

RESULTS = Path(__file__).resolve().parent.parent / "benchmarks" / "results"


def test_help_version_and_unknown(capsys):
    assert main([]) == 0
    assert "jetlag bench run" in capsys.readouterr().out
    assert main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out
    assert main(["frobnicate"]) == 2


def test_bench_list_and_show(capsys):
    assert main(["bench", "list"]) == 0
    out = capsys.readouterr().out
    assert "pusht/v1" in out and "aloha-transfer-cube/v1" in out
    assert main(["bench", "show", "pusht/v1"]) == 0
    out = capsys.readouterr().out
    assert "0.654" in out and "blend_steps 8" in out


def test_report_writes_files(tmp_path, capsys):
    rc = main(["report", str(RESULTS / "pusht"), "--protocol", "pusht/v1",
               "--out", str(tmp_path)])
    assert rc == 0
    data = json.loads((tmp_path / "pusht_v1.json").read_text(encoding="utf-8"))
    assert data["admitted"] is True
    assert data["success"]["open_loop"]["0"] == {"k": 35, "n": 50}
    assert (tmp_path / "pusht_v1.md").read_bytes().count(b"\r\n") == 0


def test_bench_run_with_a_challenger(tmp_path, monkeypatch, capsys):
    (tmp_path / "cli_chal.py").write_text(
        "from jetlag import LatencyAwareBlend\n"
        "def factory(seed, protocol):\n"
        "    return LatencyAwareBlend(k=protocol.k, window=protocol.window // 2)\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "run"
    rc = main(["bench", "run", "mock/v1", "--out", str(out), "--baselines", "open_loop",
               "--latencies-ms", "0", "--seeds", "0-1", "--strategy",
               "half=cli_chal:factory"])
    assert rc == 0
    assert (out / "half_0ms_s0-1.csv").exists()
    assert read_manifest(out / "manifest.json").strategies["half"] == {
        "challenger": "cli_chal:factory"}
    assert "jetlag report" in capsys.readouterr().out


def test_measure_writes_a_trace_that_loads(tmp_path, capsys):
    from jetlag.latency import load_trace, parse_model

    out = tmp_path / "trace.csv"
    assert main(["measure", "--preset", "mock", "--n", "20", "--warmup", "2",
                 "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "20 calls after 2 warm-up" in text and "ar1:mean=" in text
    assert len(load_trace(out)) == 20
    spec = next(line.strip() for line in text.splitlines() if "ar1:mean=" in line)
    parse_model(spec)  # the printed fit is a valid spec
