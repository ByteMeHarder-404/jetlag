"""Built-in latency traces: measurements shipped with the package.

A trace is the sequence of ``predict`` times ``jetlag measure`` recorded on a
named machine, for a named checkpoint. Load one with
``trace:builtin=<name>`` (see :func:`jetlag.latency.parse_model`) and replay it
like any other trace. Each entry records the hardware and the library versions
it was measured with, because a latency measured on a different GPU is a
different number.

Every entry was measured with ``scripts/record_builtin_trace.py`` on the
machine it names. Nothing here is a guessed latency.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["catalog", "load_builtin", "available", "write_trace"]

_DIR = Path(__file__).resolve().parent / "data" / "traces"


def _read(root: Path) -> list[dict[str, Any]]:
    path = root / "catalog.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    traces = data.get("traces", data if isinstance(data, list) else None)
    if not isinstance(traces, list):
        raise ValueError(f"{path}: expected a list under 'traces'")
    return traces


def catalog(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Trace name -> its catalog entry (hardware, versions, file)."""
    entries = {}
    for item in _read(Path(root) if root is not None else _DIR):
        name = item.get("name")
        if not name:
            raise ValueError(f"a built-in trace entry has no name: {item}")
        entries[str(name)] = item
    return entries


def available(root: Path | None = None) -> list[str]:
    """Names of the traces this install ships."""
    return sorted(catalog(root))


def load_builtin(name: str, root: Path | None = None) -> list[float]:
    """The measured latencies, in milliseconds, for a built-in trace."""
    from .latency import load_trace  # noqa: PLC0415 — latency.parse_model imports this module

    base = Path(root) if root is not None else _DIR
    entries = catalog(base)
    if name not in entries:
        have = ", ".join(entries) or "none"
        raise ValueError(
            f"no built-in trace {name!r}. This install ships: {have}. "
            "Measure one with `jetlag measure` and pass trace:path=<file>, "
            "or add it to the catalog with scripts/record_builtin_trace.py."
        )
    path = base / str(entries[name]["file"])
    if not path.exists():
        raise ValueError(f"built-in trace {name!r} lists {path.name}, which is not in the package")
    return load_trace(path)


def write_trace(
    name: str,
    samples_ms: list[float],
    meta: dict[str, Any],
    root: Path | None = None,
) -> Path:
    """Write ``name.csv`` and add (or replace) its catalog entry.

    ``meta`` is stored in the catalog and, as ``# key: value`` lines, in the
    CSV. It should name the policy, revision, hardware, device and versions.
    """
    from .latency import load_trace  # noqa: PLC0415

    base = Path(root) if root is not None else _DIR
    base.mkdir(parents=True, exist_ok=True)
    filename = f"{name}.csv"
    header = [f"# jetlag builtin trace: {name}"]
    header += [f"# {key}: {value}" for key, value in meta.items()]
    body = ["latency_ms"] + [f"{float(x):.4f}" for x in samples_ms]
    path = base / filename
    path.write_text("\n".join(header + body) + "\n", encoding="utf-8", newline="\n")
    # Round-trip through the reader so a bad sample fails here, not at replay.
    load_trace(path)
    entries = [item for item in _read(base) if item.get("name") != name]
    entry = {"name": name, "file": filename}
    entry.update({key: value for key, value in meta.items() if key not in ("name", "file")})
    entries.append(entry)
    (base / "catalog.json").write_text(
        json.dumps({"traces": entries}, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return path
