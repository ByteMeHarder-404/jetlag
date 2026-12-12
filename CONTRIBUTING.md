# Contributing to jetlag

Thanks for helping. jetlag is meant to be the common yardstick for running action-chunking
policies under latency, so the most useful contributions are the ones that let more people
measure more things the same way: new execution methods, new policies and simulators, bug
reports with a reproducing script, and results.

## Getting set up

```bash
git clone https://github.com/ByteMeHarder-404/jetlag && cd jetlag
pip install -e ".[dev,plot]"        # add sim for the MuJoCo gripper benchmark
python -m pytest                    # offline, a minute on a laptop
ruff check .
mypy
```

The core library depends only on NumPy, and the test suite needs no network and no GPU. Keep it
that way: anything that needs a simulator, a checkpoint or the internet gets a mock in the tests,
and its real-world check lives in `scripts/` or `kaggle/`.

## Ways to contribute

**Report a bug.** Open an issue with the smallest script that shows it, what you expected, and
the output of `jetlag --version` and `python -c "import numpy; print(numpy.__version__)"`.

**Add an execution method.** Write it as a `jetlag.Strategy` ([docs/api.md, writing a
strategy](docs/api.md#writing-a-strategy)). If it spends compute of its own on each request,
declare `overhead_ms`. Then:

1. Unit tests in `tests/`, including the timing convention: `actions[i]` is meant for tick
   `t_obs + i`, and a chunk that arrives late must not replay stale actions.
2. Run it on `mock/v1` with `jetlag bench run mock/v1 --out results/mine --baselines
   --strategy mine=my_module:factory`, then `jetlag report`.
3. If it reimplements a published method, show it reproduces the reference implementation's
   output (fixed inputs and seeds) before any benchmark numbers are added.

**Add a policy or a simulator.** A policy is a `jetlag.Backend` (one method, `predict`). A
simulator is a `jetlag.sim.ChunkEnv` (`reset`, `step`, `success`). Pin checkpoint revisions, and
include a validation run that reproduces the checkpoint's published success rate: a policy that
is driven wrongly gives plausible but meaningless comparisons.

**Contribute results.** Benchmark results come from the versioned protocols (`jetlag bench
list`). Include the run directory (CSV files and `manifest.json`) so others can rerun the report.
Published protocols never change; a correction becomes a new protocol version.

**Contribute a latency trace.** `jetlag measure --preset NAME --out trace.csv` on your hardware.
Say what the hardware, policy and software versions were; traces from real systems make the
simulation honest.

## Pull requests

- One change per pull request, with tests. `python -m pytest`, `ruff check .` and `mypy` pass.
- Public API changes are listed in `CHANGELOG.md` under Unreleased. Renaming or removing a public
  name keeps the old one working with a `DeprecationWarning` for at least one minor version
  ([stability policy](docs/api.md#stability)).
- New statistical comparisons are specified before the data exist: say in the pull request which
  test, which comparisons and which seeds, then run.
- Line endings LF, line length 100.

## Code of conduct

Be kind and specific. Critique code and claims, not people.
