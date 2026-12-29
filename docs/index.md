# jetlag

Choose and tune how to run an action-chunking robot policy under inference latency.

Give jetlag a policy, a simulator and a latency — a number, a distribution, or a trace recorded
on your hardware — and it reports which execution strategy holds up, how much latency each one
tolerates, and how confident that answer is.

- [API guide](api.md) — strategies, latency, environments, the command line.
- [API reference](reference.md) — generated from the docstrings.
- [Benchmarks](benchmarks.md) — results on ACT / ALOHA, Diffusion Policy / Push-T and SmolVLA / LIBERO.
- [Protocols](bench.md) — the fixed experiments.

Install with `pip install jetlag`. The repository, the examples and the changelog are at
[github.com/ByteMeHarder-404/jetlag](https://github.com/ByteMeHarder-404/jetlag).
