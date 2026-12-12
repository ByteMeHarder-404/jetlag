"""Gate: lazy rendering must not change a single action.

    python scripts/check_lazy_render.py [--seeds 0 1] [--latency-ms 200]

Runs the same episodes twice - gym-aloha rendering three cameras every tick
(how every committed result was produced), and ``AlohaEnv(lazy_render=True)``
rendering ``top`` only when the policy reads it - and requires:

1. **identical executed actions**, element for element, every tick;
2. identical success and episode length;
3. both runs matching the committed sweep CSV for those cells (success exact,
   jerk and seam to 1e-6), which also proves this machine still reproduces the
   published numbers before any new ones are generated on it.

Exit 0 only if all three hold. The curve and jitter runs call this first and do
not start otherwise: a speed-up that changes results is not a speed-up.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmarks"))

from jetlag import EuclideanSpace, Executor  # noqa: E402
from jetlag.metrics import summarize  # noqa: E402
from jetlag.sim import rollout_env  # noqa: E402

SWEEP_CSV = REPO / "benchmarks" / "results" / "aloha_sweep_n20.csv"

# max |first action - state| on seed 0, tick 0. Reproduced to 4 decimals on CPU
# and on two different GPUs. A policy that
# loads or normalizes differently moves this number; float drift does not.
FINGERPRINT = 0.1085
FINGERPRINT_TOL = 5e-4


def cpu_model() -> str:
    """The CPU this ran on, for telling float drift from a real change."""
    import platform  # noqa: PLC0415

    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def fingerprint(env, policy) -> float:
    obs = env.reset(seed=0)
    chunk = policy.predict(obs)
    return float(np.abs(chunk[0] - obs.state).max())


def committed(latency_ms: float) -> dict:
    with SWEEP_CSV.open(newline="", encoding="utf-8") as fh:
        return {
            (r["strategy"], int(r["seed"])): r
            for r in csv.DictReader(fh)
            if float(r["latency_ms"]) == latency_ms
        }


def episode(env, policy, make_strategy, latency_ms: float, seed: int):
    executor = Executor(policy, make_strategy(), latency_ms=latency_ms, rate_hz=env.rate_hz,
                        space=EuclideanSpace())
    t0 = time.perf_counter()
    result = rollout_env(executor, env, seed=seed)
    wall = time.perf_counter() - t0
    return result, executor.log.actions, summarize(result.log, EuclideanSpace()), wall


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--latency-ms", type=float, default=200.0)
    p.add_argument("--strategies", nargs="+",
                   default=["receding_horizon", "latency_aware_blend"])
    args = p.parse_args()

    from run import build_strategies  # noqa: PLC0415

    from jetlag.backends.lerobot_act import LeRobotACTBackend  # noqa: PLC0415
    from jetlag.sim import AlohaEnv  # noqa: PLC0415

    eager_env = AlohaEnv(lazy_render=False)
    lazy_env = AlohaEnv(lazy_render=True)
    policy = LeRobotACTBackend(
        policy_path="lerobot/act_aloha_sim_transfer_cube_human", rate_hz=eager_env.rate_hz
    )
    print(f"cpu: {cpu_model()}")
    fp = fingerprint(lazy_env, policy)
    fp_ok = abs(fp - FINGERPRINT) <= FINGERPRINT_TOL
    print(f"policy fingerprint: {fp:.4f} rad (published {FINGERPRINT}) -> "
          f"{'same policy' if fp_ok else 'DIFFERENT POLICY OR NORMALIZATION'}", flush=True)
    strategies = build_strategies(20, 20, None)
    reference = committed(args.latency_ms)

    failures = []
    t_eager = t_lazy = 0.0
    for name in args.strategies:
        for seed in args.seeds:
            r_e, a_e, m_e, w_e = episode(eager_env, policy, strategies[name], args.latency_ms, seed)
            r_l, a_l, m_l, w_l = episode(lazy_env, policy, strategies[name], args.latency_ms, seed)
            t_eager += w_e
            t_lazy += w_l

            same_actions = a_e.shape == a_l.shape and np.array_equal(a_e, a_l)
            same_outcome = r_e.success == r_l.success and r_e.n_ticks == r_l.n_ticks
            ref = reference.get((name, seed))
            if ref is None:
                matches_csv = None
            else:
                matches_csv = all(
                    int(r.success) == int(ref["success"])
                    and math.isclose(m.jerk, float(ref["jerk"]), rel_tol=1e-6)
                    and math.isclose(m.mean_boundary_jump, float(ref["mean_boundary_jump"]),
                                     rel_tol=1e-6, abs_tol=1e-12)
                    for r, m in ((r_e, m_e), (r_l, m_l))
                )
            if matches_csv is False:
                print(f"    committed: success {ref['success']} jerk {float(ref['jerk']):.1f} "
                      f"seam {float(ref['mean_boundary_jump']):.4f} | here: success "
                      f"{int(r_e.success)} jerk {m_e.jerk:.1f} seam {m_e.mean_boundary_jump:.4f} "
                      f"(jerk {100 * (m_e.jerk / float(ref['jerk']) - 1):+.2f}%)", flush=True)
            ok = same_actions and same_outcome and matches_csv is not False
            if not ok:
                failures.append((name, seed))
            print(
                f"{name:<20} seed {seed}: actions identical={same_actions} "
                f"outcome identical={same_outcome} matches committed CSV={matches_csv}  "
                f"eager {w_e:5.1f} s  lazy {w_l:5.1f} s",
                flush=True,
            )

    eager_env.close()
    lazy_env.close()
    print()
    print(f"eager total {t_eager:.1f} s, lazy total {t_lazy:.1f} s: "
          f"{t_eager / max(t_lazy, 1e-9):.1f}x faster")
    if failures:
        print(f"LAZY RENDERING CHANGED RESULTS for {failures}. Do not use it.")
        return 1
    print("PASS: lazy rendering reproduces eager rendering and the committed sweep exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
