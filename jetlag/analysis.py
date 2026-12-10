"""Statistics for latency-tolerance curves: small, dependency-free, tested.

Shared by :mod:`jetlag.tune` and ``benchmarks/latency_tolerance.py`` so
there is one implementation of each number the project reports.

* :func:`wilson` - a binomial interval that behaves at small n and near 0 or 1.
* :func:`isotonic_decreasing` - the best-fitting curve that never rises, so one
  lucky cell cannot define a tolerance.
* :func:`l_max` / :func:`conservative_l_max` - how much latency a strategy
  tolerates at a success threshold.
* :func:`bootstrap_l_max` - an interval for that, by resampling episodes.
* :func:`tolerance` - all of the above for one strategy's success-by-latency
  cells, with a joint bootstrap for the absolute and relative thresholds.
* :func:`mcnemar_exact` / :func:`holm` - paired comparisons and multiple-testing
  correction.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "BELOW",
    "wilson",
    "isotonic_decreasing",
    "l_max",
    "conservative_l_max",
    "bootstrap_l_max",
    "mcnemar_exact",
    "holm",
    "format_interval",
    "tolerance",
]

BELOW = "below tau at 0 ms"
"""L_max when the strategy misses the threshold even with no latency."""


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def isotonic_decreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares fit that never increases (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [weighted mean, weight, count]
    for yi, wi in zip(y, w, strict=True):
        blocks.append([float(yi), float(wi), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            wt = w1 + w2
            blocks.append([(m1 * w1 + m2 * w2) / wt if wt else 0.0, wt, c1 + c2])
    out: list[float] = []
    for mean, _, count in blocks:
        out += [mean] * int(count)
    return np.asarray(out)


def l_max(latencies: np.ndarray, fit: np.ndarray, tau: float):
    """Largest grid latency with fit >= tau; BELOW if none. Fit is non-increasing."""
    ok = np.flatnonzero(fit >= tau - 1e-12)
    if ok.size == 0 or ok[0] != 0:
        return BELOW
    return float(latencies[ok[-1]])


def conservative_l_max(latencies, k, n, tau):
    best = BELOW
    for lat, ki, ni in zip(latencies, k, n, strict=True):
        if wilson(int(ki), int(ni))[0] >= tau:
            best = float(lat)
        else:
            break
    return best


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(0, min(b, c) + 1)) / 2**m
    return min(1.0, 2 * tail)


def holm(pvalues: list[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bootstrap_l_max(
    latencies,
    k,
    n,
    tau: float | None = None,
    tau_rel: float | None = None,
    reps: int = 2000,
    rng: np.random.Generator | None = None,
) -> list:
    """L_max over ``reps`` resamples of the episodes in each cell.

    Give exactly one of ``tau`` (absolute) or ``tau_rel`` (a fraction of the
    resampled success at the first latency, which must be 0 ms).
    """
    if (tau is None) == (tau_rel is None):
        raise ValueError("give exactly one of tau and tau_rel")
    rng = rng or np.random.default_rng(0)
    lats = np.asarray(latencies, dtype=float)
    n = np.asarray(n)
    p = np.asarray(k) / n
    out = []
    for _ in range(reps):
        pb = rng.binomial(n, p) / n
        fb = isotonic_decreasing(pb, n)
        out.append(l_max(lats, fb, tau if tau is not None else tau_rel * pb[0]))
    return out


def format_interval(samples: list) -> str:
    """95% percentile interval over bootstrap L_max values on the latency grid."""
    numeric = sorted(-1.0 if s == BELOW else s for s in samples)
    lo = numeric[int(0.025 * (len(numeric) - 1))]
    hi = numeric[int(math.ceil(0.975 * (len(numeric) - 1)))]
    show = lambda v: "below" if v < 0 else f"{v:g}"  # noqa: E731
    return f"[{show(lo)}, {show(hi)}]"


def tolerance(
    cells: dict,
    tau: float = 0.80,
    tau_rel: float = 0.90,
    reps: int = 2000,
    rng: np.random.Generator | None = None,
) -> dict:
    """Latency tolerance of one strategy from ``{latency_ms: {seed: success}}``.

    Returns observed success per latency (``lats``, ``k``, ``n``, ``p``), the
    isotonic ``fit``, and L_max at the absolute threshold (``abs``) and at
    ``tau_rel`` x the strategy's own 0 ms success (``rel``), each with a 95%
    bootstrap interval (``abs_ci``, ``rel_ci``) and the conservative Wilson
    version (``abs_cons``, ``rel_cons``). The bootstrap resamples every cell's
    episodes once per replicate and evaluates both thresholds on that draw.
    ``rel`` is NaN-thresholded (always BELOW) if the grid does not start at 0 ms.
    """
    rng = rng or np.random.default_rng(0)
    lats = np.asarray(sorted(cells), dtype=float)
    n = np.asarray([len(cells[lat]) for lat in lats], dtype=int)
    k = np.asarray([sum(cells[lat].values()) for lat in lats], dtype=int)
    p = k / n
    fit = isotonic_decreasing(p, n)
    rel_tau = tau_rel * p[0] if len(lats) and lats[0] == 0 else math.nan

    boot_abs, boot_rel = [], []
    for _ in range(reps):
        pb = rng.binomial(n, p) / n
        fb = isotonic_decreasing(pb, n)
        boot_abs.append(l_max(lats, fb, tau))
        boot_rel.append(l_max(lats, fb, tau_rel * pb[0]))

    return {
        "lats": lats, "n": n, "k": k, "p": p, "fit": fit, "tau": tau, "tau_rel": rel_tau,
        "abs": l_max(lats, fit, tau), "abs_ci": format_interval(boot_abs),
        "abs_cons": conservative_l_max(lats, k, n, tau),
        "rel": l_max(lats, fit, rel_tau), "rel_ci": format_interval(boot_rel),
        "rel_cons": conservative_l_max(lats, k, n, rel_tau),
    }
