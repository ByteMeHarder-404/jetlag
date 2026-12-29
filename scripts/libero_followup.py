"""LIBERO D2 follow-up: why one initial state rendered two different images.

Usage: python scripts/libero_followup.py OUT_DIR

Needs LeRobot with the LIBERO extra; no GPU. Writes OUT_DIR/followup.json,
OUT_DIR/images.npz and OUT_DIR/panels/task*.png, and prints a verdict line,
``FOLLOWUP GO`` or ``FOLLOWUP NO-GO``. Fixed before it ran:

All 10 LIBERO-Spatial tasks at initial state 3, a fresh env per arm.

- A: resets with seeds 1000-1003 (states 0-3), the D2 reference.
- B: A again, in another fresh env.
- C: build, point at state 3, one reset with seed 1003.
- D: build, point at state 3, one reset with seed 3.
- E: jetlag's call sequence, on LeRobot's env directly: reset with seed 3 to
  build (only if nothing can be pointed at yet), point at 3, reset with seed 3.
- J: jetlag's ``LiberoEnv``, a fresh instance, ``reset(seed=30 + task)``.

A pair matches by the D2 rule (state, both images, text, initial state used).
G1: E matches J. G2: A matches B, A matches C, D matches E. G3: C and D differ
in at least one body pose. GO only if all three hold on all 10 tasks.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

# Run as a script from anywhere: jetlag is the repo this file sits in, and the
# D2 reference config lives next to this file.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

N_TASKS = 10
TRIAL = 3
SEED_REF = 1000 + TRIAL  # lerobot-eval --seed 1000; episode i resets with 1000 + i
SEED_JET = TRIAL  # jetlag passes the trial as the reset seed
TOL_POSE = 1e-6

PLANS: dict[str, list[tuple]] = {
    "A": [("reset", 1000), ("reset", 1001), ("reset", 1002), ("reset", SEED_REF)],
    "B": [("reset", 1000), ("reset", 1001), ("reset", 1002), ("reset", SEED_REF)],
    "C": [("build",), ("point", TRIAL), ("reset", SEED_REF)],
    "D": [("build",), ("point", TRIAL), ("reset", SEED_JET)],
    "E": [("build_like_jetlag", SEED_JET), ("point", TRIAL), ("reset", SEED_JET)],
}
PAIRS = {
    "E_vs_J": ("E", "J"),  # G1
    "A_vs_B": ("A", "B"),  # G2, determinism
    "A_vs_C": ("A", "C"),  # G2, history at seed 1003
    "D_vs_E": ("D", "E"),  # G2, history at seed 3
    "C_vs_D": ("C", "D"),  # G3, the seed alone
    "A_vs_J": ("A", "J"),  # D2 repeated (reported only)
}


def holders(env: Any) -> list[Any]:
    from jetlag.sim.libero import _init_state_holders  # noqa: PLC0415

    return _init_state_holders(env)


def point_at(env: Any, state: int) -> None:
    found = holders(env)
    if not found:
        raise RuntimeError("nothing under the env carries init_state_id")
    for obj in found:
        obj.init_state_id = int(state)


def used_state(found: list[Any]) -> int | None:
    if not found:
        return None
    obj = found[0]
    return int(obj.init_state_id) - int(getattr(obj, "_reset_stride", 1))


def domain_env(inner: Any) -> Any:
    """LeRobot's LiberoEnv -> LIBERO's OffScreenRenderEnv -> the env holding ``sim``."""
    obj = inner
    for _ in range(5):
        sim = getattr(obj, "sim", None)
        if sim is not None and hasattr(sim, "model"):
            return obj
        nxt = getattr(obj, "_env", None)
        if nxt is None:
            nxt = getattr(obj, "env", None)
        if nxt is None or nxt is obj:
            break
        obj = nxt
    raise RuntimeError(f"no MuJoCo sim under {type(inner).__name__}")


def body_names(model: Any) -> list[str]:
    names = getattr(model, "body_names", None)
    if names is not None and len(names) == int(model.nbody):
        return [str(n) for n in names]
    try:
        return [str(model.body_id2name(i)) for i in range(int(model.nbody))]
    except Exception:  # noqa: BLE001
        return [str(i) for i in range(int(model.nbody))]


def snapshot(obs: Any, found: list[Any]) -> dict[str, Any]:
    """Everything one arm ends on: observation, initial state, scene layout."""
    dom = domain_env(found[0])
    model, data = dom.sim.model, dom.sim.data
    fixtures = {}
    for name, fixture in dict(getattr(dom, "fixtures_dict", {}) or {}).items():
        body = model.body_name2id(fixture.root_body)
        fixtures[str(name)] = {"pos": [float(v) for v in model.body_pos[body]],
                               "quat": [float(v) for v in model.body_quat[body]]}
    return {
        "used": used_state(found),
        "text": obs.instruction,
        "state": np.asarray(obs.state, dtype=float).copy(),
        "images": {k: np.asarray(v).copy() for k, v in obs.extra["images"].items()},
        "qpos": np.array(data.qpos, dtype=float),
        "body_pos": np.array(model.body_pos, dtype=float),
        "body_quat": np.array(model.body_quat, dtype=float),
        "body_names": body_names(model),
        "fixtures": fixtures,
    }


def run_reference_arm(make: Any, task: int, plan: list[tuple]) -> dict[str, Any]:
    from jetlag.sim.libero import libero_observation  # noqa: PLC0415

    env = make(task)
    try:
        raw, resets = None, []
        for step in plan:
            if step[0] == "build":
                env._build()
            elif step[0] == "point":
                point_at(env, step[1])
            elif step[0] == "reset":
                raw, _ = env.reset(seed=[step[1]])
                resets.append(step[1])
            elif step[0] == "build_like_jetlag":
                if not holders(env):
                    raw, _ = env.reset(seed=[step[1]])
                    resets.append(step[1])
            else:
                raise ValueError(f"unknown step {step}")
        if raw is None:
            raise RuntimeError("the plan never reset the env")
        text = list(env.call("task_description"))[0]
        snap = snapshot(libero_observation(raw, 0, text), holders(env))
        snap["reset_seeds"] = resets
        return snap
    finally:
        env.close()


def run_jetlag_arm(suite: str, task: int) -> dict[str, Any]:
    from jetlag.sim.libero import LiberoEnv  # noqa: PLC0415

    jet = LiberoEnv(suite)
    try:
        obs = jet.reset(seed=TRIAL * N_TASKS + task)
        snap = snapshot(obs, holders(jet._env.env))
        snap["last_init_state"] = jet.last_init_state
        return snap
    finally:
        jet.close()


def max_abs(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.shape != b.shape:
        return None
    return float(np.abs(a - b).max()) if a.size else 0.0


def compare(x: dict[str, Any], y: dict[str, Any], tol_state: float,
            tol_image_mean: float) -> dict[str, Any]:
    row: dict[str, Any] = {"used": [x["used"], y["used"]],
                           "text_equal": x["text"] == y["text"],
                           "state_max_abs_diff": max_abs(x["state"], y["state"])}
    images: dict[str, Any] = {}
    for key in sorted(set(x["images"]) | set(y["images"])):
        a, b = x["images"].get(key), y["images"].get(key)
        if a is None or b is None or a.shape != b.shape:
            images[key] = None
            continue
        d = np.abs(a.astype(int) - b.astype(int))
        mask = d.max(axis=-1) > 0 if d.ndim == 3 else d > 0
        entry: dict[str, Any] = {"mean": float(d.mean()), "max": int(d.max()),
                                 "frac_pixels": float(mask.mean())}
        if mask.any():
            r, c = np.nonzero(mask)
            entry["bbox_rows_cols"] = [int(r.min()), int(c.min()), int(r.max()), int(c.max())]
        images[key] = entry
    row["images"] = images
    row["qpos_max_abs_diff"] = max_abs(x["qpos"], y["qpos"])
    if x["body_names"] == y["body_names"] and x["body_pos"].shape == y["body_pos"].shape:
        d = np.maximum(np.abs(x["body_pos"] - y["body_pos"]).max(axis=1),
                       np.abs(x["body_quat"] - y["body_quat"]).max(axis=1))
        row["body_pose_max_abs_diff"] = float(d.max()) if d.size else 0.0
        row["bodies_differ"] = [x["body_names"][i] for i in np.flatnonzero(d > TOL_POSE)][:20]
    else:
        row["body_pose_max_abs_diff"] = None
        row["bodies_differ"] = None
    fixtures = {}
    for name in sorted(set(x["fixtures"]) & set(y["fixtures"])):
        fx, fy = x["fixtures"][name], y["fixtures"][name]
        pos = zip(fx["pos"], fy["pos"], strict=True)
        quat = zip(fx["quat"], fy["quat"], strict=True)
        fixtures[name] = {
            "pos_diff_cm": [round(100 * (a - b), 3) for a, b in pos],
            "quat_max_abs_diff": max(abs(a - b) for a, b in quat),
        }
    row["fixtures"] = fixtures
    state_diff = row["state_max_abs_diff"]
    row["match"] = bool(
        state_diff is not None and state_diff <= tol_state
        and images and all(v is not None and v["mean"] <= tol_image_mean for v in images.values())
        and row["text_equal"] and x["used"] == y["used"] == TRIAL
    )
    return row


def save_panels(out: Path, task: int, snaps: dict[str, dict]) -> None:
    """Agent-view camera: A | J | 4x|A-J| on top, C | D | 4x|C-D| below."""
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        return
    key = "observation.images.image"
    rows = []
    for left, right in (("A", "J"), ("C", "D")):
        if left not in snaps or right not in snaps:
            continue
        a, b = snaps[left]["images"].get(key), snaps[right]["images"].get(key)
        if a is None or b is None or a.shape != b.shape:
            continue
        diff = np.clip(4 * np.abs(a.astype(int) - b.astype(int)), 0, 255).astype(np.uint8)
        rows.append(np.concatenate([a, b, diff], axis=1))
    if rows and all(r.shape == rows[0].shape for r in rows):
        (out / "panels").mkdir(exist_ok=True)
        Image.fromarray(np.concatenate(rows, axis=0)).save(out / "panels" / f"task{task}.png")


def arm_summary(snap: dict[str, Any]) -> dict[str, Any]:
    keep = ("used", "text", "reset_seeds", "last_init_state", "fixtures")
    out = {k: snap[k] for k in keep if k in snap}
    out["state"] = [round(float(v), 6) for v in snap["state"]]
    return out


def verdict(comparisons: dict[int, dict[str, Any]]) -> dict[str, bool]:
    def every(pair: str, test) -> bool:
        return len(comparisons) == N_TASKS and all(
            pair in comparisons[t] and test(comparisons[t][pair]) for t in range(N_TASKS))

    def matches(row: dict) -> bool:
        return bool(row.get("match"))

    def moved(row: dict) -> bool:
        d = row.get("body_pose_max_abs_diff")
        return d is not None and d > TOL_POSE

    g1 = every("E_vs_J", matches)
    g2 = all(every(p, matches) for p in ("A_vs_B", "A_vs_C", "D_vs_E"))
    g3 = every("C_vs_D", moved)
    return {"G1_jetlag_adds_nothing": g1, "G2_depends_only_on_seed_and_state": g2,
            "G3_seed_moves_the_scene": g3, "go": g1 and g2 and g3}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "followup")
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"plan": "D2 follow-up, fixed 2026-12-28", "trial": TRIAL,
                              "seed_reference": SEED_REF, "seed_jetlag": SEED_JET,
                              "arms": {}, "comparisons": {}, "errors": {}}
    comparisons: dict[int, dict[str, Any]] = {}
    images: dict[str, np.ndarray] = {}

    def write() -> None:
        (out / "followup.json").write_text(json.dumps(report, indent=2, default=str),
                                           encoding="utf-8")

    try:
        import lerobot  # noqa: PLC0415
        from lerobot.envs.factory import make_task_env  # noqa: PLC0415
        from libero_parity import (  # noqa: PLC0415
            SUITE,
            TOL_IMAGE_MEAN,
            TOL_STATE,
            reference_env_config,
        )

        report["lerobot"] = getattr(lerobot, "__version__", "?")
        report["suite"] = SUITE
        report["tolerances"] = {"state": TOL_STATE, "image_mean": TOL_IMAGE_MEAN, "pose": TOL_POSE}
        cfg = reference_env_config()

        def make(task: int) -> Any:
            return make_task_env(cfg, task_group=SUITE, task_id=task, n_envs=1)

        for task in range(N_TASKS):
            started = time.time()
            snaps: dict[str, dict[str, Any]] = {}
            for arm in (*PLANS, "J"):
                try:
                    if arm == "J":
                        snaps[arm] = run_jetlag_arm(SUITE, task)
                    else:
                        snaps[arm] = run_reference_arm(make, task, PLANS[arm])
                except Exception as exc:  # noqa: BLE001
                    report["errors"][f"task{task}_{arm}"] = {
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()}
            report["arms"][str(task)] = {arm: arm_summary(s) for arm, s in snaps.items()}
            rows = {name: compare(snaps[a], snaps[b], TOL_STATE, TOL_IMAGE_MEAN)
                    for name, (a, b) in PAIRS.items() if a in snaps and b in snaps}
            comparisons[task] = rows
            report["comparisons"][str(task)] = rows
            for arm, snap in snaps.items():
                for key, img in snap["images"].items():
                    images[f"task{task}_{arm}_{key.rsplit('.', 1)[-1]}"] = img
            save_panels(out, task, snaps)
            summary = " ".join(f"{name}={'match' if row['match'] else 'differ'}"
                               for name, row in rows.items())
            print(f"task {task} ({time.time() - started:.0f}s): {summary}", flush=True)
            write()
    except Exception as exc:  # noqa: BLE001
        report["fatal"] = {"error": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()}
        print(f"fatal: {report['fatal']['error']}", flush=True)

    report["verdict"] = verdict(comparisons)
    write()
    if images:
        np.savez_compressed(out / "images.npz", **images)
    for name, ok in report["verdict"].items():
        print(f"{name}: {ok}")
    go = report["verdict"]["go"]
    print("FOLLOWUP GO" if go else "FOLLOWUP NO-GO")
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
