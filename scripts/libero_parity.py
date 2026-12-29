"""LIBERO action check: does jetlag drive SmolVLA the way lerobot-eval does?

Usage: python scripts/libero_parity.py OUT_DIR

Needs a GPU, LeRobot with the LIBERO extra, and the Hub checkpoint. Writes
OUT_DIR/parity.json and prints a verdict line, ``PARITY GO`` or
``PARITY NO-GO``. Four checks, fixed before any of this ran:

- D1 initial states. (a) the trial selection jetlag used until this check,
  reproduced verbatim, on a fresh env per seed as ``benchmarks/run.py`` makes
  them; (b) the fixed ``LiberoEnv``, one instance, seeds 100-119 then 300-319.
  (b) passes if every episode used the initial state its seed names.
- D2 observation parity, all 10 tasks at trial 3: LeRobot's env reset to
  initial state 3, against jetlag's ``LiberoEnv.reset(seed=30 + task)``.
- D3 preprocessing parity: the D2 reference observation through lerobot-eval's
  steps and through jetlag's ``LeRobotBackend.encode``.
- D4 action parity: the same noise through the policy as jetlag loads it and
  as lerobot-eval loads it, on both batches.

GO only if D1b, D2, D3 and D4 all pass.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

# Run as a script from anywhere: jetlag is the repo this file sits in.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SUITE = "libero_spatial"
CHECKPOINT = "lerobot/smolvla_libero"
REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
RENAME = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
REFERENCE_SEED = 1000  # lerobot-eval --seed; episode i resets with seed + i
D1_OLD_SEEDS = list(range(100, 120))
D1_NEW_SEEDS = list(range(100, 120)) + list(range(300, 320))
D2_TRIAL = 3
TOL_STATE = 1e-5
TOL_IMAGE_MEAN = 0.5  # grey levels, uint8
TOL_BATCH = 1e-6
TOL_ACTION = 1e-4


def old_set_trial(env: Any, trial: int) -> None:
    """jetlag's ``_set_trial`` as of 27449c2, verbatim."""
    seen: set[int] = set()
    stack = [env]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen or isinstance(obj, str | bytes | int | float):
            continue
        seen.add(id(obj))
        if hasattr(obj, "init_state_id"):
            obj.init_state_id = int(trial)
        for attr in ("unwrapped", "env"):
            child = getattr(obj, attr, None)
            if child is not None and child is not obj:
                stack.append(child)
        envs = getattr(obj, "envs", None)
        if isinstance(envs, list | tuple):
            stack.extend(envs)


def used_state(env: Any) -> int | None:
    """The initial state the last reset used, read from LeRobot's counter."""
    from jetlag.sim.libero import _init_state_holders  # noqa: PLC0415

    holders = _init_state_holders(env)
    if not holders:
        return None
    obj = holders[0]
    return int(obj.init_state_id) - int(getattr(obj, "_reset_stride", 1))


def stage(report: dict, name: str):
    """Run one check; a crash is recorded as a failed check, not a lost run."""

    def wrap(fn):
        started = time.time()
        try:
            report[name] = fn()
        except Exception as exc:  # noqa: BLE001
            report[name] = {"pass": False, "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc()}
        report[name]["seconds"] = round(time.time() - started, 1)
        print(f"{name}: pass={report[name].get('pass')} "
              f"{report[name].get('error', '')}", flush=True)
        return fn

    return wrap


def reference_env_config():
    from lerobot.envs.configs import LiberoEnvConfig  # noqa: PLC0415

    # The 2026-12-27 lerobot-eval flags; the rest are LiberoEnvConfig defaults.
    return LiberoEnvConfig(
        task=SUITE, fps=20, control_mode="relative", observation_height=256,
        observation_width=256, episode_length=220, init_states=True,
    )


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def compare_batches(ref: dict, jet: dict) -> dict:
    rows = {}
    ok = set(ref) == set(jet)
    for key in sorted(set(ref) | set(jet)):
        if key not in ref or key not in jet:
            rows[key] = {"only_in": "reference" if key in ref else "jetlag"}
            continue
        a, b = ref[key], jet[key]
        if not hasattr(a, "shape") or not hasattr(b, "shape"):
            # A one-item list and its item are the same input (batch of one).
            a1 = a[0] if isinstance(a, list | tuple) and len(a) == 1 else a
            b1 = b[0] if isinstance(b, list | tuple) and len(b) == 1 else b
            same = a1 == b1
            rows[key] = {"equal": bool(same), "reference": repr(a)[:200], "jetlag": repr(b)[:200]}
            ok = ok and bool(same)
            continue
        row: dict[str, Any] = {"shape_ref": list(a.shape), "shape_jet": list(b.shape),
                               "dtype_ref": str(a.dtype), "dtype_jet": str(b.dtype)}
        if tuple(a.shape) != tuple(b.shape):
            row["equal"] = False
            ok = False
        elif a.is_floating_point() or b.is_floating_point():
            diff = float((a.float() - b.float()).abs().max()) if a.numel() else 0.0
            row["max_abs_diff"] = diff
            ok = ok and diff <= TOL_BATCH
        else:
            same = bool((a.cpu() == b.cpu()).all())
            row["equal"] = same
            ok = ok and same
        rows[key] = row
    return {"pass": ok, "keys": rows}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "parity")
    out.mkdir(parents=True, exist_ok=True)

    import torch  # noqa: PLC0415

    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    report: dict[str, Any] = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checkpoint": f"{CHECKPOINT}@{REVISION}",
        "plan": "action check, fixed 2026-12-28",
    }

    def checks() -> None:
        import lerobot  # noqa: PLC0415

        from jetlag.sim.libero import (  # noqa: PLC0415
            LiberoEnv,
            lerobot_libero_factory,
            libero_observation,
            suite_index,
        )

        report["lerobot"] = getattr(lerobot, "__version__", "?")

        @stage(report, "D1a_old_selection")
        def _d1a():
            rows = []
            for seed in D1_OLD_SEEDS:
                task, trial = suite_index(seed, 10)
                env = lerobot_libero_factory(SUITE, task, control_mode="relative",
                                             image_size=256, max_steps=220)
                old_set_trial(env, trial)
                env.reset(seed=[trial])
                rows.append({"seed": seed, "task": task, "trial": trial, "used": used_state(env)})
                env.close()
            used = [r["used"] for r in rows]
            # "pass" here means H1 confirmed: the old code always used state 0.
            return {"pass": all(u == 0 for u in used), "h1_confirmed": all(u == 0 for u in used),
                    "rows": rows}

        jet_env = LiberoEnv(SUITE)

        @stage(report, "D1b_fixed_selection")
        def _d1b():
            rows = []
            for seed in D1_NEW_SEEDS:
                _task, trial = suite_index(seed, 10)
                jet_env.reset(seed=seed)
                rows.append({"seed": seed, "trial": trial,
                             "last_init_state": jet_env.last_init_state,
                             "counter": used_state(jet_env._env.env)})
            ok = all(r["last_init_state"] == r["trial"] == r["counter"] for r in rows)
            return {"pass": ok, "rows": rows}

        from lerobot.envs.factory import make_task_env  # noqa: PLC0415

        ref_cfg = reference_env_config()
        pairs: list[dict] = []  # per task: reference raw obs, its task text, jetlag obs

        @stage(report, "D2_observation")
        def _d2():
            rows = []
            ok = True
            for task in range(10):
                env = make_task_env(ref_cfg, task_group=SUITE, task_id=task, n_envs=1)
                for episode in range(D2_TRIAL + 1):
                    raw, _info = env.reset(seed=[REFERENCE_SEED + episode])
                ref_used = used_state(env)
                text = list(env.call("task_description"))
                ref_obs = libero_observation(raw, 0, text[0])
                jet_obs = jet_env.reset(seed=D2_TRIAL * 10 + task)
                env.close()
                row: dict[str, Any] = {"task": task, "reference_used": ref_used,
                                       "jetlag_used": jet_env.last_init_state,
                                       "text_ref": text[0], "text_jet": jet_obs.instruction}
                row["state_max_abs_diff"] = float(np.abs(ref_obs.state - jet_obs.state).max())
                images = {}
                for key, ref_img in ref_obs.extra["images"].items():
                    jet_img = jet_obs.extra["images"].get(key)
                    if jet_img is None or jet_img.shape != ref_img.shape:
                        images[key] = None
                        continue
                    d = np.abs(ref_img.astype(int) - jet_img.astype(int))
                    images[key] = {"mean": float(d.mean()), "max": int(d.max())}
                row["images"] = images
                good = (row["state_max_abs_diff"] <= TOL_STATE
                        and all(v is not None and v["mean"] <= TOL_IMAGE_MEAN
                                for v in images.values())
                        and row["text_ref"] == row["text_jet"]
                        and ref_used == jet_env.last_init_state == D2_TRIAL)
                row["pass"] = good
                ok = ok and good
                rows.append(row)
                pairs.append({"raw": raw, "text": text, "jet_instruction": jet_obs.instruction})
            return {"pass": ok, "rows": rows}

        # The policy as jetlag loads it (the libero preset's backend).
        from jetlag.backends.lerobot import LeRobotBackend  # noqa: PLC0415

        backend = LeRobotBackend(policy_path=CHECKPOINT, device="cuda", rate_hz=20.0)
        inner = backend._inner
        report["jetlag_revision"] = getattr(inner, "revision", None)

        batches: list[tuple[dict, dict]] = []
        ref_parts: dict[str, Any] = {}

        @stage(report, "D3_preprocessing")
        def _d3():
            from huggingface_hub import snapshot_download  # noqa: PLC0415
            from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
            from lerobot.envs import (  # noqa: PLC0415
                make_env_pre_post_processors,
                prepare_canonical_observation,
            )
            from lerobot.policies import make_pre_post_processors  # noqa: PLC0415

            path = snapshot_download(CHECKPOINT, revision=REVISION)
            cfg = PreTrainedConfig.from_pretrained(path)
            cfg.pretrained_path = Path(path)
            cfg.device = "cuda"
            cfg.n_action_steps = 10
            env_pre, _env_post = make_env_pre_post_processors(env_cfg=ref_cfg, policy_cfg=cfg)
            pre, post = make_pre_post_processors(
                policy_cfg=cfg, pretrained_path=path, pretrained_revision=None,
                preprocessor_overrides={
                    "device_processor": {"device": "cuda"},
                    "rename_observations_processor": {"rename_map": RENAME},
                },
            )
            ref_parts.update(path=path, cfg=cfg, post=post)
            rows = []
            ok = len(pairs) == 10
            for task, pair in enumerate(pairs):
                observation = prepare_canonical_observation(pair["raw"])
                observation["task"] = list(pair["text"])
                ref_batch = pre(env_pre(observation))
                jet_obs = libero_observation(pair["raw"], 0, pair["jet_instruction"])
                jet_batch = inner.encode(jet_obs)
                row = compare_batches(ref_batch, jet_batch)
                row["task"] = task
                rows.append(row)
                ok = ok and row["pass"]
                batches.append((ref_batch, jet_batch))
            return {"pass": ok, "rows": rows}

        @stage(report, "D4_actions")
        def _d4():
            from lerobot.envs import descriptor_features  # noqa: PLC0415
            from lerobot.policies import make_policy  # noqa: PLC0415

            cfg, post = ref_parts["cfg"], ref_parts["post"]
            load_note = "make_policy"
            try:
                env = make_task_env(ref_cfg, task_group=SUITE, task_id=0, n_envs=1)
                ref_cfg.features = descriptor_features(env.descriptor)
                env.close()
                ref_policy = make_policy(cfg=cfg, env_cfg=ref_cfg, rename_map=RENAME)
            except Exception as exc:  # noqa: BLE001
                from lerobot.policies.factory import get_policy_class  # noqa: PLC0415

                load_note = f"from_pretrained (make_policy failed: {type(exc).__name__}: {exc})"
                policy_cls = get_policy_class(cfg.type)
                ref_policy = policy_cls.from_pretrained(ref_parts["path"], config=cfg)
                ref_policy.to("cuda")
            ref_policy.eval()
            jet_policy = inner.policy

            def chunk(policy, batch, noise):
                with torch.no_grad():
                    out = policy.predict_action_chunk(dict(batch), noise=noise.clone())
                    out = post(out)
                if isinstance(out, dict):
                    out = out["action"]
                return to_numpy(out).reshape(-1, out.shape[-1])[:, :7]

            rows = []
            ok = len(batches) == 10
            for task, (ref_batch, jet_batch) in enumerate(batches):
                gen = torch.Generator(device="cpu").manual_seed(0)
                noise = torch.randn(1, inner.horizon, inner.noise_dim, generator=gen).to("cuda")
                rr = chunk(ref_policy, ref_batch, noise)
                with torch.no_grad():
                    jj_out = inner._forward(dict(jet_batch), noise.clone())
                if isinstance(jj_out, dict):
                    jj_out = jj_out["action"]
                jj = to_numpy(jj_out).reshape(-1, 7)
                rj = chunk(ref_policy, jet_batch, noise)
                jr = chunk(jet_policy, ref_batch, noise)
                ref_policy.reset()
                with torch.no_grad():
                    first = ref_policy.select_action(dict(ref_batch), noise=noise.clone())
                    first = post(first)
                if isinstance(first, dict):
                    first = first["action"]
                first = to_numpy(first).reshape(-1)[:7]
                row = {
                    "task": task,
                    "ref_vs_jet": float(np.abs(rr - jj).max()),
                    "refpolicy_jetbatch_vs_ref": float(np.abs(rj - rr).max()),
                    "jetpolicy_refbatch_vs_ref": float(np.abs(jr - rr).max()),
                    "select_action_vs_chunk0": float(np.abs(first - rr[0]).max()),
                    "first_action_ref": [round(float(x), 5) for x in rr[0]],
                    "first_action_jet": [round(float(x), 5) for x in jj[0]],
                }
                row["pass"] = row["ref_vs_jet"] <= TOL_ACTION
                ok = ok and row["pass"]
                rows.append(row)
            return {"pass": ok, "reference_policy_loaded_by": load_note, "rows": rows}

        jet_env.close()

    try:
        checks()
    except Exception as exc:  # noqa: BLE001
        # Setup outside a check failed; keep what ran and say what broke.
        report["fatal"] = {"error": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()}
        print(f"fatal: {report['fatal']['error']}", flush=True)
    go = all(report.get(k, {}).get("pass") for k in
             ("D1b_fixed_selection", "D2_observation", "D3_preprocessing", "D4_actions"))
    report["go"] = bool(go)
    report["h1_confirmed"] = report.get("D1a_old_selection", {}).get("h1_confirmed")
    (out / "parity.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"H1 (old code always used initial state 0): {report['h1_confirmed']}")
    print("PARITY GO" if go else "PARITY NO-GO")
    return 0 if go else 1


if __name__ == "__main__":
    sys.exit(main())
