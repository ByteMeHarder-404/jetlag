# `libero/v1` validation

The evidence behind `libero/v1`'s validation target, `jetlag.bench.LIBERO_REFERENCE = 0.90`.
No published success rate describes the pinned SmolVLA checkpoint, so the target was measured
with LeRobot's own evaluator, and jetlag's driver was checked against it.

| run | what | success |
|---|---|---|
| `libero_reference/eval_info.json` | LeRobot's `lerobot-eval` (LeRobot 0.7.1), `lerobot/smolvla_libero` @ `1611e7bf`, LIBERO-Spatial, 10 episodes per task | 90/100 |
| `validation_s*.csv` | jetlag's `LiberoEnv` with receding horizon (k = 10, window 10) at 0 ms, seeds 300-399 | 90/100 |

Two-sided Fisher exact test: p = 1. Reproduce it with:

```bash
python scripts/analyze_libero_admission.py benchmarks/results/libero/validation
```

Seed `s` is task `s % 10` and trial `s // 10`, and trial `t` starts from the suite's `t`-th
initial state. `task_descriptions.json` names the ten tasks. Both runs used a Kaggle Tesla T4.

Settings of the reference run (the same horizon, rate, control mode and camera size as
`LiberoEnv`):

```bash
lerobot-eval --policy.path=<checkpoint @ 1611e7bf> --policy.device=cuda \
  --policy.n_action_steps=10 --env.type=libero --env.task=libero_spatial \
  --env.control_mode=relative --env.init_states=true --env.episode_length=220 \
  --env.fps=20 --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes=10 --eval.batch_size=1 --env.max_parallel_tasks=1 --seed=1000 \
  --rename_map='{"observation.images.image": "observation.images.camera1",
                 "observation.images.image2": "observation.images.camera2"}'
```

The video paths inside `eval_info.json` point at the machine that ran it; the videos are not
included. The `.meta.json` files record each jetlag run's configuration and machine. Their
version field reads `0.3.0` because the runs used the development tree before the 0.4.0 version
number was set.
