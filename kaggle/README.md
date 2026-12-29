# Running the GPU benchmarks on Kaggle

The ALOHA (ACT) and Push-T (Diffusion Policy) benchmarks need a GPU and a few gigabytes of
simulator dependencies. [kernel/jetlag_kaggle.py](kernel/jetlag_kaggle.py) runs them as a Kaggle
script kernel: it installs everything, runs the offline test suite, then the benchmark cells, and
writes one CSV per cell to the kernel output. Everything else in the repository runs locally.

It is a script rather than notebook cells because `MUJOCO_GL` must be set before MuJoCo is first
imported, which a notebook makes easy to get wrong.

## Quick start

```bash
# 1. Upload the repository as a private Kaggle dataset
git archive --format=zip --prefix=jetlag/ -o jetlag_repo.zip HEAD
kaggle datasets create -p <dir containing the zip>      # first time; later: kaggle datasets version -m "..."
kaggle datasets status <your-kaggle-username>/jetlag     # wait for "ready"

# 2. Edit kaggle/kernel/kernel-metadata.json (replace <your-kaggle-username>), then push the kernel
kaggle kernels push -p kaggle/kernel
kaggle kernels status <your-kaggle-username>/jetlag-aloha
kaggle kernels output <your-kaggle-username>/jetlag-aloha -p ./out
```

After a push, `kernels status` can briefly report the previous version as `COMPLETE`; wait for
`RUNNING` before polling for completion.

## Modes

Kaggle kernels take no arguments, so the run is selected by the `MODE` constant at the top of the
script. Set it in a copy at push time and keep the committed file at `MODE = "grid"`:

```bash
mkdir -p /tmp/kpusht && sed 's/^MODE = "grid"/MODE = "pusht"/' kaggle/kernel/jetlag_kaggle.py > /tmp/kpusht/jetlag_kaggle.py
cp kaggle/kernel/kernel-metadata.json /tmp/kpusht/   # give it a new "id"
kaggle kernels push -p /tmp/kpusht
```

| `MODE` | hardware | runs |
|---|---|---|
| `grid` | GPU | ACT on ALOHA: normalization diagnostic, profiler, sanity run, then the strategy × latency grid |
| `grid` | CPU | ACT on ALOHA: normalization diagnostic, then open loop at 0 ms over 100 episodes (validation) |
| `curve` | CPU | ACT on ALOHA, 0-1000 ms latency curve |
| `jitter` | CPU | ACT on ALOHA, lognormal-latency cells |
| `cells` | CPU | an explicit list of `benchmarks/run.py` cells (`CUSTOM_CELLS`) |
| `pusht` | GPU | Diffusion Policy on Push-T: the validation cell first, then the cells in `PUSHT_CELLS`; stops if validation fails |
| `video` | any | the README video (`scripts/make_video.py`) and the profiler |
| `traces` | GPU or CPU | built-in latency traces for ACT (ALOHA) and Diffusion Policy (Push-T); the machine is detected and recorded; copied to `results/traces/` |
| `libero` | GPU | SmolVLA on LIBERO-Spatial: one episode; LeRobot's own `lerobot-eval` as the reference; jetlag on seeds 100-199; a SmolVLA latency trace. Decide with `scripts/analyze_libero_admission.py` |
| `libero_parity` | GPU | The LIBERO action check (`scripts/libero_parity.py`): which initial state each episode uses, then observation, preprocessing and action parity with `lerobot-eval`. Only if all pass, a fresh admission run on seeds 300-399 |
| `libero_followup` | GPU | Follows up the action check's observation mismatch (`scripts/libero_followup.py`): resets LeRobot's env and jetlag's with matched and unmatched seeds and reset histories, and records images and scene layouts. Only on GO, the same admission run on seeds 300-399 |
| `libero_admit3` | GPU | The LIBERO admission run on its own: jetlag's receding horizon on seeds 300-399 against the recorded `lerobot-eval` reference, decided by `scripts/analyze_libero_admission.py` |
| `libero_grid1`, `libero_grid2` | GPU | The `libero/v1` grid (four baselines at 0, 200 and 500 ms) and the same baselines under the measured `smolvla-libero-t4` latency trace, split across two parallel sessions: seeds 200-224 and 225-249. Blocks of five seeds; the session stops itself 11 h 50 min in, just short of Kaggle's 12 h limit, and lists unfinished blocks in `libero_grid_status.json` |
| `videos` | GPU | The Push-T and LIBERO videos: each benchmark's own command with its published settings plus `--frames` for the episodes `scripts/make_video.py --choose` picks, then `make_video.py --from-frames`, which writes a video only if every outcome matches the published run |

Everything the kernel prints is also in `results/kernel_run.log`. The kernel always exits 0, because a non-zero exit makes Kaggle discard the output files, including
the partial results and logs a failed run needs. Cells stop starting before Kaggle's 12-hour limit.

On a T4, the Push-T cells (50 episodes each, batched) take about 5 minutes each; a 20-cell session
takes under 2 hours. ALOHA time is dominated by rendering the 480×640 camera.

## Dependencies

`pip install lerobot gym-aloha` does not work on Kaggle's Python 3.13:

- **`labmaze`** (required by `dm_control`) has no wheel for Python 3.13 and needs Bazel to build,
  and a single failed build makes pip install nothing. The kernel installs an empty stand-in
  package named `labmaze`, so the resolver can pick compatible `dm_control` and `mujoco` versions.
  Only `dm_control`'s maze arenas import it, and ALOHA never loads them.
- **`av`** is missing from the base `lerobot` install, hence the `[dataset]` extra.

The kernel's `install_dependencies()` handles both. Push-T additionally installs
`lerobot[dataset,diffusion]` and `gym-pusht`.

## Checking a run

- **Validation first.** Open loop at 0 ms on ALOHA should reproduce the checkpoint's published 83%
  (the protocol it was evaluated with); receding horizon `k = 8` at 0 ms on Push-T should reproduce
  65.4%. A large gap means the policy is being driven incorrectly, and no other cell is meaningful.
- **Normalization.** `scripts/diagnose_aloha.py` scores observations and predicted actions against the
  checkpoint's statistics; z-scores should sit near 0 with standard deviation near 1. Mis-scaled
  inputs do not crash a policy, they produce plausible but wrong actions.
- **Stalls** should be zero for every strategy except open loop.

## Notes on the checkpoints

- **ALOHA episode length is 400 steps, not 300.** `gym_aloha` registers the task with
  `max_episode_steps=300`, but LeRobot evaluates with `episode_length = 400`, and the published
  success rates use 400. At 300, open loop scores about 0.60 instead of 0.83. `AlohaEnv` uses 400.
- **ACT normalization statistics.** `lerobot/act_aloha_sim_transfer_cube_human` stores its statistics
  inside `model.safetensors` in a layout current LeRobot ignores. `LeRobotACTBackend` recovers and
  applies them, and raises rather than running unnormalized if it cannot.
- **Pinned revisions.** Both checkpoints were migrated upstream on 2026-11-30. The backends pin the
  revisions behind the published results; pass `revision="main"` for the latest.

## Colab

[../colab/jetlag_aloha.ipynb](../colab/jetlag_aloha.ipynb) runs the ALOHA benchmark on Colab with
the same code; the project is uploaded as a zip instead of a Kaggle dataset.
