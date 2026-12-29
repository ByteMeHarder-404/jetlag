"""LeRobot Diffusion Policy as a chunk backend.

Target checkpoint: ``lerobot/diffusion_pusht`` (Apache-2.0), Diffusion Policy
trained on Push-T. Its config: ``n_obs_steps = 2``, ``horizon = 16``,
``n_action_steps = 8``, DDPM with 100 denoising steps, one 96x96 camera and a
2-D state and action. Reported at **65.4% success over 500 episodes**
(``eval_info.json`` in the checkpoint).

Three things differ from the ACT backend, and each matters to the benchmark:

* **It conditions on history.** The policy reads the last two observations, so
  the backend keeps them through :meth:`Backend.observe`, which the executor
  calls every tick. On the first tick the one observation is used twice, as
  LeRobot does.
* **The chunk is the whole prediction from the current tick.** The model
  denoises 16 steps starting one tick in the past; LeRobot executes 8 of them.
  This backend returns all 15 from the current tick on (``full_horizon=True``),
  so a strategy has something to execute while a late chunk is in flight. The
  first 8 are exactly what LeRobot would execute; the rest are the same
  trained prediction, unused by LeRobot's default loop.
* **It samples.** Each chunk starts from random noise. The noise comes from a
  generator seeded per episode (:meth:`seed`), not from torch's global state,
  so that a run is reproducible and two strategies on the same seed start from
  the same first chunk.

Normalization uses LeRobot's own processor files, which this checkpoint ships
since its migration on 2026-11-30; the revision is pinned to that commit.

Validated: receding horizon with ``k = 8`` at 0 ms (LeRobot's own protocol)
scores 60/100 against the published 65.4%, in line with LeRobot's own
``lerobot-eval`` on the same setup (61/100).
"""

from __future__ import annotations

import threading
import warnings
from collections import deque
from typing import Any

import numpy as np

from ..types import Observation
from .base import Backend

__all__ = [
    "LeRobotDiffusionBackend",
    "DiffusionEpisode",
    "DIFFUSION_PUSHT",
    "DIFFUSION_PUSHT_REVISION",
]

DIFFUSION_PUSHT = "lerobot/diffusion_pusht"

DIFFUSION_PUSHT_REVISION = "046fc281b07dcb97b191aaf3d48b457347f3dabe"
"""Hub revision behind every published Push-T number: the 2026-11-30 migration to
LeRobot's processor format, the first revision whose normalization statistics
LeRobot 0.7 loads by itself. Pinned so the weights cannot change under a result."""


class LeRobotDiffusionBackend(Backend):
    """Wraps a pretrained LeRobot Diffusion Policy so it returns whole chunks.

    Args:
        policy_path: Hugging Face id or local directory.
        device: ``"cuda"``, ``"cpu"``, or ``None`` to pick automatically.
        rate_hz: Control rate; Push-T runs at 10 Hz.
        revision: Hub revision. ``None`` pins the default checkpoint to
            :data:`DIFFUSION_PUSHT_REVISION`.
        seed: Seed for the sampling noise; reapplied on every :meth:`reset`.
        full_horizon: Return every predicted action from the current tick
            (15 for this checkpoint) rather than LeRobot's 8.
        num_inference_steps: Denoising steps. ``None`` keeps the checkpoint's
            (100); fewer is faster and is a different policy.
    """

    image_key = "observation.image"
    state_key = "observation.state"

    def __init__(
        self,
        policy_path: str = DIFFUSION_PUSHT,
        device: str | None = None,
        rate_hz: float = 10.0,
        revision: str | None = None,
        seed: int = 0,
        full_horizon: bool = True,
        num_inference_steps: int | None = None,
        _quiet: bool = False,
    ):
        if not _quiet:
            warnings.warn(
                "LeRobotDiffusionBackend is deprecated and will be removed no earlier "
                "than 0.5.0; use jetlag.backends.lerobot.LeRobotBackend",
                DeprecationWarning,
                stacklevel=2,
            )
        import torch  # noqa: PLC0415 — deliberately lazy

        try:
            from lerobot.policies.diffusion.modeling_diffusion import (  # noqa: PLC0415
                DiffusionPolicy,
            )
            from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "LeRobotDiffusionBackend needs lerobot >= 0.7 (policy processors). "
                "Install with: pip install 'lerobot[pusht]'"
            ) from exc

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rate_hz = float(rate_hz)
        self.policy_path = policy_path
        if revision is None and policy_path == DIFFUSION_PUSHT:
            revision = DIFFUSION_PUSHT_REVISION
        self.revision = revision

        self.policy = DiffusionPolicy.from_pretrained(policy_path, revision=revision)
        self.policy.to(self.device)
        self.policy.eval()
        if num_inference_steps is not None:
            self.policy.diffusion.num_inference_steps = int(num_inference_steps)
        # LeRobot's processor steps keep the transition being processed on
        # ``self``, so two threads calling ``pre`` at once can swap episodes'
        # observations. Batched runs encode from one thread per episode, so
        # every call goes through this lock.
        self._pre_lock = threading.Lock()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config,
            pretrained_path=policy_path,
            pretrained_revision=revision,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )

        cfg = self.policy.config
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.horizon = (
            int(cfg.horizon) - self.n_obs_steps + 1 if full_horizon else int(cfg.n_action_steps)
        )
        self.action_dim = int(cfg.output_features["action"].shape[-1])
        self.image_features = list(cfg.image_features)
        if self.device.type == "cuda":
            # Same inputs, same outputs, run to run.
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        self.n_calls = 0
        self._own = DiffusionEpisode(self, seed)

    # -- episode state -------------------------------------------------------

    def episode(self, seed: int) -> DiffusionEpisode:
        """An independent backend for one episode, sharing this one's weights.

        Each holds its own observation history and noise generator, so many can
        run side by side (``jetlag.sim.batch``) and still give each seed
        exactly the noise it would get alone.
        """
        return DiffusionEpisode(self, seed)

    def seed(self, seed: int) -> None:
        """Set the sampling seed for the next episode (applied on reset)."""
        self._own.set_seed(seed)

    def reset(self) -> None:
        self._own.reset()

    def observe(self, obs: Observation) -> None:
        self._own.observe(obs)

    def predict(self, obs: Observation) -> np.ndarray:
        return self._own.predict(obs)

    def _encode(self, obs: Observation) -> dict:
        torch = self.torch
        image = np.asarray(obs.image)
        if image.ndim != 3:
            raise ValueError(f"expected an HWC image, got shape {image.shape}")
        if image.shape[-1] in (1, 3):
            image = np.transpose(image, (2, 0, 1))
        frame = torch.as_tensor(np.ascontiguousarray(image)).float() / 255.0
        state = torch.as_tensor(np.asarray(obs.state, dtype=np.float32))
        with self._pre_lock:
            batch = self.pre({self.image_key: frame, self.state_key: state})
        # The policy stacks its cameras on dim -4: (B, n_cameras, C, H, W).
        images = torch.stack([batch[k] for k in self.image_features], dim=-4)
        return {"observation.state": batch[self.state_key], "observation.images": images}

    # -- inference -----------------------------------------------------------

    def predict_batch(self, episodes: list[DiffusionEpisode]) -> list[np.ndarray]:
        """One chunk per episode, from one batched pass through the network."""
        torch = self.torch
        self.n_calls += len(episodes)
        with torch.no_grad():
            keys = episodes[0].history[0].keys()
            batch = {
                k: torch.cat([torch.stack([h[k] for h in ep.history], dim=1) for ep in episodes])
                for k in keys
            }
            model = self.policy.diffusion
            cond = model._prepare_global_conditioning(batch)
            sample = self._sample(cond, [ep.generator for ep in episodes])
            start = self.n_obs_steps - 1
            actions = self.post(sample[:, start : start + self.horizon])
        return [self._check(a) for a in actions.float().cpu().numpy()]

    def _sample(self, cond, generators) -> Any:
        """LeRobot's ``conditional_sample``, with one generator per sample.

        Batched, a single generator would hand each episode noise that depends on
        which other episodes shared its batch. Here sample *i* draws its starting
        noise and every denoising step's noise from its own generator, in the same
        order as an unbatched call, so a seed gets the same noise either way.
        """
        torch = self.torch
        model = self.policy.diffusion
        param = next(model.parameters())
        shape = (1, int(model.config.horizon), self.action_dim)
        sample = torch.cat([
            torch.randn(size=shape, dtype=param.dtype, device=param.device, generator=g)
            for g in generators
        ])
        scheduler = model.noise_scheduler
        scheduler.set_timesteps(model.num_inference_steps)
        for t in scheduler.timesteps:
            out = model.unet(
                sample,
                torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),
                global_cond=cond,
            )
            sample = torch.cat([
                scheduler.step(out[i : i + 1], t, sample[i : i + 1], generator=g).prev_sample
                for i, g in enumerate(generators)
            ])
        return sample


class DiffusionEpisode(Backend):
    """One episode's view of a :class:`LeRobotDiffusionBackend`: its own history
    and noise, the shared network."""

    def __init__(self, parent: LeRobotDiffusionBackend, seed: int = 0):
        self.parent = parent
        self.horizon = parent.horizon
        self.action_dim = parent.action_dim
        self.rate_hz = parent.rate_hz
        self.history: deque = deque(maxlen=parent.n_obs_steps)
        self._history_tick: int | None = None
        self.generator = parent.torch.Generator(device=parent.device)
        self._seed = int(seed)
        self.reset()

    def set_seed(self, seed: int) -> None:
        self._seed = int(seed)
        self.generator.manual_seed(self._seed)

    def reset(self) -> None:
        self.history.clear()
        self._history_tick = None
        self.generator.manual_seed(self._seed)

    def observe(self, obs: Observation) -> None:
        if self._history_tick == obs.tick:
            return
        encoded = self.parent._encode(obs)
        if not self.history:
            for _ in range(self.parent.n_obs_steps):  # first tick: repeat, as LeRobot does
                self.history.append(encoded)
        else:
            self.history.append(encoded)
        self._history_tick = obs.tick

    def predict(self, obs: Observation) -> np.ndarray:
        self.observe(obs)  # no-op if the executor already showed this tick
        return self.parent.predict_batch([self])[0]
