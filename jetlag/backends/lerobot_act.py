"""LeRobot ACT as a chunk backend.

Target checkpoint: ``lerobot/act_aloha_sim_transfer_cube_human`` (Apache-2.0),
ACT trained on 50 human demonstrations of the ALOHA cube-transfer task.
Its config reports ``chunk_size = 100``, ``n_action_steps = 100``, a single
camera ``observation.images.top`` of shape [3, 480, 640], and 14-dimensional
state and action. It is reported at 83.0% success over 500 episodes.

Two things about that checkpoint make it a good subject:

* ``n_action_steps`` equals ``chunk_size``, so out of the box it runs fully
  open loop — the baseline this library argues against.
* ``temporal_ensemble_coeff`` is null, so the published numbers use no
  ensembling at all. There is room to show a difference either way.

Heavy imports (torch, lerobot) happen inside the constructor, so importing
:mod:`jetlag` on a machine without them still works.

Validated: open loop at 0 ms reproduces the checkpoint's published success
rate (81/100 against 0.83), identically on lerobot 0.4.4 and 0.7. LeRobot's
policy API has changed across versions, so the chunk call probes for whichever
method this install provides and reports clearly if none fit.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ..types import Observation
from .base import Backend

__all__ = [
    "LeRobotACTBackend",
    "ACT_ALOHA_TRANSFER_CUBE",
    "ACT_ALOHA_REVISION",
    "resolve_revision",
]

ACT_ALOHA_TRANSFER_CUBE = "lerobot/act_aloha_sim_transfer_cube_human"

ACT_ALOHA_REVISION = "ba73b2766f1371cdc133ca4efb97eb090d744625"
"""The Hub revision of the ALOHA checkpoint behind every published number here.

Pinned because the checkpoint was migrated upstream on 2026-11-30 to
LeRobot's processor format (commit 27aff44a), which moved the normalization
statistics out of ``model.safetensors``. Unpinned, a run after that date loads
a different file layout - and, without the statistics this backend recovers,
fails (or worse, would run unnormalized). A published number must name the
exact weights it came from; this is that name. Pass ``revision="main"`` to opt
into the latest instead.
"""


def resolve_revision(policy_path: str, revision: str | None) -> str | None:
    """The default checkpoint pins to :data:`ACT_ALOHA_REVISION`; others take
    what they are given (``None`` = the Hub's latest)."""
    if revision is None and policy_path == ACT_ALOHA_TRANSFER_CUBE:
        return ACT_ALOHA_REVISION
    return revision


class LeRobotACTBackend(Backend):
    """Wraps a pretrained LeRobot policy so it returns whole action chunks.

    LeRobot's own ``select_action`` hands back one action at a time from an
    internal queue, which is exactly the decision this library wants to take
    over. So the chunk is requested directly instead.

    Args:
        policy_path: Hugging Face id or local directory.
        device: ``"cuda"``, ``"cpu"``, or ``None`` to pick automatically.
        image_key: Observation key for the camera.
        state_key: Observation key for proprioception.
        rate_hz: Control rate of the target environment. ALOHA sim runs at 50.
        horizon: Chunk length. ``None`` reads it from the policy config.
        revision: Hub revision to load. ``None`` pins the default checkpoint to
            :data:`ACT_ALOHA_REVISION`, the one all results here used.
    """

    def __init__(
        self,
        policy_path: str = ACT_ALOHA_TRANSFER_CUBE,
        device: str | None = None,
        image_key: str = "observation.images.top",
        state_key: str = "observation.state",
        rate_hz: float = 50.0,
        horizon: int | None = None,
        revision: str | None = None,
        _quiet: bool = False,
    ):
        if not _quiet:
            warnings.warn(
                "LeRobotACTBackend is deprecated and will be removed no earlier than "
                "0.5.0; use jetlag.backends.lerobot.LeRobotBackend",
                DeprecationWarning,
                stacklevel=2,
            )
        import torch  # noqa: PLC0415 — deliberately lazy

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.image_key = image_key
        self.state_key = state_key
        self.rate_hz = float(rate_hz)
        self.policy_path = policy_path
        self.revision = resolve_revision(policy_path, revision)

        self.policy = self._load_policy(policy_path, self.revision)
        self.policy.to(self.device)
        self.policy.eval()

        # Who normalizes? Older LeRobot policies carry their own normalization
        # layers. Newer ones moved it into separate processor files, which this
        # checkpoint was published before and does not have: its statistics sit
        # inside model.safetensors in the old layout and are silently ignored
        # on load. Running without them gives plausible-looking garbage, so
        # they are read back out and applied here.
        self.stats: dict[str, tuple[Any, Any]] = {}
        self.manual_normalization = not hasattr(self.policy, "normalize_inputs")
        if self.manual_normalization:
            self.stats = self._load_legacy_stats(policy_path, self.revision)
            missing = [k for k in (self.state_key, self.image_key, "action") if k not in self.stats]
            if missing:
                raise RuntimeError(
                    f"no normalization statistics for {missing} in {policy_path}. "
                    f"Found: {sorted(self.stats)}. This LeRobot expects processor files "
                    "the checkpoint does not ship, and the legacy statistics could not "
                    "be recovered, so the policy cannot be run correctly."
                )

        cfg = getattr(self.policy, "config", None)
        self.horizon = (
            int(horizon)
            if horizon is not None
            else int(
                getattr(cfg, "chunk_size", None) or getattr(cfg, "n_action_steps", None) or 100
            )
        )
        self.action_dim = int(self._infer_action_dim(cfg))
        self.n_calls = 0

    # -- loading -------------------------------------------------------------

    @staticmethod
    def _load_policy(path: str, revision: str | None = None):
        """Import ACTPolicy from whichever module path this LeRobot provides."""
        candidates = (
            "lerobot.policies.act.modeling_act",
            "lerobot.common.policies.act.modeling_act",
        )
        errors = []
        for module_name in candidates:
            try:
                module = __import__(module_name, fromlist=["ACTPolicy"])
                if revision is None:
                    return module.ACTPolicy.from_pretrained(path)
                return module.ACTPolicy.from_pretrained(path, revision=revision)
            except ImportError as exc:  # module layout differs by version
                errors.append(f"{module_name}: {exc}")
        raise ImportError(
            "Could not import ACTPolicy from any known LeRobot layout.\n"
            + "\n".join(errors)
            + "\nInstall with: pip install 'lerobot[aloha]'"
        )

    def _load_legacy_stats(
        self, path: str, revision: str | None = None
    ) -> dict[str, tuple[Any, Any]]:
        """Recover mean/std from a checkpoint saved in the pre-processor layout.

        Keys look like ``normalize_inputs.buffer_observation_state.mean`` and
        ``unnormalize_outputs.buffer_action.std``. Returns
        ``{feature_key: (mean, std)}`` with feature keys in the dotted form the
        policy uses, e.g. ``observation.images.top``.
        """
        import os  # noqa: PLC0415

        from safetensors.torch import load_file  # noqa: PLC0415

        if os.path.isdir(path):
            weights = os.path.join(path, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            weights = hf_hub_download(path, "model.safetensors", revision=revision)
        state = load_file(weights)

        known = {
            self.state_key.replace(".", "_"): self.state_key,
            self.image_key.replace(".", "_"): self.image_key,
            "action": "action",
        }
        found: dict[str, dict[str, Any]] = {}
        for key, tensor in state.items():
            if "buffer_" not in key or not key.endswith((".mean", ".std")):
                continue
            # Inputs come from normalize_inputs, the action from unnormalize_outputs.
            if not key.startswith(("normalize_inputs.", "unnormalize_outputs.")):
                continue
            flat, kind = key.split("buffer_", 1)[1].rsplit(".", 1)
            if flat in known:
                found.setdefault(known[flat], {})[kind] = tensor.float().to(self.device)
        return {k: (v["mean"], v["std"]) for k, v in found.items() if {"mean", "std"} <= set(v)}

    def _normalize(self, batch: dict) -> dict:
        out = dict(batch)
        for key in (self.state_key, self.image_key):
            if key in out:
                mean, std = self.stats[key]
                out[key] = (out[key] - mean) / (std + 1e-8)
        return out

    def _unnormalize_action(self, actions):
        mean, std = self.stats["action"]
        return actions * std + mean

    @staticmethod
    def _infer_action_dim(cfg: Any) -> int:
        features = getattr(cfg, "output_features", None) or {}
        action = features.get("action") if isinstance(features, dict) else None
        shape = getattr(action, "shape", None)
        if shape:
            return int(shape[-1])
        return 14  # ALOHA bimanual default

    # -- inference -----------------------------------------------------------

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def _batch(self, obs: Observation) -> dict:
        torch = self.torch
        state = torch.as_tensor(np.asarray(obs.state, dtype=np.float32))[None].to(self.device)
        batch = {self.state_key: state}

        if obs.image is not None:
            image = np.asarray(obs.image)
            if image.ndim != 3:
                raise ValueError(f"expected an HWC or CHW image, got shape {image.shape}")
            if image.shape[-1] in (1, 3):  # HWC -> CHW
                image = np.transpose(image, (2, 0, 1))
            tensor = torch.as_tensor(np.ascontiguousarray(image)).float()
            if tensor.max() > 1.5:  # uint8 range -> [0, 1], as LeRobot expects
                tensor = tensor / 255.0
            batch[self.image_key] = tensor[None].to(self.device)
        return batch

    def _chunk_from_policy(self, batch: dict):
        """Ask for a whole chunk, trying the APIs different LeRobot versions expose."""
        if hasattr(self.policy, "predict_action_chunk"):
            return self.policy.predict_action_chunk(batch)

        # Older layout: the model returns (actions, ...) already unnormalized by
        # the policy wrapper, so normalization has to be applied by hand.
        if hasattr(self.policy, "model") and hasattr(self.policy, "normalize_inputs"):
            prepared = self.policy.normalize_inputs(batch)
            out = self.policy.model(prepared)
            actions = out[0] if isinstance(out, tuple) else out
            if hasattr(self.policy, "unnormalize_outputs"):
                actions = self.policy.unnormalize_outputs({"action": actions})["action"]
            return actions

        raise AttributeError(
            "This LeRobot policy exposes neither predict_action_chunk nor "
            f"model + normalize_inputs. Available: {sorted(dir(self.policy))[:40]}"
        )

    def predict(self, obs: Observation) -> np.ndarray:
        self.n_calls += 1
        with self.torch.no_grad():
            batch = self._batch(obs)
            if self.manual_normalization:
                actions = self._unnormalize_action(self._chunk_from_policy(self._normalize(batch)))
            else:
                actions = self._chunk_from_policy(batch)
        actions = actions.squeeze(0).float().cpu().numpy()
        if actions.ndim != 2:
            raise ValueError(f"expected (chunk, action_dim) from the policy, got {actions.shape}")
        # Trust the policy's real chunk length over the configured one.
        self.horizon, self.action_dim = int(actions.shape[0]), int(actions.shape[1])
        return self._check(actions)

    def episode(self, seed: int = 0) -> ACTEpisode:
        """One episode's view of this policy, for batched runs.

        ACT's chunk call is a function of the observation, so episodes share the
        network and keep no noise of their own. ``seed`` is accepted so every
        batchable backend has the same ``episode(seed)`` signature.
        """
        return ACTEpisode(self, seed)

    def predict_batch(self, episodes: list[ACTEpisode]) -> list[np.ndarray]:
        """One chunk per episode, from one batched pass through the network.

        Same inputs as calling :meth:`predict` on each observation. A
        deterministic policy, so the only difference from one-at-a-time calls
        is the float rounding of the batched matmuls.
        """
        if not episodes:
            return []
        torch = self.torch
        observations: list[Observation] = []
        for episode in episodes:
            if episode.latest is None:
                raise RuntimeError("observe() an episode before a batched predict")
            observations.append(episode.latest)
        batches = [self._batch(obs) for obs in observations]
        keys = batches[0].keys()
        stacked = {key: torch.cat([batch[key] for batch in batches], dim=0) for key in keys}
        self.n_calls += len(episodes)
        with torch.no_grad():
            if self.manual_normalization:
                actions = self._unnormalize_action(
                    self._chunk_from_policy(self._normalize(stacked))
                )
            else:
                actions = self._chunk_from_policy(stacked)
        array = np.asarray(actions.float().cpu().numpy(), dtype=float)
        if array.ndim != 3 or array.shape[0] != len(episodes):
            raise ValueError(
                f"batched ACT call returned {array.shape}, expected "
                f"({len(episodes)}, chunk, action_dim)"
            )
        # One horizon for the shared policy: every row of a batch has the same length.
        self.horizon, self.action_dim = int(array.shape[1]), int(array.shape[2])
        return [self._check(row) for row in array]


class ACTEpisode(Backend):
    """One episode's view of a :class:`LeRobotACTBackend`: the latest observation,
    the shared network."""

    def __init__(self, parent: LeRobotACTBackend, seed: int = 0):
        self.parent = parent
        self.horizon = parent.horizon
        self.action_dim = parent.action_dim
        self.rate_hz = parent.rate_hz
        self.latest: Observation | None = None
        self.seed = int(seed)

    def observe(self, obs: Observation) -> None:
        self.latest = obs

    def predict(self, obs: Observation) -> np.ndarray:
        self.observe(obs)
        chunk = self.parent.predict_batch([self])[0]
        self.horizon, self.action_dim = self.parent.horizon, self.parent.action_dim
        return chunk
