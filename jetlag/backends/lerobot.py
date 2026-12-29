"""One backend for any LeRobot policy.

ACT, Diffusion Policy, pi0, pi0.5 and SmolVLA all publish checkpoints through
the same Hub layout: a config, a weight file, and (since the processor
migration) a pre- and post-processor. This module loads that layout once and
returns a whole action chunk, which is the piece LeRobot's own ``select_action``
keeps inside an internal queue.

Two checkpoints predate that layout, or sample in a way a plain batched forward
would mix up, and both already have a validated path:

* ``lerobot/act_aloha_sim_transfer_cube_human`` keeps its normalization
  statistics in ``model.safetensors``. :class:`~jetlag.backends.lerobot_act.LeRobotACTBackend`
  recovers them. Replacing that path would silently change every published
  ALOHA number.
* ``lerobot/diffusion_pusht`` samples, conditions on two observations, and must
  give each episode its own noise so a batched run matches a serial one.
  :class:`~jetlag.backends.lerobot_diffusion.LeRobotDiffusionBackend` does that.

Everything else — pi0, pi0.5, SmolVLA, a newer ACT — goes through the processor
path below. Named checkpoints are pinned; pass ``revision`` to override, or
``revision="main"`` for the Hub's latest.

The per-policy classes still construct and still behave as before. They warn
on construction and will be removed no earlier than 0.5.0.
"""

from __future__ import annotations

import inspect
import threading
from collections import deque
from typing import Any

import numpy as np

from ..types import Observation
from .base import Backend
from .lerobot_act import ACT_ALOHA_REVISION, ACT_ALOHA_TRANSFER_CUBE, LeRobotACTBackend
from .lerobot_diffusion import (
    DIFFUSION_PUSHT,
    DIFFUSION_PUSHT_REVISION,
    LeRobotDiffusionBackend,
)

__all__ = [
    "LeRobotBackend",
    "PINS",
    "SMOLVLA_LIBERO",
    "SMOLVLA_LIBERO_REVISION",
    "policy_family",
    "resolve_pin",
    "chunk_array",
]

SMOLVLA_LIBERO = "lerobot/smolvla_libero"

SMOLVLA_LIBERO_REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
"""Hub revision of the public SmolVLA LIBERO finetune, read from the Hub on
2026-12-18. Its config has ``n_action_steps = 10`` and a chunk of 50."""

PINS: dict[str, str] = {
    ACT_ALOHA_TRANSFER_CUBE: ACT_ALOHA_REVISION,
    DIFFUSION_PUSHT: DIFFUSION_PUSHT_REVISION,
    SMOLVLA_LIBERO: SMOLVLA_LIBERO_REVISION,
}
"""Default Hub revision for the checkpoints jetlag names. Any other path is
loaded at the revision you pass (``None`` = the Hub's latest)."""

# SmolVLA's LIBERO finetune names its cameras camera1/camera2. LeRobot's LIBERO
# env names the same views image/image2. The map is this checkpoint's own.
SMOLVLA_LIBERO_RENAME = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def policy_family(policy_path: str) -> str:
    """``"act"``, ``"diffusion"`` or ``"generic"``, from the repo id alone.

    A local directory whose name does not say which policy it is comes back
    ``"generic"``; loading then reads ``type`` from the config and dispatches.
    """
    name = policy_path.rstrip("/\\").split("/")[-1].split("\\")[-1].lower()
    if policy_path == DIFFUSION_PUSHT or name == "diffusion" or name.startswith("diffusion_"):
        return "diffusion"
    if policy_path == ACT_ALOHA_TRANSFER_CUBE or name == "act" or name.startswith("act_"):
        return "act"
    return "generic"


def resolve_pin(policy_path: str, revision: str | None) -> str | None:
    """The pinned revision for a known checkpoint, unless the caller set one."""
    if revision is not None:
        return revision
    return PINS.get(policy_path)


def chunk_array(actions: Any, *, horizon: int, action_dim: int) -> np.ndarray:
    """A policy output as ``(horizon, action_dim)`` float64.

    Accepts a tensor, a numpy array, or a mapping with an ``"action"`` entry.
    A leading batch of 1 is removed. Columns past ``action_dim`` are the
    padding flow policies add to a fixed width (SmolVLA pads to 32) and are
    dropped. Rows past ``horizon`` are dropped; fewer rows than ``horizon``
    is an error, because the executor was told a length the policy did not
    return.
    """
    if isinstance(actions, dict):
        if "action" not in actions:
            raise ValueError(f"policy output has no 'action' entry: {sorted(actions)}")
        actions = actions["action"]
    if hasattr(actions, "detach"):
        actions = actions.detach()
    if hasattr(actions, "float") and hasattr(actions, "cpu"):
        actions = actions.float().cpu().numpy()
    array = np.asarray(actions, dtype=float)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError(f"expected one chunk, got a batch of {array.shape[0]}")
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"expected (chunk, action_dim), got {array.shape}")
    if array.shape[1] < action_dim or array.shape[0] < horizon:
        raise ValueError(
            f"policy returned {array.shape}, which is shorter than {(horizon, action_dim)}"
        )
    return np.asarray(array[:horizon, :action_dim], dtype=float)


def _visual(feature: Any) -> bool:
    kind = getattr(feature, "type", feature)
    return "VISUAL" in str(kind).upper()


class LeRobotBackend(Backend):
    """A LeRobot checkpoint as a chunk backend.

    Args:
        policy_path: Hugging Face id or a local directory.
        device: ``"cuda"``, ``"cpu"``, or ``None`` to pick automatically.
        rate_hz: Control rate of the environment the actions are for. Defaults
            to 50 for ACT, 10 for Diffusion Policy, and 20 otherwise.
        revision: Hub revision. ``None`` uses :data:`PINS` for a known
            checkpoint and the Hub's latest for any other.
        seed: Sampling seed for policies that draw noise. Reapplied on
            :meth:`reset`. Ignored by deterministic policies.
        task: Language instruction used when an observation does not carry one.
            SmolVLA and pi0 condition on it.
        rename: Map observation image keys onto the names in the checkpoint.
            The SmolVLA LIBERO finetune has a default (its cameras are
            ``camera1`` and ``camera2``; LIBERO calls them ``image`` and
            ``image2``).
    """

    def __init__(
        self,
        policy_path: str,
        device: str | None = None,
        rate_hz: float | None = None,
        revision: str | None = None,
        seed: int = 0,
        task: str | None = None,
        rename: dict[str, str] | None = None,
    ):
        self.policy_path = policy_path
        self.revision = resolve_pin(policy_path, revision)
        self._seed = int(seed)
        family = policy_family(policy_path)
        if family == "generic":
            peeked = _peek_type(policy_path, self.revision)
            if peeked in ("act", "diffusion"):
                family = peeked
        if rate_hz is None:
            rate_hz = {"act": 50.0, "diffusion": 10.0}.get(family, 20.0)
        self.rate_hz = float(rate_hz)
        if family == "act":
            self._inner: Backend = LeRobotACTBackend(
                policy_path=policy_path, device=device, rate_hz=self.rate_hz,
                revision=self.revision, _quiet=True,
            )
        elif family == "diffusion":
            self._inner = LeRobotDiffusionBackend(
                policy_path=policy_path, device=device, rate_hz=self.rate_hz,
                revision=self.revision, seed=seed, _quiet=True,
            )
        else:
            if rename is None and policy_path == SMOLVLA_LIBERO:
                rename = dict(SMOLVLA_LIBERO_RENAME)
            self._inner = _ProcessorBackend(
                policy_path, self.revision, device, self.rate_hz, seed, task, rename or {},
            )
        self.horizon = int(self._inner.horizon)
        self.action_dim = int(self._inner.action_dim)

    def predict(self, obs: Observation) -> np.ndarray:
        actions = self._inner.predict(obs)
        self.horizon = int(self._inner.horizon)
        self.action_dim = int(self._inner.action_dim)
        return actions

    def observe(self, obs: Observation) -> None:
        self._inner.observe(obs)

    def reset(self) -> None:
        self._inner.reset()

    def seed(self, seed: int) -> None:
        """Set the sampling seed for the next episode."""
        self._seed = int(seed)
        if hasattr(self._inner, "seed"):
            self._inner.seed(seed)

    def episode(self, seed: int) -> Backend:
        """An independent backend for one episode, sharing this one's weights."""
        return self._inner.episode(seed)  # type: ignore[attr-defined]

    def predict_batch(self, episodes: list[Any]) -> list[np.ndarray]:
        """One chunk per episode, from one batched forward pass."""
        chunks = self._inner.predict_batch(episodes)  # type: ignore[attr-defined]
        self.horizon = int(self._inner.horizon)
        self.action_dim = int(self._inner.action_dim)
        return chunks

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        # Scripts written against the old classes read .stats, .device, .policy.
        return getattr(self._inner, name)


def _register_policy_types() -> None:
    """Import each policy's configuration module so its type name is registered.

    ``PreTrainedConfig.from_pretrained`` looks the config's ``type`` up in a
    registry that starts empty. The names are registered by importing the
    configuration modules (``import lerobot.policies`` does this). Without
    that, a SmolVLA checkpoint fails with "type 'smolvla' is not registered"
    and an empty list of available types.
    """
    import importlib  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    try:
        import lerobot.policies as policies  # noqa: PLC0415
    except ImportError:
        return
    root = Path(policies.__file__).resolve().parent
    for path in sorted(root.glob("*/configuration_*.py")):
        module = f"lerobot.policies.{path.parent.name}.{path.stem}"
        try:
            importlib.import_module(module)
        except ImportError:
            continue


def _peek_type(policy_path: str, revision: str | None) -> str | None:
    """The config's ``type``, or ``None`` if LeRobot is not installed.

    A Hub id is not downloaded here beyond what ``from_pretrained`` needs to
    read the config. A missing install leaves the family as generic, and the
    generic loader then reports the same missing install.
    """
    try:
        from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
    except ImportError:
        return None
    _register_policy_types()
    config = PreTrainedConfig.from_pretrained(policy_path, revision=revision)
    return str(getattr(config, "type", "") or "") or None


class _ProcessorBackend(Backend):
    """A processor-format LeRobot policy: pi0, pi0.5, SmolVLA, and the rest.

    History, when ``n_obs_steps`` is more than 1, is kept per episode the way
    Diffusion Policy's is: the first observation is repeated so the window is
    full at tick 0. Processor steps keep the transition they are handling on
    ``self``, so every ``pre`` call takes the same lock the Diffusion backend
    uses; without it, batched episodes swap observations.
    """

    def __init__(
        self,
        policy_path: str,
        revision: str | None,
        device: str | None,
        rate_hz: float,
        seed: int,
        task: str | None,
        rename: dict[str, str],
    ):
        import torch  # noqa: PLC0415

        try:
            from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
            from lerobot.policies.factory import (  # noqa: PLC0415
                get_policy_class,
                make_pre_post_processors,
            )
        except ImportError as exc:
            raise ImportError(
                "LeRobotBackend needs lerobot. Install with: pip install 'lerobot'"
            ) from exc

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rate_hz = float(rate_hz)
        self.policy_path = policy_path
        self.revision = revision
        self.default_task = task
        self.rename = dict(rename)
        self._pre_lock = threading.Lock()

        _register_policy_types()
        config = PreTrainedConfig.from_pretrained(policy_path, revision=revision)
        if hasattr(config, "device"):
            config.device = str(self.device)
        policy_cls = get_policy_class(config.type)
        self.policy_type = str(config.type)
        self.policy = policy_cls.from_pretrained(policy_path, config=config, revision=revision)
        self.policy.to(self.device)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config,
            pretrained_path=policy_path,
            pretrained_revision=revision,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )

        cfg = self.policy.config
        features = getattr(cfg, "input_features", None) or {}
        self.image_keys = [key for key, feature in features.items() if _visual(feature)]
        if not self.image_keys:
            self.image_keys = ["observation.images.image"]
        self.state_key = "observation.state"
        self.n_obs_steps = int(getattr(cfg, "n_obs_steps", 1) or 1)
        output = (getattr(cfg, "output_features", None) or {}).get("action")
        shape = getattr(output, "shape", None) or (7,)
        self.action_dim = int(shape[-1])
        # Flow policies (SmolVLA, pi0) project a padded action. The real action
        # is 7 wide; the network's noise is max_action_dim wide (32 here).
        # Passing the unpadded width crashes the first layer.
        self.noise_dim = int(getattr(cfg, "max_action_dim", None) or self.action_dim)
        self.horizon = int(
            getattr(cfg, "chunk_size", None) or getattr(cfg, "horizon", None)
            or getattr(cfg, "n_action_steps", None) or 100
        )
        self.n_calls = 0
        self._accepts_noise = "noise" in inspect.signature(
            self.policy.predict_action_chunk
        ).parameters
        self._own = _ProcessorEpisode(self, seed)

    def seed(self, seed: int) -> None:
        self._own.set_seed(seed)

    def reset(self) -> None:
        self._own.reset()
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def observe(self, obs: Observation) -> None:
        self._own.observe(obs)

    def predict(self, obs: Observation) -> np.ndarray:
        return self._own.predict(obs)

    def episode(self, seed: int) -> _ProcessorEpisode:
        return _ProcessorEpisode(self, seed)

    def _image_tensor(self, image: Any):
        torch = self.torch
        frame = np.asarray(image)
        if frame.ndim == 4 and frame.shape[0] == 1:  # a vector env's leading 1
            frame = frame[0]
        if frame.ndim != 3:
            raise ValueError(f"expected an HWC image, got shape {frame.shape}")
        if frame.shape[-1] in (1, 3):
            frame = np.transpose(frame, (2, 0, 1))
        tensor = torch.as_tensor(np.ascontiguousarray(frame)).float()
        if float(tensor.max()) > 1.5:
            tensor = tensor / 255.0
        return tensor

    def _state_tensor(self, state: Any):
        array = np.asarray(state, dtype=np.float32).reshape(-1)
        return self.torch.as_tensor(array)

    def encode(self, obs: Observation) -> dict:
        """One observation as the policy's preprocessor returns it, with a batch dim."""
        images = {str(key): value for key, value in dict(obs.extra.get("images") or {}).items()}
        if obs.image is not None and self.image_keys[0] not in images:
            # The first camera, under the env's name or already renamed.
            source = next((key for key, dest in self.rename.items() if dest == self.image_keys[0]),
                          self.image_keys[0])
            images.setdefault(source, obs.image)
        for source, dest in self.rename.items():
            if source in images and dest not in images:
                images[dest] = images.pop(source)
        missing = [key for key in self.image_keys if key not in images]
        if missing:
            raise ValueError(
                f"{self.policy_path} expects images {missing}; the observation has "
                f"{sorted(images) or 'none'}. Pass them on Observation.extra['images'] "
                "or set rename=."
            )
        raw: dict[str, Any] = {
            key: self._image_tensor(images[key]) for key in self.image_keys
        }
        raw[self.state_key] = self._state_tensor(obs.state)
        instruction = obs.instruction if obs.instruction is not None else self.default_task
        if instruction is not None:
            raw["task"] = instruction
        with self._pre_lock:
            return self.pre(raw)

    def _noise(self, generator, batch: int):
        if not self._accepts_noise:
            return None
        # Drawn on CPU from the episode's generator, then moved: a CUDA
        # generator cannot fill a CPU tensor, and the reverse fails too.
        return self.torch.randn(
            batch, self.horizon, self.noise_dim, generator=generator,
        ).to(self.device)

    def _forward(self, batch: dict, noise) -> Any:
        kwargs = {"noise": noise} if noise is not None else {}
        out = self.policy.predict_action_chunk(batch, **kwargs)
        return self.post(out) if self.post is not None else out

    def predict_batch(self, episodes: list[_ProcessorEpisode]) -> list[np.ndarray]:
        torch = self.torch
        self.n_calls += len(episodes)
        with torch.no_grad():
            sample = episodes[0].history[-1]
            keys = [key for key, value in sample.items() if hasattr(value, "shape")]
            if self.n_obs_steps == 1:
                batch = {
                    key: torch.cat([ep.history[-1][key] for ep in episodes], dim=0) for key in keys
                }
            else:
                batch = {
                    key: torch.cat([
                        torch.stack([step[key] for step in ep.history], dim=1) for ep in episodes
                    ])
                    for key in keys
                }
            # Language, once the preprocessor has not already turned it into tokens.
            for key, value in sample.items():
                if hasattr(value, "shape"):
                    continue
                batch[key] = [ep.history[-1][key] for ep in episodes]
            if self._accepts_noise:
                noise = torch.cat([ep.noise(self) for ep in episodes])
            else:
                noise = None
                # The policy draws its own noise. One episode can be seeded so
                # request n is the same for every strategy. A batched forward
                # draws once for the whole batch, which is a different sequence;
                # Diffusion Policy does not come through this path.
                if len(episodes) == 1:
                    torch.manual_seed(episodes[0].draw_seed())
            out = self._forward(batch, noise)
        rows = out
        if isinstance(rows, dict):
            rows = rows["action"]
        if hasattr(rows, "detach"):
            rows = rows.detach().float().cpu().numpy()
        array = np.asarray(rows, dtype=float)
        if array.ndim == 2:  # one episode came back without a batch dim
            array = array[None]
        return [
            self._check(chunk_array(row, horizon=self.horizon, action_dim=self.action_dim))
            for row in array
        ]


class _ProcessorEpisode(Backend):
    """One episode's history and noise for a :class:`_ProcessorBackend`."""

    def __init__(self, parent: _ProcessorBackend, seed: int = 0):
        self.parent = parent
        self.horizon = parent.horizon
        self.action_dim = parent.action_dim
        self.rate_hz = parent.rate_hz
        self.history: deque = deque(maxlen=parent.n_obs_steps)
        self._history_tick: int | None = None
        self.generator = parent.torch.Generator(device="cpu")
        self._seed = int(seed)
        self.reset()

    def set_seed(self, seed: int) -> None:
        self._seed = int(seed)
        self.generator.manual_seed(self._seed)

    def reset(self) -> None:
        self.history.clear()
        self._history_tick = None
        self.generator.manual_seed(self._seed)

    def draw_seed(self) -> int:
        """One integer from this episode's generator, so request n is paired."""
        torch = self.parent.torch
        return int(torch.randint(0, 2**31 - 1, (), generator=self.generator))

    def noise(self, parent: _ProcessorBackend):
        return parent._noise(self.generator, 1)

    def observe(self, obs: Observation) -> None:
        if self._history_tick == obs.tick:
            return
        encoded = self.parent.encode(obs)
        if not self.history:
            for _ in range(self.parent.n_obs_steps):
                self.history.append(encoded)
        else:
            self.history.append(encoded)
        self._history_tick = obs.tick

    def predict(self, obs: Observation) -> np.ndarray:
        self.observe(obs)
        return self.parent.predict_batch([self])[0]
