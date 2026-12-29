"""The unified LeRobot backend: pins, deprecation, chunk shaping, ACT batching.

Nothing here loads a checkpoint or opens a network connection.
"""

from __future__ import annotations

import contextlib

import numpy as np
import pytest

from jetlag.backends.lerobot import (
    PINS,
    SMOLVLA_LIBERO,
    SMOLVLA_LIBERO_REVISION,
    chunk_array,
    policy_family,
    resolve_pin,
)
from jetlag.backends.lerobot_act import (
    ACT_ALOHA_REVISION,
    ACT_ALOHA_TRANSFER_CUBE,
    LeRobotACTBackend,
)
from jetlag.backends.lerobot_diffusion import DIFFUSION_PUSHT, DIFFUSION_PUSHT_REVISION
from jetlag.bench import LIBERO_REFERENCE, PROTOCOLS, _libero_protocol
from jetlag.types import Observation


def test_known_checkpoints_are_pinned_and_the_libero_protocol_uses_the_pin():
    assert resolve_pin(ACT_ALOHA_TRANSFER_CUBE, None) == ACT_ALOHA_REVISION
    assert resolve_pin(DIFFUSION_PUSHT, None) == DIFFUSION_PUSHT_REVISION
    assert resolve_pin(SMOLVLA_LIBERO, None) == SMOLVLA_LIBERO_REVISION
    assert resolve_pin(SMOLVLA_LIBERO, "main") == "main"
    assert resolve_pin("lerobot/pi0_base", None) is None
    protocol = _libero_protocol(0.5)
    assert protocol.policy == SMOLVLA_LIBERO
    assert protocol.policy_revision == PINS[SMOLVLA_LIBERO]
    assert protocol.k == 10 and protocol.task == "libero_spatial"
    assert protocol.admission is not None and protocol.admission.published == 0.5
    assert set(protocol.seeds).isdisjoint(protocol.admission.seeds)


def test_libero_protocol_is_registered_with_the_measured_reference():
    protocol = PROTOCOLS["libero/v1"]
    assert LIBERO_REFERENCE == 0.90
    assert protocol.admission is not None
    assert protocol.admission.published == LIBERO_REFERENCE
    assert protocol.admission.strategy == "receding_horizon"
    assert protocol.admission.latency_ms == 0.0
    # The seeds the reference was matched on. Earlier runs on 0-199 used a driver
    # that always started from initial state 0, so they must not be reused.
    assert protocol.admission.seeds == range(300, 400)
    assert set(protocol.admission.seeds).isdisjoint(range(0, 200))
    # Every seed is a real initial state (50 per LIBERO-Spatial task, 10 tasks), and
    # the comparison grid never meets an initial state used for validation.
    trials = {s // 10 for s in protocol.admission.seeds}
    assert max(trials) < 50
    assert trials.isdisjoint({s // 10 for s in protocol.seeds})


@pytest.mark.parametrize(
    ("path", "family"),
    [
        (ACT_ALOHA_TRANSFER_CUBE, "act"),
        ("local/act_my_task", "act"),
        (DIFFUSION_PUSHT, "diffusion"),
        ("lerobot/diffusion_pusht", "diffusion"),
        (SMOLVLA_LIBERO, "generic"),
        ("lerobot/pi0_base", "generic"),
        ("lerobot/pi05_libero", "generic"),
        ("outputs/actor", "generic"),
    ],
)
def test_policy_family_from_the_name(path, family):
    assert policy_family(path) == family


def test_chunk_array_drops_padding_and_a_leading_batch():
    padded = np.arange(50 * 32, dtype=float).reshape(1, 50, 32)
    out = chunk_array(padded, horizon=50, action_dim=7)
    assert out.shape == (50, 7)
    assert np.array_equal(out, padded[0, :, :7])


def test_chunk_array_reads_an_action_mapping_and_rejects_a_short_chunk():
    out = chunk_array({"action": np.ones((10, 7))}, horizon=10, action_dim=7)
    assert out.shape == (10, 7)
    with pytest.raises(ValueError):
        chunk_array(np.ones((4, 7)), horizon=10, action_dim=7)


def test_policy_types_are_not_required_when_lerobot_is_absent(monkeypatch):
    import builtins

    real = builtins.__import__

    def block(name, *args, **kwargs):
        if name == "lerobot" or name.startswith("lerobot."):
            raise ImportError("no lerobot")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    from jetlag.backends.lerobot import _peek_type, _register_policy_types

    _register_policy_types()
    assert _peek_type("lerobot/smolvla_libero", "abc") is None


def test_deprecated_classes_warn_before_they_import_torch(monkeypatch):
    import builtins

    real = builtins.__import__

    def block(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("blocked")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.warns(DeprecationWarning, match="LeRobotBackend"):
        with pytest.raises(ImportError):
            LeRobotACTBackend()
    from jetlag.backends.lerobot_diffusion import LeRobotDiffusionBackend

    with pytest.warns(DeprecationWarning, match="LeRobotBackend"):
        with pytest.raises(ImportError):
            LeRobotDiffusionBackend()


class _Tensor:
    """Enough of a tensor for the ACT batch path, backed by a numpy array."""

    def __init__(self, array):
        self.a = np.asarray(array)

    def __getitem__(self, item):
        return _Tensor(self.a[item])

    def to(self, _device):
        return self

    def squeeze(self, axis=None):
        return _Tensor(np.squeeze(self.a, axis=axis))

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    @property
    def shape(self):
        return self.a.shape


class _Torch:
    def as_tensor(self, array):
        return _Tensor(array)

    def cat(self, tensors, dim=0):
        return _Tensor(np.concatenate([t.a for t in tensors], axis=dim))

    def no_grad(self):
        return contextlib.nullcontext()


def test_act_batch_matches_one_at_a_time_and_stacks_the_batch():
    seen = []

    class Policy:
        def predict_action_chunk(self, batch):
            state = batch["observation.state"].a
            seen.append(state.shape[0])
            # (B, 4, 2): the chunk is the state, repeated.
            return _Tensor(np.repeat(state[:, None, :], 4, axis=1))

    parent = object.__new__(LeRobotACTBackend)
    parent.torch = _Torch()
    parent.device = "cpu"
    parent.state_key = "observation.state"
    parent.image_key = "observation.images.top"
    parent.manual_normalization = False
    parent.policy = Policy()
    parent.horizon, parent.action_dim = 4, 2
    parent.n_calls = 0

    obs = [
        Observation(tick=0, state=np.array([float(i), 0.0]))
        for i in range(2)
    ]
    alone = parent.predict(obs[0])
    episodes = [parent.episode(i) for i in range(2)]
    for ep, one in zip(episodes, obs, strict=True):
        ep.observe(one)
    batched = parent.predict_batch(episodes)

    assert seen == [1, 2]  # the single predict, then the batch of two
    assert alone.shape == (4, 2)
    assert np.array_equal(batched[0], np.repeat(obs[0].state[None, :], 4, axis=0))
    assert np.array_equal(batched[1][0], obs[1].state)
    assert parent.n_calls == 1 + 2
