"""LazyFrame: rendered on read, cached, and never stale.

The equivalence with eager rendering in real ALOHA needs MuJoCo and the
checkpoint, so it is checked by ``scripts/check_lazy_render.py`` on Kaggle.
These cover the contract that makes that equivalence possible.
"""

from __future__ import annotations

import numpy as np
import pytest

from jetlag import Observation
from jetlag.sim.env import LazyFrame


class FakeSim:
    """A clock and a renderer that counts its calls."""

    def __init__(self):
        self.tick = 0
        self.renders = 0

    def render(self):
        self.renders += 1
        return np.full((4, 6, 3), self.tick, dtype=np.uint8)

    def frame(self):
        return LazyFrame(self.render, self.tick, lambda: self.tick, shape=(4, 6, 3))


def test_nothing_is_rendered_until_read():
    sim = FakeSim()
    frames = [sim.frame() for _ in range(10)]
    assert sim.renders == 0
    assert frames[0].shape == (4, 6, 3) and frames[0].ndim == 3  # metadata needs no render


def test_reading_renders_once_and_caches():
    sim = FakeSim()
    frame = sim.frame()
    a = np.asarray(frame)
    b = np.asarray(frame)
    assert sim.renders == 1
    assert a.shape == (4, 6, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)


def test_a_stale_frame_raises_instead_of_showing_the_wrong_moment():
    sim = FakeSim()
    frame = sim.frame()
    sim.tick += 1  # the environment stepped
    with pytest.raises(RuntimeError, match="moved on"):
        np.asarray(frame)


def test_a_frame_read_in_time_stays_valid_afterwards():
    sim = FakeSim()
    frame = sim.frame()
    first = np.asarray(frame).copy()
    sim.tick += 5
    assert np.array_equal(np.asarray(frame), first), "cached frame must not re-render"
    assert sim.renders == 1


def test_works_inside_an_observation_like_any_array():
    sim = FakeSim()
    sim.tick = 3
    obs = Observation(tick=3, state=np.zeros(2), image=sim.frame())
    assert obs.image is not None
    as_float = np.asarray(obs.image, dtype=np.float32)
    assert as_float.dtype == np.float32 and float(as_float[0, 0, 0]) == 3.0
