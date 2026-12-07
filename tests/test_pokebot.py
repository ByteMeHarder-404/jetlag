"""PokeBot request building and response parsing, with no network.

These are the parts that can be got right before spending a single call. The
response shapes below are built from the published schema, so they verify that
the client agrees with the documentation — not that the documentation is right.
The first real call is still the test of that, which is why the parser's error
messages say what it actually received.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from jetlag import Observation
from jetlag.backends.pokebot import (
    build_payload,
    encode_image,
    load_api_key,
    parse_chunk,
)


def _have_image_encoder() -> bool:
    for name in ("PIL", "imageio"):
        try:
            __import__(name)
            return True
        except ImportError:
            pass
    return False


# Encoding a frame needs Pillow or imageio, which come with the [api] extra,
# not the NumPy-only core. Skip rather than fail on a core-only install.
needs_image_encoder = pytest.mark.skipif(
    not _have_image_encoder(), reason="needs Pillow or imageio: pip install jetlag[api]"
)

HORIZON, DIM = 40, 8


def pose_obs(tick: int = 0, instruction: str = "pick up the cup") -> Observation:
    state = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0, 0.5])
    image = np.full((48, 64, 3), 120, dtype=np.uint8)
    return Observation(tick=tick, state=state, image=image, instruction=instruction)


def response_with(actions: np.ndarray) -> dict:
    """A response body shaped as the published schema describes."""
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "execute_actions",
                                "arguments": json.dumps({"output": actions.tolist()}),
                            },
                        }
                    ],
                }
            }
        ]
    }


# --- parsing -----------------------------------------------------------------


def test_parses_a_well_formed_chunk():
    actions = np.arange(HORIZON * DIM, dtype=float).reshape(HORIZON, DIM)
    np.testing.assert_allclose(parse_chunk(response_with(actions)), actions)


def test_accepts_arguments_already_decoded():
    """Some gateways decode the tool-call arguments for you."""
    actions = np.zeros((HORIZON, DIM))
    payload = response_with(actions)
    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = {
        "output": actions.tolist()
    }
    assert parse_chunk(payload).shape == (HORIZON, DIM)


def test_picks_the_execute_actions_tool_call():
    actions = np.ones((HORIZON, DIM))
    payload = response_with(actions)
    payload["choices"][0]["message"]["tool_calls"].insert(
        0, {"function": {"name": "something_else", "arguments": "{}"}}
    )
    np.testing.assert_allclose(parse_chunk(payload), actions)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, "no 'choices'"),
        ({"choices": []}, "empty 'choices'"),
        ({"choices": [{"message": {"content": "I cannot do that"}}]}, "no tool_calls"),
    ],
)
def test_parse_errors_say_what_arrived(payload, expected):
    """A call that cost budget cannot be repeated for free, so the message has
    to carry enough to diagnose it the first time."""
    with pytest.raises(ValueError, match=expected):
        parse_chunk(payload)


def test_rejects_a_chunk_of_the_wrong_width():
    bad = np.zeros((HORIZON, 7))
    with pytest.raises(ValueError, match=r"expected an \(N, 8\) chunk"):
        parse_chunk(response_with(bad))


def test_rejects_non_finite_actions():
    actions = np.zeros((HORIZON, DIM))
    actions[3, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        parse_chunk(response_with(actions))


def test_rejects_unparseable_arguments():
    payload = response_with(np.zeros((HORIZON, DIM)))
    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{oops"
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_chunk(payload)


# --- request building --------------------------------------------------------


@needs_image_encoder
def test_payload_matches_the_published_shape():
    payload = build_payload(pose_obs(), model="poke-aurora-preview")

    assert payload["model"] == "poke-aurora-preview"
    content = payload["messages"][0]["content"]
    kinds = [part["type"] for part in content]
    assert kinds == ["image_url", "text"]

    text = json.loads(content[1]["text"])
    assert text["instruction"] == "pick up the cup"
    assert len(text["state"]) == 8
    assert text["state"][6] == 1.0  # qw, xyzw order


@needs_image_encoder
def test_payload_embeds_the_image_as_a_data_url():
    content = build_payload(pose_obs())["messages"][0]["content"]
    url = content[0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert len(url) > 100


def test_state_must_be_eight_dimensional():
    obs = Observation(tick=0, state=np.zeros(7), image=np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="expects an 8-D state"):
        build_payload(obs)


def test_a_camera_frame_is_required():
    obs = Observation(tick=0, state=np.zeros(8))
    with pytest.raises(ValueError, match="needs a camera frame"):
        build_payload(obs)


def test_overlong_instructions_are_rejected_before_sending():
    """Better to fail locally than to spend a call discovering the limit."""
    obs = Observation(
        tick=0,
        state=np.zeros(8),
        image=np.zeros((4, 4, 3), dtype=np.uint8),
        instruction="x" * 5000,
    )
    with pytest.raises(ValueError, match="limit is 4096"):
        build_payload(obs)


@needs_image_encoder
def test_encode_image_accepts_chw_and_float():
    chw = np.zeros((3, 16, 16), dtype=np.uint8)
    assert encode_image(chw).startswith("data:image/png;base64,")

    as_float = np.ones((16, 16, 3), dtype=np.float32)
    assert encode_image(as_float).startswith("data:image/png;base64,")


# --- key handling ------------------------------------------------------------


def test_key_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("POKEBOT_API_KEY", "  secret-value  ")
    assert load_api_key("/nonexistent/path") == "secret-value"


def test_missing_key_explains_where_it_belongs(monkeypatch, tmp_path):
    monkeypatch.delenv("POKEBOT_API_KEY", raising=False)
    with pytest.raises(FileNotFoundError, match="outside the repository"):
        load_api_key(tmp_path / "no-key-here")


def test_empty_key_file_is_rejected(monkeypatch, tmp_path):
    monkeypatch.delenv("POKEBOT_API_KEY", raising=False)
    path = tmp_path / "api_key"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="is empty"):
        load_api_key(path)


def test_repr_never_contains_the_key(monkeypatch):
    """A key pasted into a traceback or a notebook output is a leaked key."""
    pytest.importorskip("httpx")
    monkeypatch.setenv("POKEBOT_API_KEY", "sk-do-not-leak-me")
    from jetlag.backends.pokebot import PokeBotBackend

    backend = PokeBotBackend()
    try:
        assert "do-not-leak-me" not in repr(backend)
        assert "poke-aurora-preview" in repr(backend)
    finally:
        backend.close()

