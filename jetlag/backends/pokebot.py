"""PokeBot RoboAPI (Poke-Aurora) as a chunk backend.

A production world-action model behind an HTTP API: one wrist-camera frame, an
instruction and an 8-D pose go in; a 40 x 8 chunk of absolute flange targets at
30 Hz comes out, about 1.33 seconds of motion. The API returns actions only —
no predicted frames, and no control over the horizon, the denoising steps or
the sampling noise.

That last point decides what this backend is for. Real-time chunking proper
constrains the already-committed prefix *inside* the denoising process, which
needs access to the sampler. A black box offers none, so the only thing
available from outside is the client-side approximation in
:class:`~jetlag.executor.strategies.LatencyAwareBlend`. What this backend
demonstrates is the library driving a real production API, with real network
latency, and measuring the seam quality of its output.

Written against the published API schema. Request building and response
parsing are separate pure functions, tested offline against recorded
responses.

Usage is metered and subject to PokeBot's terms. Wrap this in a
:class:`~jetlag.backends.recording.RecordedBackend` with a
:class:`~jetlag.backends.recording.CallBudget`; never call it in a loop
that has not been rehearsed against a replay.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..types import Observation
from .base import Backend

__all__ = ["PokeBotBackend", "build_payload", "parse_chunk", "encode_image", "load_api_key"]

DEFAULT_BASE_URL = "https://api.pokebot.com/v1"
DEFAULT_MODEL = "poke-aurora-preview"
DEFAULT_KEY_PATH = "~/.pokebot/api_key"
STATE_LAYOUT = ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")


def load_api_key(path: str | Path = DEFAULT_KEY_PATH) -> str:
    """Read the API key from disk, or from ``POKEBOT_API_KEY``.

    The key is never logged, never written into a recording, and never put in a
    URL. It is read from outside the repository on purpose, so that nothing in
    the project tree can contain it even by accident.
    """
    env = os.environ.get("POKEBOT_API_KEY")
    if env:
        return env.strip()
    key_path = Path(path).expanduser()
    if not key_path.exists():
        raise FileNotFoundError(
            f"no API key at {key_path} and POKEBOT_API_KEY is unset. "
            "The key belongs outside the repository."
        )
    key = key_path.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"{key_path} is empty")
    return key


def encode_image(image: np.ndarray, fmt: str = "PNG") -> str:
    """Encode an HWC uint8 array as a base64 data URL.

    Tries Pillow, then imageio. Both are optional dependencies, so the error
    says what to install rather than failing on an import line.
    """
    array = np.asarray(image)
    if array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))  # CHW -> HWC
    if array.dtype != np.uint8:
        array = np.clip(array * (255.0 if array.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)

    buffer = io.BytesIO()
    try:
        from PIL import Image  # noqa: PLC0415

        Image.fromarray(array).save(buffer, format=fmt)
    except ImportError:
        try:
            import imageio.v3 as iio  # noqa: PLC0415

            buffer.write(iio.imwrite("<bytes>", array, extension=f".{fmt.lower()}"))
        except ImportError as exc:
            raise ImportError(
                "encoding an image needs Pillow or imageio: pip install pillow"
            ) from exc

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/{fmt.lower()};base64,{encoded}"


def build_payload(
    obs: Observation,
    model: str = DEFAULT_MODEL,
    default_instruction: str = "",
) -> dict[str, Any]:
    """Build the OpenAI-compatible request body for one observation.

    Pure: no network, no key, no clock. Separated from the HTTP call so that
    the shape of the request can be tested on a laptop.
    """
    state = np.asarray(obs.state, dtype=float).ravel()
    if state.shape != (8,):
        raise ValueError(
            f"Poke-Aurora expects an 8-D state {STATE_LAYOUT}, got shape {state.shape}"
        )
    if obs.image is None:
        raise ValueError("Poke-Aurora needs a camera frame; obs.image is None")

    instruction = obs.instruction or default_instruction
    if len(instruction) > 4096:
        raise ValueError(f"instruction is {len(instruction)} chars; the limit is 4096")

    text = json.dumps({"instruction": instruction, "state": [float(v) for v in state]})
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": encode_image(obs.image)}},
                    {"type": "text", "text": text},
                ],
            }
        ],
    }


def parse_chunk(payload: dict[str, Any]) -> np.ndarray:
    """Pull the ``(40, 8)`` action chunk out of a response body.

    The actions arrive as arguments to a tool call named ``execute_actions``,
    JSON-encoded inside a string. Each failure mode gets its own message,
    because "KeyError: 'choices'" tells you nothing when a call cost real
    budget and cannot be repeated for free.
    """
    try:
        choices = payload["choices"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"no 'choices' in response; keys were {_keys(payload)}") from exc
    if not choices:
        raise ValueError("response contained an empty 'choices' list")

    message = choices[0].get("message", {})
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        raise ValueError(
            "no tool_calls in the response message; "
            f"message keys were {_keys(message)}. Content: {str(message.get('content'))[:200]}"
        )

    call = next(
        (c for c in tool_calls if c.get("function", {}).get("name") == "execute_actions"),
        tool_calls[0],
    )
    arguments = call.get("function", {}).get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"tool call arguments were not valid JSON: {arguments[:200]}") from exc
    if not isinstance(arguments, dict) or "output" not in arguments:
        raise ValueError(f"no 'output' in tool call arguments; keys were {_keys(arguments)}")

    actions = np.asarray(arguments["output"], dtype=float)
    if actions.ndim != 2 or actions.shape[1] != 8:
        raise ValueError(f"expected an (N, 8) chunk, got shape {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("chunk contained non-finite values")
    return actions


def _keys(obj: Any) -> list[str]:
    return sorted(obj) if isinstance(obj, dict) else [f"<{type(obj).__name__}>"]


class PokeBotBackend(Backend):
    """Poke-Aurora over HTTP.

    Args:
        api_key: The key. ``None`` reads it from ``key_path`` or the
            environment.
        key_path: Where to look for the key.
        base_url: API root.
        model: Model id.
        instruction: Default instruction when an observation carries none.
        timeout: Per-request timeout in seconds.
        max_retries: Retries for 429 and 5xx only. Never retries a 4xx, which
            would spend budget repeating a request that cannot succeed.
    """

    def __init__(
        self,
        api_key: str | None = None,
        key_path: str | Path = DEFAULT_KEY_PATH,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        instruction: str = "",
        timeout: float = 60.0,
        max_retries: int = 2,
        horizon: int = 40,
    ):
        import httpx  # noqa: PLC0415 — optional dependency

        self._httpx = httpx
        self._key = api_key or load_api_key(key_path)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.instruction = instruction
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.horizon = int(horizon)
        self.action_dim = 8
        self.rate_hz = 30.0
        self.n_calls = 0
        self.last_request_id: str | None = None
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __repr__(self) -> str:
        # Never render the key, not even partially.
        return f"PokeBotBackend(model={self.model!r}, calls={self.n_calls})"

    def predict(self, obs: Observation) -> np.ndarray:
        httpx = self._httpx
        payload = build_payload(obs, model=self.model, default_instruction=self.instruction)

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post("/chat/completions", json=payload)
            except httpx.RequestError as exc:  # transport failure: nothing was metered
                last_error = exc
                if attempt == self.max_retries:
                    raise
                continue

            self.n_calls += 1
            self.last_request_id = response.headers.get("X-Request-ID")

            if response.status_code in (429, 500, 502, 503, 504):
                last_error = RuntimeError(
                    f"{response.status_code} from PokeBot: {response.text[:200]}"
                )
                if attempt == self.max_retries:
                    raise last_error
                continue

            if response.status_code >= 400:
                # A 4xx will not succeed on retry; failing fast protects budget.
                raise RuntimeError(
                    f"{response.status_code} from PokeBot (not retried): {response.text[:300]}"
                )

            actions = parse_chunk(response.json())
            self.horizon, self.action_dim = int(actions.shape[0]), int(actions.shape[1])
            return actions

        raise RuntimeError(f"PokeBot request failed after retries: {last_error}")
