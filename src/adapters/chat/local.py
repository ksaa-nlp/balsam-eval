"""Local chat-completions adapter for LM Evaluation Harness multimodal support.

Extends lm-eval's built-in LocalChatCompletion to add image and audio support.
For text-only requests, delegates entirely to the parent implementation.
Multimodal requests process one at a time using inherited model_call()
and parse_generations() machinery.

Works with any OpenAI-compatible endpoint (vLLM, TGI, Ollama, etc.).

Dependencies: lm-eval[api], numpy, soundfile
"""

import base64
import copy
import io
import json
import logging
import os
from functools import cached_property
from typing import Any, Dict, List, Optional, Protocol, Tuple, cast

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from tqdm import tqdm

from lm_eval.api.registry import register_model  # type: ignore[import-untyped]
from lm_eval.models.api_models import JsonChatStr  # type: ignore[import-untyped]
from lm_eval.models.openai_completions import (  # type: ignore[import-untyped]
    LocalChatCompletion,
)
from src.adapters.chat._provider_requests import ProviderChatCompletion
from src.adapters.chat._provider_utils import validate_generation_results

logger = logging.getLogger(__name__)


class _LocalChatRuntime(Protocol):
    """Runtime members omitted by lm-eval's incomplete type declarations."""

    model: str
    base_url: str

    def model_call(self, **kwargs: Any) -> Any:
        """Call chat-completions endpoint."""
        raise NotImplementedError

    def parse_generations(self, response: Any) -> List[str]:
        """Extract generated text from endpoint response."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Audio helpers (self-contained, no external src.* imports)
# ---------------------------------------------------------------------------


def _audio_dicts_to_base64_wav(audio_dicts: List[dict]) -> List[str]:
    """Convert lm-eval audio dicts to base64-encoded WAV strings."""
    results = []
    for audio in audio_dicts:
        array = np.array(audio["array"])
        if array.dtype != np.float32:
            array = array.astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, array, audio["sampling_rate"], format="WAV", subtype="PCM_16")
        results.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return results


def _build_openai_audio_parts(audio_dicts: List[dict]) -> List[dict]:
    """Build OpenAI-format input_audio content parts."""
    return [
        {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}
        for b64 in _audio_dicts_to_base64_wav(audio_dicts)
    ]


def _build_openai_image_parts(images: List[Any]) -> List[dict]:
    """Encode PIL-compatible images as OpenAI image_url content parts."""
    parts = []
    for image in images:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{data}"},
        })
    return parts


def _inject_media_into_messages(
    messages: List[dict], media_parts: List[dict]
) -> List[dict]:
    """Inject media content parts into the last user message."""
    messages = copy.deepcopy(messages)
    if not messages:
        messages.append({"role": "user", "content": []})

    last_user = None
    for msg in reversed(messages):
        if msg.get("role") == "user":
            last_user = msg
            break
    if last_user is None:
        last_user = messages[-1]

    content = last_user.get("content", "")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    elif not isinstance(content, list):
        content = [{"type": "text", "text": str(content)}]

    last_user["content"] = media_parts + content
    last_user.pop("type", None)
    return messages


def _inject_audio_into_messages(
    messages: List[dict], audio_parts: List[dict]
) -> List[dict]:
    """Compatibility wrapper for audio-only callers."""
    return _inject_media_into_messages(messages, audio_parts)


def _parse_chat_prompt(prompt_obj: Any) -> List[Dict[str, Any]]:
    """Parse a prompt object (JsonChatStr or string) into a chat message list."""
    if hasattr(prompt_obj, "prompt"):
        try:
            parsed: List[Dict[str, Any]] = json.loads(prompt_obj.prompt)
            return parsed
        except (json.JSONDecodeError, TypeError):
            return [{"role": "user", "content": str(prompt_obj.prompt)}]
    if isinstance(prompt_obj, str):
        try:
            parsed = json.loads(prompt_obj)
            if isinstance(parsed, list):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
        return [{"role": "user", "content": prompt_obj}]
    return [{"role": "user", "content": str(prompt_obj)}]


def _has_audio(requests: list) -> bool:
    """Check if any request contains audio data in auxiliary_args."""
    return any(
        len(req.args) > 2
        and isinstance(req.args[2], dict)
        and "audio" in req.args[2]
        for req in requests
        if hasattr(req, "args")
    )


def _has_multimodal(requests: list) -> bool:
    """Check if any request contains image or audio auxiliary data."""
    return any(
        len(req.args) > 2
        and isinstance(req.args[2], dict)
        and bool(req.args[2].get("visual") or req.args[2].get("audio"))
        for req in requests
        if hasattr(req, "args")
    )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


@register_model("local-adapter")
class LocalAudioLM(ProviderChatCompletion):
    """Local OpenAI-compatible chat-completions adapter with audio support.

    Inherits all text-only functionality from lm-eval's LocalChatCompletion
    (payload creation, response parsing, async batching).
    Overrides generate_until() only when audio is present.
    """

    MULTIMODAL = True

    def __init__(
        self,
        base_url: Optional[str] = None,
        tokenizer_backend: Optional[str] = None,
        tokenized_requests: bool = False,
        **kwargs: Any,
    ):
        base_url = base_url or os.environ.get("BASE_URL")
        super().__init__(
            base_url=base_url,  # pyright: ignore[reportCallIssue]
            tokenizer_backend=tokenizer_backend,  # pyright: ignore[reportCallIssue]
            tokenized_requests=tokenized_requests,  # pyright: ignore[reportCallIssue]
            **kwargs,
        )
        runtime = cast(_LocalChatRuntime, self)
        logger.info(
            "Initialized LocalAudioLM with model '%s' at %s",
            runtime.model,
            runtime.base_url,
        )

    @cached_property
    def api_key(self) -> str:
        """Read OPENAI_API_KEY lazily so callers can override it per instance."""
        return os.environ.get("OPENAI_API_KEY", "")

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #

    def generate_until(
        self, requests: list, disable_tqdm: bool = False
    ) -> List[str]:
        if not requests:
            return []

        if not _has_multimodal(requests):
            result: List[str] = super().generate_until(
                requests,
                disable_tqdm=disable_tqdm,  # pyright: ignore[reportCallIssue]
            )
            return validate_generation_results(result, len(requests), "Local Chat")

        runtime = cast(_LocalChatRuntime, self)
        results: List[str] = []
        for req in tqdm(
            requests,
            desc=f"Generating {runtime.model}",
            disable=disable_tqdm,
        ):
            prompt_obj = req.args[0]
            gen_kwargs = req.args[1] if len(req.args) > 1 else {}
            aux = req.args[2] if len(req.args) > 2 else {}
            images = aux.get("visual") if isinstance(aux, dict) else None
            audio_dicts = aux.get("audio") if isinstance(aux, dict) else None

            messages = _parse_chat_prompt(prompt_obj)

            media_parts = []
            if images:
                media_parts.extend(_build_openai_image_parts(images))
            if audio_dicts:
                media_parts.extend(_build_openai_audio_parts(audio_dicts))
            if media_parts:
                messages = _inject_media_into_messages(messages, media_parts)

            chat_str = JsonChatStr(json.dumps(messages))
            response = runtime.model_call(
                messages=[chat_str],
                generate=True,
                gen_kwargs=copy.deepcopy(gen_kwargs),
            )
            parsed = runtime.parse_generations(response)
            results.extend(validate_generation_results(parsed, 1, "Local Chat"))

        assert len(results) == len(requests), (
            f"Result count mismatch: {len(results)} vs {len(requests)}"
        )
        return validate_generation_results(results, len(requests), "Local Chat")

    # ------------------------------------------------------------------ #
    # Loglikelihood stubs
    # ------------------------------------------------------------------ #

    def loglikelihood(
        self, requests: list, **kwargs: Any
    ) -> List[Tuple[float, bool]]:
        raise NotImplementedError(
            "Local Chat API does not support loglikelihood"
        )

    def loglikelihood_rolling(
        self, requests: list, disable_tqdm: bool = False
    ) -> List[float]:
        raise NotImplementedError(
            "Local Chat API does not support loglikelihood_rolling"
        )


class LocalEvaluationLM(LocalAudioLM):
    """The model under test on an OpenAI-compatible endpoint, audio included."""

    def generate_until(
        self, requests: list, disable_tqdm: bool = False
    ) -> List[str]:
        if _has_audio(requests):
            return super().generate_until(
                requests,
                disable_tqdm=disable_tqdm,  # pyright: ignore[reportCallIssue]
            )
        # LocalAudioLM rejects empty replies; here they must be scored as wrong answers.
        result: List[str] = LocalChatCompletion.generate_until(
            self,
            requests,
            disable_tqdm=disable_tqdm,  # pyright: ignore[reportCallIssue]
        )
        return result
