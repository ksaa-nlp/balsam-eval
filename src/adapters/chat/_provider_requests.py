"""Requests to OpenAI-compatible providers, which differ in the settings and pace they accept."""

import asyncio
import copy
import logging
import re
import time
from typing import Any, NamedTuple, Optional, cast

import requests
from lm_eval.models.api_models import (  # type: ignore[import-untyped]
    LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER,
)
from lm_eval.models.openai_completions import (  # type: ignore[import-untyped]
    LocalChatCompletion,
)

logger = logging.getLogger(__name__)

ATTEMPTS = 3
# Seconds after which a question is given up instead of asked again.
GIVE_UP_AFTER = 900


class ProviderError(RuntimeError):
    """The provider's own answer to a request that got no usable reply."""


class _Failure(NamedTuple):
    status: Optional[int]
    text: str
    retry_after: Optional[float] = None


def _read(response: requests.Response) -> dict[str, Any] | _Failure:
    """The reply, or why there is none; gateways also put errors inside a 200."""
    status: Optional[int] = response.status_code
    if response.ok:
        try:
            body = response.json()
        except ValueError:
            body = None
        reply: dict[str, Any] = body if isinstance(body, dict) else {}
        choice = (reply.get("choices") or [{}])[0]
        error = reply.get("error") or choice.get("error")
        if choice and not error and choice.get("finish_reason") != "error":
            return reply
        code = error.get("code") if isinstance(error, dict) else None
        status = code if isinstance(code, int) else None
    try:
        retry_after = float(response.headers.get("Retry-After", ""))
    except ValueError:
        retry_after = None
    return _Failure(status, response.text, retry_after)


def _refused_setting(payload: dict[str, Any], failure: _Failure) -> Optional[str]:
    """The setting a refusal names first, if the request can go without it."""
    if failure.status not in (400, 422):
        return None
    needed = {"messages", "model", "max_completion_tokens"}
    # Without its newer name in the answer, the limit itself is what was refused.
    if "max_completion_tokens" not in failure.text:
        needed.add("max_tokens")
    places = {
        match.start(): name
        for name in payload.keys() - needed
        if (match := re.search(rf"\b{re.escape(name)}\b", failure.text))
    }
    return places[min(places)] if places else None


def _without(payload: dict[str, Any], name: str) -> dict[str, Any]:
    rest = {key: value for key, value in payload.items() if key != name}
    if name == "max_tokens" and name in payload:
        rest["max_completion_tokens"] = payload[name]
    return rest


def _pause(failure: _Failure, attempt: int, elapsed: float) -> Optional[float]:
    """Seconds to wait before asking again, or None when asking again can't help."""
    status = failure.status
    if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
        return None
    if "insufficient_quota" in failure.text:
        return None
    if status in (429, 503) and failure.retry_after is not None:
        pause = max(failure.retry_after, attempt)
    elif attempt < ATTEMPTS:
        pause = attempt * (30 if status == 429 else 5)
    else:
        return None
    return pause if elapsed + pause <= GIVE_UP_AFTER else None


class ProviderChatCompletion(LocalChatCompletion):
    """Chat completions that go without a refused setting, wait when told to, and report errors."""

    _refused: frozenset[str] = frozenset()

    def __init__(self, **kwargs: Any):
        # lm-eval's own retries would repeat every wait made here.
        super().__init__(**{**kwargs, "max_retries": 1})

    def _ask(self, payload: dict[str, Any], **options: Any) -> dict[str, Any]:
        lm = cast(Any, self)
        for setting in self._refused:
            payload = _without(payload, setting)
        refused: set[str] = set()
        attempt = 0
        started = time.monotonic()
        while True:
            try:
                result = _read(
                    requests.post(
                        lm.base_url,
                        json=payload,
                        headers=lm.header,
                        verify=lm.verify_certificate,
                        **options,
                    )
                )
            except requests.RequestException as exc:
                result = _Failure(None, str(exc))
            if not isinstance(result, _Failure):
                # Kept only once it worked: a refusal can quote a question that has the same word.
                self._refused |= refused
                return result

            name = _refused_setting(payload, result)
            if name:
                logger.warning("Asking again without '%s': %s", name, result.text[:500])
                refused.add(name)
                payload = _without(payload, name)
                continue

            attempt += 1
            pause = _pause(result, attempt, time.monotonic() - started)
            if pause is None:
                answered = f"answered {result.status}" if result.status else "gave no usable answer"
                raise ProviderError(f"The provider {answered}: {result.text[:500]}")
            logger.warning("Asking again in %.0f s: %s", pause, result.text[:500])
            time.sleep(pause)

    def model_call(
        self,
        messages: Any,
        *,
        generate: bool = True,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Send one request with the payload lm-eval builds for it."""
        lm = cast(Any, self)
        return self._ask(
            lm._create_payload(
                lm.create_message(messages),
                generate=generate,
                gen_kwargs=copy.deepcopy(gen_kwargs),
                seed=lm._seed,
                eos=lm.eos_string,
                **kwargs,
            )
        )

    async def amodel_call(
        self,
        session: Any,
        sem: asyncio.Semaphore,
        messages: Any,
        *,
        generate: bool = True,
        cache_keys: Any = None,
        ctxlens: Any = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> list[str]:
        """Send one of several parallel requests; lm-eval gives these no end-of-text stop."""
        lm = cast(Any, self)
        payload = lm._create_payload(
            lm.create_message(messages),
            generate=generate,
            gen_kwargs=copy.deepcopy(gen_kwargs),
            seed=lm._seed,
            **kwargs,
        )
        async with sem:
            reply = await asyncio.to_thread(self._ask, payload, timeout=lm.timeout)
        return [
            LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER if text is None else text
            for text in lm.parse_generations(reply)
        ]
