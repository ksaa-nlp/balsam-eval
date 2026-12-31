"""Judges that search the web, through their own provider, before they score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Optional
from urllib.parse import urlsplit

import requests

from src.adapters.chat._provider_utils import EmptyGenerationError

if TYPE_CHECKING:
    from src.llm_judger.base_llm_judge import ModelConfig

MAX_SEARCHES = 3
MAX_CONTINUATIONS = 5
TIMEOUT_SECONDS = 600

_PROVIDER_BY_HOST = {
    "api.openai.com": "openai",
    "api.anthropic.com": "anthropic",
}
_PROVIDERS = ("openai", "anthropic")


@dataclass
class SearchReply:
    """A judge's reply and the pages its searches returned."""

    text: str
    sources: list[dict[str, str]]


def search_provider(provider: str, endpoint_url: Optional[str]) -> Optional[str]:
    """Whose web search a judge can use, or None."""
    if not endpoint_url:
        return provider if provider in _PROVIDERS else None
    return _PROVIDER_BY_HOST.get(urlsplit(endpoint_url).hostname or "")


def _supported_provider(config: ModelConfig) -> str:
    """Refuse a judge that would score without searching."""
    provider = search_provider(config.provider, config.endpoint_url)
    if provider is None:
        raise ValueError(f"Judge {config.name} has no web search")
    return provider


def _post(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(url, headers=headers, json=body, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    data: dict[str, Any] = response.json()
    return data


def _sources(pages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Each page once, in the order found."""
    found = {
        page["url"]: {"url": page["url"], "title": page.get("title") or ""}
        for page in pages
        if page.get("url")
    }
    return list(found.values())


class SearchingJudge:
    """Asks a judge once, and accepts its reply only when it searched."""

    def __init__(self, config: ModelConfig, max_tokens: int):
        provider = _supported_provider(config)
        self._model = config.name
        self._sites = config.web_search_sites or []
        self._max_tokens = max_tokens
        self._api_key = config.api_key or ""
        if not config.api_key:
            raise ValueError(f"Judge {config.name} needs an API key to search the web")
        self._ask = {
            "openai": self._ask_openai,
            "anthropic": self._ask_anthropic,
        }[provider]

    def generate(self, prompt: str) -> SearchReply:
        """The judge's JSON answer and its sources."""
        text, searches = self._ask(prompt)
        if not searches:
            raise EmptyGenerationError(f"Judge {self._model} answered without searching the web")
        # Searching models write around the JSON object they were asked for.
        return SearchReply(
            text=text[text.find("{"):text.rfind("}") + 1],
            sources=_sources(page for pages in searches for page in pages),
        )

    # Each _ask_* returns the reply's text and, for every completed search, the pages it found.

    def _ask_openai(self, prompt: str) -> tuple[str, list[list[dict[str, Any]]]]:
        tool: dict[str, Any] = {"type": "web_search"}
        if self._sites:
            tool["filters"] = {"allowed_domains": self._sites}
        data = _post(
            "https://api.openai.com/v1/responses",
            {"Authorization": f"Bearer {self._api_key}"},
            {
                "model": self._model,
                "input": prompt,
                "tools": [tool],
                "tool_choice": "required",
                "max_tool_calls": MAX_SEARCHES,
                "max_output_tokens": self._max_tokens,
                "include": ["web_search_call.action.sources"],
                # This API keeps benchmark questions on OpenAI's side unless told not to.
                "store": False,
            },
        )
        output = data.get("output") or []
        text = "".join(
            part.get("text") or ""
            for item in output
            if item.get("type") == "message"
            for part in item.get("content") or []
        )
        actions = [
            item.get("action") or {}
            for item in output
            if item.get("type") == "web_search_call" and item.get("status") == "completed"
        ]
        return text, [
            action.get("sources") or [] for action in actions if action.get("type") == "search"
        ]

    def _ask_anthropic(self, prompt: str) -> tuple[str, list[list[dict[str, Any]]]]:
        tool: dict[str, Any] = {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": MAX_SEARCHES,
        }
        if self._sites:
            tool["allowed_domains"] = self._sites
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        text = ""
        searches = []
        for _ in range(1 + MAX_CONTINUATIONS):
            data = _post(
                "https://api.anthropic.com/v1/messages",
                {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"},
                {
                    "model": self._model,
                    "max_tokens": self._max_tokens,
                    "messages": messages,
                    "tools": [tool],
                },
            )
            content = data.get("content") or []
            for block in content:
                if block.get("type") == "text":
                    text += block["text"]
                elif block.get("type") == "web_search_tool_result":
                    # A failed search holds one error object here instead of a list.
                    if isinstance(block.get("content"), list):
                        searches.append(block["content"])
                    text = ""
            if data.get("stop_reason") != "pause_turn":
                break
            messages.append({"role": "assistant", "content": content})
        return text, searches
