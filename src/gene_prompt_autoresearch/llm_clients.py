"""OpenAI-compatible chat clients used for gene-description generation."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Sequence
from typing import Any, Protocol


class ChatClient(Protocol):
    """Minimal interface required by the prompt-generation pipeline."""

    def complete(
        self,
        *,
        messages: Sequence[dict[str, str]],
        model: str,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        """Return one chat completion as plain text."""

    def model_identity(self, model: str) -> dict[str, Any]:
        """Return concrete server model metadata used in runtime manifests."""


class OpenAICompatibleChatClient:
    """Thin OpenAI SDK wrapper with bounded exponential-backoff retries."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 240.0,
        max_retries: int = 5,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 30.0,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if retry_base_seconds < 0 or retry_max_seconds < 0:
            raise ValueError("retry delays must be non-negative")

        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required unless --mock mode is enabled"
            )
        resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The openai package is required for non-mock generation. "
                "Install the project dependencies first."
            ) from exc

        client_kwargs: dict[str, Any] = {
            "api_key": resolved_api_key,
            "timeout": timeout,
            # Retries are handled here so their behavior is visible and testable.
            "max_retries": 0,
        }
        if resolved_base_url:
            client_kwargs["base_url"] = resolved_base_url

        self._client = OpenAI(**client_kwargs)
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds

    def complete(
        self,
        *,
        messages: Sequence[dict[str, str]],
        model: str,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                request: dict[str, Any] = {
                    "model": model,
                    "messages": list(messages),
                    "temperature": temperature,
                }
                if seed is not None:
                    request["seed"] = int(seed)
                if self.max_tokens is not None:
                    request["max_tokens"] = self.max_tokens
                if self.extra_body:
                    request["extra_body"] = self.extra_body
                completion = self._client.chat.completions.create(**request)
                text = completion.choices[0].message.content
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Chat completion returned empty text")
                return text.strip()
            except Exception as exc:  # The SDK exposes several provider errors.
                last_error = exc
                if attempt >= self.max_retries:
                    break
                delay = min(
                    self.retry_base_seconds * (2**attempt),
                    self.retry_max_seconds,
                )
                time.sleep(delay)

        assert last_error is not None
        raise RuntimeError(
            f"Chat completion failed after {self.max_retries + 1} attempts"
        ) from last_error

    def model_identity(self, model: str) -> dict[str, Any]:
        """Return the concrete model metadata exposed by the server."""

        endpoint = "retrieve"
        try:
            value = self._client.models.retrieve(model)
        except Exception as retrieve_error:
            # vLLM exposes GET /v1/models but not GET /v1/models/{model}.
            listing = self._client.models.list()
            candidates = list(getattr(listing, "data", ()))
            value = next(
                (
                    item
                    for item in candidates
                    if getattr(item, "id", None) == model
                ),
                None,
            )
            if value is None:
                raise LookupError(
                    f"Model {model!r} was not present in the server model list"
                ) from retrieve_error
            endpoint = "list"
        if hasattr(value, "model_dump"):
            returned = value.model_dump(mode="json")
        elif isinstance(value, dict):
            returned = dict(value)
        else:
            returned = {
                key: item
                for key, item in vars(value).items()
                if not key.startswith("_")
            }
        return {
            "requested_model": model,
            "identity_endpoint": endpoint,
            "returned": returned,
        }


class MockChatClient:
    """Deterministic local client for exercising the text-generation pipeline."""

    _GENE_PATTERN = re.compile(r"^Gene: (.+)$", re.MULTILINE)
    _SOURCE_DATA_PATTERN = re.compile(
        r"<source_data_json>\n(.*?)\n</source_data_json>", re.DOTALL
    )

    def complete(
        self,
        *,
        messages: Sequence[dict[str, str]],
        model: str,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        del model, temperature, seed
        user_message = next(
            (item["content"] for item in reversed(messages) if item["role"] == "user"),
            "",
        )
        gene_match = self._GENE_PATTERN.search(user_message)
        if gene_match is None:
            raise ValueError("Mock prompt does not contain a Gene field")
        gene = gene_match.group(1).strip()

        source_match = self._SOURCE_DATA_PATTERN.search(user_message)
        if source_match is not None:
            payload = json.loads(source_match.group(1))
            source_texts = [
                str(source.get("text", "")).strip()
                for source in payload.get("sources", [])
                if str(source.get("text", "")).strip()
            ]
            if source_texts:
                return f"{gene}. " + " ".join(source_texts)
        return f"{gene} is a gene with no supplied public functional metadata."

    def model_identity(self, model: str) -> dict[str, Any]:
        return {
            "requested_model": model,
            "returned": {"id": "mock-chat-model", "revision": "deterministic-v1"},
        }
