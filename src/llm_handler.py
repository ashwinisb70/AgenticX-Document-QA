"""Configurable, context-grounded LLM answer generation."""

from __future__ import annotations

import json
import logging
import os
import socket
import urllib.error
import urllib.request
from typing import Any, Callable

from dotenv import load_dotenv


logger = logging.getLogger(__name__)


def _streamlit_secret(name: str) -> str | None:
    """Read a Streamlit secret without making Streamlit a required module."""

    try:
        import streamlit as st

        value = st.secrets.get(name)
        return value if isinstance(value, str) and value.strip() else None
    except Exception:
        return None


SYSTEM_PROMPT = """You are a document question-answering assistant.
Answer only from the supplied document context. Do not use outside knowledge,
invent facts, or make unsupported assumptions. Handle conflicting context
carefully and distinguish uncertainty. If the supplied context does not contain
enough information, state clearly: "The answer is not available in the documents."
Give a concise, understandable answer."""


class LLMError(Exception):
    """Base exception for LLM operations."""


class LLMConfigurationError(LLMError):
    """Raised for invalid or incomplete provider configuration."""


class LLMAuthenticationError(LLMError):
    """Raised when provider authentication fails."""


class LLMRateLimitError(LLMError):
    """Raised when a provider rate limit is reached."""


class LLMConnectionError(LLMError):
    """Raised for provider connection failures."""


class LLMTimeoutError(LLMError):
    """Raised when a provider request times out."""


class LLMResponseError(LLMError):
    """Raised when a provider response cannot be used."""


def _validate_question(question: str) -> str:
    if not isinstance(question, str):
        raise LLMConfigurationError("question must be a string")
    question = question.strip()
    if not question:
        raise LLMConfigurationError("question cannot be empty")
    return question


def build_context(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks and preserve their citation metadata."""

    if not isinstance(chunks, list):
        raise LLMConfigurationError("context chunks must be a list")
    if not chunks:
        raise LLMConfigurationError("retrieved document context cannot be empty")

    sections = []
    for index, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            raise LLMConfigurationError("each retrieved chunk must be a dictionary")
        text = chunk.get("text")
        if not isinstance(text, str) or not text.strip():
            raise LLMConfigurationError("each retrieved chunk must contain text")

        source = chunk.get("source") or "Unknown source"
        page_number = chunk.get("page_number")
        location = f"{source}"
        if page_number is not None:
            location += f", page {page_number}"
        sections.append(f"[Source {index}: {location}]\n{text.strip()}")

    return "\n\n".join(sections)


class LLMHandler:
    """Generate answers using Ollama, Groq, OpenAI, or Anthropic APIs."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        request_callable: Callable[..., Any] | None = None,
    ) -> None:
        load_dotenv()
        self.provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
        if self.provider not in {"ollama", "groq", "openai", "anthropic"}:
            raise LLMConfigurationError(
                f"Unsupported LLM_PROVIDER '{self.provider}'. "
                "Use ollama, groq, openai, or anthropic."
            )

        default_models = {
            "ollama": "llama3.2",
            "groq": "llama-3.3-70b-versatile",
            "openai": "gpt-4o-mini",
            "anthropic": "claude-3-5-haiku-latest",
        }
        provider_model = os.getenv("GROQ_MODEL") if self.provider == "groq" else None
        self.model = (
            model
            or provider_model
            or os.getenv("LLM_MODEL")
            or default_models[self.provider]
        ).strip()
        if timeout is None:
            try:
                timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "300"))
            except (TypeError, ValueError) as exc:
                raise LLMConfigurationError(
                    "LLM_TIMEOUT_SECONDS must be a positive number"
                ) from exc
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise LLMConfigurationError("timeout must be greater than zero")
        self.timeout = float(timeout)
        self.request_callable = request_callable

        if self.provider == "ollama":
            self.api_key = None
        else:
            environment_keys = {
                "groq": "GROQ_API_KEY",
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
            }
            environment_key = environment_keys[self.provider]
            if api_key is not None:
                self.api_key = api_key
            elif self.provider == "groq":
                self.api_key = _streamlit_secret(environment_key) or os.getenv(environment_key)
            else:
                self.api_key = os.getenv(environment_key)
            if not self.api_key:
                raise LLMConfigurationError(
                    f"{environment_key} is required for provider '{self.provider}'"
                )

    def _request(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        try:
            if self.request_callable is not None:
                response = self.request_callable(
                    url,
                    headers,
                    payload,
                    timeout=self.timeout,
                )
                if not isinstance(response, dict):
                    raise LLMResponseError("LLM provider returned a malformed response.")
                return response

            request = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={**headers, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                try:
                    return json.loads(response.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise LLMResponseError(
                        "LLM provider returned invalid JSON."
                    ) from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if self.provider == "ollama" and exc.code == 404:
                raise LLMResponseError(
                    f"Ollama model '{self.model}' was not found. "
                    f"Run 'ollama pull {self.model}' and verify it with 'ollama list'."
                ) from exc
            if exc.code in (401, 403):
                raise LLMAuthenticationError("LLM provider authentication failed.") from exc
            if exc.code == 429:
                raise LLMRateLimitError("LLM provider rate limit reached.") from exc
            raise LLMResponseError(
                f"LLM provider returned HTTP {exc.code}: {detail[:300]}"
            ) from exc
        except LLMError:
            raise
        except (TimeoutError, socket.timeout) as exc:
            logger.warning(
                "LLM provider request timed out after %.1f seconds at %s",
                self.timeout,
                url,
            )
            raise LLMTimeoutError(
                f"LLM provider request timed out after {int(self.timeout)} seconds."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                logger.warning(
                    "LLM provider request timed out after %.1f seconds at %s",
                    self.timeout,
                    url,
                )
                raise LLMTimeoutError(
                    f"LLM provider request timed out after {int(self.timeout)} seconds."
                ) from exc
            if self.provider == "ollama":
                raise LLMConnectionError(
                    f"Could not connect to Ollama at {url}. "
                    "Start Ollama from PowerShell with 'ollama serve', "
                    "then verify 'ollama list'."
                ) from exc
            raise LLMConnectionError("Could not connect to the LLM provider.") from exc

    def _provider_request(self, prompt: str) -> dict[str, Any]:
        if self.provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            try:
                num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "1024"))
            except (TypeError, ValueError) as exc:
                raise LLMConfigurationError(
                    "OLLAMA_NUM_PREDICT must be a positive integer"
                ) from exc
            if num_predict <= 0:
                raise LLMConfigurationError(
                    "OLLAMA_NUM_PREDICT must be a positive integer"
                )
            return self._request(
                f"{base_url}/api/chat",
                {},
                {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {"num_predict": num_predict},
                },
            )

        if self.provider == "groq":
            return self._request(
                "https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {self.api_key}"},
                {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )

        if self.provider == "openai":
            base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
            return self._request(
                f"{base_url}/chat/completions",
                {"Authorization": f"Bearer {self.api_key}"},
                {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )

        base_url = os.getenv(
            "ANTHROPIC_BASE_URL",
            "https://api.anthropic.com",
        ).rstrip("/")
        return self._request(
            f"{base_url}/v1/messages",
            {
                "x-api-key": self.api_key or "",
                "anthropic-version": os.getenv(
                    "ANTHROPIC_API_VERSION",
                    "2023-06-01",
                ),
            },
            {
                "model": self.model,
                "max_tokens": 1024,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    def _extract_answer(self, response: dict[str, Any]) -> str:
        if not isinstance(response, dict):
            raise LLMResponseError("LLM provider returned a malformed response.")

        if self.provider == "ollama":
            message = response.get("message")
            if not isinstance(message, dict):
                raise LLMResponseError(
                    "Ollama returned a malformed response without message content."
                )
            answer = message.get("content")
        elif self.provider in {"groq", "openai"}:
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise LLMResponseError(
                    f"{self.provider.title()} returned a malformed response without choices."
                )
            choice = choices[0]
            if not isinstance(choice, dict):
                raise LLMResponseError(
                    f"{self.provider.title()} returned a malformed choice."
                )
            message = choice.get("message")
            if not isinstance(message, dict):
                raise LLMResponseError(
                    f"{self.provider.title()} returned a malformed message."
                )
            answer = message.get("content")
        else:
            content = response.get("content", [])
            if not isinstance(content, list):
                raise LLMResponseError(
                    "Anthropic returned a malformed response without content."
                )
            answer = "\n".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )

        if not isinstance(answer, str) or not answer.strip():
            raise LLMResponseError("LLM provider returned no usable answer.")
        return answer.strip()

    def generate_answer(
        self,
        question: str,
        context_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate one structured, context-grounded answer."""

        question = _validate_question(question)
        context = build_context(context_chunks)
        prompt = (
            "Use the document context below to answer the question.\n\n"
            f"DOCUMENT CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{question}"
        )

        response = self._provider_request(prompt)
        sources = [
            {
                "source": chunk.get("source"),
                "page_number": chunk.get("page_number"),
                "chunk_index": chunk.get("chunk_index"),
                "metadata": chunk.get("metadata", chunk.get("document_metadata", {})),
            }
            for chunk in context_chunks
        ]
        return {
            "answer": self._extract_answer(response),
            "sources": sources,
            "question": question,
            "provider": self.provider,
            "model": self.model,
        }
