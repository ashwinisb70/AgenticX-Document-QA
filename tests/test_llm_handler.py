import pytest

import src.llm_handler as llm_handler_module
from src.llm_handler import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMHandler,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)


def chunks():
    return [
        {
            "text": "Retrieval compares query and document embeddings.",
            "source": "guide.pdf",
            "page_number": 4,
            "chunk_index": 1,
            "metadata": {"topic": "retrieval"},
        }
    ]


def test_handler_initialization_uses_environment(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    handler = LLMHandler()

    assert handler.provider == "ollama"
    assert handler.model == "test-model"


def test_successful_answer_and_context_metadata() -> None:
    captured = {}

    def request(url, headers, payload, timeout):
        captured.update({"url": url, "headers": headers, "payload": payload, "timeout": timeout})
        return {"message": {"content": "Retrieval compares embeddings."}}

    handler = LLMHandler(
        provider="ollama",
        model="test-model",
        timeout=12,
        request_callable=request,
    )
    result = handler.generate_answer("How does retrieval work?", chunks())

    assert result["answer"] == "Retrieval compares embeddings."
    assert result["sources"][0]["source"] == "guide.pdf"
    assert result["sources"][0]["page_number"] == 4
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["options"]["num_predict"] == 1024
    assert "Retrieval compares query and document embeddings." in captured["payload"]["messages"][1]["content"]
    assert "How does retrieval work?" in captured["payload"]["messages"][1]["content"]


def test_ollama_defaults_to_llama32_and_a_long_generation_timeout(monkeypatch) -> None:
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    handler = LLMHandler(provider="ollama")

    assert handler.model == "llama3.2"
    assert handler.timeout == 300


def test_ollama_base_url_is_used(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/")
    captured = {}

    def request(url, headers, payload, timeout):
        captured["url"] = url
        return {"message": {"content": "Answer"}}

    handler = LLMHandler(provider="ollama", request_callable=request)
    handler.generate_answer("Question?", chunks())

    assert captured["url"] == "http://127.0.0.1:11435/api/chat"


@pytest.mark.parametrize("question", ["", "   ", None, 123])
def test_question_validation(question) -> None:
    handler = LLMHandler(provider="ollama", request_callable=lambda *args, **kwargs: {})

    with pytest.raises(LLMConfigurationError):
        handler.generate_answer(question, chunks())


def test_empty_context() -> None:
    handler = LLMHandler(provider="ollama", request_callable=lambda *args, **kwargs: {})

    with pytest.raises(LLMConfigurationError):
        handler.generate_answer("Question?", [])


def test_missing_openai_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        LLMHandler(provider="openai")


def test_groq_success_uses_expected_url_payload_and_key(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    captured = {}

    def request(url, headers, payload, timeout):
        captured.update({
            "url": url,
            "headers": headers,
            "payload": payload,
            "timeout": timeout,
        })
        return {
            "choices": [
                {"message": {"content": "Groq grounded answer."}}
            ]
        }

    handler = LLMHandler(
        provider="groq",
        model="llama-test",
        api_key="test-groq-key",
        timeout=45,
        request_callable=request,
    )
    result = handler.generate_answer("Question?", chunks())

    assert result["answer"] == "Groq grounded answer."
    assert result["provider"] == "groq"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-groq-key"
    assert captured["payload"]["model"] == "llama-test"
    assert captured["payload"]["messages"][0]["content"]
    assert captured["timeout"] == 45


def test_groq_defaults_and_missing_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_handler_module, "_streamlit_secret", lambda name: None)

    handler = LLMHandler(provider="groq", api_key="test-groq-key")

    assert handler.model == "llama-3.3-70b-versatile"

    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        LLMHandler(provider="groq", api_key=None)


def test_groq_model_is_configurable(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", "custom-groq-model")

    handler = LLMHandler(provider="groq", api_key="test-groq-key")

    assert handler.model == "custom-groq-model"


def test_groq_timeout_error() -> None:
    handler = LLMHandler(
        provider="groq",
        api_key="test-groq-key",
        request_callable=lambda *args, **kwargs: (_ for _ in ()).throw(
            TimeoutError("late")
        ),
    )

    with pytest.raises(LLMTimeoutError):
        handler.generate_answer("Question?", chunks())


def test_groq_http_error() -> None:
    import io
    import urllib.error
    from unittest.mock import patch

    handler = LLMHandler(provider="groq", api_key="test-groq-key")
    http_error = urllib.error.HTTPError(
        "https://api.groq.com/openai/v1/chat/completions",
        500,
        "error",
        {},
        io.BytesIO(b'{"error":"provider unavailable"}'),
    )

    with patch("urllib.request.urlopen", side_effect=http_error):
        with pytest.raises(LLMResponseError, match="HTTP 500"):
            handler.generate_answer("Question?", chunks())


def test_groq_malformed_response() -> None:
    handler = LLMHandler(
        provider="groq",
        api_key="test-groq-key",
        request_callable=lambda *args, **kwargs: {"choices": "invalid"},
    )

    with pytest.raises(LLMResponseError, match="malformed response"):
        handler.generate_answer("Question?", chunks())


@pytest.mark.parametrize(
    ("status", "error_type"),
    [(401, LLMAuthenticationError), (429, LLMRateLimitError)],
)
def test_http_error_mapping(status, error_type) -> None:
    import io
    import urllib.error
    from unittest.mock import patch

    handler = LLMHandler(provider="ollama")
    http_error = urllib.error.HTTPError(
        "http://provider",
        status,
        "error",
        {},
        io.BytesIO(b"provider error"),
    )
    with patch("urllib.request.urlopen", side_effect=http_error):
        with pytest.raises(error_type):
            handler._request("http://provider", {}, {})


def test_connection_error() -> None:
    import urllib.error
    from unittest.mock import patch

    handler = LLMHandler(provider="ollama")
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("offline"),
    ):
        with pytest.raises(LLMConnectionError):
            handler._request("http://provider", {}, {})


def test_timeout_error() -> None:
    handler = LLMHandler(provider="ollama")

    import urllib.error
    from unittest.mock import patch

    with patch("urllib.request.urlopen", side_effect=TimeoutError("late")):
        with pytest.raises(LLMTimeoutError):
            handler._request("http://provider", {}, {})


def test_missing_ollama_model_has_actionable_error() -> None:
    import io
    import urllib.error
    from unittest.mock import patch

    handler = LLMHandler(provider="ollama", model="llama3.2")
    http_error = urllib.error.HTTPError(
        "http://localhost:11434/api/chat",
        404,
        "not found",
        {},
        io.BytesIO(b'{"error":"model not found"}'),
    )

    with patch("urllib.request.urlopen", side_effect=http_error):
        with pytest.raises(LLMResponseError, match=r"ollama pull llama3\.2"):
            handler._request("http://localhost:11434/api/chat", {}, {})


def test_invalid_json_response_is_wrapped() -> None:
    from unittest.mock import MagicMock, patch

    response = MagicMock()
    response.read.return_value = b"not-json"
    response.__enter__.return_value = response
    handler = LLMHandler(provider="ollama")

    with patch("urllib.request.urlopen", return_value=response):
        with pytest.raises(LLMResponseError, match="invalid JSON"):
            handler._request("http://provider", {}, {})


def test_malformed_ollama_response_is_rejected() -> None:
    handler = LLMHandler(
        provider="ollama",
        request_callable=lambda *args, **kwargs: {"message": {}},
    )

    with pytest.raises(LLMResponseError, match="no usable answer"):
        handler.generate_answer("Question?", chunks())


def test_openai_provider_response_remains_supported() -> None:
    handler = LLMHandler(
        provider="openai",
        model="gpt-test",
        api_key="test-key",
        request_callable=lambda *args, **kwargs: {
            "choices": [{"message": {"content": "OpenAI answer"}}]
        },
    )

    result = handler.generate_answer("Question?", chunks())

    assert result["answer"] == "OpenAI answer"
    assert result["provider"] == "openai"


def test_anthropic_provider_response_remains_supported() -> None:
    handler = LLMHandler(
        provider="anthropic",
        model="claude-test",
        api_key="test-key",
        request_callable=lambda *args, **kwargs: {
            "content": [{"type": "text", "text": "Anthropic answer"}]
        },
    )

    result = handler.generate_answer("Question?", chunks())

    assert result["answer"] == "Anthropic answer"
    assert result["provider"] == "anthropic"


def test_insufficient_context_response_is_preserved() -> None:
    handler = LLMHandler(
        provider="ollama",
        request_callable=lambda *args, **kwargs: {
            "message": {
                "content": "The answer is not available in the documents."
            }
        },
    )

    result = handler.generate_answer("A question", chunks())

    assert "not available" in result["answer"]
