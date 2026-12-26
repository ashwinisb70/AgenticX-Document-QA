import pytest

from src.llm_handler import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMHandler,
    LLMRateLimitError,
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
    assert "Retrieval compares query and document embeddings." in captured["payload"]["messages"][1]["content"]
    assert "How does retrieval work?" in captured["payload"]["messages"][1]["content"]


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
