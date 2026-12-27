from pathlib import Path
from types import SimpleNamespace

import pytest

import src.rag_pipeline as rag_pipeline_module
from src.llm_handler import LLMError
from src.pdf_processor import CorruptedPDFError
from src.rag_pipeline import NOT_AVAILABLE, RAGPipeline, RAGPipelineInputError


class FakeVectorStore:
    def __init__(self) -> None:
        self.collection = object()
        self.chunks = []

    def add_chunks(self, chunks, upsert=False):
        self.chunks.extend(chunks)
        return [f"chunk-{index}" for index in range(len(chunks))]


class FakeRetriever:
    def __init__(self, results=None) -> None:
        self.results = results or []

    def retrieve(self, query, top_k=None):
        return self.results


class FakeLLM:
    def __init__(self, answer="Grounded answer.", error=None) -> None:
        self.answer = answer
        self.error = error

    def generate_answer(self, question, chunks):
        if self.error:
            raise self.error
        return {
            "answer": self.answer,
            "sources": [{"source": chunk["source"], "page_number": chunk["page_number"]} for chunk in chunks],
            "provider": "test",
            "model": "test",
        }


def make_pipeline(
    retriever=None,
    llm=None,
    relevance_distance_threshold=None,
    relevance_metric=None,
):
    return RAGPipeline(
        vector_store=FakeVectorStore(),
        retriever=retriever or FakeRetriever(),
        llm_handler=llm or FakeLLM(),
        embedding_model=object(),
        relevance_distance_threshold=relevance_distance_threshold,
        relevance_metric=relevance_metric,
    )


def test_successful_pdf_ingestion_chunking_embedding_and_storage(monkeypatch, tmp_path: Path) -> None:
    pipeline = make_pipeline()
    pdf_path = tmp_path / "guide.pdf"
    pdf_path.write_bytes(b"%PDF-fake")
    monkeypatch.setattr(
        rag_pipeline_module,
        "extract_pdf_text",
        lambda path: [{
            "text": "A useful document passage.",
            "page_number": 3,
            "source": "temporary.pdf",
            "source_path": str(path),
            "document_metadata": {"title": "Guide"},
        }],
    )
    captured = {}

    def fake_embed(chunks, model=None):
        captured["chunks"] = chunks
        embedded = [dict(chunk, embedding=[0.1]) for chunk in chunks]
        return embedded

    monkeypatch.setattr(rag_pipeline_module, "embed_chunks", fake_embed)

    result = pipeline.ingest_pdfs([pdf_path])

    assert result["chunks"] == 1
    assert result["documents_ingested"] == ["guide.pdf"]
    assert captured["chunks"][0]["page_number"] == 3
    assert captured["chunks"][0]["source"] == "guide.pdf"
    assert pipeline.vector_store.chunks[0]["embedding"] == [0.1]


def test_uploaded_pdf_source_name_is_preserved(monkeypatch) -> None:
    pipeline = make_pipeline()
    monkeypatch.setattr(
        rag_pipeline_module,
        "extract_pdf_text",
        lambda path: [{
            "text": "Uploaded text",
            "page_number": 2,
            "source": "temporary",
            "source_path": str(path),
            "document_metadata": {},
        }],
    )
    monkeypatch.setattr(
        rag_pipeline_module,
        "embed_chunks",
        lambda chunks, model=None: [dict(chunk, embedding=[0.1]) for chunk in chunks],
    )
    uploaded = SimpleNamespace(name="my-report.pdf", getvalue=lambda: b"%PDF-fake")

    result = pipeline.ingest_pdfs([uploaded])

    assert result["documents_ingested"] == ["my-report.pdf"]
    assert pipeline.vector_store.chunks[0]["source"] == "my-report.pdf"
    assert pipeline.vector_store.chunks[0]["page_number"] == 2


def test_successful_answer_and_citations_preserve_page_and_passage() -> None:
    retrieved = [{
        "text": "The project was evaluated in 2026.",
        "source": "guide.pdf",
        "page_number": 7,
        "chunk_index": 2,
    }]
    pipeline = make_pipeline(retriever=FakeRetriever(retrieved))

    result = pipeline.ask_question("When was the project evaluated?")

    assert result["answer"] == "Grounded answer."
    assert result["citations"][0]["source"] == "guide.pdf"
    assert result["citations"][0]["page_number"] == 7
    assert result["citations"][0]["text"] == "The project was evaluated in 2026."


def test_empty_document_is_handled(monkeypatch, tmp_path: Path) -> None:
    pipeline = make_pipeline()
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"%PDF-fake")
    monkeypatch.setattr(
        rag_pipeline_module,
        "extract_pdf_text",
        lambda path: [],
    )

    result = pipeline.ingest_pdfs([pdf_path])

    assert result["chunks"] == 0
    assert result["chunk_ids"] == []


def test_no_retrieved_context_returns_unavailable_without_llm() -> None:
    pipeline = make_pipeline(retriever=FakeRetriever([]), llm=FakeLLM(answer="should not run"))

    result = pipeline.ask_question("Unrelated question")

    assert result["answer"] == NOT_AVAILABLE
    assert result["citations"] == []


@pytest.mark.parametrize(
    ("metric", "distance"),
    [
        ("l2", 0.2),
        ("cosine", 0.2),
        ("ip", 0.2),
    ],
)
def test_relevant_chunks_pass_configured_distance_policy(metric, distance) -> None:
    retrieved = [{
        "text": "Relevant passage.",
        "source": "guide.pdf",
        "page_number": 4,
        "chunk_index": 1,
        "distance": distance,
        "distance_metric": metric,
    }]
    pipeline = make_pipeline(
        retriever=FakeRetriever(retrieved),
        relevance_distance_threshold=0.3,
        relevance_metric=metric,
    )

    result = pipeline.ask_question("A relevant question")

    assert result["answer"] == "Grounded answer."
    assert result["citations"][0]["text"] == "Relevant passage."


@pytest.mark.parametrize(
    ("metric", "distance"),
    [
        ("l2", 0.8),
        ("cosine", 0.8),
        ("ip", 0.8),
    ],
)
def test_irrelevant_chunks_fail_configured_distance_policy(metric, distance) -> None:
    retrieved = [{
        "text": "Possibly unrelated passage.",
        "source": "guide.pdf",
        "page_number": 4,
        "chunk_index": 1,
        "distance": distance,
        "distance_metric": metric,
    }]
    pipeline = make_pipeline(
        retriever=FakeRetriever(retrieved),
        llm=FakeLLM(answer="should not run"),
        relevance_distance_threshold=0.3,
        relevance_metric=metric,
    )

    result = pipeline.ask_question("An unsupported question")

    assert result["answer"] == NOT_AVAILABLE
    assert result["citations"] == []


def test_metric_mismatch_does_not_silently_use_chunks() -> None:
    retrieved = [{
        "text": "Passage.",
        "source": "guide.pdf",
        "page_number": 4,
        "chunk_index": 1,
        "distance": 0.1,
        "distance_metric": "l2",
    }]
    pipeline = make_pipeline(
        retriever=FakeRetriever(retrieved),
        relevance_distance_threshold=0.3,
        relevance_metric="cosine",
    )

    result = pipeline.ask_question("Question")

    assert result["answer"] == NOT_AVAILABLE


def test_llm_errors_are_wrapped() -> None:
    pipeline = make_pipeline(
        retriever=FakeRetriever([{"text": "context", "source": "guide.pdf", "page_number": 1}]),
        llm=FakeLLM(error=LLMError("provider failed")),
    )

    with pytest.raises(rag_pipeline_module.RAGPipelineError, match="Could not generate"):
        pipeline.ask_question("Question?")


def test_pdf_processing_errors_are_returned_in_ingestion_result(monkeypatch, tmp_path: Path) -> None:
    pipeline = make_pipeline()
    pdf_path = tmp_path / "broken.pdf"
    pdf_path.write_bytes(b"%PDF-fake")

    def broken(path):
        raise CorruptedPDFError("could not read")

    monkeypatch.setattr(rag_pipeline_module, "extract_pdf_text", broken)

    result = pipeline.ingest_pdfs([pdf_path])

    assert result["chunks"] == 0
    assert result["errors"][0]["source"] == "broken.pdf"
    assert "could not read" in result["errors"][0]["error"]


@pytest.mark.parametrize("documents", [[], "guide.pdf"])
def test_invalid_ingestion_input(documents) -> None:
    pipeline = make_pipeline()
    with pytest.raises(RAGPipelineInputError):
        pipeline.ingest_pdfs(documents)


@pytest.mark.parametrize("question", ["", "   ", None, 123])
def test_invalid_question(question) -> None:
    pipeline = make_pipeline()
    with pytest.raises(RAGPipelineInputError):
        pipeline.ask_question(question)
