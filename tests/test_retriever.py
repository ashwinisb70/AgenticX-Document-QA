import numpy as np
import pytest

from src.retriever import (
    RetrievalDatabaseError,
    RetrievalInputError,
    SemanticRetriever,
)


class FakeEmbeddingModel:
    def encode(
        self,
        texts,
        batch_size=None,
        convert_to_numpy=None,
        show_progress_bar=None,
    ):
        if isinstance(texts, str):
            return np.ones(384, dtype=float)
        return np.vstack(
            [np.ones(384, dtype=float) for _ in range(len(texts))]
        )


class FakeCollection:
    def __init__(self, count=3, response=None, metadata=None) -> None:
        self._count = count
        self.response = response or {}
        self.metadata = metadata

    def count(self):
        return self._count

    def query(self, **kwargs):
        return self.response


class FakeVectorStore:
    def __init__(self, collection) -> None:
        self.collection = collection
        self.embedding_model = FakeEmbeddingModel()


def sample_response():
    return {
        "ids": [["chunk-2", "chunk-1", "chunk-3"]],
        "documents": [["Second result", "First result", "Third result"]],
        "metadatas": [
            [
                {"source": "guide.pdf", "page_number": 2, "chunk_index": 1},
                {"source": "manual.pdf", "page_number": 1, "chunk_index": 0},
                {"source": "guide.pdf", "page_number": 3, "chunk_index": 0},
            ]
        ],
        "distances": [[0.1, 0.2, 0.3]],
    }


def test_relevant_retrieval_and_metadata_preserved() -> None:
    retriever = SemanticRetriever(FakeVectorStore(FakeCollection(response=sample_response())))

    results = retriever.retrieve("Where is retrieval explained?", top_k=3)

    assert [result["id"] for result in results] == ["chunk-2", "chunk-1", "chunk-3"]
    assert results[0]["text"] == "Second result"
    assert results[0]["source"] == "guide.pdf"
    assert results[0]["page_number"] == 2
    assert results[0]["chunk_index"] == 1
    assert results[0]["distance"] == 0.1
    assert results[0]["distance_metric"] == "l2"


def test_top_k_limits_results() -> None:
    retriever = SemanticRetriever(FakeVectorStore(FakeCollection(response=sample_response())))

    results = retriever.retrieve("retrieval", top_k=2)

    assert len(results) == 2


def test_cosine_distance_is_not_labeled_as_raw_similarity() -> None:
    retriever = SemanticRetriever(
        FakeVectorStore(
            FakeCollection(
                response=sample_response(),
                metadata={"hnsw:space": "cosine"},
            )
        )
    )

    result = retriever.retrieve("retrieval")[0]

    assert result["distance"] == 0.1
    assert result["similarity"] == pytest.approx(0.9)
    assert result["distance_metric"] == "cosine"


def test_inner_product_distance_is_not_labeled_as_cosine_similarity() -> None:
    retriever = SemanticRetriever(
        FakeVectorStore(
            FakeCollection(
                response=sample_response(),
                metadata={"hnsw:space": "ip"},
            )
        )
    )

    result = retriever.retrieve("retrieval")[0]

    assert result["distance"] == 0.1
    assert result["distance_metric"] == "ip"
    assert result["similarity"] is None
    assert result["inner_product_similarity"] == pytest.approx(0.9)


def test_empty_collection_returns_empty_list() -> None:
    retriever = SemanticRetriever(FakeVectorStore(FakeCollection(count=0)))

    assert retriever.retrieve("anything") == []


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_empty_or_invalid_query(query) -> None:
    retriever = SemanticRetriever(FakeVectorStore(FakeCollection(response=sample_response())))

    with pytest.raises(RetrievalInputError):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(top_k) -> None:
    retriever = SemanticRetriever(FakeVectorStore(FakeCollection(response=sample_response())))

    with pytest.raises(RetrievalInputError):
        retriever.retrieve("query", top_k=top_k)


def test_duplicate_chunks_are_not_returned_unnecessarily() -> None:
    response = sample_response()
    response["ids"][0] = ["chunk-1", "chunk-1", "chunk-2"]
    retriever = SemanticRetriever(FakeVectorStore(FakeCollection(response=response)))

    results = retriever.retrieve("query", top_k=3)

    assert [result["id"] for result in results] == ["chunk-1", "chunk-2"]


def test_database_error_is_wrapped() -> None:
    class BrokenCollection(FakeCollection):
        def count(self):
            raise RuntimeError("database unavailable")

    retriever = SemanticRetriever(FakeVectorStore(BrokenCollection()))

    with pytest.raises(RetrievalDatabaseError):
        retriever.retrieve("query")
