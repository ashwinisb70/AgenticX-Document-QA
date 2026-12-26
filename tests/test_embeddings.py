from unittest.mock import patch

import numpy as np
import pytest

import src.embeddings as embeddings


class FakeEmbeddingModel:
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.calls = 0

    def encode(self, texts, batch_size=None, convert_to_numpy=None, show_progress_bar=None):
        self.calls += 1
        if isinstance(texts, str):
            return np.arange(self.dimension, dtype=float)
        return np.vstack(
            [np.full(self.dimension, index + 1, dtype=float) for index in range(len(texts))]
        )


@pytest.fixture(autouse=True)
def clear_model_cache():
    embeddings._MODEL_CACHE.clear()
    yield
    embeddings._MODEL_CACHE.clear()


def test_load_embedding_model_is_cached() -> None:
    fake_model = FakeEmbeddingModel()
    with patch("src.embeddings.SentenceTransformer", return_value=fake_model) as constructor:
        first = embeddings.load_embedding_model("test-model")
        second = embeddings.load_embedding_model("test-model")

    assert first is fake_model
    assert second is fake_model
    constructor.assert_called_once_with("test-model")


def test_single_text_embedding() -> None:
    model = FakeEmbeddingModel()

    vector = embeddings.embed_text("Document question", model=model)

    assert len(vector) == 384
    assert all(isinstance(value, float) for value in vector)


def test_multiple_text_embedding_count_shape_and_dimensions() -> None:
    model = FakeEmbeddingModel()

    vectors = embeddings.embed_texts(["One", "Two", "Three"], batch_size=2, model=model)

    assert len(vectors) == 3
    assert {len(vector) for vector in vectors} == {384}
    assert all(isinstance(value, float) for vector in vectors for value in vector)


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_or_invalid_single_text(text) -> None:
    model = FakeEmbeddingModel()
    with pytest.raises((ValueError, TypeError)):
        embeddings.embed_text(text, model=model)


def test_empty_text_list_and_invalid_text_list() -> None:
    model = FakeEmbeddingModel()
    with pytest.raises(ValueError):
        embeddings.embed_texts([], model=model)
    with pytest.raises(TypeError):
        embeddings.embed_texts("not a list", model=model)
    with pytest.raises((ValueError, TypeError)):
        embeddings.embed_texts(["valid", ""], model=model)


def test_embed_chunks_preserves_metadata_and_does_not_modify_input() -> None:
    model = FakeEmbeddingModel()
    chunks = [
        {
            "text": "First chunk",
            "source": "guide.pdf",
            "page_number": 1,
            "document_metadata": {"title": "Guide"},
        },
        {"text": "Second chunk", "source": "guide.pdf", "page_number": 2},
    ]

    embedded = embeddings.embed_chunks(chunks, model=model)

    assert [chunk["embedding"] for chunk in embedded]
    assert embedded[0]["source"] == "guide.pdf"
    assert embedded[0]["page_number"] == 1
    assert embedded[0]["document_metadata"] == {"title": "Guide"}
    assert "embedding" not in chunks[0]
    assert embedded[0]["document_metadata"] is not chunks[0]["document_metadata"]
