import numpy as np
import pytest

from src.vector_store import (
    DuplicateChunkError,
    PersistentVectorStore,
    VectorStoreInputError,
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
            texts = [texts]
            return np.ones(384, dtype=float)
        return np.vstack(
            [np.full(384, index + 1, dtype=float) for index in range(len(texts))]
        )


@pytest.fixture
def store(tmp_path):
    return PersistentVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name="test_chunks",
        embedding_model=FakeEmbeddingModel(),
    )


@pytest.fixture
def chunk():
    return {
        "text": "A document chunk.",
        "source": "guide.pdf",
        "source_path": "/documents/guide.pdf",
        "page_number": 2,
        "chunk_index": 0,
        "document_metadata": {"title": "Guide", "year": 2026},
    }


def test_collection_creation_and_persistent_directory(store, tmp_path) -> None:
    assert store.persist_directory == tmp_path / "chroma"
    assert store.persist_directory.is_dir()
    assert store.info() == {"name": "test_chunks", "count": 0}


def test_add_and_retrieve_one_chunk(store, chunk) -> None:
    ids = store.add_chunks([chunk])

    assert len(ids) == 1
    records = store.get_by_ids(ids)
    assert records["documents"] == ["A document chunk."]
    assert records["metadatas"][0]["source"] == "guide.pdf"
    assert records["metadatas"][0]["page_number"] == 2
    assert len(records["embeddings"][0]) == 384


def test_add_multiple_chunks(store) -> None:
    chunks = [
        {
            "text": "First chunk",
            "source": "guide.pdf",
            "page_number": 1,
            "chunk_index": 0,
        },
        {
            "text": "Second chunk",
            "source": "guide.pdf",
            "page_number": 2,
            "chunk_index": 0,
        },
    ]

    ids = store.add_chunks(chunks)

    assert len(ids) == 2
    assert store.info()["count"] == 2


def test_delete_by_ids(store, chunk) -> None:
    ids = store.add_chunks([chunk])
    store.delete_by_ids(ids)

    assert store.info()["count"] == 0


def test_delete_document(store) -> None:
    chunks = [
        {"text": "One", "source": "guide.pdf", "page_number": 1, "chunk_index": 0},
        {"text": "Two", "source": "guide.pdf", "page_number": 2, "chunk_index": 0},
    ]
    store.add_chunks(chunks)
    store.delete_document("guide.pdf")

    assert store.info()["count"] == 0


def test_duplicate_id_handling_and_upsert(store, chunk) -> None:
    ids = store.add_chunks([chunk])

    with pytest.raises(DuplicateChunkError):
        store.add_chunks([chunk])

    changed = dict(chunk)
    changed["text"] = "Updated chunk."
    store.add_chunks([changed], upsert=True)

    records = store.get_by_ids(ids)
    assert records["documents"] == ["Updated chunk."]


def test_empty_input(store) -> None:
    with pytest.raises(VectorStoreInputError):
        store.add_chunks([])
    with pytest.raises(VectorStoreInputError):
        store.get_by_ids([])


def test_invalid_metadata(store) -> None:
    invalid = {
        "text": "Chunk",
        "source": "guide.pdf",
        "page_number": 1,
        "document_metadata": {"unsupported": object()},
    }
    with pytest.raises(VectorStoreInputError):
        store.add_chunks([invalid])
