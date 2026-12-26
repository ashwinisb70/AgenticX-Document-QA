"""Sentence Transformers embedding utilities."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from sentence_transformers import SentenceTransformer


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache a Sentence Transformers model."""

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")

    model_name = model_name.strip()
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def _validate_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.strip()
    if not text:
        raise ValueError("text cannot be empty")
    return text


def _vector_to_list(vector: Any) -> list[float]:
    values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    if not values:
        raise RuntimeError("Embedding model returned an empty vector")
    return [float(value) for value in values]


def embed_text(
    text: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    model: SentenceTransformer | None = None,
) -> list[float]:
    """Generate one numerical embedding vector for text."""

    text = _validate_text(text)
    embedding_model = model if model is not None else load_embedding_model(model_name)
    vector = embedding_model.encode(text, convert_to_numpy=True)
    return _vector_to_list(vector)


def embed_texts(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
    model: SentenceTransformer | None = None,
) -> list[list[float]]:
    """Generate embedding vectors for multiple texts in batches."""

    if not isinstance(texts, list):
        raise TypeError("texts must be a list")
    if not texts:
        raise ValueError("texts cannot be empty")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    validated_texts = [_validate_text(text) for text in texts]
    embedding_model = model if model is not None else load_embedding_model(model_name)
    vectors = embedding_model.encode(
        validated_texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    if len(vectors) != len(validated_texts):
        raise RuntimeError("Embedding model returned an unexpected number of vectors")

    return [_vector_to_list(vector) for vector in vectors]


def embed_chunks(
    chunks: list[dict[str, Any]],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
    model: SentenceTransformer | None = None,
) -> list[dict[str, Any]]:
    """Copy chunks and attach embeddings while preserving original metadata."""

    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list")
    if not chunks:
        raise ValueError("chunks cannot be empty")
    if any(not isinstance(chunk, dict) for chunk in chunks):
        raise TypeError("each chunk must be a dictionary")

    texts = [chunk.get("text") for chunk in chunks]
    embeddings = embed_texts(
        texts,
        model_name=model_name,
        batch_size=batch_size,
        model=model,
    )

    embedded_chunks: list[dict[str, Any]] = []
    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunk = deepcopy(chunk)
        embedded_chunk["embedding"] = embedding
        embedded_chunks.append(embedded_chunk)
    return embedded_chunks
