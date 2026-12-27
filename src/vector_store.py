"""Persistent ChromaDB storage for embedded document chunks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from src.embeddings import embed_chunks


class VectorStoreError(Exception):
    """Base exception for vector-store operations."""


class DuplicateChunkError(VectorStoreError):
    """Raised when a chunk ID already exists and upsert is disabled."""


class VectorStoreInputError(VectorStoreError):
    """Raised when chunks or metadata are invalid."""


def _flatten_metadata(
    metadata: dict[str, Any],
    prefix: str = "",
) -> dict[str, str | int | float | bool]:
    """Flatten nested metadata and convert unsupported values safely."""

    flattened: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            raise VectorStoreInputError("Metadata keys must be non-empty strings")

        output_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_metadata(value, output_key))
        elif isinstance(value, (list, tuple)):
            flattened[output_key] = json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )
        elif value is None:
            flattened[output_key] = ""
        elif isinstance(value, (str, int, float, bool)):
            flattened[output_key] = value
        else:
            raise VectorStoreInputError(
                f"Unsupported metadata value for '{output_key}': {type(value).__name__}"
            )
    return flattened


def prepare_chunk_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert a chunk's useful fields into Chroma-compatible metadata."""

    metadata: dict[str, str | int | float | bool] = {}
    for field in ("source", "source_path", "page_number", "chunk_index"):
        if field not in chunk:
            continue
        value = chunk[field]
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            metadata[field] = value
        else:
            raise VectorStoreInputError(
                f"Metadata field '{field}' must be a scalar value"
            )

    document_metadata = chunk.get("document_metadata", {})
    if document_metadata is None:
        document_metadata = {}
    if not isinstance(document_metadata, dict):
        raise VectorStoreInputError("document_metadata must be a dictionary")

    flattened_document_metadata = _flatten_metadata(
        document_metadata,
        prefix="document",
    )
    metadata.update(flattened_document_metadata)
    return metadata


def generate_chunk_id(chunk: dict[str, Any], fallback_index: int = 0) -> str:
    """Generate a stable chunk ID from source and location."""

    if not isinstance(chunk, dict):
        raise VectorStoreInputError("Each chunk must be a dictionary")

    explicit_id = chunk.get("id")
    if explicit_id is not None:
        if not isinstance(explicit_id, str) or not explicit_id.strip():
            raise VectorStoreInputError("Chunk id must be a non-empty string")
        return explicit_id

    source = str(chunk.get("source", "unknown"))
    source_path = str(chunk.get("source_path", ""))
    page_number = str(chunk.get("page_number", ""))
    chunk_index = str(chunk.get("chunk_index", fallback_index))
    identity = "\x1f".join((source, source_path, page_number, chunk_index))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


class PersistentVectorStore:
    """Persistent local Chroma collection for document chunks."""

    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str = "document_chunks",
        embedding_model: Any | None = None,
        distance_metric: str | None = None,
    ) -> None:
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise VectorStoreInputError("collection_name must be a non-empty string")

        if distance_metric is not None:
            if not isinstance(distance_metric, str):
                raise VectorStoreInputError("distance_metric must be a string")
            normalized_metric = distance_metric.strip().lower()
            aliases = {
                "inner product": "ip",
                "inner_product": "ip",
                "dot": "ip",
            }
            normalized_metric = aliases.get(normalized_metric, normalized_metric)
            if normalized_metric not in {"l2", "cosine", "ip"}:
                raise VectorStoreInputError(
                    "distance_metric must be one of: l2, cosine, ip"
                )
        else:
            normalized_metric = None

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        collection_kwargs: dict[str, Any] = {"name": collection_name.strip()}
        if normalized_metric is not None:
            collection_kwargs["metadata"] = {"hnsw:space": normalized_metric}
        self.collection: Collection = self.client.get_or_create_collection(
            **collection_kwargs
        )
        self.embedding_model = embedding_model

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        upsert: bool = False,
    ) -> list[str]:
        """Embed and add chunks, returning their IDs."""

        if not isinstance(chunks, list):
            raise VectorStoreInputError("chunks must be a list")
        if not chunks:
            raise VectorStoreInputError("chunks cannot be empty")

        ids = [
            generate_chunk_id(chunk, fallback_index=index)
            for index, chunk in enumerate(chunks)
        ]
        existing = set(self.collection.get(ids=ids, include=[]).get("ids", []))
        duplicates = [chunk_id for chunk_id in ids if chunk_id in existing]

        if duplicates and not upsert:
            raise DuplicateChunkError(
                f"Chunk IDs already exist: {', '.join(duplicates)}"
            )

        if all(
            isinstance(chunk, dict)
            and isinstance(chunk.get("embedding"), list)
            and chunk["embedding"]
            for chunk in chunks
        ):
            embedded_chunks = chunks
        else:
            embedded_chunks = embed_chunks(
                chunks,
                model=self.embedding_model,
            )
        documents = [chunk["text"] for chunk in embedded_chunks]
        embeddings = [chunk["embedding"] for chunk in embedded_chunks]
        metadatas = [prepare_chunk_metadata(chunk) for chunk in embedded_chunks]

        operation = self.collection.upsert if upsert else self.collection.add
        operation(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return ids

    def get_by_ids(self, ids: list[str]) -> dict[str, Any]:
        """Retrieve stored records by ID."""

        if not isinstance(ids, list) or not ids:
            raise VectorStoreInputError("ids must be a non-empty list")
        if any(not isinstance(record_id, str) or not record_id for record_id in ids):
            raise VectorStoreInputError("Each ID must be a non-empty string")

        return self.collection.get(
            ids=ids,
            include=["documents", "metadatas", "embeddings"],
        )

    def delete_by_ids(self, ids: list[str]) -> None:
        """Delete records by ID."""

        if not isinstance(ids, list) or not ids:
            raise VectorStoreInputError("ids must be a non-empty list")
        if any(not isinstance(record_id, str) or not record_id for record_id in ids):
            raise VectorStoreInputError("Each ID must be a non-empty string")
        self.collection.delete(ids=ids)

    def delete_document(self, source: str) -> None:
        """Delete all records for a source document."""

        if not isinstance(source, str) or not source:
            raise VectorStoreInputError("source must be a non-empty string")
        self.collection.delete(where={"source": source})

    def info(self) -> dict[str, Any]:
        """Return collection name and record count."""

        return {
            "name": self.collection.name,
            "count": self.collection.count(),
        }
