"""Semantic retrieval from the persistent ChromaDB document collection."""

from __future__ import annotations

from typing import Any

from src.embeddings import embed_text


class RetrievalError(Exception):
    """Base exception for retrieval operations."""


class RetrievalInputError(RetrievalError):
    """Raised for invalid retrieval input."""


class RetrievalDatabaseError(RetrievalError):
    """Raised when the vector database cannot complete a query."""


class SemanticRetriever:
    """Retrieve document chunks relevant to a natural-language query."""

    def __init__(
        self,
        vector_store: Any,
        top_k: int = 4,
        embedding_model: Any | None = None,
    ) -> None:
        if not hasattr(vector_store, "collection"):
            raise RetrievalInputError("vector_store must expose a Chroma collection")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise RetrievalInputError("top_k must be a positive integer")

        self.vector_store = vector_store
        self.collection = vector_store.collection
        self.embedding_model = (
            embedding_model
            if embedding_model is not None
            else getattr(vector_store, "embedding_model", None)
        )
        self.top_k = top_k

    def _collection_metric(self) -> str:
        try:
            metadata = getattr(self.collection, "metadata", None)
            if isinstance(metadata, dict):
                metric = metadata.get("hnsw:space")
                if isinstance(metric, str) and metric:
                    metric = metric.lower()
                    if metric in {"inner product", "inner_product", "dot", "ip"}:
                        return "ip"
                    return metric
        except Exception:
            pass
        return "l2"

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Return top matching chunks and their source metadata."""

        if not isinstance(query, str):
            raise RetrievalInputError("query must be a string")
        query = query.strip()
        if not query:
            raise RetrievalInputError("query cannot be empty")

        result_count = top_k if top_k is not None else self.top_k
        if (
            not isinstance(result_count, int)
            or isinstance(result_count, bool)
            or result_count <= 0
        ):
            raise RetrievalInputError("top_k must be a positive integer")

        try:
            collection_count = self.collection.count()
        except Exception as exc:
            raise RetrievalDatabaseError("Could not read the vector collection.") from exc

        if collection_count == 0:
            return []

        try:
            query_embedding = embed_text(query, model=self.embedding_model)
            response = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(result_count, collection_count),
                include=["documents", "metadatas", "distances"],
            )
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalDatabaseError(
                "Could not search the vector collection."
            ) from exc

        result_ids = (response.get("ids") or [[]])[0]
        result_documents = (response.get("documents") or [[]])[0]
        result_metadatas = (response.get("metadatas") or [[]])[0]
        result_distances = (response.get("distances") or [[]])[0]

        metric = self._collection_metric()
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for index, chunk_id in enumerate(result_ids):
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)

            metadata = result_metadatas[index] if index < len(result_metadatas) else {}
            metadata = metadata or {}
            distance = result_distances[index] if index < len(result_distances) else None
            document = (
                result_documents[index] if index < len(result_documents) else None
            )

            cosine_similarity = None
            if metric == "cosine" and isinstance(distance, (int, float)):
                cosine_similarity = 1.0 - float(distance)

            inner_product_similarity = None
            if metric == "ip" and isinstance(distance, (int, float)):
                # Chroma's IP-space HNSW distance is 1 - inner product.
                inner_product_similarity = 1.0 - float(distance)

            results.append(
                {
                    "id": chunk_id,
                    "text": document,
                    "source": metadata.get("source"),
                    "page_number": metadata.get("page_number"),
                    "chunk_index": metadata.get("chunk_index"),
                    "metadata": metadata,
                    "distance": float(distance) if isinstance(distance, (int, float)) else None,
                    "distance_metric": metric,
                    "similarity": cosine_similarity,
                    "inner_product_similarity": inner_product_similarity,
                }
            )

            if len(results) >= result_count:
                break

        return results
