"""End-to-end orchestration for the AgenticX document RAG pipeline."""

from __future__ import annotations

import os
import tempfile
import math
from pathlib import Path
from typing import Any

from src.embeddings import embed_chunks
from src.llm_handler import LLMHandler
from src.pdf_processor import PDFProcessingError, extract_pdf_text
from src.retriever import SemanticRetriever
from src.text_splitter import ChunkingConfigError, split_pages_into_chunks
from src.vector_store import PersistentVectorStore


NOT_AVAILABLE = "The answer is not available in the documents."


class RAGPipelineError(Exception):
    """Base exception for pipeline orchestration failures."""


class RAGPipelineInputError(RAGPipelineError):
    """Raised when pipeline input is invalid."""


class RAGPipeline:
    """Connect PDF ingestion, chunking, storage, retrieval, and answer generation."""

    def __init__(
        self,
        persist_directory: str | Path = "chroma_db",
        collection_name: str = "document_chunks",
        top_k: int = 4,
        chunk_size: int = 1000,
        overlap: int = 150,
        chunk_strategy: str = "fixed",
        relevance_distance_threshold: float | None = None,
        relevance_metric: str | None = None,
        embedding_model: Any | None = None,
        vector_store: Any | None = None,
        retriever: Any | None = None,
        llm_handler: Any | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        if not isinstance(chunk_strategy, str) or chunk_strategy.strip().lower() not in {
            "fixed",
            "recursive",
        }:
            raise RAGPipelineInputError(
                "chunk_strategy must be 'fixed' or 'recursive'"
            )
        self.chunk_strategy = chunk_strategy.strip().lower()
        self.embedding_model = embedding_model
        if (
            relevance_distance_threshold is not None
            and (
                isinstance(relevance_distance_threshold, bool)
                or not isinstance(relevance_distance_threshold, (int, float))
                or not math.isfinite(relevance_distance_threshold)
            )
        ):
            raise RAGPipelineInputError(
                "relevance_distance_threshold must be a finite number or None"
            )
        self.relevance_distance_threshold = (
            float(relevance_distance_threshold)
            if relevance_distance_threshold is not None
            else None
        )
        self.relevance_metric = (
            self._normalize_metric(relevance_metric)
            if relevance_metric is not None
            else None
        )
        if (
            self.relevance_metric is not None
            and self.relevance_metric not in {"l2", "cosine", "ip"}
        ):
            raise RAGPipelineInputError(
                "relevance_metric must be one of: l2, cosine, ip"
            )
        if (
            self.relevance_metric is not None
            and self.relevance_distance_threshold is None
        ):
            raise RAGPipelineInputError(
                "relevance_metric requires relevance_distance_threshold"
            )
        self.vector_store = vector_store or PersistentVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_model=embedding_model,
        )
        self.retriever = retriever or SemanticRetriever(
            self.vector_store,
            top_k=top_k,
            embedding_model=embedding_model,
        )
        self.llm_handler = llm_handler or LLMHandler()

    @staticmethod
    def _normalize_metric(metric: str) -> str:
        if not isinstance(metric, str):
            raise RAGPipelineInputError("relevance_metric must be a string")
        normalized = metric.strip().lower()
        if normalized in {"inner product", "inner_product", "dot", "ip"}:
            return "ip"
        return normalized

    def _filter_relevant_chunks(
        self,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Apply an explicit maximum-distance relevance policy."""

        if self.relevance_distance_threshold is None:
            return chunks

        relevant: list[dict[str, Any]] = []
        for chunk in chunks:
            metric = self._normalize_metric(chunk.get("distance_metric", ""))
            if metric not in {"l2", "cosine", "ip"}:
                continue
            if self.relevance_metric is not None and metric != self.relevance_metric:
                continue

            distance = chunk.get("distance")
            if (
                isinstance(distance, bool)
                or not isinstance(distance, (int, float))
                or not math.isfinite(distance)
            ):
                continue
            # Chroma's l2, cosine, and ip distances are lower-is-better.
            # IP's Chroma distance is 1 - inner product.
            if float(distance) <= self.relevance_distance_threshold:
                relevant.append(chunk)
        return relevant

    @staticmethod
    def _uploaded_bytes(document: Any) -> bytes:
        if hasattr(document, "getvalue"):
            return document.getvalue()
        if hasattr(document, "read"):
            position = document.tell() if hasattr(document, "tell") else None
            if hasattr(document, "seek"):
                document.seek(0)
            data = document.read()
            if hasattr(document, "seek") and position is not None:
                document.seek(position)
            return data if isinstance(data, bytes) else str(data).encode("utf-8")
        raise RAGPipelineInputError("Uploaded document must expose getvalue() or read().")

    def _prepare_pdf(self, document: str | os.PathLike[str] | Any) -> tuple[Path, str, bool]:
        if isinstance(document, (str, os.PathLike)):
            path = Path(document)
            if not path.exists():
                raise RAGPipelineInputError(f"PDF file does not exist: {path}")
            return path, path.name, False

        name = getattr(document, "name", None)
        if not isinstance(name, str) or not name:
            raise RAGPipelineInputError("Uploaded PDF must have a filename.")
        if not name.lower().endswith(".pdf"):
            raise RAGPipelineInputError("Only PDF files with a .pdf extension are supported.")
        data = self._uploaded_bytes(document)
        if not isinstance(data, bytes):
            raise RAGPipelineInputError("Uploaded PDF content must be bytes.")

        handle = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        try:
            handle.write(data)
        finally:
            handle.close()
        return Path(handle.name), name, True

    def ingest_pdfs(
        self,
        documents: list[str | os.PathLike[str] | Any],
    ) -> dict[str, Any]:
        """Ingest PDF paths or uploaded file objects and preserve source filenames."""

        if not isinstance(documents, list) or not documents:
            raise RAGPipelineInputError("documents must be a non-empty list")

        ingested_documents: list[str] = []
        all_chunks: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []

        for document in documents:
            temporary_path: Path | None = None
            try:
                pdf_path, original_name, is_temporary = self._prepare_pdf(document)
                if is_temporary:
                    temporary_path = pdf_path

                pages = extract_pdf_text(pdf_path)
                for page in pages:
                    page["source"] = original_name
                    if is_temporary:
                        page["source_path"] = original_name

                chunks = split_pages_into_chunks(
                    pages,
                    chunk_size=self.chunk_size,
                    overlap=self.overlap,
                    strategy=self.chunk_strategy,
                )
                all_chunks.extend(chunks)
                ingested_documents.append(original_name)
            except (PDFProcessingError, RAGPipelineInputError, ChunkingConfigError, TypeError, ValueError) as exc:
                name = getattr(document, "name", None)
                if name is None and isinstance(document, (str, os.PathLike)):
                    name = Path(document).name
                errors.append({"source": str(name or "unknown"), "error": str(exc)})
            finally:
                if temporary_path is not None:
                    try:
                        temporary_path.unlink()
                    except OSError:
                        pass

        if all_chunks:
            try:
                embedded_chunks = embed_chunks(
                    all_chunks,
                    model=self.embedding_model,
                )
                ids = self.vector_store.add_chunks(embedded_chunks, upsert=True)
            except Exception as exc:
                raise RAGPipelineError(f"Could not store document chunks: {exc}") from exc
        else:
            ids = []

        return {
            "documents_ingested": ingested_documents,
            "chunks": len(all_chunks),
            "chunk_ids": ids,
            "errors": errors,
        }

    def ask_question(self, question: str) -> dict[str, Any]:
        """Retrieve context, generate a grounded answer, and return citations."""

        if not isinstance(question, str) or not question.strip():
            raise RAGPipelineInputError("question must be a non-empty string")

        try:
            retrieved_chunks = self.retriever.retrieve(question, top_k=self.top_k)
        except Exception as exc:
            raise RAGPipelineError(f"Could not retrieve document context: {exc}") from exc

        usable_chunks = [
            chunk
            for chunk in retrieved_chunks
            if isinstance(chunk, dict)
            and isinstance(chunk.get("text"), str)
            and chunk["text"].strip()
        ]
        usable_chunks = self._filter_relevant_chunks(usable_chunks)
        if not usable_chunks:
            return {
                "answer": NOT_AVAILABLE,
                "citations": [],
                "question": question.strip(),
                "sources": [],
            }

        try:
            result = self.llm_handler.generate_answer(question.strip(), usable_chunks)
        except Exception as exc:
            raise RAGPipelineError(f"Could not generate an answer: {exc}") from exc

        citations = [
            {
                "source": chunk.get("source"),
                "page_number": chunk.get("page_number"),
                "text": chunk.get("text"),
                "chunk_index": chunk.get("chunk_index"),
            }
            for chunk in usable_chunks
        ]
        return {
            "answer": result.get("answer", NOT_AVAILABLE),
            "citations": citations,
            "question": question.strip(),
            "sources": result.get("sources", citations),
            "provider": result.get("provider"),
            "model": result.get("model"),
        }


# Streamlit-friendly convenience functions.


def ingest_uploaded_pdfs(
    documents: list[str | os.PathLike[str] | Any],
    pipeline: RAGPipeline,
) -> dict[str, Any]:
    """Ingest uploaded PDF objects or PDF paths with a pipeline instance."""

    return pipeline.ingest_pdfs(documents)


def ask_document_question(question: str, pipeline: RAGPipeline) -> dict[str, Any]:
    """Ask a question against documents already ingested by a pipeline instance."""

    return pipeline.ask_question(question)
