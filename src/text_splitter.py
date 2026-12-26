"""Text preprocessing and configurable chunking for extracted PDF pages."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any


class ChunkingConfigError(ValueError):
    """Raised when text chunking settings are invalid."""


def clean_text(text: str) -> str:
    """Normalize PDF whitespace without deleting words or punctuation."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            whitespace_positions = [
                index
                for index in range(max(start + 1, end - 100), end)
                if text[index].isspace()
            ]
            if whitespace_positions:
                end = whitespace_positions[-1]

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(start + 1, end - overlap)
        if start > 0:
            following_whitespace = text.find(" ", start)
            if start < following_whitespace < min(len(text), start + 50):
                start = following_whitespace + 1

    return chunks


def split_pages_into_chunks(
    pages: list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Clean page text and split it into chunks with copied source metadata."""

    if chunk_size <= 0:
        raise ChunkingConfigError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ChunkingConfigError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ChunkingConfigError("overlap must be smaller than chunk_size")

    chunks: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict):
            raise TypeError("each page must be a dictionary")

        text = clean_text(str(page.get("text", "")))
        if not text:
            continue

        for chunk_index, chunk_text in enumerate(
            _chunk_text(text, chunk_size, overlap)
        ):
            chunks.append(
                {
                    "text": chunk_text,
                    "source": page.get("source"),
                    "source_path": page.get("source_path"),
                    "page_number": page.get("page_number"),
                    "document_metadata": deepcopy(page.get("document_metadata", {})),
                    "chunk_index": chunk_index,
                }
            )

    return chunks
