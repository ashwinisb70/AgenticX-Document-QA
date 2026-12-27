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


def _split_by_separators(text: str, chunk_size: int) -> list[str]:
    """Split text recursively at paragraph, sentence, line, and space boundaries."""

    if len(text) <= chunk_size:
        return [text]

    if "\n\n" in text:
        parts = [part.strip() for part in re.split(r"\n\n+", text) if part.strip()]
    elif re.search(r"[.!?](?:\s+|$)", text):
        parts = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+", text)
            if part.strip()
        ]
    elif "\n" in text:
        parts = [part.strip() for part in text.split("\n") if part.strip()]
    elif " " in text:
        parts = [part for part in text.split(" ") if part]
    else:
        return [
            text[index:index + chunk_size]
            for index in range(0, len(text), chunk_size)
        ]

    units: list[str] = []
    for part in parts:
        if len(part) <= chunk_size:
            units.append(part)
        else:
            units.extend(_split_long_unit(part, chunk_size))
    return units


def _split_long_unit(text: str, chunk_size: int) -> list[str]:
    """Recursively split an oversized unit using the next finer boundary."""

    if len(text) <= chunk_size:
        return [text]
    if re.search(r"[.!?](?:\s+|$)", text):
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        if len(parts) > 1:
            units: list[str] = []
            for part in parts:
                units.extend(
                    [part] if len(part) <= chunk_size else _split_long_unit(part, chunk_size)
                )
            return units
    if "\n" in text:
        parts = [part.strip() for part in text.split("\n") if part.strip()]
        if len(parts) > 1:
            units = []
            for part in parts:
                units.extend(
                    [part] if len(part) <= chunk_size else _split_long_unit(part, chunk_size)
                )
            return units
    if " " in text:
        words = [word for word in text.split(" ") if word]
        units = []
        for word in words:
            units.extend(
                [word] if len(word) <= chunk_size else [
                    word[index:index + chunk_size]
                    for index in range(0, len(word), chunk_size)
                ]
            )
        return units
    return [
        text[index:index + chunk_size]
        for index in range(0, len(text), chunk_size)
    ]


def _recursive_chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Split recursively by semantic boundaries, then add configurable overlap."""

    units = _split_by_separators(text, chunk_size)
    merged: list[str] = []
    current = ""
    for unit in units:
        separator = " " if current and unit else ""
        candidate = f"{current}{separator}{unit}"
        if current and len(candidate) > chunk_size:
            merged.append(current)
            current = unit
        else:
            current = candidate
    if current:
        merged.append(current)

    if overlap == 0 or len(merged) <= 1:
        return [chunk for chunk in merged if chunk.strip()]

    overlapped: list[str] = []
    for index, chunk in enumerate(merged):
        if index == 0:
            overlapped.append(chunk)
            continue
        suffix = merged[index - 1][-overlap:].strip()
        candidate = f"{suffix} {chunk}".strip()
        if len(candidate) <= chunk_size:
            overlapped.append(candidate)
        else:
            available = max(1, chunk_size - len(chunk) - 1)
            suffix = merged[index - 1][-min(overlap, available):].strip()
            candidate = f"{suffix} {chunk}".strip()
            overlapped.append(candidate[:chunk_size].strip())
    return [chunk for chunk in overlapped if chunk.strip()]


def split_pages_recursive(
    pages: list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict[str, Any]]:
    """Chunk pages recursively while preserving page and document metadata."""

    _validate_chunk_config(chunk_size, overlap)
    chunks: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict):
            raise TypeError("each page must be a dictionary")
        text = clean_text(str(page.get("text", "")))
        if not text:
            continue
        for chunk_index, chunk_text in enumerate(
            _recursive_chunk_text(text, chunk_size, overlap)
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


def _validate_chunk_config(chunk_size: int, overlap: int) -> None:
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ChunkingConfigError("chunk_size must be greater than zero")
    if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0:
        raise ChunkingConfigError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ChunkingConfigError("overlap must be smaller than chunk_size")


def split_pages_into_chunks(
    pages: list[dict[str, Any]],
    chunk_size: int = 1000,
    overlap: int = 150,
    strategy: str = "fixed",
) -> list[dict[str, Any]]:
    """Split pages using fixed or recursive chunking with copied metadata."""

    if not isinstance(strategy, str):
        raise ChunkingConfigError("strategy must be 'fixed' or 'recursive'")
    strategy = strategy.strip().lower()
    if strategy not in {"fixed", "recursive"}:
        raise ChunkingConfigError("strategy must be 'fixed' or 'recursive'")
    if strategy == "recursive":
        return split_pages_recursive(pages, chunk_size=chunk_size, overlap=overlap)

    _validate_chunk_config(chunk_size, overlap)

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
