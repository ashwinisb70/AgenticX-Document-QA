from copy import deepcopy

import pytest

from src.text_splitter import (
    ChunkingConfigError,
    clean_text,
    split_pages_into_chunks,
)


def test_clean_text_normalizes_whitespace_without_removing_meaningful_text() -> None:
    text = "  AgenticX   Document\r\n  QA  project.\r\n\r\nSecond  paragraph."

    cleaned = clean_text(text)

    assert cleaned == "AgenticX Document\nQA project.\n\nSecond paragraph."


def test_empty_text_returns_no_chunks() -> None:
    assert split_pages_into_chunks([{"text": "  \n ", "page_number": 1}]) == []


def test_short_text_returns_one_chunk_and_preserves_metadata() -> None:
    pages = [
        {
            "text": "A short document page.",
            "source": "guide.pdf",
            "source_path": "/documents/guide.pdf",
            "page_number": 3,
            "document_metadata": {"title": "Guide"},
        }
    ]

    chunks = split_pages_into_chunks(pages)

    assert len(chunks) == 1
    assert chunks[0]["text"] == "A short document page."
    assert chunks[0]["source"] == "guide.pdf"
    assert chunks[0]["source_path"] == "/documents/guide.pdf"
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["document_metadata"] == {"title": "Guide"}


def test_long_text_is_chunked_with_configured_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(40))

    chunks = split_pages_into_chunks(
        [{"text": text, "source": "long.pdf", "page_number": 1}],
        chunk_size=60,
        overlap=10,
    )

    assert len(chunks) > 1
    assert all(chunk["text"] for chunk in chunks)
    assert all(len(chunk["text"]) <= 60 for chunk in chunks)
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["source"] == "long.pdf"


def test_multiple_pages_keep_original_page_numbers_and_metadata_is_copied() -> None:
    pages = [
        {
            "text": "Page one text",
            "source": "multi.pdf",
            "page_number": 1,
            "document_metadata": {"author": "A"},
        },
        {
            "text": "Page two text",
            "source": "multi.pdf",
            "page_number": 2,
            "document_metadata": {"author": "A"},
        },
    ]
    original = deepcopy(pages)

    chunks = split_pages_into_chunks(pages, chunk_size=100, overlap=10)

    assert [chunk["page_number"] for chunk in chunks] == [1, 2]
    assert pages == original
    chunks[0]["document_metadata"]["author"] = "Changed"
    assert chunks[1]["document_metadata"]["author"] == "A"


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_invalid_chunking_configuration(
    chunk_size: int, overlap: int
) -> None:
    with pytest.raises(ChunkingConfigError):
        split_pages_into_chunks(
            [{"text": "Some text"}], chunk_size=chunk_size, overlap=overlap
        )


def test_recursive_short_text_preserves_metadata() -> None:
    pages = [{
        "text": "A short recursive chunk.",
        "source": "guide.pdf",
        "source_path": "/guide.pdf",
        "page_number": 5,
        "document_metadata": {"title": "Guide"},
    }]

    chunks = split_pages_into_chunks(pages, chunk_size=100, overlap=10, strategy="recursive")

    assert chunks[0]["text"] == "A short recursive chunk."
    assert chunks[0]["source"] == "guide.pdf"
    assert chunks[0]["source_path"] == "/guide.pdf"
    assert chunks[0]["page_number"] == 5
    assert chunks[0]["document_metadata"] == {"title": "Guide"}


def test_recursive_prefers_paragraph_boundaries() -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."

    chunks = split_pages_into_chunks(
        [{"text": text}],
        chunk_size=18,
        overlap=0,
        strategy="recursive",
    )

    assert "First paragraph." in chunks[0]["text"]
    assert "Second paragraph." in chunks[1]["text"]
    assert "Third paragraph." in chunks[2]["text"]


def test_recursive_prefers_sentence_boundaries_before_spaces() -> None:
    text = "Alpha sentence. Beta sentence. Gamma sentence."

    chunks = split_pages_into_chunks(
        [{"text": text}],
        chunk_size=30,
        overlap=0,
        strategy="recursive",
    )

    assert any("Alpha sentence." in chunk["text"] for chunk in chunks)
    assert all(len(chunk["text"]) <= 30 for chunk in chunks)


def test_recursive_long_text_overlap_and_no_empty_chunks() -> None:
    text = " ".join(f"word{i}" for i in range(50))

    chunks = split_pages_into_chunks(
        [{"text": text}],
        chunk_size=60,
        overlap=10,
        strategy="recursive",
    )

    assert len(chunks) > 1
    assert all(chunk["text"] for chunk in chunks)
    assert all(len(chunk["text"]) <= 60 for chunk in chunks)


def test_recursive_empty_and_missing_metadata_are_safe() -> None:
    assert split_pages_into_chunks(
        [{"text": "  ", "page_number": 1}],
        strategy="recursive",
    ) == []

    chunks = split_pages_into_chunks(
        [{"text": "Text", "page_number": 1}],
        strategy="recursive",
    )
    assert chunks[0]["document_metadata"] == {}


def test_fixed_and_recursive_strategies_can_be_selected() -> None:
    pages = [{"text": "One two three four.", "page_number": 1}]

    fixed = split_pages_into_chunks(pages, chunk_size=10, overlap=2, strategy="fixed")
    recursive = split_pages_into_chunks(
        pages, chunk_size=10, overlap=2, strategy="recursive"
    )

    assert fixed
    assert recursive


@pytest.mark.parametrize("strategy", ["unknown", "", None, 1])
def test_invalid_strategy(strategy) -> None:
    with pytest.raises(ChunkingConfigError):
        split_pages_into_chunks([{"text": "Text"}], strategy=strategy)


def test_default_strategy_remains_fixed() -> None:
    pages = [{"text": "A long fixed strategy document."}]

    default_chunks = split_pages_into_chunks(pages, chunk_size=12, overlap=2)
    explicit_fixed = split_pages_into_chunks(
        pages, chunk_size=12, overlap=2, strategy="fixed"
    )

    assert default_chunks == explicit_fixed
