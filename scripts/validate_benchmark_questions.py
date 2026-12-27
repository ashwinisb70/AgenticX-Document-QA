"""Validate benchmark questions against extracted PDF text."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pdf_processor import extract_pdf_text


DATASET_PATH = PROJECT_ROOT / "benchmark_results" / "benchmark_questions.json"
PDF_PATH = PROJECT_ROOT / "data" / "thinkpython2.pdf"


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def validate() -> tuple[int, set[int]]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    pages = extract_pdf_text(PDF_PATH)
    page_map = {page["page_number"]: page["text"] for page in pages}
    covered_pages: set[int] = set()

    if len(dataset) < 20:
        raise AssertionError(f"Expected at least 20 questions, found {len(dataset)}")

    for item in dataset:
        question_id = item["question_id"]
        if item["source_filename"] != PDF_PATH.name:
            raise AssertionError(f"{question_id}: unexpected source filename")
        if not item["expected_answer"].strip():
            raise AssertionError(f"{question_id}: empty expected answer")

        for page_number in item["page_numbers"]:
            if page_number not in page_map:
                raise AssertionError(f"{question_id}: page {page_number} does not exist")
            covered_pages.add(page_number)
            passage = normalize(item["supporting_passage"])
            page_text = normalize(page_map[page_number])
            if passage not in page_text:
                raise AssertionError(
                    f"{question_id}: supporting passage not found on page {page_number}"
                )

    return len(dataset), covered_pages


if __name__ == "__main__":
    count, pages = validate()
    print(f"Validated {count} questions across {len(pages)} pages.")
