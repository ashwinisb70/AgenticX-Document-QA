import json
from pathlib import Path

from src.pdf_processor import extract_pdf_text


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "benchmark_results" / "benchmark_questions.json"
PDF_PATH = ROOT / "data" / "thinkpython2.pdf"


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def test_benchmark_questions_are_valid_and_present_in_pdf() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    pages = extract_pdf_text(PDF_PATH)
    page_map = {page["page_number"]: page["text"] for page in pages}

    assert len(dataset) >= 20
    ids = [item["question_id"] for item in dataset]
    assert len(ids) == len(set(ids))

    for item in dataset:
        assert item["source_filename"] == "thinkpython2.pdf"
        assert item["expected_answer"].strip()
        assert item["supporting_passage"].strip()
        for page_number in item["page_numbers"]:
            assert page_number in page_map
            assert normalize(item["supporting_passage"]) in normalize(page_map[page_number])
