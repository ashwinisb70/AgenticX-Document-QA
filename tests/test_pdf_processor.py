from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from src.pdf_processor import (
    CorruptedPDFError,
    EmptyPDFError,
    InvalidPDFError,
    extract_pdf_text,
)


def _write_text_pdf(path: Path, pages: list[str]) -> None:
    def make_pdf_bytes(page_text: str) -> tuple[bytes, list[int]]:
        pdf = bytearray(b"%PDF-1.4\n")
        offsets: list[int] = [0]
        escaped_text = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped_text}) Tj ET\n".encode("ascii")
        objects = [
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
            b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
            b"5 0 obj\n<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream\nendobj\n",
        ]
        for obj in objects:
            offsets.append(len(pdf))
            pdf.extend(obj)
        xref = len(pdf)
        pdf.extend(b"xref\n0 6\n0000000000 65535 f \n")
        for offset in offsets[1:]:
            pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
        pdf.extend(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n" + str(xref).encode("ascii") + b"\n%%EOF\n")
        return bytes(pdf), offsets

    if len(pages) == 1:
        path.write_bytes(make_pdf_bytes(pages[0])[0])
        return

    writer = PdfWriter()
    for page_text in pages:
        temporary = path.parent / f"{path.stem}-page.pdf"
        temporary.write_bytes(make_pdf_bytes(page_text)[0])
        reader = PdfReader(temporary)
        writer.append(reader)
        temporary.unlink()
    writer.write(path)


def test_extract_pdf_text_page_by_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "guide.pdf"
    _write_text_pdf(pdf_path, ["First page text", "Second page text"])

    pages = extract_pdf_text(pdf_path)

    assert [page["page_number"] for page in pages] == [1, 2]
    assert "First page text" in pages[0]["text"]
    assert "Second page text" in pages[1]["text"]
    assert pages[0]["source"] == "guide.pdf"
    assert isinstance(pages[0]["document_metadata"], dict)
    assert pages[0]["source_path"] == str(pdf_path)


def test_multiple_documents(tmp_path: Path) -> None:
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    _write_text_pdf(first, ["First document"])
    _write_text_pdf(second, ["Second document"])

    assert "First document" in extract_pdf_text(first)[0]["text"]
    assert "Second document" in extract_pdf_text(second)[0]["text"]


def test_empty_pdf_raises(tmp_path: Path) -> None:
    pdf_path = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.write(pdf_path)

    with pytest.raises(EmptyPDFError):
        extract_pdf_text(pdf_path)


def test_invalid_file_type(tmp_path: Path) -> None:
    text_path = tmp_path / "document.txt"
    text_path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(InvalidPDFError):
        extract_pdf_text(text_path)


def test_invalid_pdf_header(tmp_path: Path) -> None:
    pdf_path = tmp_path / "fake.pdf"
    pdf_path.write_text("not a pdf", encoding="utf-8")

    with pytest.raises(InvalidPDFError):
        extract_pdf_text(pdf_path)


def test_corrupted_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\nbroken")

    with pytest.raises(CorruptedPDFError):
        extract_pdf_text(pdf_path)
