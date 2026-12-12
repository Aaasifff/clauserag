import docx
import pymupdf
import pytest

from app.ingestion import MAX_WORDS, UnreadableDocument, process_document, split_clauses, split_long


def test_each_numbered_or_capital_heading_starts_a_clause():
    text = "1. Payment\nPay in 45 days.\n\n2.1 Late fees\nAED 100.\n\nGOVERNING LAW\nDubai law."
    assert split_clauses(text) == [
        "1. Payment\nPay in 45 days.",
        "2.1 Late fees\nAED 100.",
        "GOVERNING LAW\nDubai law.",
    ]


def test_a_title_stays_with_the_first_heading_under_it():
    assert split_clauses("LEASE\nSection 1 Rent\nAED 10.") == ["LEASE\nSection 1 Rent\nAED 10."]


def test_ordinary_lines_are_not_headings():
    text = "The fee is fixed.\n30 days after the invoice it is late.\nIt stays fixed."
    assert len(split_clauses(text)) == 1


def test_long_clauses_overlap_and_lose_nothing():
    words = [f"w{n}" for n in range(1000)]
    pieces = split_long(" ".join(words))
    assert all(len(piece.split()) <= MAX_WORDS for piece in pieces)
    assert {word for piece in pieces for word in piece.split()} == set(words)
    assert pieces[0].split()[-1] in pieces[1].split()


def test_pdf_chunks_keep_their_page_number(tmp_path):
    path = tmp_path / "lease.pdf"
    with pymupdf.open() as pdf:
        for text in ("1. Rent\nAED 5,000 a month.", "2. Notice\n60 days."):
            pdf.new_page().insert_text((72, 72), text)
        pdf.save(path)
    chunks = process_document(path)
    assert [(c.page, c.doc_name) for c in chunks] == [(1, "lease.pdf"), (2, "lease.pdf")]
    assert "60 days" in chunks[1].text


def test_word_tables_are_read(tmp_path):
    document = docx.Document()
    document.add_paragraph("Fees")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Support", "AED 900"
    document.save(tmp_path / "fees.docx")
    assert "Support | AED 900" in process_document(tmp_path / "fees.docx")[0].text


def test_files_without_text_are_rejected(tmp_path):
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(tmp_path / "scan.pdf")
    with pytest.raises(UnreadableDocument, match="OCR"):
        process_document(tmp_path / "scan.pdf")
