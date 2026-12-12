"""
ingestion.py
Handles document text extraction (PDF/DOCX/TXT) and chunking.
"""
import os
import re
from dataclasses import dataclass, field
from typing import List

import pypdf
import pdfplumber
import docx


@dataclass
class Chunk:
    text: str
    doc_name: str
    page: int
    chunk_id: int
    metadata: dict = field(default_factory=dict)


def extract_text_from_pdf(path: str) -> List[dict]:
    """Returns list of {page_num, text}. Falls back from pypdf to pdfplumber."""
    pages = []
    try:
        reader = pypdf.PdfReader(path)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append({"page_num": i + 1, "text": text})
        # If pypdf got almost nothing, try pdfplumber (better layout handling)
        if sum(len(p["text"].strip()) for p in pages) < 20:
            raise ValueError("pypdf extraction too sparse, falling back")
    except Exception:
        pages = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                pages.append({"page_num": i + 1, "text": text})
    return pages


def extract_text_from_docx(path: str) -> List[dict]:
    """DOCX has no native page concept — treat whole doc as page 1,
    but keep paragraph structure for heading detection."""
    d = docx.Document(path)
    text = "\n".join(p.text for p in d.paragraphs)
    return [{"page_num": 1, "text": text}]


def extract_text_from_txt(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [{"page_num": 1, "text": f.read()}]


def extract_text(path: str) -> List[dict]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext == ".docx":
        return extract_text_from_docx(path)
    elif ext in (".txt", ".md"):
        return extract_text_from_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --- Semantic-ish chunking -------------------------------------------------
# True semantic chunking needs an embedding-similarity pass; for a portfolio
# scope we approximate it by splitting on structural boundaries (headings,
# numbered clauses, blank lines) first, then packing those into ~500-800
# token windows with overlap, so we don't cut clauses mid-sentence.

HEADING_PATTERN = re.compile(
    r"^(?:(?:ARTICLE|Article|Section|SECTION)\s+\d+[.:]?|"
    r"\d+(?:\.\d+)*\s+[A-Z][A-Za-z ]{2,60}|"
    r"[A-Z][A-Z \d]{4,60})$"
)

TOKEN_ESTIMATE_RATIO = 0.75  # ~0.75 words per token is conservative for English


def _approx_tokens(s: str) -> int:
    return int(len(s.split()) / TOKEN_ESTIMATE_RATIO)


def split_into_segments(text: str) -> List[str]:
    """Split on blank lines and heading-like lines to get clause/paragraph
    boundaries before packing into token windows."""
    lines = text.split("\n")
    segments = []
    current = []
    for line in lines:
        stripped = line.strip()
        if HEADING_PATTERN.match(stripped) and current:
            segments.append("\n".join(current).strip())
            current = [line]
        elif stripped == "" and current:
            segments.append("\n".join(current).strip())
            current = []
        else:
            current.append(line)
    if current:
        segments.append("\n".join(current).strip())
    return [s for s in segments if s]


def pack_segments(
    segments: List[str], target_tokens: int = 650, overlap_tokens: int = 130
) -> List[str]:
    """Greedily pack segments into windows near target_tokens, carrying
    overlap from the tail of the previous window."""
    chunks = []
    buffer = ""
    buffer_tokens = 0
    for seg in segments:
        seg_tokens = _approx_tokens(seg)
        if buffer_tokens + seg_tokens > target_tokens and buffer:
            chunks.append(buffer.strip())
            # carry overlap: take the tail words of buffer
            words = buffer.split()
            overlap_words = words[-int(overlap_tokens * TOKEN_ESTIMATE_RATIO):]
            buffer = " ".join(overlap_words) + "\n\n" + seg
            buffer_tokens = _approx_tokens(buffer)
        else:
            buffer = (buffer + "\n\n" + seg).strip() if buffer else seg
            buffer_tokens += seg_tokens
    if buffer.strip():
        chunks.append(buffer.strip())
    return chunks


def chunk_document(doc_name: str, pages: List[dict]) -> List[Chunk]:
    chunks = []
    chunk_id = 0
    for page in pages:
        text = clean_text(page["text"])
        if not text:
            continue
        segments = split_into_segments(text)
        packed = pack_segments(segments)
        for p in packed:
            chunks.append(
                Chunk(
                    text=p,
                    doc_name=doc_name,
                    page=page["page_num"],
                    chunk_id=chunk_id,
                    metadata={"doc_name": doc_name, "page": page["page_num"]},
                )
            )
            chunk_id += 1
    return chunks


def process_document(path: str) -> List[Chunk]:
    doc_name = os.path.basename(path)
    pages = extract_text(path)
    return chunk_document(doc_name, pages)
