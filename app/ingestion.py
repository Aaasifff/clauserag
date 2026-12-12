"""Extract text from PDF, Word and text files, and split it into clauses."""

import re
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf
from docx.table import Table

MAX_WORDS = 350  # a longer clause is split into overlapping windows
OVERLAP_WORDS = 60

# "ARTICLE 4", "Section 2.1 Fees", "7. Termination", "3.2 Late payment", "GOVERNING LAW"
HEADING = re.compile(
    r"^(?:(?:article|section|clause|schedule|annex)\s+[\dA-Z]+(?:\.\d+)*\b.{0,80}"
    r"|\d{1,2}(?:\.\d{1,2})*[.)]?\s+[A-Z].{1,80}"
    r"|[A-Z][A-Z\d &,/'()-]{3,60})$",
    re.IGNORECASE,
)


@dataclass
class Chunk:
    text: str
    doc_name: str
    page: int
    chunk_id: int


class UnreadableDocument(ValueError):
    """The file has no text that can be searched."""


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return (page number, text) pairs. Word and text files count as one page."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with pymupdf.open(path) as pdf:
            return [(number, page.get_text(sort=True)) for number, page in enumerate(pdf, 1)]
    if suffix == ".docx":
        return [(1, _docx_text(path))]
    if suffix in (".txt", ".md"):
        return [(1, path.read_text(encoding="utf-8", errors="replace"))]
    raise UnreadableDocument(f"{path.name}: use a PDF, DOCX, TXT or MD file.")


def _docx_text(path: Path) -> str:
    """Read paragraphs and tables in the order they appear in the document."""
    parts = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            parts += [" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows]
        else:
            parts.append(block.text)
    return "\n".join(parts)


def _is_heading(line: str) -> bool:
    if not HEADING.match(line) or line.endswith((".", ";", ",")):
        return False
    numbered = re.match(r"\d|article|section|clause|schedule|annex", line, re.IGNORECASE)
    # An unnumbered heading has to be in capitals, or ordinary short lines would match.
    return bool(numbered) or line.isupper()


def split_clauses(text: str) -> list[str]:
    """Start a new clause at every heading. Text without headings stays together."""
    clauses: list[list[str]] = [[]]
    for line in (re.sub(r"\s+", " ", raw).strip() for raw in text.splitlines()):
        if not line:
            continue
        # A heading directly under another heading belongs to the same clause.
        if _is_heading(line) and any(not _is_heading(seen) for seen in clauses[-1]):
            clauses.append([])
        clauses[-1].append(line)
    return ["\n".join(clause) for clause in clauses if clause]


def split_long(clause: str) -> list[str]:
    words = clause.split()
    if len(words) <= MAX_WORDS:
        return [clause]
    step = MAX_WORDS - OVERLAP_WORDS
    starts = range(0, len(words) - OVERLAP_WORDS, step)
    return [" ".join(words[start : start + MAX_WORDS]) for start in starts]


def process_document(path: str | Path) -> list[Chunk]:
    path = Path(path)
    pieces = [
        (page, piece)
        for page, text in extract_pages(path)
        for clause in split_clauses(text)
        for piece in split_long(clause)
    ]
    if not pieces:
        raise UnreadableDocument(f"{path.name}: no text found. A scanned file needs OCR first.")
    return [Chunk(piece, path.name, page, number) for number, (page, piece) in enumerate(pieces)]
