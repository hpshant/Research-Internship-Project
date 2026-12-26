"""Extract text with page references and split it into overlapping chunks."""
from dataclasses import dataclass
from io import BytesIO
import re

from docx import Document
from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    page: int
    index: int
    text: str


def read_document(data: bytes, filename: str) -> list[Page]:
    extension = filename.rsplit(".", 1)[-1].lower()
    if extension == "pdf":
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("This PDF is password protected.")
        pages = [Page(i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
    elif extension == "docx":
        doc = Document(BytesIO(data))
        paragraphs = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            paragraphs.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        pages = [Page(1, "\n".join(paragraphs))]
    elif extension == "txt":
        pages = [Page(1, data.decode("utf-8-sig", errors="replace"))]
    else:
        raise ValueError("Please upload a PDF, DOCX or TXT file.")
    pages = [Page(p.number, re.sub(r"\s+", " ", p.text).strip()) for p in pages]
    pages = [p for p in pages if p.text]
    if not pages:
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")
    return pages


def chunk_pages(pages: list[Page], size: int = 160, overlap: int = 30) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than chunk size.")
    chunks = []
    for page in pages:
        words = page.text.split()
        for start in range(0, len(words), size - overlap):
            part = words[start:start + size]
            chunks.append(Chunk(page.number, len(chunks), " ".join(part)))
            if start + size >= len(words):
                break
    return chunks
