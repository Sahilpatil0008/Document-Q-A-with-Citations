"""Step 1: extract text per PDF page, keeping file name + page number."""
from dataclasses import dataclass
from pathlib import Path

import pymupdf as fitz


@dataclass
class Page:
    source: str  # file name
    page: int  # 1-indexed page number
    text: str


def load_pdf(path: str | Path, display_name: str | None = None) -> list[Page]:
    path = Path(path)
    name = display_name or path.name
    pages: list[Page] = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:  # skip blank / image-only pages
                pages.append(Page(source=name, page=i, text=text))
    return pages


def load_pdf_bytes(data: bytes, name: str) -> list[Page]:
    pages: list[Page] = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(Page(source=name, page=i, text=text))
    return pages
