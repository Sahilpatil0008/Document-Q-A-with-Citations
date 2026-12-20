"""Render a PDF page as PNG with the quoted sentence(s) highlighted."""
import re

import pymupdf


def render_page(data: bytes, page_no: int, quote: str, zoom: float = 1.6) -> bytes:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[page_no - 1]
        hits = page.search_for(quote)
        if not hits:  # quotes can wrap across lines: search sentence by sentence, then by word windows
            for sent in re.split(r"(?<=[.!?])\s+", quote):
                found = page.search_for(sent)
                if not found:
                    words = sent.split()
                    for i in range(0, max(1, len(words) - 4), 4):
                        found += page.search_for(" ".join(words[i : i + 5]))
                hits += found
        for rect in hits:
            page.add_highlight_annot(rect)
        # Crop to the area that has text so the preview isn't mostly blank paper.
        clip = pymupdf.Rect()
        for block in page.get_text("blocks"):
            clip |= pymupdf.Rect(block[:4])
        clip = (clip + (-20, -20, 20, 20)) & page.rect if not clip.is_empty else page.rect
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, annots=True).tobytes("png")
