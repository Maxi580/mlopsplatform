import json
import mimetypes
import subprocess
import sys
from dataclasses import dataclass, field

from mlp_core import config


class UnreadableDocument(ValueError):
    """The file is no text file or PDF, or its text can't be read."""


@dataclass(frozen=True)
class ExtractedText:
    text: str
    type: str
    pages: int | None = None
    warnings: list[str] = field(default_factory=list)


def extracted_text(name: str, content: bytes) -> ExtractedText:
    """The file's text: a PDF's with page lines, a UTF-8 text file's as it is; else
    UnreadableDocument."""
    if (mimetypes.guess_type(name)[0] or "").startswith("image/"):
        raise UnreadableDocument(f"{name} is an image; only text files and PDF are taken")
    if name.lower().endswith(".pdf") or content.startswith(b"%PDF"):
        return pdf_text(name, content)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise UnreadableDocument(f"{name} is no UTF-8 text file or PDF") from None
    if "\x00" in text:
        raise UnreadableDocument(f"{name} is no UTF-8 text file or PDF")
    return ExtractedText(text, "text")


def pdf_text(name: str, content: bytes) -> ExtractedText:
    """The PDF's pages after page lines, read in a short-lived process, as the parser may hang or
    bloat on a hostile file; a warning names the pages without text."""
    # 1. Each page's text, from a process with a time and memory cap.
    command = [sys.executable, "-I", "-m", "mlp_api.serving.documents.pdf_pages"]
    try:
        read = subprocess.run(
            [*command, str(config.DOCUMENT_PDF_MEMORY_MB)],
            input=content,
            capture_output=True,
            timeout=config.DOCUMENT_PDF_TIMEOUT.total_seconds(),
        )
        pages = json.loads(read.stdout) if read.returncode == 0 else None
    except (subprocess.TimeoutExpired, ValueError):
        pages = None
    if pages is None:
        raise UnreadableDocument(f"couldn't read this PDF: {name}")

    # 2. The text with page lines, and which pages have none.
    text = "\n".join(
        f"{config.DOCUMENT_PAGE_LINE.format(page=number)}\n{page}"
        for number, page in enumerate(pages, 1)
    )
    empty = [number for number, page in enumerate(pages, 1) if not page.strip()]
    if not empty:
        return ExtractedText(text, "pdf", len(pages))
    warning = f"{page_ranges(empty)} {'has' if len(empty) == 1 else 'have'} no text; scanned?"
    return ExtractedText(text, "pdf", len(pages), [warning])


def page_ranges(pages: list[int]) -> str:
    """`page 3`, or `pages 2–4 and 6`."""
    ranges, start = [], pages[0]
    for previous, page in zip(pages, [*pages[1:], None], strict=True):
        if page != previous + 1:
            ranges.append(str(start) if start == previous else f"{start}–{previous}")
            start = page
    if len(pages) == 1:
        return f"page {ranges[0]}"
    listed = ", ".join(ranges[:-1])
    return f"pages {listed} and {ranges[-1]}" if listed else f"pages {ranges[0]}"
