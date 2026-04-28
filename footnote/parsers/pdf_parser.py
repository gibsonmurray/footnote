from __future__ import annotations
import re
from pathlib import Path
from typing import Any

import pdfplumber

from footnote.models import DocumentChunk, LocationMeta
from footnote.parsers.base import BaseParser

_HEADING_MAX_WORDS = 10

# Looks like a heading: short, no trailing period, title/upper case
_ALL_CAPS_RE = re.compile(r"^[A-Z0-9][A-Z0-9 \t\-:&/\.]{2,}$")
_ATX_RE = re.compile(r"^#{1,6}\s+(.+)$")


def _heading_level(line: str) -> tuple[int, str] | None:
    """Return (level, title) if line looks like a heading, else None."""
    stripped = line.strip()
    if not stripped:
        return None

    # ATX markdown headings
    m = _ATX_RE.match(stripped)
    if m:
        hashes = len(line) - len(line.lstrip("#"))
        return hashes, m.group(1).strip()

    words = stripped.split()
    if len(words) > _HEADING_MAX_WORDS:
        return None
    if stripped.endswith(".") or stripped.endswith(","):
        return None

    # All-caps short line
    if _ALL_CAPS_RE.match(stripped) and len(words) >= 2:
        return 1, stripped.title()

    # Title-case short line (no lowercase start, no sentence punctuation)
    if stripped[0].isupper() and not re.search(r"[,;]", stripped):
        # Heuristic: if ALL words are capitalized or it's short, it's a heading
        cap_words = sum(1 for w in words if w[0].isupper() or not w[0].isalpha())
        if cap_words == len(words) and len(words) <= 6:
            return 2, stripped

    return None


def _parse_page_text(text: str) -> list[tuple[str, bool]]:
    """
    Parse a page's raw text into (content, is_heading) tuples.
    Groups consecutive non-heading lines into paragraph blocks.
    """
    lines = text.splitlines()
    results: list[tuple[str, bool]] = []
    para_lines: list[str] = []

    def flush():
        nonlocal para_lines
        if para_lines:
            results.append((" ".join(para_lines), False))
            para_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
            continue

        hl = _heading_level(stripped)
        if hl is not None:
            flush()
            results.append((stripped, True))
        else:
            para_lines.append(stripped)

    flush()
    return results


class PdfParser(BaseParser):
    def parse(self, file_path: Path) -> tuple[list[DocumentChunk], dict[str, Any]]:
        chunks: list[DocumentChunk] = []
        char_offset = 0
        para_index = 0
        metadata: dict[str, Any] = {}

        with pdfplumber.open(file_path) as pdf:
            metadata["page_count"] = len(pdf.pages)
            if pdf.metadata:
                for key in ("Title", "Author", "Subject", "Creator"):
                    val = pdf.metadata.get(key)
                    if val:
                        metadata[key.lower()] = val

            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if not page_text.strip():
                    continue

                items = _parse_page_text(page_text)

                for content, is_heading in items:
                    if not content:
                        continue

                    if is_heading:
                        hl = _heading_level(content)
                        if hl:
                            level, title = hl
                            self._push_heading(level, title)
                        # Emit heading as its own chunk so it's searchable
                        chunk = DocumentChunk(
                            chunk_index=para_index,
                            text=content,
                            token_count=0,
                            location=LocationMeta(
                                paragraph_index=para_index,
                                page_number=page.page_number,
                                section_path=self._current_section_path(),
                                char_offset=char_offset,
                            ),
                        )
                        chunks.append(chunk)
                        para_index += 1
                        char_offset += len(content) + 1
                    else:
                        chunk = DocumentChunk(
                            chunk_index=para_index,
                            text=content,
                            token_count=0,
                            location=LocationMeta(
                                paragraph_index=para_index,
                                page_number=page.page_number,
                                section_path=self._current_section_path(),
                                char_offset=char_offset,
                            ),
                        )
                        chunks.append(chunk)
                        para_index += 1
                        char_offset += len(content) + 1

        return chunks, metadata
