from __future__ import annotations
import re
from pathlib import Path
from typing import Any

from footnote.models import DocumentChunk, LocationMeta
from footnote.parsers.base import BaseParser

# ATX-style markdown headings
_ATX_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
# Setext-style underlines (must look ahead — handled inline)
_SETEXT_H1 = re.compile(r"^=+$")
_SETEXT_H2 = re.compile(r"^-+$")
# Page break marker, e.g. "--- Page 3 ---" or "\f"
_PAGE_MARKER = re.compile(r"[-=]{3,}\s*[Pp]age\s+(\d+)\s*[-=]{3,}")


class TextParser(BaseParser):
    def parse(self, file_path: Path) -> tuple[list[DocumentChunk], dict[str, Any]]:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()

        chunks: list[DocumentChunk] = []
        char_offset = 0
        para_index = 0
        current_page: int | None = None
        current_line = 1
        metadata: dict[str, Any] = {"line_count": len(lines)}

        # Group lines into paragraphs (separated by blank lines)
        para_lines: list[str] = []
        para_start_line = 1

        def flush_para() -> None:
            nonlocal para_index, char_offset, para_start_line
            nonlocal para_lines

            para_text = "\n".join(para_lines).strip()
            if not para_text:
                para_lines = []
                return

            # Detect and handle heading
            first = para_lines[0] if para_lines else ""
            second = para_lines[1] if len(para_lines) > 1 else ""

            heading_level = None
            heading_title = None

            atx_match = _ATX_HEADING.match(first)
            if atx_match:
                heading_level = len(atx_match.group(1))
                heading_title = atx_match.group(2).strip()
            elif _SETEXT_H1.match(second) and first:
                heading_level = 1
                heading_title = first.strip()
            elif _SETEXT_H2.match(second) and first:
                heading_level = 2
                heading_title = first.strip()

            if heading_level is not None and heading_title:
                self._push_heading(heading_level, heading_title)

            section_path = self._current_section_path()
            chunk = DocumentChunk(
                chunk_index=para_index,
                text=para_text,
                token_count=0,
                location=LocationMeta(
                    paragraph_index=para_index,
                    page_number=current_page,
                    section_path=section_path,
                    char_offset=char_offset,
                    line_number=para_start_line,
                ),
            )
            chunks.append(chunk)
            para_index += 1
            char_offset += len(para_text) + 2
            para_lines = []

        for i, line in enumerate(lines):
            current_line = i + 1

            # Detect page marker
            pm = _PAGE_MARKER.match(line.strip())
            if pm:
                flush_para()
                current_page = int(pm.group(1))
                para_start_line = current_line + 1
                continue

            if line.strip() == "":
                if para_lines:
                    para_start_line_saved = para_start_line
                    flush_para()
                    para_start_line = current_line + 1
            else:
                if not para_lines:
                    para_start_line = current_line
                para_lines.append(line)

        # Flush any remaining content
        if para_lines:
            flush_para()

        return chunks, metadata
