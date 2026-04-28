from __future__ import annotations
import re
from pathlib import Path
from typing import Any

from striprtf.striprtf import rtf_to_text

from footnote.models import DocumentChunk, LocationMeta
from footnote.parsers.base import BaseParser


class RtfParser(BaseParser):
    def parse(self, file_path: Path) -> tuple[list[DocumentChunk], dict[str, Any]]:
        raw = file_path.read_bytes().decode("latin-1", errors="replace")
        plain = rtf_to_text(raw)

        chunks: list[DocumentChunk] = []
        char_offset = 0
        para_index = 0
        metadata: dict[str, Any] = {"format": "rtf", "note": "RTF citations have limited location precision"}

        # Split on blank lines
        raw_paragraphs = re.split(r"\n{2,}", plain)

        for raw_para in raw_paragraphs:
            text = raw_para.strip()
            if not text:
                char_offset += len(raw_para) + 2
                continue

            chunk = DocumentChunk(
                chunk_index=para_index,
                text=text,
                token_count=0,
                location=LocationMeta(
                    paragraph_index=para_index,
                    page_number=None,
                    section_path=self._current_section_path(),
                    char_offset=char_offset,
                ),
            )
            chunks.append(chunk)
            para_index += 1
            char_offset += len(raw_para) + 2

        metadata["paragraph_count"] = para_index
        return chunks, metadata
