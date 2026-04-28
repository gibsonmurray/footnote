from __future__ import annotations
import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.oxml.ns import qn

from footnote.models import DocumentChunk, LocationMeta
from footnote.parsers.base import BaseParser

_HEADING_STYLE_RE = re.compile(r"Heading\s+(\d+)", re.IGNORECASE)


def _heading_level(style_name: str) -> int | None:
    m = _HEADING_STYLE_RE.match(style_name or "")
    if m:
        return int(m.group(1))
    if style_name and style_name.lower() == "title":
        return 0
    return None


def _table_to_text(table) -> str:
    """Flatten a docx table into readable text."""
    rows = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


class DocxParser(BaseParser):
    def parse(self, file_path: Path) -> tuple[list[DocumentChunk], dict[str, Any]]:
        doc = Document(file_path)
        chunks: list[DocumentChunk] = []
        char_offset = 0
        para_index = 0
        metadata: dict[str, Any] = {}

        # Extract core properties
        props = doc.core_properties
        if props.title:
            metadata["title"] = props.title
        if props.author:
            metadata["author"] = props.author
        if props.created:
            metadata["created"] = str(props.created)
        if props.modified:
            metadata["modified"] = str(props.modified)

        # Walk document body in order (paragraphs and tables interleaved)
        body = doc.element.body
        for child in body.iterchildren():
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

            if tag == "p":
                # Paragraph
                from docx.text.paragraph import Paragraph as DocxParagraph
                para = DocxParagraph(child, doc)
                text = para.text.strip()
                if not text:
                    char_offset += 1
                    continue

                style_name = para.style.name if para.style else ""
                level = _heading_level(style_name)
                if level is not None:
                    self._push_heading(max(level, 1), text)
                    # Still emit heading text as a chunk so it's searchable
                    section_path = self._current_section_path()
                else:
                    section_path = self._current_section_path()

                chunk = DocumentChunk(
                    chunk_index=para_index,
                    text=text,
                    token_count=0,
                    location=LocationMeta(
                        paragraph_index=para_index,
                        page_number=None,   # docx has no reliable page info
                        section_path=section_path,
                        char_offset=char_offset,
                    ),
                )
                chunks.append(chunk)
                para_index += 1
                char_offset += len(text) + 1

            elif tag == "tbl":
                from docx.table import Table as DocxTable
                table = DocxTable(child, doc)
                text = _table_to_text(table).strip()
                if not text:
                    continue

                section_path = self._current_section_path()
                table_section = section_path + ["[Table]"]

                chunk = DocumentChunk(
                    chunk_index=para_index,
                    text=text,
                    token_count=0,
                    location=LocationMeta(
                        paragraph_index=para_index,
                        page_number=None,
                        section_path=table_section,
                        char_offset=char_offset,
                    ),
                )
                chunks.append(chunk)
                para_index += 1
                char_offset += len(text) + 1

        metadata["paragraph_count"] = para_index
        return chunks, metadata
