from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LocationMeta:
    paragraph_index: int           # 0-indexed, always present
    page_number: int | None        # 1-indexed; None for formats without reliable pages
    section_path: list[str]        # breadcrumb of headings, e.g. ["Chapter 1", "1.2 Methods"]
    char_offset: int               # character offset from document start
    line_number: int | None = None # for plain text; None otherwise

    def label(self) -> str:
        """Short human-readable location label for display."""
        parts: list[str] = []
        if self.page_number is not None:
            parts.append(f"p.{self.page_number}")
        parts.append(f"¶{self.paragraph_index + 1}")
        if self.line_number is not None:
            parts.append(f"L{self.line_number}")
        return "  ".join(parts) if parts else "—"

    def section_label(self) -> str:
        if not self.section_path:
            return "—"
        return " › ".join(self.section_path)


@dataclass
class DocumentChunk:
    chunk_index: int
    text: str
    token_count: int
    location: LocationMeta


@dataclass
class DocumentInfo:
    file_path: str
    file_type: str            # "pdf" | "docx" | "rtf" | "txt" | "md"
    total_chunks: int
    total_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Citation:
    chunk_index: int
    location: LocationMeta
    excerpt: str              # short verbatim quote from the chunk


@dataclass
class AnswerResult:
    answer: str
    citations: list[Citation]
    tokens_used: dict[str, int]  # input, output, cache_read_input, cache_creation_input
