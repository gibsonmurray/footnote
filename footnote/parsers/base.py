from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from footnote.models import DocumentChunk, LocationMeta


class BaseParser(ABC):
    """Abstract base for all document parsers."""

    def __init__(self) -> None:
        self._section_stack: list[tuple[int, str]] = []  # (level, title)

    def _push_heading(self, level: int, title: str) -> None:
        """Update the section stack when a heading is encountered."""
        # Pop any headings at the same or deeper level
        self._section_stack = [(l, t) for l, t in self._section_stack if l < level]
        self._section_stack.append((level, title))

    def _current_section_path(self) -> list[str]:
        return [t for _, t in self._section_stack]

    @abstractmethod
    def parse(self, file_path: Path) -> tuple[list[DocumentChunk], dict[str, Any]]:
        """
        Parse a document into raw paragraph-level chunks and metadata.

        Returns:
            chunks: list of DocumentChunk (token_count=0, filled later by chunker)
            metadata: dict with keys like title, author, page_count, etc.
        """
