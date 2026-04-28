from __future__ import annotations
import re
from pathlib import Path
from typing import Any

from footnote.models import DocumentChunk, LocationMeta
from footnote.parsers.base import BaseParser

_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK_TAGS = {"div", "section", "article", "main", "aside", "blockquote"}
_SKIP_TAGS = {"script", "style", "head", "nav", "figure", "template"}
_MIN_TEXT_LEN = 5


class EpubParser(BaseParser):
    def parse(self, file_path: Path) -> tuple[list[DocumentChunk], dict[str, Any]]:
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup, NavigableString, Tag

        self._bs_classes = (NavigableString, Tag)
        book = epub.read_epub(str(file_path))

        metadata: dict[str, Any] = {}
        if t := book.get_metadata("DC", "title"):
            metadata["title"] = t[0][0]
        if a := book.get_metadata("DC", "creator"):
            metadata["author"] = ", ".join(x[0] for x in a)
        if lang := book.get_metadata("DC", "language"):
            metadata["language"] = lang[0][0]
        if pub := book.get_metadata("DC", "publisher"):
            metadata["publisher"] = pub[0][0]
        if d := book.get_metadata("DC", "date"):
            metadata["date"] = d[0][0]

        self._chunks: list[DocumentChunk] = []
        self._para_index = 0
        self._char_offset = 0
        self._current_page: int | None = None

        for item_id, _ in book.spine:
            item = book.get_item_with_id(item_id)
            if item is None:
                continue
            mt = item.media_type or ""
            if mt not in ("application/xhtml+xml", "text/html"):
                continue

            soup = BeautifulSoup(item.get_content(), "html.parser")
            body = soup.find("body") or soup
            self._walk(body)

        result_chunks = self._chunks
        metadata["paragraph_count"] = self._para_index
        del self._chunks, self._para_index, self._char_offset, self._current_page
        return result_chunks, metadata

    def _walk(self, element) -> None:
        from bs4 import NavigableString, Tag

        for child in element.children:
            if isinstance(child, NavigableString):
                continue
            if not isinstance(child, Tag) or not child.name:
                continue

            tag = child.name
            if tag in _SKIP_TAGS:
                continue

            # EPUB3 page break: <span epub:type="pagebreak" title="42"/>
            epub_type = child.get("epub:type") or child.get("role") or ""
            if "pagebreak" in epub_type:
                self._extract_page_number(child)
                continue

            # Legacy page anchors: <a id="page42"> or <span id="p42">
            el_id = child.get("id") or ""
            if tag in ("a", "span") and re.match(r"(?:page|pg?)\d+", el_id, re.IGNORECASE):
                m = re.search(r"\d+", el_id)
                if m:
                    self._current_page = int(m.group())

            if tag in _HEADING_TAGS:
                self._emit_heading(child, int(tag[1]))
            elif tag == "p":
                self._emit_para(child)
            elif tag in ("ul", "ol"):
                for li in child.find_all("li", recursive=False):
                    self._emit_para(li)
            elif tag in _BLOCK_TAGS:
                # Only recurse if this div contains block-level children;
                # otherwise treat it as a paragraph itself.
                has_blocks = any(
                    isinstance(c, Tag) and c.name in (_HEADING_TAGS | _BLOCK_TAGS | {"p", "ul", "ol"})
                    for c in child.children
                    if isinstance(c, Tag)
                )
                if has_blocks:
                    self._walk(child)
                else:
                    self._emit_para(child)

    def _extract_page_number(self, el) -> None:
        for attr in ("title", "aria-label"):
            val = (el.get(attr) or "").strip()
            if val:
                m = re.search(r"\d+", val)
                if m:
                    self._current_page = int(m.group())
                    return
        text = el.get_text(strip=True)
        m = re.search(r"\d+", text)
        if m:
            self._current_page = int(m.group())

    def _emit_heading(self, el, level: int) -> None:
        text = re.sub(r"\s+", " ", el.get_text(separator=" ", strip=True)).strip()
        if not text:
            return
        self._push_heading(level, text)
        self._add_chunk(text)

    def _emit_para(self, el) -> None:
        text = re.sub(r"\s+", " ", el.get_text(separator=" ", strip=True)).strip()
        if len(text) < _MIN_TEXT_LEN:
            return
        self._add_chunk(text)

    def _add_chunk(self, text: str) -> None:
        self._chunks.append(DocumentChunk(
            chunk_index=self._para_index,
            text=text,
            token_count=0,
            location=LocationMeta(
                paragraph_index=self._para_index,
                page_number=self._current_page,
                section_path=self._current_section_path(),
                char_offset=self._char_offset,
            ),
        ))
        self._para_index += 1
        self._char_offset += len(text) + 1
