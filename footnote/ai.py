from __future__ import annotations
import json
import os
import re
from typing import TYPE_CHECKING, Any, AsyncGenerator

import anthropic

from footnote.config import MODEL, MAX_CONTEXT_TOKENS, RELEVANCE_CANDIDATE_TOKENS, MAX_CACHE_BREAKPOINTS
from footnote.models import AnswerResult, Citation, DocumentChunk, DocumentInfo, LocationMeta
from footnote.chunker import select_relevant_chunks, total_tokens

if TYPE_CHECKING:
    from footnote.embeddings import EmbedIndex


def _retrieve(
    question: str,
    chunks: list[DocumentChunk],
    embed_index: "EmbedIndex | None",
    max_tokens: int,
) -> list[DocumentChunk]:
    if embed_index is not None:
        from footnote.embeddings import select_relevant_chunks_semantic
        return select_relevant_chunks_semantic(question, chunks, embed_index, max_tokens)
    return select_relevant_chunks(question, chunks, max_tokens)


_SYSTEM_PROMPT = """\
You are a precise document analyst. Answer questions based ONLY on the document \
provided. Always cite specific locations for every factual claim.

Format your response in exactly this structure — no other text before or after:
<a>
Your complete answer in plain prose.
</a>
<c>
[{"chunk_index": N, "excerpt": "verbatim quote up to 60 words"}]
</c>

Rules:
- Answer fully inside the <a> block
- The <c> block must contain only a valid JSON array of citation objects
- Citations must not be empty unless the document has no relevant information
- Excerpts must be verbatim quotes from the document, not paraphrases
- If the document does not answer the question, say so clearly and set <c> to []"""


class _StreamParser:
    """
    Incremental parser for <a>answer</a><c>citations json</c> streaming output.
    Call feed() with each text chunk; it returns displayable answer text.
    Call get_citations_json() after streaming finishes.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_answer = False
        self._answer_done = False
        self._citations_buf = ""
        self._skip_leading_newline = False

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        out = ""

        while self._buf:
            if not self._in_answer and not self._answer_done:
                idx = self._buf.find("<a>")
                if idx >= 0:
                    self._buf = self._buf[idx + 3:]
                    self._in_answer = True
                    self._skip_leading_newline = True
                elif len(self._buf) > 3:
                    self._buf = self._buf[-3:]
                    break
                else:
                    break

            elif self._in_answer:
                if self._skip_leading_newline:
                    if self._buf and self._buf[0] == "\n":
                        self._buf = self._buf[1:]
                    self._skip_leading_newline = False
                    continue

                idx = self._buf.find("</a>")
                if idx >= 0:
                    out += self._buf[:idx]
                    self._buf = self._buf[idx + 4:]
                    self._in_answer = False
                    self._answer_done = True
                else:
                    safe = max(0, len(self._buf) - 4)
                    out += self._buf[:safe]
                    self._buf = self._buf[safe:]
                    break

            else:  # answer_done, collecting citations
                self._citations_buf += self._buf
                self._buf = ""

        return out

    def flush(self) -> str:
        if self._in_answer and self._buf:
            out = self._buf
            self._buf = ""
            return out
        return ""

    def get_citations_json(self) -> str:
        text = self._citations_buf
        s = text.find("<c>")
        e = text.find("</c>")
        if s >= 0 and e > s:
            return text[s + 3:e].strip()
        text = text.strip()
        if text.startswith("["):
            return text
        return "[]"


def _parse_citations_json(json_str: str, chunks: list[DocumentChunk]) -> list[Citation]:
    try:
        raw = json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        return []
    chunk_map = {c.chunk_index: c for c in chunks}
    citations: list[Citation] = []
    for rc in raw:
        ci = rc.get("chunk_index")
        if ci is None:
            continue
        chunk = chunk_map.get(ci)
        if chunk is None:
            continue
        citations.append(Citation(
            chunk_index=ci,
            location=chunk.location,
            excerpt=rc.get("excerpt", ""),
        ))
    return citations


def _parse_ai_response(raw: str, chunks: list[DocumentChunk]) -> tuple[str, list[Citation]]:
    """Parse response — handles XML format and falls back to JSON."""
    raw = raw.strip()

    a_start = raw.find("<a>")
    a_end = raw.find("</a>")
    if a_start >= 0 and a_end > a_start:
        answer = raw[a_start + 3:a_end].strip()
        c_start = raw.find("<c>")
        c_end = raw.find("</c>")
        cit_json = raw[c_start + 3:c_end].strip() if c_start >= 0 and c_end > c_start else "[]"
        return answer, _parse_citations_json(cit_json, chunks)

    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw, []

    answer = data.get("answer", raw)
    raw_citations = data.get("citations", [])
    chunk_map = {c.chunk_index: c for c in chunks}
    citations: list[Citation] = []
    for rc in raw_citations:
        ci = rc.get("chunk_index")
        if ci is None:
            continue
        chunk = chunk_map.get(ci)
        if chunk is None:
            continue
        citations.append(Citation(
            chunk_index=ci,
            location=chunk.location,
            excerpt=rc.get("excerpt", ""),
        ))
    return answer, citations


def _format_chunks_for_prompt(chunks: list[DocumentChunk]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        loc = chunk.location
        header_parts = [f"[CHUNK {chunk.chunk_index}]"]
        if loc.page_number is not None:
            header_parts.append(f"Page {loc.page_number}")
        header_parts.append(f"Paragraph {loc.paragraph_index + 1}")
        if loc.section_path:
            header_parts.append(f"Section: {' › '.join(loc.section_path)}")
        if loc.line_number is not None:
            header_parts.append(f"Line {loc.line_number}")
        header = "  |  ".join(header_parts)
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)


def _build_document_content_blocks(chunks: list[DocumentChunk]) -> list[dict[str, Any]]:
    doc_text = _format_chunks_for_prompt(chunks)
    chunk_size = max(len(doc_text) // MAX_CACHE_BREAKPOINTS, 4000)

    segments: list[str] = []
    start = 0
    while start < len(doc_text):
        end = min(start + chunk_size, len(doc_text))
        boundary = doc_text.rfind("\n\n", start, end)
        if boundary > start + chunk_size // 2:
            end = boundary + 2
        segments.append(doc_text[start:end])
        start = end

    if len(segments) > MAX_CACHE_BREAKPOINTS:
        segments = segments[: MAX_CACHE_BREAKPOINTS - 1] + [
            "".join(segments[MAX_CACHE_BREAKPOINTS - 1:])
        ]

    blocks: list[dict[str, Any]] = []
    for seg in segments:
        blocks.append({"type": "text", "text": seg, "cache_control": {"type": "ephemeral"}})
    return blocks


def _extract_usage(usage: Any) -> dict[str, int]:
    return {
        "input": getattr(usage, "input_tokens", 0),
        "output": getattr(usage, "output_tokens", 0),
        "cache_read_input": getattr(usage, "cache_read_input_tokens", 0),
        "cache_creation_input": getattr(usage, "cache_creation_input_tokens", 0),
    }


# ─── Streaming generators ────────────────────────────────────────────────────

async def stream_ask(
    chunks: list[DocumentChunk],
    question: str,
    doc_info: DocumentInfo,
    embed_index: "EmbedIndex | None" = None,
) -> AsyncGenerator[tuple[str, Any], None]:
    """
    Yields ('text', str) for each streamed answer chunk,
    then ('result', AnswerResult) once complete.
    """
    client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    total = total_tokens(chunks)
    active = _retrieve(question, chunks, embed_index, RELEVANCE_CANDIDATE_TOKENS) if total > MAX_CONTEXT_TOKENS else chunks
    doc_blocks = _build_document_content_blocks(active)

    messages: list[dict[str, Any]] = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Here is the document to analyze:\n\n"},
            *doc_blocks,
            {"type": "text", "text": f"\n\nQuestion: {question}"},
        ],
    }]

    parser = _StreamParser()
    usage = None

    async with client.messages.stream(
        model=MODEL,
        max_tokens=2048,
        system=_SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        async for text_chunk in stream.text_stream:
            displayable = parser.feed(text_chunk)
            if displayable:
                yield "text", displayable
        remaining = parser.flush()
        if remaining:
            yield "text", remaining
        final = await stream.get_final_message()
        usage = _extract_usage(final.usage)

    citations = _parse_citations_json(parser.get_citations_json(), active)
    yield "result", AnswerResult(answer="", citations=citations, tokens_used=usage or {})


class ChatSession:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        doc_info: DocumentInfo,
        embed_index: "EmbedIndex | None" = None,
    ) -> None:
        self._doc_info = doc_info
        self._client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self._all_chunks = chunks
        self._embed_index = embed_index
        self._needs_filtering = total_tokens(chunks) > MAX_CONTEXT_TOKENS

        if not self._needs_filtering:
            self._doc_blocks = _build_document_content_blocks(chunks)
            self._messages: list[dict[str, Any]] = []
        else:
            self._last_answer: str = ""

    async def stream_turn(self, question: str) -> AsyncGenerator[tuple[str, Any], None]:
        if self._needs_filtering:
            async for item in self._stream_large(question):
                yield item
        else:
            async for item in self._stream_small(question):
                yield item

    async def _stream_small(self, question: str) -> AsyncGenerator[tuple[str, Any], None]:
        if not self._messages:
            self._messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Here is the document to analyze:\n\n"},
                    *self._doc_blocks,
                    {"type": "text", "text": f"\n\nQuestion: {question}"},
                ],
            })
        else:
            self._messages.append({"role": "user", "content": question})

        parser = _StreamParser()
        full_raw = ""
        usage = None

        async with self._client.messages.stream(
            model=MODEL,
            max_tokens=2048,
            system=_SYSTEM_PROMPT,
            messages=self._messages,
        ) as stream:
            async for text_chunk in stream.text_stream:
                full_raw += text_chunk
                displayable = parser.feed(text_chunk)
                if displayable:
                    yield "text", displayable
            remaining = parser.flush()
            if remaining:
                yield "text", remaining
            final = await stream.get_final_message()
            usage = _extract_usage(final.usage)

        self._messages.append({"role": "assistant", "content": full_raw})
        citations = _parse_citations_json(parser.get_citations_json(), self._all_chunks)
        yield "result", AnswerResult(answer="", citations=citations, tokens_used=usage or {})

    async def _stream_large(self, question: str) -> AsyncGenerator[tuple[str, Any], None]:
        active = _retrieve(question, self._all_chunks, self._embed_index, RELEVANCE_CANDIDATE_TOKENS)
        doc_blocks = _build_document_content_blocks(active)

        content: list[dict[str, Any]] = [
            {"type": "text", "text": "Here is a selection of the most relevant passages from the document:\n\n"},
            *doc_blocks,
        ]
        if self._last_answer:
            content.append({
                "type": "text",
                "text": f"\n\nContext from the previous question in this session: {self._last_answer[:300]}",
            })
        content.append({"type": "text", "text": f"\n\nQuestion: {question}"})

        messages = [{"role": "user", "content": content}]

        parser = _StreamParser()
        answer_text = ""
        usage = None

        async with self._client.messages.stream(
            model=MODEL,
            max_tokens=2048,
            system=_SYSTEM_PROMPT,
            messages=messages,
        ) as stream:
            async for text_chunk in stream.text_stream:
                displayable = parser.feed(text_chunk)
                if displayable:
                    answer_text += displayable
                    yield "text", displayable
            remaining = parser.flush()
            if remaining:
                answer_text += remaining
                yield "text", remaining
            final = await stream.get_final_message()
            usage = _extract_usage(final.usage)

        self._last_answer = answer_text[:300]
        citations = _parse_citations_json(parser.get_citations_json(), active)
        yield "result", AnswerResult(answer="", citations=citations, tokens_used=usage or {})
