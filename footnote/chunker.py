from __future__ import annotations
import re
from typing import Sequence

import tiktoken

from footnote.config import CHUNK_TARGET_TOKENS, MIN_CHUNK_TOKENS, CHUNK_OVERLAP_SENTENCES, RELEVANCE_CANDIDATE_TOKENS
from footnote.models import DocumentChunk, LocationMeta

_ENC = tiktoken.get_encoding("cl100k_base")

_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\'\(])")


def _count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _split_sentences(text: str) -> list[str]:
    parts = _SENT_BOUNDARY.split(text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(
    raw_paragraphs: list[DocumentChunk],
    target_tokens: int = CHUNK_TARGET_TOKENS,
    min_tokens: int = MIN_CHUNK_TOKENS,
    overlap_sentences: int = CHUNK_OVERLAP_SENTENCES,
) -> list[DocumentChunk]:
    """
    Chunk strategy:
    1. Each paragraph is a chunk candidate.
    2. Paragraphs shorter than min_tokens merge with the next paragraph
       (or previous if at end of document) as long as combined ≤ target_tokens.
    3. Paragraphs longer than target_tokens are split at sentence boundaries,
       with overlap_sentences carried forward.
    4. Every output chunk retains the LocationMeta of its first contributing paragraph.
    """
    if not raw_paragraphs:
        return []

    # First pass: count tokens for raw paragraphs
    for para in raw_paragraphs:
        para.token_count = _count_tokens(para.text)

    # Second pass: merge short paragraphs into neighbors
    merged: list[DocumentChunk] = []
    pending_text = ""
    pending_tokens = 0
    pending_location = raw_paragraphs[0].location

    for para in raw_paragraphs:
        tok = para.token_count
        combined_tokens = pending_tokens + (1 if pending_text else 0) + tok

        if not pending_text:
            # Start fresh accumulation
            pending_text = para.text
            pending_tokens = tok
            pending_location = para.location
        elif tok < min_tokens and combined_tokens <= target_tokens:
            # Merge short paragraph into current accumulation
            pending_text = pending_text + "\n\n" + para.text
            pending_tokens = combined_tokens
        elif pending_tokens < min_tokens and combined_tokens <= target_tokens:
            # Current accumulation was short, merge with next
            pending_text = pending_text + "\n\n" + para.text
            pending_tokens = combined_tokens
        else:
            # Flush current accumulation
            merged.append(DocumentChunk(
                chunk_index=len(merged),
                text=pending_text,
                token_count=pending_tokens,
                location=pending_location,
            ))
            pending_text = para.text
            pending_tokens = tok
            pending_location = para.location

    # Flush last
    if pending_text:
        merged.append(DocumentChunk(
            chunk_index=len(merged),
            text=pending_text,
            token_count=pending_tokens,
            location=pending_location,
        ))

    # Third pass: split oversized chunks at sentence boundaries
    final: list[DocumentChunk] = []
    overlap_buf: list[str] = []   # sentences carried from previous chunk

    for candidate in merged:
        if candidate.token_count <= target_tokens:
            # Fits as-is; prepend overlap if we have it
            if overlap_buf:
                text = " ".join(overlap_buf) + " " + candidate.text
                tok = _count_tokens(text)
            else:
                text = candidate.text
                tok = candidate.token_count

            final.append(DocumentChunk(
                chunk_index=len(final),
                text=text,
                token_count=tok,
                location=candidate.location,
            ))
            # Carry last overlap_sentences for next chunk
            sents = _split_sentences(candidate.text)
            overlap_buf = sents[-overlap_sentences:] if len(sents) > overlap_sentences else []
        else:
            # Split at sentence boundaries
            sentences = _split_sentences(candidate.text)
            if not sentences:
                sentences = [candidate.text]

            if overlap_buf:
                sentences = overlap_buf + sentences

            buf_sents: list[str] = []
            buf_tokens = 0
            start_location = candidate.location

            for sent in sentences:
                t = _count_tokens(sent)
                if buf_tokens + t > target_tokens and buf_sents:
                    chunk_text = " ".join(buf_sents)
                    final.append(DocumentChunk(
                        chunk_index=len(final),
                        text=chunk_text,
                        token_count=_count_tokens(chunk_text),
                        location=start_location,
                    ))
                    # Overlap
                    overlap_buf = buf_sents[-overlap_sentences:]
                    buf_sents = list(overlap_buf) + [sent]
                    buf_tokens = sum(_count_tokens(s) for s in buf_sents)
                    start_location = candidate.location
                else:
                    buf_sents.append(sent)
                    buf_tokens += t

            if buf_sents:
                chunk_text = " ".join(buf_sents)
                final.append(DocumentChunk(
                    chunk_index=len(final),
                    text=chunk_text,
                    token_count=_count_tokens(chunk_text),
                    location=start_location,
                ))
                overlap_buf = buf_sents[-overlap_sentences:]

    # Re-index
    for i, chunk in enumerate(final):
        chunk.chunk_index = i

    return final


def select_relevant_chunks(
    question: str,
    chunks: list[DocumentChunk],
    max_tokens: int = RELEVANCE_CANDIDATE_TOKENS,
) -> list[DocumentChunk]:
    """
    Score chunks using BM25 (Okapi BM25), which outperforms plain TF-IDF by
    normalizing for document length and using a saturation function on term
    frequency. No external dependencies required.

    BM25 parameters: k1=1.5 (TF saturation), b=0.75 (length normalization).
    Returns the top-scoring subset within max_tokens, in original document order.
    """
    import math

    # Tokenize: 3+ character words, lowercased
    def tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w{3,}\b", text.lower())

    query_terms = set(tokenize(question))
    if not query_terms:
        return _truncate_to_budget(chunks, max_tokens)

    # Pre-tokenize all chunks
    chunk_tokens: list[list[str]] = [tokenize(c.text) for c in chunks]
    n = len(chunks)

    # Document frequency per query term
    df: dict[str, int] = {}
    for terms in chunk_tokens:
        seen = set(terms)
        for t in query_terms & seen:
            df[t] = df.get(t, 0) + 1

    # Average document length (in tokens)
    avg_dl = sum(len(t) for t in chunk_tokens) / max(n, 1)

    k1 = 1.5
    b = 0.75

    scores: list[tuple[float, int]] = []  # (score, original_index)
    for i, (chunk, terms) in enumerate(zip(chunks, chunk_tokens)):
        dl = len(terms)
        tf_map: dict[str, int] = {}
        for t in terms:
            if t in query_terms:
                tf_map[t] = tf_map.get(t, 0) + 1

        score = 0.0
        for t in query_terms:
            if t not in tf_map:
                continue
            tf = tf_map[t]
            idf = math.log((n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1)
            # Length-normalized TF with saturation
            tf_norm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(avg_dl, 1)))
            score += idf * tf_norm

        scores.append((score, i))

    scores.sort(key=lambda x: x[0], reverse=True)

    selected: list[DocumentChunk] = []
    total_tok = 0
    for score, idx in scores:
        chunk = chunks[idx]
        if total_tok + chunk.token_count > max_tokens:
            continue  # skip rather than stop: a smaller later chunk may fit
        selected.append(chunk)
        total_tok += chunk.token_count
        if total_tok >= max_tokens * 0.95:
            break

    selected.sort(key=lambda c: c.chunk_index)
    return selected


def _truncate_to_budget(chunks: list[DocumentChunk], max_tokens: int) -> list[DocumentChunk]:
    result: list[DocumentChunk] = []
    total = 0
    for chunk in chunks:
        if total + chunk.token_count > max_tokens:
            break
        result.append(chunk)
        total += chunk.token_count
    return result


def total_tokens(chunks: list[DocumentChunk]) -> int:
    return sum(c.token_count for c in chunks)
