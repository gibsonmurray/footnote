from __future__ import annotations
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from footnote.models import DocumentChunk
from footnote.chunker import RELEVANCE_CANDIDATE_TOKENS

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

_model = None
_chroma_client = None


def _get_model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(model_name=EMBED_MODEL)
    return _model


def _get_client():
    global _chroma_client
    if _chroma_client is None:
        import chromadb
        from footnote.config import CHROMA_DIR
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _chroma_client


def _collection_name(doc_path: Path) -> str:
    h = hashlib.sha256(str(doc_path.resolve()).encode()).hexdigest()[:16]
    return f"fn_{h}"


@dataclass
class EmbedIndex:
    collection: Any      # chromadb.Collection
    n_chunks: int
    dims: int = field(default=EMBED_DIM)


def build_index(
    chunks: list[DocumentChunk],
    doc_path: Path | str,
    progress_callback: Callable[[int, int], None] | None = None,
) -> EmbedIndex:
    doc_path = Path(doc_path)
    model = _get_model()
    client = _get_client()
    col_name = _collection_name(doc_path)
    mtime = doc_path.stat().st_mtime

    try:
        client.delete_collection(col_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=col_name,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c.text for c in chunks]
    ids = [str(c.chunk_index) for c in chunks]
    total = len(texts)

    embeddings: list[list[float]] = []
    for i, vec in enumerate(model.embed(texts)):
        embeddings.append(vec.tolist())
        if progress_callback:
            progress_callback(i, total)

    metadatas = [{"chunk_index": c.chunk_index, "doc_mtime": mtime} for c in chunks]
    collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas)

    return EmbedIndex(collection=collection, n_chunks=len(chunks))


def save_index(index: EmbedIndex, doc_path: Path | str) -> Path:
    # ChromaDB persists automatically; return the storage dir for display
    from footnote.config import CHROMA_DIR
    return CHROMA_DIR


def load_index(doc_path: Path | str) -> EmbedIndex | None:
    doc_path = Path(doc_path)
    client = _get_client()
    col_name = _collection_name(doc_path)

    try:
        collection = client.get_collection(col_name)
    except Exception:
        return None

    results = collection.get(limit=1, include=["metadatas"])
    if not results["metadatas"]:
        return None

    stored_mtime = results["metadatas"][0].get("doc_mtime", 0.0)
    if doc_path.stat().st_mtime > stored_mtime:
        return None

    return EmbedIndex(collection=collection, n_chunks=collection.count())


def get_or_build_index(
    chunks: list[DocumentChunk],
    doc_path: Path | str,
    progress_callback: Callable[[int, int], None] | None = None,
) -> EmbedIndex:
    cached = load_index(doc_path)
    if cached is not None:
        return cached
    return build_index(chunks, doc_path, progress_callback=progress_callback)


def select_relevant_chunks_semantic(
    question: str,
    chunks: list[DocumentChunk],
    index: EmbedIndex,
    max_tokens: int = RELEVANCE_CANDIDATE_TOKENS,
) -> list[DocumentChunk]:
    model = _get_model()
    q_vec = list(next(model.embed([question])))

    n = index.collection.count()
    if n == 0:
        return chunks

    results = index.collection.query(
        query_embeddings=[q_vec],
        n_results=n,
        include=[],
    )

    chunk_map = {c.chunk_index: c for c in chunks}
    ids = results["ids"][0]  # ordered by similarity (most similar first)

    selected: list[DocumentChunk] = []
    total_tok = 0
    for id_str in ids:
        chunk = chunk_map.get(int(id_str))
        if chunk is None:
            continue
        if total_tok + chunk.token_count <= max_tokens:
            selected.append(chunk)
            total_tok += chunk.token_count
        if total_tok >= max_tokens * 0.95:
            break

    selected.sort(key=lambda c: c.chunk_index)
    return selected
