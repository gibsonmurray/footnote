from __future__ import annotations
import asyncio
import os
from pathlib import Path

import typer
from rich.prompt import Prompt

import footnote.display as display
from footnote.chunker import chunk_document, total_tokens
from footnote.models import DocumentInfo
from footnote.config import MAX_CONTEXT_TOKENS, RELEVANCE_CANDIDATE_TOKENS

console = display.console

app = typer.Typer(
    name="footnote",
    help="AI-powered document Q&A with exact citations.",
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)

PARSERS: dict[str, type] = {}


def _load_parsers() -> None:
    global PARSERS
    if PARSERS:
        return
    from footnote.parsers import PdfParser, DocxParser, EpubParser, RtfParser, TextParser
    PARSERS = {
        ".pdf": PdfParser,
        ".docx": DocxParser,
        ".doc": DocxParser,
        ".epub": EpubParser,
        ".rtf": RtfParser,
        ".txt": TextParser,
        ".md": TextParser,
        ".markdown": TextParser,
    }


def _check_api_key() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        display.render_error(
            "ANTHROPIC_API_KEY is not set.\n"
            "Export it with:  export ANTHROPIC_API_KEY=sk-ant-..."
        )
        raise typer.Exit(1)


def _parse_file(file: Path, quiet: bool = False) -> tuple[list, DocumentInfo]:
    _load_parsers()

    suffix = file.suffix.lower()
    parser_class = PARSERS.get(suffix)
    if not parser_class:
        display.render_error(
            f"Unsupported format: '{suffix}'\n"
            f"Supported: {', '.join(sorted(PARSERS))}"
        )
        raise typer.Exit(1)

    file_type = suffix.lstrip(".")
    if file_type == "markdown":
        file_type = "md"

    with console.status(f"[grey50]parsing {file.name}…[/grey50]", spinner="dots"):
        parser = parser_class()
        raw_chunks, metadata = parser.parse(file)

    if not raw_chunks:
        display.render_error("No content could be extracted from the document.")
        raise typer.Exit(1)

    if file_type == "rtf" and not quiet:
        display.render_warning("RTF has limited structural metadata — citations use paragraph index only.")

    with console.status("[grey50]chunking…[/grey50]", spinner="dots"):
        chunks = chunk_document(raw_chunks)

    tok = total_tokens(chunks)
    if tok > MAX_CONTEXT_TOKENS and not quiet:
        coverage_pct = min(100, round(RELEVANCE_CANDIDATE_TOKENS / tok * 100))
        display.render_warning(
            f"Large document ({tok:,} tokens, ~{tok // 750:,} pages). "
            f"Retrieval selects the top ~{coverage_pct}% per question. "
            f"Add [bold]--embed[/bold] for semantic search."
        )

    doc_info = DocumentInfo(
        file_path=str(file),
        file_type=file_type,
        total_chunks=len(chunks),
        total_tokens=tok,
        metadata=metadata,
    )
    return chunks, doc_info


def _auto_embed_index(chunks, file: Path, force: bool = False):
    from footnote.embeddings import load_index, get_or_build_index

    cached = load_index(file)
    if cached is not None:
        display.render_status("embedding index loaded from cache")
        return cached

    tok = total_tokens(chunks)
    if force or tok > MAX_CONTEXT_TOKENS:
        display.render_status(f"building embedding index ({len(chunks)} chunks) — saved for future runs")
        with console.status("[grey50]embedding…[/grey50]", spinner="dots"):
            return get_or_build_index(chunks, file)

    return None


# ─── Commands ────────────────────────────────────────────────────────────────

@app.command()
def ask(
    file: Path = typer.Argument(..., help="Document to analyze", exists=True),
    question: str = typer.Argument(..., help="Question to ask about the document"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show token usage"),
    embed: bool = typer.Option(False, "--embed", "-e", help="Use semantic embedding retrieval"),
):
    """
    Ask a single question about a document and get an answer with exact citations.

    Examples:
      footnote ask report.pdf "What were the main findings?"
      footnote ask novel.pdf "Why does the protagonist leave?" --embed
      footnote ask thesis.docx "What methodology was used?" --verbose
    """
    _check_api_key()
    chunks, doc_info = _parse_file(file)

    embed_index = _auto_embed_index(chunks, file, force=embed)

    from footnote.ai import stream_ask

    async def _run():
        result = None
        console.print()
        async for kind, val in stream_ask(chunks, question, doc_info, embed_index=embed_index):
            if kind == "text":
                console.print(val, end="", markup=False, highlight=False)
            elif kind == "result":
                result = val
        console.print()
        return result

    result = asyncio.run(_run())
    if result:
        display.render_citations_footer(result.citations, verbose=verbose, tokens=result.tokens_used)


@app.command()
def chat(
    file: Path = typer.Argument(..., help="Document to analyze", exists=True),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show token usage after each answer"),
    embed: bool = typer.Option(False, "--embed", "-e", help="Use semantic embedding retrieval"),
):
    """
    Start an interactive Q&A session about a document.

    The document is loaded once — all questions in the session reuse it.
    Use --embed for better retrieval on large documents.

    Examples:
      footnote chat paper.pdf
      footnote chat novel.pdf --embed
    """
    _check_api_key()
    chunks, doc_info = _parse_file(file)

    embed_index = _auto_embed_index(chunks, file, force=embed)

    from footnote.ai import ChatSession
    session = ChatSession(chunks, doc_info, embed_index=embed_index)

    retrieval = "semantic" if embed_index is not None else "BM25"
    display.render_chat_header(doc_info, retrieval)

    async def _loop() -> None:
        last_citations: list = []
        turn = 0
        while True:
            try:
                question = Prompt.ask("[bold steel_blue1] ›[/bold steel_blue1]")
            except (EOFError, KeyboardInterrupt):
                display.render_chat_goodbye()
                break

            q = question.strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit", "q", ":q"):
                display.render_chat_goodbye()
                break

            # Citation toggle commands
            if last_citations:
                if q.isdigit():
                    idx = int(q) - 1
                    if 0 <= idx < len(last_citations):
                        display.render_citation_detail(last_citations[idx], idx + 1)
                    else:
                        console.print(f"\n  [grey50]no source [{q}][/grey50]\n")
                    continue
                if q.lower() in ("s", "sources", "show"):
                    display.render_citations_all(last_citations)
                    continue

            turn += 1
            display.render_chat_turn(turn)
            console.print()

            result = None
            async for kind, val in session.stream_turn(q):
                if kind == "text":
                    console.print(val, end="", markup=False, highlight=False)
                elif kind == "result":
                    result = val
            console.print()

            last_citations = result.citations if result else []
            display.render_citations_footer(
                last_citations,
                verbose=verbose,
                tokens=result.tokens_used if result else {},
            )

    asyncio.run(_loop())


@app.command()
def index(
    file: Path = typer.Argument(..., help="Document to build embedding index for", exists=True),
    force: bool = typer.Option(False, "--force", "-f", help="Rebuild even if a valid index exists"),
):
    """
    Pre-build the semantic embedding index for a document.

    The index is stored in the local ChromaDB at ~/.footnote/chroma.
    Subsequent ask --embed and chat --embed calls load it instantly.

    Examples:
      footnote index novel.pdf
      footnote index thesis.docx --force
    """
    from footnote.embeddings import build_index, save_index, load_index, EMBED_MODEL
    from footnote.config import CHROMA_DIR
    from rich.progress import Progress, SpinnerColumn, BarColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn

    chunks, doc_info = _parse_file(file, quiet=True)

    if not force:
        cached = load_index(file)
        if cached is not None:
            display.render_index_cached(
                CHROMA_DIR,
                cached.n_chunks,
                cached.dims,
                EMBED_MODEL,
            )
            return

    n = len(chunks)
    display.render_index_header(n, EMBED_MODEL)

    with Progress(
        SpinnerColumn(style="steel_blue1"),
        TextColumn("[grey50]{task.description}[/grey50]"),
        BarColumn(
            complete_style="steel_blue1",
            finished_style="green3",
            bar_width=40,
        ),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task(f"embedding {n} chunks", total=n)

        def on_chunk(current: int, total: int) -> None:
            progress.update(task, completed=current + 1)

        idx = build_index(chunks, file, progress_callback=on_chunk)

    display.render_index_done(CHROMA_DIR, n, idx.dims, EMBED_MODEL)


@app.command()
def info(
    file: Path = typer.Argument(..., help="Document to inspect", exists=True),
):
    """
    Show document structure, metadata, and chunk breakdown.

    Example:
      footnote info report.docx
    """
    chunks, doc_info = _parse_file(file)
    display.render_document_info(doc_info, chunks)


if __name__ == "__main__":
    app()
