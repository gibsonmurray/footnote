"""
display.py — all Rich rendering for footnote.

Color system:
  brand / borders : steel_blue1
  answer          : bright_white text, steel_blue1 border
  citations       : gold1
  info / meta     : medium_purple3
  sections        : cyan1
  success         : green3
  error           : red3
  warning         : dark_orange3
  dim             : grey50
"""
from __future__ import annotations
import os
import shutil
from pathlib import Path

from rich.align import Align
from rich.columns import Columns
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.tree import Tree
from rich import box

from footnote.models import AnswerResult, Citation, DocumentChunk, DocumentInfo

# ─── Console ────────────────────────────────────────────────────────────────

console = Console(highlight=False)

# Terminal width cap so panels never look ridiculous on wide terminals
_MAX_WIDTH = 90


def _width() -> int:
    return min(shutil.get_terminal_size().columns, _MAX_WIDTH)


# ─── Public helpers used by cli.py ──────────────────────────────────────────

def render_error(message: str) -> None:
    console.print()
    console.print(Panel(
        f"[red]{message}[/red]",
        title="[bold red] error [/bold red]",
        border_style="red",
        padding=(0, 2),
        width=_width(),
    ))
    console.print()


def render_warning(message: str) -> None:
    console.print(f"[dark_orange3] warning[/dark_orange3]  [dim]{message}[/dim]")


def render_status(message: str) -> None:
    console.print(f"[grey50]{message}[/grey50]")


# ─── Answer ─────────────────────────────────────────────────────────────────

def render_answer(result: AnswerResult, verbose: bool = False) -> None:
    """Legacy boxed answer — used by the ask command."""
    console.print()
    answer_text = Text(result.answer, style="bright_white")
    console.print(Panel(
        answer_text,
        border_style="steel_blue1",
        padding=(1, 3),
        width=_width(),
    ))
    if result.citations:
        _render_citations_compact(result.citations)
    else:
        console.print(f"  [grey50]No citations returned.[/grey50]")
    if verbose:
        _render_token_stats(result.tokens_used)
    console.print()


def render_citations_footer(citations: list[Citation], verbose: bool = False, tokens: dict | None = None) -> None:
    """Compact footer shown after a streamed chat answer."""
    if citations:
        n = len(citations)
        nums = "  ".join(f"[bold grey50][{i}][/bold grey50]" for i in range(1, n + 1))
        hint = f"type a number to expand" + (", s for all" if n > 1 else "")
        console.print(f"\n  {nums}  [grey35]·  {n} source{'s' if n > 1 else ''}  ·  {hint}[/grey35]")
    if verbose and tokens:
        console.print()
        _render_token_stats(tokens)
    console.print()


def render_citation_detail(citation: Citation, number: int) -> None:
    """Single citation expanded inline."""
    loc = citation.location
    loc_parts: list[str] = []
    if loc.page_number is not None:
        loc_parts.append(f"p.{loc.page_number}")
    loc_parts.append(f"§{loc.paragraph_index + 1}")
    if loc.line_number is not None:
        loc_parts.append(f"L{loc.line_number}")
    loc_str = " · ".join(loc_parts)

    sec = loc.section_label()
    sec_str = f"  [dim grey50]{sec}[/dim grey50]" if sec != "—" else ""

    excerpt = citation.excerpt.strip().strip('"')
    if len(excerpt) > 160:
        excerpt = excerpt[:157] + "…"

    console.print()
    console.print(f"  [bold gold1][{number}][/bold gold1]  [gold1]{loc_str}[/gold1]{sec_str}")
    console.print(f"  [dim italic]\"{excerpt}\"[/dim italic]")
    console.print()


def render_citations_all(citations: list[Citation]) -> None:
    """All citations expanded."""
    console.print()
    for i, cit in enumerate(citations, 1):
        render_citation_detail(cit, i)


def _render_citations_compact(citations: list[Citation]) -> None:
    """Footnote-style citation list — compact and readable."""
    n = len(citations)
    label = f"[gold1] {n} source{'s' if n > 1 else ''} [/gold1]"

    lines: list[Text] = []
    for i, cit in enumerate(citations, 1):
        loc = cit.location
        # Location string
        loc_parts: list[str] = []
        if loc.page_number is not None:
            loc_parts.append(f"p.{loc.page_number}")
        loc_parts.append(f"§{loc.paragraph_index + 1}")
        if loc.line_number is not None:
            loc_parts.append(f"L{loc.line_number}")
        loc_str = " · ".join(loc_parts)

        # Section breadcrumb
        sec = loc.section_label()
        if sec == "—":
            sec = ""
        if len(sec) > 45:
            sec = sec[:42] + "…"

        # Excerpt
        excerpt = cit.excerpt.strip().strip('"')
        if len(excerpt) > 120:
            excerpt = excerpt[:117] + "…"

        # Line 1: number + location + section
        header = Text()
        header.append(f" [{i}] ", style="bold gold1")
        header.append(loc_str, style="gold1")
        if sec:
            header.append(f"  ·  {sec}", style="dim gold1")
        lines.append(header)

        # Line 2: excerpt indented
        ex_line = Text()
        ex_line.append("     ")
        ex_line.append(f'"{excerpt}"', style="dim italic")
        lines.append(ex_line)

        if i < n:
            lines.append(Text(""))  # blank line between citations

    content = Group(*lines)
    console.print(Panel(
        content,
        title=label,
        title_align="left",
        border_style="gold1",
        padding=(0, 1),
        width=_width(),
    ))


def _render_token_stats(tokens: dict[str, int]) -> None:
    total_in = tokens.get("input", 0) + tokens.get("cache_read_input", 0) + tokens.get("cache_creation_input", 0)
    cache_read = tokens.get("cache_read_input", 0)
    cache_create = tokens.get("cache_creation_input", 0)
    out = tokens.get("output", 0)
    hit_rate = f"{100 * cache_read / total_in:.0f}%" if total_in else "—"

    t = Table(box=None, show_header=False, padding=(0, 2))
    t.add_column(style="grey50", no_wrap=True)
    t.add_column(style="dim", justify="right")
    t.add_row("input", f"{tokens.get('input', 0):,}")
    t.add_row("cache created", f"{cache_create:,}")
    t.add_row("cache hit", f"{cache_read:,}  [grey35]({hit_rate})[/grey35]")
    t.add_row("output", f"{out:,}")

    console.print(Panel(
        t,
        title="[grey50] token usage [/grey50]",
        title_align="left",
        border_style="grey35",
        padding=(0, 1),
        width=_width(),
    ))


# ─── Document info ───────────────────────────────────────────────────────────

def render_document_info(info: DocumentInfo, chunks: list[DocumentChunk]) -> None:
    console.print()
    w = _width()

    # ── Title bar ──────────────────────────────────────────────────────────
    fname = Path(info.file_path).name
    pages_est = f"~{info.total_tokens // 750:,} pages" if info.total_tokens > 1000 else ""
    subtitle = (
        f"[grey50]{info.file_type.upper()}  ·  "
        f"{info.total_chunks} chunks  ·  "
        f"{info.total_tokens:,} tokens"
        + (f"  ·  {pages_est}" if pages_est else "")
        + "[/grey50]"
    )
    console.print(Panel(
        Align.center(
            Group(
                Align.center(Text(fname, style="bold bright_white")),
                Align.center(Text.from_markup(subtitle)),
            )
        ),
        border_style="medium_purple3",
        padding=(0, 2),
        width=w,
    ))
    console.print()

    # ── Metadata + section tree side by side ───────────────────────────────
    skip_keys = {"paragraph_count", "note", "format"}
    meta_rows: list[tuple[str, str]] = []
    for k, v in info.metadata.items():
        if k in skip_keys or not v:
            continue
        val = str(v)
        if len(val) > 38:
            val = val[:35] + "…"
        meta_rows.append((k.capitalize(), val))

    if meta_rows:
        meta_t = Table(box=None, show_header=False, padding=(0, 1), expand=True)
        meta_t.add_column(style="medium_purple3", no_wrap=True)
        meta_t.add_column(style="dim")
        for k, v in meta_rows:
            meta_t.add_row(k, v)
        meta_panel = Panel(
            meta_t,
            title="[medium_purple3] metadata [/medium_purple3]",
            title_align="left",
            border_style="medium_purple3",
            padding=(0, 1),
        )
    else:
        meta_panel = None

    # Section tree
    section_paths = [c.location.section_path for c in chunks if c.location.section_path]
    if section_paths:
        tree = _build_section_tree(chunks)
        tree_panel = Panel(
            tree,
            title="[cyan1] structure [/cyan1]",
            title_align="left",
            border_style="cyan1",
            padding=(0, 1),
        )
    else:
        tree_panel = None

    if meta_panel and tree_panel:
        console.print(Columns([meta_panel, tree_panel], equal=True, expand=True))
    elif meta_panel:
        console.print(meta_panel)
    elif tree_panel:
        console.print(tree_panel)

    console.print()

    # ── Token distribution bar ─────────────────────────────────────────────
    _render_token_bar(chunks, w)
    console.print()

    # ── Chunk table ────────────────────────────────────────────────────────
    _render_chunk_table(chunks, w)
    console.print()


def _build_section_tree(chunks: list[DocumentChunk]) -> Tree:
    """Build a rich Tree from chunk section_paths."""
    tree = Tree("[bold bright_white]document[/bold bright_white]")
    # Track nodes by path tuple so we can find parents
    node_map: dict[tuple[str, ...], object] = {(): tree}

    seen: set[tuple[str, ...]] = set()
    for chunk in chunks:
        path = chunk.location.section_path
        for depth in range(len(path)):
            key = tuple(path[:depth + 1])
            if key in seen:
                continue
            seen.add(key)
            parent_key = tuple(path[:depth])
            parent_node = node_map.get(parent_key, tree)
            label = path[depth]
            style = "cyan1" if depth == 0 else "dim cyan1"
            prefix = "  " * depth
            child = parent_node.add(f"[{style}]{label}[/{style}]")
            node_map[key] = child

    return tree


def _render_token_bar(chunks: list[DocumentChunk], width: int) -> None:
    """Horizontal bar showing token distribution across chunks."""
    if not chunks:
        return
    max_tok = max(c.token_count for c in chunks)
    if max_tok == 0:
        return

    bar_width = min(width - 12, 60)
    console.print(f"[medium_purple3] token distribution [/medium_purple3]  [grey50](each row = 1 chunk)[/grey50]")
    console.print()
    for chunk in chunks[:20]:  # cap at 20 for readability
        fill = int(chunk.token_count / max_tok * bar_width)
        bar = "█" * fill + "░" * (bar_width - fill)
        loc = chunk.location.label().ljust(10)
        console.print(f"  [grey50]{loc}[/grey50] [steel_blue1]{bar}[/steel_blue1] [dim]{chunk.token_count}[/dim]")
    if len(chunks) > 20:
        console.print(f"  [grey50]… {len(chunks) - 20} more chunks[/grey50]")


def _render_chunk_table(chunks: list[DocumentChunk], width: int) -> None:
    table = Table(
        box=box.SIMPLE,
        show_header=True,
        header_style="bold grey70",
        border_style="grey35",
        title="[grey70] chunks [/grey70]",
        title_justify="left",
        width=width,
        expand=False,
    )
    table.add_column("#", style="grey50", width=5, no_wrap=True)
    table.add_column("location", style="steel_blue1", width=12, no_wrap=True)
    table.add_column("tokens", justify="right", style="dim", width=7, no_wrap=True)
    table.add_column("section", style="dim cyan1", width=22)
    table.add_column("preview", overflow="fold")

    preview_count = min(15, len(chunks))
    for chunk in chunks[:preview_count]:
        preview = chunk.text[:70].replace("\n", " ").strip()
        if len(chunk.text) > 70:
            preview += "…"
        sec = chunk.location.section_label()
        if sec == "—":
            sec = ""
        if len(sec) > 22:
            sec = sec[:19] + "…"
        table.add_row(
            str(chunk.chunk_index),
            chunk.location.label(),
            str(chunk.token_count),
            sec,
            f"[dim]{preview}[/dim]",
        )
    if len(chunks) > preview_count:
        remaining = len(chunks) - preview_count
        table.add_row(
            "…", "…", "…", "…",
            f"[grey50]+ {remaining} more chunk{'s' if remaining > 1 else ''}[/grey50]"
        )

    console.print(table)


# ─── Chat header & turn separators ──────────────────────────────────────────

def render_chat_header(doc_info: DocumentInfo, retrieval: str) -> None:
    w = _width()
    fname = Path(doc_info.file_path).name
    pages_est = f"~{doc_info.total_tokens // 750:,} pages · " if doc_info.total_tokens > 1000 else ""

    left = Text()
    left.append("footnote", style="bold steel_blue1")
    left.append("  chat", style="grey50")

    right = Text(justify="right")
    right.append(f"{pages_est}{doc_info.total_chunks} chunks · {retrieval}", style="grey50")

    title_text = Text()
    title_text.append(fname, style="bold bright_white")

    hint = Text("type your question  ·  exit / ctrl-c to quit", style="grey35", justify="center")

    console.print()
    console.print(Panel(
        Group(
            Align.center(title_text),
            Align.center(hint),
        ),
        title=Text.assemble(("footnote", "bold steel_blue1"), ("  ·  chat", "grey50")),
        subtitle=Text(f"{pages_est}{doc_info.total_chunks} chunks  ·  {retrieval}", style="grey50"),
        border_style="steel_blue1",
        padding=(0, 3),
        width=w,
    ))
    console.print()


def render_chat_turn(turn: int) -> None:
    console.print()
    console.print(Rule(f"[grey42] {turn} [/grey42]", style="grey35"))
    console.print()


def render_chat_question(question: str) -> None:
    console.print(f"[bold steel_blue1] you[/bold steel_blue1]  [bright_white]{question}[/bright_white]")
    console.print()


def render_chat_goodbye() -> None:
    console.print()
    console.print(Rule(style="grey35"))
    console.print(Align.center(Text("goodbye", style="grey42")))
    console.print()


# ─── Index command ───────────────────────────────────────────────────────────

def render_index_header(n_chunks: int, model: str) -> None:
    console.print()
    console.print(Panel(
        Group(
            Text(f"Building semantic index", style="bold bright_white", justify="center"),
            Text(f"{n_chunks} chunks  ·  {model}", style="grey50", justify="center"),
            Text("model downloads automatically on first use (~23 MB)", style="grey35", justify="center"),
        ),
        border_style="steel_blue1",
        padding=(0, 3),
        width=_width(),
    ))
    console.print()


def render_index_done(path: Path, n_chunks: int, dims: int, model: str) -> None:
    console.print()
    console.print(Panel(
        Group(
            Text("index saved", style="bold green3", justify="center"),
            Text(str(path), style="grey50", justify="center"),
            Text(f"{n_chunks} chunks  ·  {dims}-dim  ·  {model}", style="grey35", justify="center"),
        ),
        border_style="green3",
        padding=(0, 3),
        width=_width(),
    ))
    console.print()


def render_index_cached(path: Path, n_chunks: int, dims: int, model: str) -> None:
    console.print()
    console.print(Panel(
        Group(
            Text("index already up to date", style="bold green3", justify="center"),
            Text(str(path), style="grey50", justify="center"),
            Text(f"{n_chunks} chunks  ·  {dims}-dim  ·  {model}", style="grey35", justify="center"),
            Text("use --force to rebuild", style="grey35", justify="center"),
        ),
        border_style="green3",
        padding=(0, 3),
        width=_width(),
    ))
    console.print()
