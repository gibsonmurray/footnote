from pathlib import Path

MODEL = "claude-sonnet-4-6"

CHROMA_DIR = Path.home() / ".footnote" / "chroma"

# Chunking
CHUNK_TARGET_TOKENS = 800    # max tokens per chunk
MIN_CHUNK_TOKENS = 40        # paragraphs below this merge with neighbors
CHUNK_OVERLAP_SENTENCES = 2

# Context window management
MAX_CONTEXT_TOKENS = 180_000   # leave headroom below 200K
RELEVANCE_CANDIDATE_TOKENS = 120_000  # max tokens to send for large docs

# How many cache breakpoints the API allows
MAX_CACHE_BREAKPOINTS = 4
