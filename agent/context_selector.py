"""
agent/context_selector.py
Selects the most relevant chunks from fetched pages to send to the LLM.

Pipeline:
1. chunk_text()         — split pages into overlapping text chunks
2. embed_texts()        — embed query + chunks via local sentence-transformers
3. score_chunks()       — cosine_similarity * domain_trust_multiplier
4. select_chunks()      — interleaved diversity selection under token budget

Uses all-MiniLM-L6-v2 locally — no API calls, no rate limits.
Embedding prefix anchors vectors in the right semantic space:
  "Source: {domain} | Title: {title}\n\n{text}"
"""

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import tiktoken
from sentence_transformers import SentenceTransformer

import config
from agent.fetcher import FetchedPage

logger = logging.getLogger(__name__)

# Load model once at module level — avoids reloading on every call
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model. Downloads on first use (~80MB)."""
    global _model
    if _model is None:
        logger.info("Loading embedding model all-MiniLM-L6-v2...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedding model loaded.")
    return _model


# ── Token counting ────────────────────────────────────────────────────────────

_tokenizer = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base encoding."""
    return len(_tokenizer.encode(text))


# ── Dataclass ─────────────────────────────────────────────────────────────────

@dataclass
class ContextChunk:
    """A ranked text chunk ready for LLM context."""
    text: str
    url: str
    title: str
    domain: str
    score: float
    source: str         # "fetched" | "tavily_raw" | "tavily_snippet"
    token_count: int = 0


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(page: FetchedPage) -> list[tuple[str, FetchedPage]]:
    """
    Split a FetchedPage into overlapping text chunks.

    Strategy:
    1. Split by double newline (paragraph boundaries) first
    2. For paragraphs longer than CHUNK_SIZE, apply sliding window
    3. Discard chunks below MIN_CHUNK_SIZE

    Returns list of (chunk_text, source_page) tuples.
    """
    chunks: list[tuple[str, FetchedPage]] = []
    paragraphs = [p.strip() for p in page.text.split("\n\n") if p.strip()]

    for para in paragraphs:
        if len(para) <= config.CHUNK_SIZE:
            if len(para) >= config.MIN_CHUNK_SIZE:
                chunks.append((para, page))
        else:
            # Sliding window for long paragraphs
            start = 0
            while start < len(para):
                end = start + config.CHUNK_SIZE
                chunk = para[start:end].strip()
                if len(chunk) >= config.MIN_CHUNK_SIZE:
                    chunks.append((chunk, page))
                start += config.CHUNK_SIZE - config.CHUNK_OVERLAP
                if start >= len(para):
                    break

    return chunks


# ── Embedding ─────────────────────────────────────────────────────────────────

def _make_embed_text(chunk: str, page: FetchedPage) -> str:
    """
    Prepend source metadata before embedding.
    Anchors the vector in the correct semantic space even if the chunk
    contains generic prose.
    """
    return f"Source: {page.domain} | Title: {page.title}\n\n{chunk}"


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings using all-MiniLM-L6-v2.
    Returns array of shape (len(texts), embedding_dim).
    """
    model = _get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


# ── Scoring ───────────────────────────────────────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _get_trust_multiplier(domain: str) -> float:
    """Return domain trust multiplier from config. Default 1.0 for unknown domains."""
    return config.DOMAIN_TRUST_SCORES.get(domain, 1.0)


# ── Main selection function ───────────────────────────────────────────────────

def select_context(
    query: str,
    pages: list[FetchedPage],
) -> list[ContextChunk]:
    """
    Select the most relevant chunks from fetched pages.

    Steps:
    1. Chunk all pages
    2. Embed query + all chunks
    3. Score: cosine_similarity * trust_multiplier
    4. Group by domain
    5. Interleaved diversity selection — take top chunk per domain first,
       then second-best per domain, etc.
    6. Stop when TOKEN_BUDGET is reached

    Args:
        query: the user's research query
        pages: list of FetchedPage objects from fetcher

    Returns:
        Ordered list of ContextChunk objects within token budget
    """
    if not pages:
        logger.warning("No pages provided to context selector")
        return []

    # ── Step 1: Chunk all pages ───────────────────────────────────────────────
    all_chunks: list[tuple[str, FetchedPage]] = []
    for page in pages:
        page_chunks = chunk_text(page)
        all_chunks.extend(page_chunks)

    if not all_chunks:
        logger.warning("No chunks produced from %d pages", len(pages))
        return []

    logger.info("Produced %d chunks from %d pages", len(all_chunks), len(pages))

    # ── Step 2: Embed query + chunks ──────────────────────────────────────────
    chunk_texts_raw = [c[0] for c in all_chunks]
    chunk_pages = [c[1] for c in all_chunks]

    # Prepend metadata prefix before embedding
    texts_to_embed = [_make_embed_text(t, p) for t, p in zip(chunk_texts_raw, chunk_pages)]
    texts_to_embed = [query] + texts_to_embed  # query is index 0

    logger.info("Embedding %d texts (1 query + %d chunks)...", len(texts_to_embed), len(chunk_texts_raw))
    embeddings = embed_texts(texts_to_embed)

    query_embedding = embeddings[0]
    chunk_embeddings = embeddings[1:]

    # ── Step 3: Score each chunk ──────────────────────────────────────────────
    scored: list[ContextChunk] = []
    for i, (chunk_text_str, page) in enumerate(zip(chunk_texts_raw, chunk_pages)):
        sim = cosine_similarity(query_embedding, chunk_embeddings[i])
        trust = _get_trust_multiplier(page.domain)
        final_score = sim * trust
        token_count = _count_tokens(chunk_text_str)

        scored.append(ContextChunk(
            text=chunk_text_str,
            url=page.url,
            title=page.title,
            domain=page.domain,
            score=final_score,
            source=page.source,
            token_count=token_count,
        ))

    # ── Step 4: Group by domain, sort each group by score ────────────────────
    domain_groups: dict[str, list[ContextChunk]] = {}
    for chunk in scored:
        domain_groups.setdefault(chunk.domain, []).append(chunk)

    for domain in domain_groups:
        domain_groups[domain].sort(key=lambda c: c.score, reverse=True)

    # ── Step 5: Interleaved diversity selection ───────────────────────────────
    # Take top chunk from every domain first, then second-best from every domain, etc.
    # This guarantees source diversity in the token budget.
    selected: list[ContextChunk] = []
    token_used = 0
    domain_counters: dict[str, int] = {d: 0 for d in domain_groups}
    max_depth = max(len(v) for v in domain_groups.values())

    for depth in range(max_depth):
        # Sort domains by their next-best chunk score (highest first)
        domains_at_depth = [
            d for d in domain_groups
            if domain_counters[d] < len(domain_groups[d])
        ]
        domains_at_depth.sort(
            key=lambda d: domain_groups[d][domain_counters[d]].score,
            reverse=True,
        )

        for domain in domains_at_depth:
            idx = domain_counters[domain]
            if idx >= len(domain_groups[domain]):
                continue

            # Enforce per-domain cap
            already_from_domain = sum(1 for c in selected if c.domain == domain)
            if already_from_domain >= config.MAX_CHUNKS_PER_DOMAIN:
                continue

            chunk = domain_groups[domain][idx]
            domain_counters[domain] += 1

            # Enforce token budget
            if token_used + chunk.token_count > config.TOKEN_BUDGET:
                logger.info(
                    "Token budget reached (%d/%d) — stopping selection",
                    token_used, config.TOKEN_BUDGET,
                )
                return selected

            selected.append(chunk)
            token_used += chunk.token_count

    logger.info(
        "Selected %d chunks from %d domains using %d/%d tokens",
        len(selected),
        len({c.domain for c in selected}),
        token_used,
        config.TOKEN_BUDGET,
    )
    return selected
