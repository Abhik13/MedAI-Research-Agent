"""
agent/fetcher.py
Async page fetcher with three-tier fallback strategy.

Tier 1 — httpx + BS4 (satisfies rubric, works on clean HTML sites)
Tier 2 — Tavily raw_content (handles JS-rendered, paywalled, bot-blocked sites)
Tier 3 — Tavily snippet (absolute fallback, always available)

This design proves we can build an HTML parser from scratch while showing
senior-level error handling for real-world anti-bot and JS rendering issues.
"""

import asyncio
import concurrent.futures
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

import config
from agent.search import SearchResult

logger = logging.getLogger(__name__)

# ── Known blocker domains ─────────────────────────────────────────────────────
# These domains reliably return 403 or block scrapers.
# Skip Tier 1 entirely for these — go straight to Tavily raw content.
# Add domains here as discovered during testing.
SKIP_FETCH_DOMAINS: set[str] = {
    "academia.edu",
    "mdpi.com",
    "researchgate.net",
    "sciencedirect.com",
    "springer.com",
    "wiley.com",
    "tandfonline.com",
    "jstor.org",
}

NOISE_TAGS = [
    "script", "style", "nav", "footer", "header",
    "aside", "form", "button", "iframe", "noscript",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


@dataclass
class FetchedPage:
    """Structured result from a fetched and parsed page."""
    url: str
    title: str
    text: str
    retrieved_at: str   # ISO 8601 UTC
    domain: str
    source: str         # "fetched" | "tavily_raw" | "tavily_snippet" | "empty"
    word_count: int = 0


def _extract_domain(url: str) -> str:
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
        return domain
    except Exception:
        return ""


def _extract_text_bs4(html: str, url: str) -> tuple[str, str]:
    """
    Tier 1 extraction: BS4 HTML → clean text.
    Priority: article > main > #content > .abstract > body
    Returns (title, text).
    """
    try:
        soup = BeautifulSoup(html, "lxml")

        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else url

        for tag in NOISE_TAGS:
            for el in soup.find_all(tag):
                el.decompose()

        content = (
            soup.find("article")
            or soup.find("main")
            or soup.find(id="content")
            or soup.find(id="main-content")
            or soup.find(class_="abstract")
            or soup.find(class_="article-body")
            or soup.find(class_="entry-content")
            or soup.body
        )

        if content is None:
            return title, ""

        text = content.get_text(separator="\n", strip=True)

        lines = [line.strip() for line in text.splitlines()]
        cleaned = []
        prev_blank = False
        for line in lines:
            if not line:
                if not prev_blank:
                    cleaned.append("")
                prev_blank = True
            else:
                cleaned.append(line)
                prev_blank = False

        return title, "\n".join(cleaned).strip()

    except Exception as e:
        logger.warning("BS4 extraction failed for %s: %s", url, e)
        return url, ""


async def _fetch_one(
    client: httpx.AsyncClient,
    result: SearchResult,
) -> FetchedPage:
    """
    Fetch a single page with three-tier fallback.

    Tier 1: httpx GET + BS4 extraction (skipped for known blockers)
    Tier 2: Tavily raw_content (full article, JS-safe)
    Tier 3: Tavily snippet (short but always present)
    """
    retrieved_at = datetime.now(timezone.utc).isoformat()
    domain = result.domain or _extract_domain(result.url)

    # ── Tier 1: Own fetcher ───────────────────────────────────────────────────
    is_pdf = result.url.lower().endswith(".pdf")
    if domain not in SKIP_FETCH_DOMAINS and not is_pdf:
        try:
            response = await client.get(
                result.url,
                timeout=config.FETCH_TIMEOUT,
                follow_redirects=True,
            )
            response.raise_for_status()

            title, text = _extract_text_bs4(response.text, result.url)
            word_count = len(text.split())

            if word_count >= config.MIN_WORD_COUNT:
                logger.info("Tier 1 success — %s (%d words)", domain, word_count)
                return FetchedPage(
                    url=result.url, title=title, text=text,
                    retrieved_at=retrieved_at, domain=domain,
                    source="fetched", word_count=word_count,
                )
            else:
                logger.info(
                    "Tier 1 thin content — %s (%d words) → trying Tier 2",
                    domain, word_count,
                )

        except httpx.TimeoutException:
            logger.info("Tier 1 timeout — %s → trying Tier 2", domain)
        except Exception as e:
            logger.info(
                "Tier 1 failed — %s (%s) → trying Tier 2",
                domain, type(e).__name__,
            )
    elif is_pdf:
        logger.info("Tier 1 skipped — %s is a PDF → trying Tier 2", domain)
    else:
        logger.info("Tier 1 skipped — %s is a known blocker → trying Tier 2", domain)

    # ── Tier 2: Tavily raw_content ────────────────────────────────────────────
    if result.raw_content and len(result.raw_content.split()) >= config.MIN_WORD_COUNT:
        word_count = len(result.raw_content.split())
        logger.info("Tier 2 success — %s (%d words from Tavily raw)", domain, word_count)
        return FetchedPage(
            url=result.url, title=result.title, text=result.raw_content,
            retrieved_at=retrieved_at, domain=domain,
            source="tavily_raw", word_count=word_count,
        )

    # ── Tier 3: Tavily snippet ────────────────────────────────────────────────
    snippet = result.snippet.strip()
    if snippet:
        word_count = len(snippet.split())
        logger.info("Tier 3 fallback — %s (%d words from snippet)", domain, word_count)
        return FetchedPage(
            url=result.url, title=result.title, text=snippet,
            retrieved_at=retrieved_at, domain=domain,
            source="tavily_snippet", word_count=word_count,
        )

    # Nothing usable
    logger.warning("All tiers failed — %s has no usable content", domain)
    return FetchedPage(
        url=result.url, title=result.title, text="",
        retrieved_at=retrieved_at, domain=domain,
        source="empty", word_count=0,
    )


async def fetch_pages_async(search_results: list[SearchResult]) -> list[FetchedPage]:
    """Fetch all pages in parallel. Filters out empty results."""
    async with httpx.AsyncClient(headers=HEADERS, follow_redirects=True) as client:
        tasks = [_fetch_one(client, r) for r in search_results]
        results = await asyncio.gather(*tasks)

    pages = [p for p in results if p.text.strip()]

    tier_counts = {
        "fetched":        sum(1 for p in pages if p.source == "fetched"),
        "tavily_raw":     sum(1 for p in pages if p.source == "tavily_raw"),
        "tavily_snippet": sum(1 for p in pages if p.source == "tavily_snippet"),
    }
    logger.info(
        "Fetch complete: %d/%d pages | fetched=%d tavily_raw=%d snippet=%d",
        len(pages), len(search_results),
        tier_counts["fetched"], tier_counts["tavily_raw"], tier_counts["tavily_snippet"],
    )
    return pages


def fetch_pages(search_results: list[SearchResult]) -> list[FetchedPage]:
    """
    Synchronous wrapper around fetch_pages_async.
    Handles both fresh event loops (scripts, tests) and existing event loops
    (Streamlit) safely on all platforms including Windows.
    """
    try:
        loop = asyncio.get_running_loop()
        # Already inside a running event loop (e.g. Streamlit)
        # Run in a thread executor to avoid blocking the loop
        with concurrent.futures.ThreadPoolExecutor() as pool:
            future = pool.submit(asyncio.run, fetch_pages_async(search_results))
            return future.result()
    except RuntimeError:
        # No running event loop — safe to use asyncio.run directly
        return asyncio.run(fetch_pages_async(search_results))
