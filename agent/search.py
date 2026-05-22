"""
agent/search.py
Tavily search wrapper. Runs multiple queries, deduplicates by URL,
returns structured SearchResult objects with full raw content where available.
"""

import logging
from dataclasses import dataclass, field
from urllib.parse import urlparse

from tavily import TavilyClient

import config

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Structured result from a single search hit."""
    title: str
    url: str
    snippet: str          # short Tavily content field (~270 words)
    score: float
    domain: str
    raw_content: str = field(default="")  # full Tavily extraction when available


def _extract_domain(url: str) -> str:
    """Extract clean domain from a URL."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
        return domain
    except Exception:
        return ""


def search(queries: list[str]) -> list[SearchResult]:
    """
    Run all planned search queries against Tavily.
    Uses search_depth=advanced and include_raw_content=True for deep content.
    Deduplicates results by URL across all queries.
    Catches 429 rate limit errors gracefully.

    Args:
        queries: list of search query strings from the planner

    Returns:
        Deduplicated list of SearchResult objects
    """
    if not config.TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY is not set in .env")

    client = TavilyClient(api_key=config.TAVILY_API_KEY)
    seen_urls: set[str] = set()
    results: list[SearchResult] = []

    for query in queries:
        try:
            logger.info("Searching Tavily: %s", query)

            kwargs = {
                "query": query,
                "search_depth": config.SEARCH_DEPTH,
                "max_results": config.MAX_SEARCH_RESULTS,
                "include_raw_content": True,  # full extracted text from Tavily
            }

            if config.PREFERRED_DOMAINS:
                kwargs["include_domains"] = config.PREFERRED_DOMAINS

            response = client.search(**kwargs)
            raw_results = response.get("results", [])

            for item in raw_results:
                url = item.get("url", "").strip()
                if not url or url in seen_urls:
                    continue

                seen_urls.add(url)
                results.append(
                    SearchResult(
                        title=item.get("title", "No title"),
                        url=url,
                        snippet=item.get("content", ""),
                        score=float(item.get("score", 0.0)),
                        domain=_extract_domain(url),
                        raw_content=item.get("raw_content") or "",
                    )
                )

        except Exception as e:
            err_str = str(e)
            if "429" in err_str:
                logger.warning("Tavily rate limit hit for query '%s' — skipping", query)
            else:
                logger.warning("Search failed for query '%s': %s", query, err_str)
            continue

    logger.info(
        "Search complete: %d unique results across %d queries "
        "(%d with full raw content)",
        len(results),
        len(queries),
        sum(1 for r in results if r.raw_content),
    )
    return results
