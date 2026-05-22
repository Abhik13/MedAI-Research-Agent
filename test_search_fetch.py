import logging
logging.basicConfig(level=logging.INFO)

from agent.search import search
from agent.fetcher import fetch_pages

print("=== SEARCH TEST ===")
results = search(["AI stroke detection CT scan deep learning"])
for r in results:
    print(f"  [{r.score:.2f}] {r.title[:60]} | {r.domain}")

print("\n=== FETCH TEST ===")
pages = fetch_pages(results[:3])  # pass results directly, not urls
for p in pages:
    print(f"  [{p.source}] {p.domain} | {len(p.text.split())} words | {p.title[:50]}")