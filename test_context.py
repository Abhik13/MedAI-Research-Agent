# test_context.py
import logging
logging.basicConfig(level=logging.INFO)

from agent.search import search
from agent.fetcher import fetch_pages
from agent.context_selector import select_context

query = "What accuracy do transformer models achieve for stroke detection on CT scans?"

print("=== SEARCHING ===")
results = search([query])

print("\n=== FETCHING ===")
pages = fetch_pages(results)

print("\n=== SELECTING CONTEXT ===")
chunks = select_context(query, pages)

print(f"\nSelected {len(chunks)} chunks:")
for i, c in enumerate(chunks):
    print(f"\n[{i+1}] score={c.score:.3f} | {c.domain} | {c.token_count} tokens")
    print(f"     {c.text[:150]}...")