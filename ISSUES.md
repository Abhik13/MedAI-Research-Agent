# Build Issues Log
Running log of problems encountered during development and how they were resolved.

---

## Issue #1 — `google.generativeai` Package Deprecated
**When:** Block 1 — session/manager.py  
**Symptom:**
```
FutureWarning: All support for the `google.generativeai` package has ended.
Please switch to the `google.genai` package.
```
**Cause:** The `google-generativeai` pip package is deprecated. Google has migrated to `google-genai`.  
**Fix:**
- Ran `pip install google-genai`
- Updated `requirements.txt`: replaced `google-generativeai>=0.8.0` with `google-genai>=1.0.0`
- Updated all imports from `import google.generativeai as genai` to `from google import genai` + `from google.genai import types`
- Updated `generate_content` calls to use `client = genai.Client(api_key=...)` pattern

---

## Issue #2 — Page Fetcher Returning 0 Results
**When:** Block 2 — agent/fetcher.py test  
**Symptom:**
```
Fetched 0/3 pages successfully
```
**Causes (two separate problems):**

**2a. 403 Forbidden from MDPI and Academia.edu**  
Both sites actively block scrapers regardless of User-Agent spoofing.  
These are common academic content hosts behind paywalls or anti-scraping middleware.

**2b. PMC returning only 18 words despite 200 OK**  
PubMed Central renders content via JavaScript. BS4 only sees the HTML shell,
not the dynamically loaded article text. Result: near-empty extraction.

**Fix:** Rewrote fetcher with a two-tier strategy:
- **Tier 1:** Attempt full page fetch + BS4 extraction (rich content when it works)
- **Tier 2:** Fall back to Tavily's pre-extracted `content` field when fetch fails or returns thin text
- Changed `fetch_pages()` signature to accept `SearchResult` objects (not raw URLs) so Tavily snippet is always available as fallback
- Added `source` field to `FetchedPage` dataclass: `"fetched"` | `"tavily_snippet"` | `"empty"`
- Empty pages filtered out after fetch — nothing with no text reaches context selector

**Lesson:** Never rely solely on raw HTML fetching for academic content.
Tavily's extraction is a reliable fallback that should always be available.

---

## Issue #3 — Shallow Content from Tavily Snippets
**When:** Block 2 review — content depth analysis  
**Problem:** Original plan used httpx+BS4 as sole fetcher. When that failed
(403s, JS rendering), fallback to Tavily snippets gave only ~270 words per
source — insufficient for deep research queries needing methodology, datasets,
and specific accuracy numbers.  
**Fix:** Added `include_raw_content=True` to Tavily search calls:
- `raw_content` field returns full Tavily-extracted article text (500–5000 words)
- `SearchResult` dataclass updated to carry `raw_content` alongside `snippet`
- Fetcher upgraded to three-tier: fetched → tavily_raw → tavily_snippet
- Context selector then chunks and ranks this rich content — LLM only sees the most relevant pieces  

**Architecture note:** This is the correct design for a deep research agent:
fetch deeply, select precisely. Tavily handles JS rendering and paywalls at
scale better than a custom scraper.

---

## Issue #4 — Performance: Wasting Time on Known Blocker Domains
**When:** Block 2 — fetcher performance review  
**Problem:** httpx was attempting Tier 1 fetches on domains known to always
return 403 (MDPI, Academia.edu, ResearchGate etc). Each attempt wastes
~2–10 seconds of async time before falling through to Tier 2.  
**Fix:** Added `SKIP_FETCH_DOMAINS` set in `fetcher.py`. Domains in this set
skip Tier 1 entirely and go directly to Tavily raw content.  
**Result:** Eliminates unnecessary network calls for blocked domains —
confirmed in test output: `Tier 1 skipped — known blocker → trying Tier 2`

---

## Issue #5 — asyncio.run() Incompatibility with Streamlit
**When:** Block 2 — pre-emptive fix before UI integration  
**Problem:** Streamlit runs its own internal event loop. Calling `asyncio.run()`
from within an already-running loop raises `RuntimeError: This event loop is
already running` — would crash the entire app when fetch is called from `loop.py`
via `app.py`.  
**Fix:** Updated `fetch_pages()` synchronous wrapper with event loop detection:
```python
try:
    loop = asyncio.get_running_loop()
    # Inside Streamlit — use thread executor
    with concurrent.futures.ThreadPoolExecutor() as pool:
        future = pool.submit(asyncio.run, fetch_pages_async(search_results))
        return future.result()
except RuntimeError:
    # No running loop — safe to call directly
    return asyncio.run(fetch_pages_async(search_results))
```
**Lesson:** Always account for async context when writing sync wrappers
for components that will be called from a Streamlit UI.

---
<!-- Add new issues below this line -->

## Issue #6 — PDF Binary Garbage in Context Chunks
**When:** Block 3 — context_selector.py test
**Symptom:** Chunks from thesai.org contained raw PDF binary — `%%EOF`, `startxref`, hex characters. Corrupted the context sent to the LLM.
**Cause:** thesai.org URL ended in `.pdf`. httpx downloaded the raw PDF binary. BS4 attempted text extraction on binary content and produced garbage.
**Fix:** Added PDF detection in `fetcher.py` — if URL ends in `.pdf`, skip Tier 1 entirely and go straight to Tier 2 (Tavily raw content which is properly extracted clean text).
```python
is_pdf = result.url.lower().endswith(".pdf")
if domain not in SKIP_FETCH_DOMAINS and not is_pdf:
    # Tier 1 fetch
```
**Lesson:** Always check content type before passing to BS4. PDFs need a dedicated extraction pipeline or a pre-extraction service like Tavily's raw_content.

---
## Issue #7 — Streamlit Watcher Clashing with Transformers

**When:** Block 5 — `app.py` (Streamlit UI Integration)

**Symptom:** Running `streamlit run app.py` flooded the terminal with dozens of tracebacks ending in:
`ModuleNotFoundError: No module named 'torchvision'`

**Cause:** Streamlit's `local_sources_watcher` heavily scans installed packages in the virtual environment to support auto-reloading. When it scanned the `transformers` library (installed specifically for `sentence-transformers`), it peeked into multimodal/vision modules that lazily import PyTorch's `torchvision`. Since we are doing text-only embeddings, `torchvision` wasn't installed, causing the watcher to throw continuous errors. *(Note: The app still functioned perfectly, this was purely terminal noise.)*

**Fix:** - Quick resolution: Ran `pip install torchvision` to satisfy the missing optional dependency and silence the watcher.
- Alternative framework resolution: Configured `.streamlit/config.toml` to disable aggressive fast-reruns and server watching.

**Lesson:** Framework file watchers (Streamlit, Next.js, etc.) can interact unpredictably with massive, multi-modal ML libraries that rely on optional dependencies.


## Issue #8 — Gemini 503 Service Unavailable on Burst LLM Calls
When: Block 4 — first full e2e test
Symptom: Multiple LLM calls in quick succession returned 503 UNAVAILABLE.
Planner, gate, conflict detector, and answerer all failed in the same run.
Cause: Gemini free tier experiences demand spikes. Multiple rapid sequential
calls within one research loop triggered rate limiting.
Fix: Created agent/llm_client.py — shared client with exponential backoff retry.
Retries 3 times with 5s, 10s, 20s delays on 503/429 errors.
All LLM calls across planner, answerer, loop, and session manager now route
through call_llm() for consistent retry behaviour.


## Issue #9 — Gemini 2.5 Flash Free Tier: 20 Requests/Day Hard Limit
**When:** Block 4 — first full e2e test run
**Symptom:** Answerer failed with 429 RESOURCE_EXHAUSTED on the final LLM
call. Error message: "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20"
**Cause:** gemini-2.5-flash free tier is capped at 20 requests/day globally
per project. One full research run (2 iterations) consumes 6-7 LLM calls.
3 test runs exhausted the daily quota entirely.
**Impact:** Eval harness requires ~60 LLM calls (12 questions × 5 calls each).
20 RPD makes this completely infeasible on the free tier.
**Fix:** Switched primary model to gemini-2.0-flash which has 1500 RPD on
the free tier — sufficient for all development, testing, and eval runs.
gemini-2.5-flash retained as a swap-in option for the final demo recording
where answer quality matters most (one line change in config.py).
**Design note added to README:** The model is configurable via LLM_MODEL
in config.py — no other code changes required to switch between models.
This separation of config from code is intentional.


## Issue #10 — Model Fallback Strategy for Free Tier Quota
**Decision:** gemini-2.5-flash (primary, 20 RPD) → gemini-2.0-flash (fallback, 1500 RPD)
**Trigger:** 429 RESOURCE_EXHAUSTED on any LLM call
**Behaviour:** llm_client.py catches 429, sets _using_fallback=True permanently
for the session, retries the failed call immediately on fallback model.
All subsequent calls in the session use fallback automatically.
**Transparency:** loop.py yields a visible status message to the UI when
fallback activates — users see exactly what happened and why.
**Why transparent:** Hiding this would be dishonest. Showing it demonstrates
resilient system design.


## Issue #11 — Gemini Free Tier Insufficient for Evaluation Harness
**When:** Block 6 — running full 12-question eval
**Symptom:** Answerer failed with 429 RESOURCE_EXHAUSTED after 2-3 questions.
Both gemini-2.5-flash (20 RPD) and gemini-2.0-flash (RPM limited) exhausted
simultaneously. All 12 questions ran but most final answers were empty strings.
**Root cause:** A single complex query with 3 iterations uses 15+ LLM calls.
The 20 RPD limit on gemini-2.5-flash is exhausted in under 2 full research runs.
Running 12 evaluation questions requires ~80 LLM calls — 4x the daily quota.
**Fix:** Replaced gemini-2.0-flash fallback with Groq llama-3.3-70b (14,400 RPD).
Two-tier chain: Gemini 2.5 Flash → Groq. 429 on Gemini triggers permanent switch
to Groq for the session. Switch is surfaced transparently in the UI stream.
**Impact on eval:** Pipeline (search, fetch, context selection) completed correctly
for all 12 questions. M5 Conflict Detection = 100%, M6 Iteration = 50% from
pipeline-level signals. M1/M4/M7 require complete answers — partially affected
by quota exhaustion before Groq fallback was implemented.

---

## Issue #12 — LLM Answer Truncation at 1000 Tokens
**When:** Block 5 — app testing with WHO vs AHA query
**Symptom:** Answer cut off mid-sentence mid-citation: "[American Red Cross vs."
The LLM started a citation but the response was truncated before completion.
**Cause:** LLM_QUALITY max_output_tokens was set to 1000. A comparison answer
with inline citations across 20+ sources easily requires 2000-3000 tokens.
**Fix:** Increased max_output_tokens in LLM_QUALITY from 1000 to 3000.

---

## Issue #13 — Groq Context Length Overflow on Large Answer Payloads
**When:** Block 5 — testing with Groq as primary model
**Symptom:** Answerer returned error despite pipeline completing successfully.
22 context chunks + system instruction + conversation history exceeded
Groq's context window for llama-3.3-70b.
**Fix:** Limited answerer to top 10 chunks maximum regardless of how many
were selected by context_selector. Keeps prompt within safe context limits
while preserving the most relevant evidence.
**Note:** Gemini 2.5 Flash handles the full 22-chunk context fine due to
its 1M token window. The 10-chunk limit is a Groq-specific constraint.

---