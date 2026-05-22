"""
config.py
All configuration constants for the Deep Research Agent.
Modify values here — nothing is hardcoded elsewhere.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# ── LLM Settings ─────────────────────────────────────────────────────────────
LLM_MODEL: str = "llama-3.3-70b-versatile"   # Groq — 14400 RPD free, fast inference
LLM_MODEL_GROQ: str = "llama-3.3-70b-versatile"  # Groq fallback — 14400 RPD free

# Fast calls: iteration gate, conflict detector
LLM_FAST: dict = {
    "max_output_tokens": 150,
    "temperature": 0.1,
}

# Quality calls: planner, answerer
LLM_QUALITY: dict = {
    "max_output_tokens": 3000,
    "temperature": 0.3,
}

# Summary calls: conversation history compression
LLM_SUMMARY: dict = {
    "max_output_tokens": 400,
    "temperature": 0.1,
}

# ── Agent Loop ────────────────────────────────────────────────────────────────
MAX_ITERATIONS: int = 3          # max research iterations before forced answer

# ── Search ────────────────────────────────────────────────────────────────────
SEARCH_DEPTH: str = "advanced"   # Tavily search depth: "basic" or "advanced"
MAX_SEARCH_RESULTS: int = 5      # results per query
# Optional: leave empty [] for no domain preference
# Populate to bias Tavily toward trusted sources
PREFERRED_DOMAINS: list = []

# ── Fetcher ───────────────────────────────────────────────────────────────────
FETCH_TIMEOUT: int = 10          # seconds before skipping a URL
MIN_WORD_COUNT: int = 50         # skip pages with fewer words after extraction

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 1500           # characters per chunk
CHUNK_OVERLAP: int = 300         # overlap between consecutive chunks
MIN_CHUNK_SIZE: int = 100        # discard chunks smaller than this

# ── Context Selection ─────────────────────────────────────────────────────────
TOKEN_BUDGET: int = 6000         # max tokens sent to LLM as web context
MAX_CHUNKS_PER_DOMAIN: int = 2   # diversity cap — max chunks from one domain

# Domain trust multipliers — flexible dict, add/remove any domain
# Scores above 1.0 boost ranking; default for unlisted domains is 1.0
DOMAIN_TRUST_SCORES: dict = {
    "pubmed.ncbi.nlm.nih.gov": 1.5,
    "ncbi.nlm.nih.gov":        1.5,
    "arxiv.org":               1.4,
    "who.int":                 1.5,
    "fda.gov":                 1.5,
    "nih.gov":                 1.4,
    "nejm.org":                1.4,
    "thelancet.com":           1.4,
    "bmj.com":                 1.3,
    "nature.com":              1.3,
    "jamanetwork.com":         1.3,
    "clinicaltrials.gov":      1.4,
    "mayoclinic.org":          1.2,
    "cdc.gov":                 1.3,
    "cochranelibrary.com":     1.4,
}

# ── Session Management ────────────────────────────────────────────────────────
HISTORY_SUMMARY_THRESHOLD: int = 3   # summarize when turns exceed this number
DB_PATH: str = "sessions.db"         # SQLite database file path

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_SLEEP_SECONDS: float = 4.0      # delay between eval questions (rate limit)

# ── Uncertainty Phrases ───────────────────────────────────────────────────────
# Used by metrics.py to detect uncertainty acknowledgment in answers
UNCERTAINTY_PHRASES: list = [
    "evidence is conflicting",
    "data is limited",
    "clinical trials show mixed",
    "further study is required",
    "mechanisms are not fully understood",
    "long-term data is sparse",
    "results vary across cohorts",
    "statistically insignificant",
    "insufficient evidence",
    "could not find",
    "unable to confirm",
    "sources do not address",
    "no clear consensus",
    "limited information available",
    "current evidence does not",
    "research is ongoing",
    "not yet established",
]
