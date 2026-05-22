"""
agent/loop.py
Core agent loop. Orchestrates the full research pipeline as a Python generator.
Yields status strings for streaming, then yields the final AgentState.

Flow per iteration:
  plan → search → fetch → select context → iteration gate
  (repeat if SEARCH_MORE, max MAX_ITERATIONS)
  → conflict detection → answer → yield final state
"""

import logging
from dataclasses import dataclass, field

import config
from agent.llm_client import call_llm, get_active_model
from agent.planner import ResearchPlanner
from agent.search import search
from agent.fetcher import fetch_pages
from agent.context_selector import select_context
from agent.answerer import ContextAnswerer

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    """Single source of truth for one research turn."""
    query: str
    conversation_history: list = field(default_factory=list)
    plan: str = ""
    queries_issued: list = field(default_factory=list)
    urls_opened: list = field(default_factory=list)
    snippets_selected: list = field(default_factory=list)
    conflict_note: str = ""
    final_answer: str = ""
    iterations: int = 0
    is_done: bool = False


class DeepResearchAgent:
    def __init__(self):
        self.planner = ResearchPlanner()
        self.answerer = ContextAnswerer()

    def _run_iteration_gate(self, query: str, chunks: list) -> bool:
        """
        Complexity-aware gate. Only returns False (SEARCH_MORE) if something
        concrete and answerable is genuinely missing.
        Returns True = DONE, False = SEARCH_MORE.
        """
        if not chunks:
            return False

        context_preview = "\n\n".join([
            f"[{getattr(c, 'domain', 'source')}]: {getattr(c, 'text', str(c))[:300]}"
            for c in chunks[:5]
        ])

        prompt = f"""You are a strict research completeness evaluator.

Query: "{query}"

Available context snippets:
{context_preview}

Evaluation rules:
- If the query is simple and factual and the context contains a direct answer → output DONE
- If the query asks for specific details (numbers, named datasets, comparisons, named entities) AND those specifics are completely absent from the context → output SEARCH_MORE
- Only output SEARCH_MORE if something concrete and answerable is genuinely missing — not just because more context would be nice
- When in doubt → output DONE

Output your decision on the FIRST LINE as exactly one word: DONE or SEARCH_MORE"""

        try:
            text = call_llm(prompt, config.LLM_FAST)
            first_line = text.strip().split("\n")[0].strip().upper()
            is_done = "SEARCH_MORE" not in first_line
            logger.info("Iteration gate: %s", "DONE" if is_done else "SEARCH_MORE")
            return is_done
        except Exception as e:
            logger.warning("Iteration gate failed (%s) — defaulting to DONE", e)
            return True

    def _run_conflict_detector(self, chunks: list) -> str:
        """
        LLM-based conflict detection across selected chunks.
        Returns structured conflict note or 'None'.
        """
        if not chunks:
            return "None"

        context_preview = "\n\n".join([
            f"[{getattr(c, 'domain', 'source')}]: {getattr(c, 'text', str(c))[:400]}"
            for c in chunks
        ])

        prompt = f"""Identify explicit contradictions across these scientific/clinical text snippets.

A contradiction is defined as:
- Conflicting statistical values (e.g., "45%" vs "12%")
- Opposing therapeutic recommendations
- Disparaging efficacy findings

Context:
{context_preview}

Output exactly:
CONFLICT: YES or NO
EXPLANATION: one sentence describing the conflict if YES, or 'None' if NO
SOURCES: [domain1, domain2] if YES, or [] if NO"""

        try:
            result = call_llm(prompt, config.LLM_FAST)
            logger.info("Conflict detector: %s", result[:80])
            return result.strip()
        except Exception as e:
            logger.warning("Conflict detector failed (%s) — returning None", e)
            return "None"

    def run(self, query: str, history: list = None):
        """
        Generator that yields progress strings during research,
        then yields the final AgentState object.
        """
        state = AgentState(query=query, conversation_history=history or [])
        all_fetched_pages = []

        # ── Planning ──────────────────────────────────────────────────────────
        yield "Planning research..."
        plan_dict = self.planner.generate_plan(query, state.conversation_history)
        state.plan = plan_dict.get("plan", "")
        current_search_queries = plan_dict.get("search_queries", [query])
        state.queries_issued.extend(current_search_queries)

        yield f"Plan: {state.plan}"
        yield f"Searching for: {', '.join(current_search_queries)}"

        # ── Iteration loop ────────────────────────────────────────────────────
        while not state.is_done and state.iterations < config.MAX_ITERATIONS:

            yield f"Searching the web... (iteration {state.iterations + 1}/{config.MAX_ITERATIONS})"
            search_results = search(current_search_queries)

            yield f"Fetching {len(search_results)} sources..."
            fetched_pages = fetch_pages(search_results)
            all_fetched_pages.extend(fetched_pages)

            for p in fetched_pages:
                if p.url not in state.urls_opened:
                    state.urls_opened.append(p.url)

            yield "Selecting relevant context..."
            state.snippets_selected = select_context(state.query, all_fetched_pages)

            # ── Iteration gate ────────────────────────────────────────────────
            is_sufficient = self._run_iteration_gate(state.query, state.snippets_selected)

            if is_sufficient or state.iterations >= config.MAX_ITERATIONS - 1:
                state.is_done = True
            else:
                yield "Insufficient context — generating follow-up queries..."
                refine_result = self.planner.generate_plan(
                    f"I need more specific data for: {query}. "
                    f"Focus on concrete metrics, datasets, and quantitative results.",
                    state.conversation_history,
                )
                current_search_queries = refine_result.get("search_queries", [query])
                state.queries_issued.extend(current_search_queries)
                logger.info("Follow-up queries: %s", current_search_queries)

            state.iterations += 1

        # ── Conflict detection ────────────────────────────────────────────────
        yield "Running conflict detection..."
        state.conflict_note = self._run_conflict_detector(state.snippets_selected)

        # ── Answer generation ─────────────────────────────────────────────────
        yield "Generating answer with citations..."
        state.final_answer = self.answerer.generate_answer(
            state.query,
            state.snippets_selected,
            state.conflict_note,
            state.conversation_history,
        )

        yield state
