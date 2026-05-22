"""
agent/planner.py
Research planner. Translates user queries into a research plan
and 2-4 distinct search queries.
Uses response_mime_type via system prompt since Groq doesn't support it natively.
"""

import json
import logging

import config
from agent.llm_client import call_llm

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are an expert research planner for a deep research agent.
Your job is to translate user queries into a concrete research pathway.

Rules:
1. Translate colloquial or layperson terms to precise technical terminology
   (e.g., 'stroke scan' → 'ischemic stroke CT perfusion imaging',
          'high blood pressure' → 'hypertension').
2. Include mechanism, methodology, or domain-specific terms where relevant.
3. Produce exactly 2 to 4 search queries covering DIFFERENT angles of the issue.
   - At least one query should target indexed literature or authoritative sources
     (append 'clinical trial results', 'meta-analysis', 'systematic review',
      or 'official guidelines' where appropriate).
   - Do NOT produce duplicate variations of the same query phrase.
4. Keep the plan concise — 1 to 2 sentences.

You MUST return a valid JSON object and NOTHING ELSE — no markdown, no backticks:
{"plan": "1-2 sentence research methodology", "search_queries": ["query 1", "query 2"]}"""


class ResearchPlanner:
    def __init__(self):
        pass

    def generate_plan(self, query: str, conversation_history: list = None) -> dict:
        history_context = ""
        if conversation_history:
            history_context = "Prior Conversation Context:\n" + "\n".join(
                [f"{m.get('role', 'user')}: {m.get('content', '')}"
                 for m in conversation_history[-3:]]
            ) + "\n\n"

        prompt = f"{history_context}Current User Query: {query}"

        try:
            text = call_llm(prompt, config.LLM_QUALITY, SYSTEM_INSTRUCTION)

            # Strip markdown code fences if present
            text = text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            text = text.strip()

            result = json.loads(text)

            if "search_queries" not in result or not result["search_queries"]:
                result["search_queries"] = [query]
            if "plan" not in result:
                result["plan"] = f"Researching: {query}"

            logger.info(
                "Plan generated: %d queries | %s",
                len(result["search_queries"]),
                result["plan"][:80],
            )
            return result

        except Exception as e:
            logger.error("Planner LLM failed: %s", e)
            return {
                "plan": f"Executing broad search for: {query}",
                "search_queries": [query],
            }
