"""
agent/answerer.py
Final answer generator. Produces a grounded, cited answer from selected
context chunks, conflict note, and conversation history.
"""

import logging

import config
from agent.llm_client import call_llm

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are an elite, objective deep research analyst.
Your goal is to provide a comprehensive, highly accurate answer grounded ONLY
in the provided source snippets.

CITATION RULES (CRITICAL - FOLLOW EXACTLY):
1. Every major fact or claim MUST be cited inline using EXACTLY this Markdown format: [Title — domain](url)
2. EXAMPLE OF CORRECT CITATION: The sky is blue [Atmosphere Science — nasa.gov](https://nasa.gov/sky).
3. Do NOT use numbers like [1]. Do NOT use bare URLs. You MUST use the exact Markdown bracket/parentheses format.
4. Never manufacture or extrapolate a URL. Only cite URLs explicitly listed in the provided snippets.

CONFLICT HANDLING:
1. If the 'Conflict Analysis Note' says CONFLICT: YES, you MUST explicitly write: "There is a conflict in the sources:" and cite both sides.
2. CRITICAL: Even when explaining a conflict, you MUST STILL cite the opposing claims using the exact format: [Title — domain](url). Do not use generic references.

UNCERTAINTY HANDLING (CRITICAL):
1. If the evidence is thin, missing, or about a fictional or non-existent product,
   you MUST explicitly include these exact phrases in your answer:
   "insufficient evidence" and "could not retrieve".
2. Explain the gap clearly and explicitly propose 2-3 concrete next research steps.

FORMAT:
- Write in clear prose paragraphs, not bullet lists
- Place citations inline immediately after the claim they support
- End with a ## Sources section listing all cited URLs"""


class ContextAnswerer:
    def __init__(self):
        pass

    def generate_answer(
        self,
        query: str,
        context_chunks: list,
        conflict_note: str,
        conversation_history: list = None,
    ) -> str:
        if not context_chunks:
            return (
                "There is insufficient evidence and I could not retrieve enough "
                "reliable information from the web to answer this query confidently. "
                "Please try rephrasing or broadening your search."
            )

        # Limit to top 10 chunks to stay within model context limits
        context_chunks = context_chunks[:12]

        formatted_context = "GROUNDED SEARCH CONTEXT SNIPPETS:\n"
        for i, chunk in enumerate(context_chunks):
            formatted_context += (
                f"[{i}] Source Domain: {chunk.domain}\n"
                f"Title: {chunk.title}\n"
                f"URL: {chunk.url}\n"
                f"Content: {chunk.text}\n"
                f"---\n"
            )

        history_context = ""
        if conversation_history:
            history_context = "CONVERSATION HISTORY:\n" + "\n".join(
                [f"{m.get('role', 'user')}: {m.get('content', '')}"
                 for m in conversation_history[-3:]]
            ) + "\n\n"

        prompt = (
            f"{history_context}"
            f"{formatted_context}\n"
            f"Conflict Analysis Note: {conflict_note}\n\n"
            f"TARGET QUERY: {query}"
        )

        try:
            return call_llm(prompt, config.LLM_QUALITY, SYSTEM_INSTRUCTION)
        except Exception as e:
            logger.error("Answerer LLM failed: %s", e)
            return (
                "An error occurred while generating the final answer. "
                "The research pipeline completed successfully but the "
                "language model failed to format the response."
            )
