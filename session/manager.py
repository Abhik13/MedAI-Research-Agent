"""
session/manager.py
Handles all session persistence: create/load sessions, save turns,
build conversation context for LLM, summarize old history.
"""

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from agent.llm_client import call_llm


import config

logger = logging.getLogger(__name__)

# ── DB Setup ──────────────────────────────────────────────────────────────────

def _get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with row_factory set."""
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist. Safe to call multiple times."""
    schema_path = Path(__file__).parent / "schema.sql"
    schema = schema_path.read_text(encoding="utf-8")
    with _get_connection() as conn:
        conn.executescript(schema)
    logger.info("Database initialised at %s", config.DB_PATH)


# ── Session CRUD ──────────────────────────────────────────────────────────────

def create_session() -> str:
    """
    Create a new session and return its session_id.
    """
    session_id = str(uuid.uuid4())
    now = _now()
    with _get_connection() as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, created_at, rolling_summary) VALUES (?, ?, ?)",
            (session_id, now, ""),
        )
    logger.info("Created session %s", session_id)
    return session_id


def load_session(session_id: str) -> Optional[dict]:
    """
    Load a session by ID. Returns dict or None if not found.
    """
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
    if row is None:
        return None
    return dict(row)


def list_sessions() -> list[dict]:
    """
    Return all sessions ordered by creation time descending.
    """
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT session_id, created_at, rolling_summary FROM sessions ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_session(session_id: str) -> None:
    """Delete a session and all its turns."""
    with _get_connection() as conn:
        conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    logger.info("Deleted session %s", session_id)


# ── Turn CRUD ─────────────────────────────────────────────────────────────────

def save_turn(
    session_id: str,
    query: str,
    search_queries: list[str],
    urls_opened: list[str],
    snippets_selected: list[dict],
    final_answer: str,
) -> str:
    """
    Save a completed turn's full audit trail to the DB.
    Returns the new turn_id.
    """
    turn_id = str(uuid.uuid4())
    now = _now()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO turns
                (turn_id, session_id, query, search_queries, urls_opened,
                 snippets_selected, final_answer, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                turn_id,
                session_id,
                query,
                json.dumps(search_queries),
                json.dumps(urls_opened),
                json.dumps(snippets_selected),
                final_answer,
                now,
            ),
        )
    logger.info("Saved turn %s for session %s", turn_id, session_id)
    return turn_id


def get_turns(session_id: str) -> list[dict]:
    """
    Return all turns for a session ordered oldest-first.
    """
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM turns WHERE session_id = ? ORDER BY timestamp ASC",
            (session_id,),
        ).fetchall()
    turns = []
    for row in rows:
        t = dict(row)
        t["search_queries"] = json.loads(t["search_queries"])
        t["urls_opened"] = json.loads(t["urls_opened"])
        t["snippets_selected"] = json.loads(t["snippets_selected"])
        turns.append(t)
    return turns


# ── Context Builder ───────────────────────────────────────────────────────────

def get_conversation_context(session_id: str) -> str:
    """
    Build conversation context string to prepend to LLM calls.

    Logic:
    - If turns <= THRESHOLD: return raw Q&A pairs for all turns
    - If turns > THRESHOLD: return rolling_summary + raw Q&A for recent turns
    - If summarisation fails: fall back to last 3 turns raw
    """
    session = load_session(session_id)
    if session is None:
        return ""

    turns = get_turns(session_id)
    if not turns:
        return ""

    threshold = config.HISTORY_SUMMARY_THRESHOLD

    if len(turns) <= threshold:
        return _format_turns_raw(turns)

    # Need summarisation
    rolling_summary = session.get("rolling_summary", "")
    recent_turns = turns[-3:]  # always keep last 3 raw

    if not rolling_summary:
        # First time summarising — summarise everything except last 3
        old_turns = turns[:-3]
        try:
            rolling_summary = _summarise_turns(old_turns)
            _update_rolling_summary(session_id, rolling_summary)
        except Exception as e:
            logger.warning("Summarisation failed, falling back to last 3 turns: %s", e)
            return _format_turns_raw(recent_turns)

    context_parts = []
    if rolling_summary:
        context_parts.append(f"[Earlier conversation summary]\n{rolling_summary}")
    context_parts.append("[Recent conversation]\n" + _format_turns_raw(recent_turns))
    return "\n\n".join(context_parts)


def _format_turns_raw(turns: list[dict]) -> str:
    """Format a list of turns as readable Q&A pairs."""
    parts = []
    for t in turns:
        parts.append(f"User: {t['query']}\nAssistant: {t['final_answer']}")
    return "\n\n".join(parts)


def _summarise_turns(turns: list[dict]) -> str:
    """Call LLM to compress old turns into a rolling summary."""
    formatted = _format_turns_raw(turns)
    prompt = (
        "Summarise the following research conversation history concisely. "
        "Preserve key facts, findings, and any important context that would "
        "help answer future questions in the same session. "
        "Be factual and brief.\n\n"
        f"{formatted}"
    )
    return call_llm(prompt, config.LLM_SUMMARY).strip()


def _update_rolling_summary(session_id: str, summary: str) -> None:
    """Persist the rolling summary back to the sessions table."""
    with _get_connection() as conn:
        conn.execute(
            "UPDATE sessions SET rolling_summary = ? WHERE session_id = ?",
            (summary, session_id),
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _now() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()
