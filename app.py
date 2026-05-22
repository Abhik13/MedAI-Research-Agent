"""
app.py
Streamlit UI for the Deep Research Agent.
No custom CSS — pure Streamlit defaults.
"""

import streamlit as st

from session.manager import (
    init_db,
    create_session,
    list_sessions,
    delete_session,
    get_turns,
    save_turn,
)
from agent.loop import DeepResearchAgent

st.set_page_config(
    page_title="Deep Research Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Init ──────────────────────────────────────────────────────────────────────
init_db()

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = DeepResearchAgent()


# ── Helpers ───────────────────────────────────────────────────────────────────

def start_new_session():
    sid = create_session()
    st.session_state.current_session_id = sid
    st.session_state.messages = []


def load_existing_session(session_id: str):
    st.session_state.current_session_id = session_id
    turns = get_turns(session_id)
    st.session_state.messages = []
    for turn in turns:
        st.session_state.messages.append({
            "role": "user",
            "content": turn["query"],
        })
        st.session_state.messages.append({
            "role": "assistant",
            "content": turn["final_answer"],
            "conflict_note": turn.get("conflict_note", ""),
            "urls": turn.get("urls_opened", []),
            "search_queries": turn.get("search_queries", []),
            "snippets": turn.get("snippets_selected", []),
        })


def render_audit_trail(search_queries, urls, snippets):
    with st.expander("Research Audit Trail"):
        if search_queries:
            st.markdown("**Search Queries Issued:**")
            for q in search_queries:
                st.markdown(f"- `{q}`")

        if urls:
            st.markdown("**Sources Fetched:**")
            for u in urls:
                domain = u.split("/")[2] if "/" in u else u
                st.markdown(f"- [{domain}]({u})")

        if snippets:
            st.markdown(f"**Context Snippets Selected ({len(snippets)}):**")
            for i, c in enumerate(snippets):
                domain = c.get("domain", "?") if isinstance(c, dict) else c.domain
                score = c.get("score", 0.0) if isinstance(c, dict) else c.score
                text = (c.get("text", "")[:200] if isinstance(c, dict) else c.text[:200])
                st.caption(f"[{i+1}] {domain} — score: {score:.3f} — {text}...")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 Deep Research")
    st.caption("Multi-source research with citations and conflict detection.")
    st.divider()

    if st.button("➕ New Session", type="primary", use_container_width=True):
        start_new_session()
        st.rerun()

    st.subheader("Session History")
    sessions = list_sessions()

    if not sessions:
        st.caption("No sessions yet.")
    else:
        for session in sessions:
            col1, col2 = st.columns([5, 1])
            with col1:
                label = f"Session · {session['created_at'][:16].replace('T', ' ')}"
                if st.button(label, key=f"sess_{session['session_id']}", use_container_width=True):
                    load_existing_session(session["session_id"])
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"del_{session['session_id']}"):
                    delete_session(session["session_id"])
                    if st.session_state.current_session_id == session["session_id"]:
                        st.session_state.current_session_id = None
                        st.session_state.messages = []
                    st.rerun()

    st.divider()
    st.caption("Powered by Gemini 2.0 · Tavily · SentenceTransformers")


# ── Main area ─────────────────────────────────────────────────────────────────
if st.session_state.current_session_id is None:
    st.title("Deep Research Agent")
    st.write(
        "Iterative multi-source research with inline citations, "
        "conflict detection, and session memory."
    )
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### Iterative Search")
        st.write("Re-queries when context is insufficient.")
    with col2:
        st.markdown("### Citations")
        st.write("Every claim grounded to a source URL.")
    with col3:
        st.markdown("### Conflict Detection")
        st.write("Flags when trusted sources disagree.")

else:
    turns = get_turns(st.session_state.current_session_id)
    st.caption(
        f"Session: `{st.session_state.current_session_id[:8]}...` · {len(turns)} turn(s)"
    )

    if not st.session_state.messages:
        st.info("Session ready. Ask your research question below.")

    # ── Conversation history ──────────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant":
                conflict = msg.get("conflict_note", "")
                if conflict and "YES" in conflict.upper():
                    st.warning(f"**Conflict Detected:** {conflict}")

                if msg.get("search_queries") or msg.get("urls"):
                    render_audit_trail(
                        msg.get("search_queries", []),
                        msg.get("urls", []),
                        msg.get("snippets", []),
                    )

    # ── Chat input ────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask a deep research question..."):

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        with st.chat_message("assistant"):
            final_state = None

            with st.status("🔍 Researching...", expanded=True) as status:
                for update in st.session_state.agent.run(prompt, history=history):
                    if isinstance(update, str):
                        st.write(f"⟩ {update}")
                    else:
                        final_state = update
                status.update(label="Research Complete", state="complete", expanded=False)

            if final_state and final_state.final_answer:
                st.markdown(final_state.final_answer)

                if final_state.conflict_note and "YES" in final_state.conflict_note.upper():
                    st.warning(f"**⚖️ Conflict Detected:** {final_state.conflict_note}")

                render_audit_trail(
                    final_state.queries_issued,
                    final_state.urls_opened,
                    final_state.snippets_selected,
                )

                serializable_snippets = [
                    {
                        "text": c.text[:200],
                        "url": c.url,
                        "title": c.title,
                        "domain": c.domain,
                        "score": round(c.score, 4),
                    }
                    for c in final_state.snippets_selected
                ]

                save_turn(
                    session_id=st.session_state.current_session_id,
                    query=prompt,
                    search_queries=final_state.queries_issued,
                    urls_opened=final_state.urls_opened,
                    snippets_selected=serializable_snippets,
                    final_answer=final_state.final_answer,
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_state.final_answer,
                    "conflict_note": final_state.conflict_note,
                    "urls": final_state.urls_opened,
                    "search_queries": final_state.queries_issued,
                    "snippets": serializable_snippets,
                })

            else:
                st.error("Answer could not be generated. Please try again.")

        st.rerun()
