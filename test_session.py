from session.manager import init_db, create_session, save_turn, get_turns, get_conversation_context

init_db()
sid = create_session()
print("Created session:", sid)

save_turn(
    session_id=sid,
    query="What is ASPECTS scoring?",
    search_queries=["ASPECTS scoring stroke CT"],
    urls_opened=["https://pubmed.ncbi.nlm.nih.gov/example"],
    snippets_selected=[{"text": "ASPECTS is a 10-point scoring system...", "domain": "pubmed.ncbi.nlm.nih.gov"}],
    final_answer="ASPECTS is a 10-point topographic scoring system for CT evaluation of stroke."
)

turns = get_turns(sid)
print("Turns saved:", len(turns))
print("Query:", turns[0]["query"])
print("Context:\n", get_conversation_context(sid))