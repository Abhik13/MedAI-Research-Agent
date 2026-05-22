-- Deep Research Agent — SQLite Schema

-- Sessions table
-- One row per research session
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,          -- ISO 8601 timestamp
    rolling_summary TEXT DEFAULT ''         -- LLM-compressed summary of old turns
);

-- Turns table
-- Full audit trail for every user query within a session
CREATE TABLE IF NOT EXISTS turns (
    turn_id             TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL,
    query               TEXT NOT NULL,       -- original user query
    search_queries      TEXT DEFAULT '[]',   -- JSON array of queries issued to Tavily
    urls_opened         TEXT DEFAULT '[]',   -- JSON array of URLs fetched
    snippets_selected   TEXT DEFAULT '[]',   -- JSON array of {text, url, title, domain, score}
    final_answer        TEXT DEFAULT '',     -- the agent's final response
    timestamp           TEXT NOT NULL,       -- ISO 8601 timestamp
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

-- Index for fast turn retrieval ordered by time within a session
CREATE INDEX IF NOT EXISTS idx_turns_session
    ON turns(session_id, timestamp DESC);
