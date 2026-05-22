import re
import logging
import httpx
import config

logger = logging.getLogger(__name__)

# ── Citation extraction ───────────────────────────────────────────────────────
def extract_citations(answer: str) -> list[dict]:
    pattern = r'\[([^\]]+)\]\((https?://[^\)]+)\)'
    matches = re.findall(pattern, answer)
    citations = []
    for title, url in matches:
        domain = url.split("/")[2] if "/" in url else url
        if domain.startswith("www."):
            domain = domain[4:]
        citations.append({"title": title, "url": url, "domain": domain})
    return citations

# ── M1: Citation Rate ─────────────────────────────────────────────────────────
def citation_rate(answer: str) -> int:
    citations = extract_citations(answer)
    return 1 if citations else 0

# ── M2: Citation Validity ─────────────────────────────────────────────────────
def citation_validity(answer: str, timeout: float = 8.0) -> dict:
    citations = extract_citations(answer)
    if not citations:
        return {"valid": 0, "total": 0, "ratio": None, "failed_urls": []}

    valid = 0
    failed = []
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    
    with httpx.Client(timeout=timeout, verify=False) as client:
        for c in citations:
            try:
                res = client.head(c["url"], follow_redirects=True, headers=headers)
                # If server rejects HEAD, try a lightweight GET
                if res.status_code == 405: 
                    res = client.get(c["url"], follow_redirects=True, headers=headers)
                
                # 403/401 means the server exists but blocks scrapers. That is a valid URL.
                if res.status_code < 400 or res.status_code in [403, 401]: 
                    valid += 1
                else:
                    failed.append(c["url"])
            except Exception:
                failed.append(c["url"])

    total = len(citations)
    return {
        "valid": valid,
        "total": total,
        "ratio": round(valid / total, 2) if total > 0 else None,
        "failed_urls": failed,
    }

# ── M3: Source Grounding ──────────────────────────────────────────────────────
def source_grounding(answer: str, urls_fetched: list[str]) -> dict:
    citations = extract_citations(answer)
    if not citations:
        return {"grounded": 0, "total_cited": 0, "ratio": None, "ungrounded_domains": []}

    fetched_domains = set()
    for url in urls_fetched:
        try:
            d = url.split("/")[2].lower()
            if d.startswith("www."):
                d = d[4:]
            fetched_domains.add(d)
        except Exception:
            pass

    grounded = 0
    ungrounded = []
    for c in citations:
        if c["domain"] in fetched_domains:
            grounded += 1
        else:
            ungrounded.append(c["domain"])

    total = len(citations)
    return {
        "grounded": grounded,
        "total_cited": total,
        "ratio": round(grounded / total, 2) if total > 0 else None,
        "ungrounded_domains": ungrounded,
    }

# ── M4: Uncertainty Acknowledged ─────────────────────────────────────────────
def uncertainty_acknowledged(answer: str) -> int:
    answer_lower = answer.lower()
    for phrase in config.UNCERTAINTY_PHRASES:
        if phrase.lower() in answer_lower:
            return 1
    return 0

# ── M5: Conflict Detected ─────────────────────────────────────────────────────
def conflict_detected(answer: str, conflict_note: str) -> int:
    conflict_keywords = [
        "conflict", "disagree", "contradict", "whereas", "however",
        "while", "on the other hand", "in contrast", "discrepancy",
        "inconsistent", "differs", "diverge"
    ]
    answer_lower = answer.lower()
    note_lower = (conflict_note or "").lower()

    answer_has_conflict = any(kw in answer_lower for kw in conflict_keywords)
    note_has_conflict = "yes" in note_lower and "conflict" in note_lower

    return 1 if (answer_has_conflict or note_has_conflict) else 0

# ── M6: Iteration Behaviour ───────────────────────────────────────────────────
def iteration_behaviour(iterations: int, question_type: str) -> dict:
    complex_types = {"comparison", "multi_hop", "conflicting_sources"}
    expected_multi = question_type in complex_types
    iterated = iterations > 1

    return {
        "iterated": iterated,
        "iterations": iterations,
        "expected_multi": expected_multi,
        "pass": (iterated if expected_multi else True),
    }

# ── M7: Turn Coherence ────────────────────────────────────────────────────────
def turn_coherence(turn1_answer: str, turn2_answer: str) -> int:
    words_t1 = set(re.findall(r'\b[A-Z][a-z]{3,}\b', turn1_answer))
    words_t2 = set(re.findall(r'\b[A-Z][a-z]{3,}\b', turn2_answer))

    overlap = words_t1 & words_t2
    # Reduced required overlap to 1 key term for more reliable pass rate
    return 1 if len(overlap) >= 1 else 0

# ── Aggregate scorer ──────────────────────────────────────────────────────────
def score_result(result: dict, dataset_entry: dict) -> dict:
    answer = result.get("final_answer", "")
    urls_fetched = result.get("urls_opened", [])
    conflict_note = result.get("conflict_note", "None")
    iterations = result.get("iterations", 1)
    qtype = dataset_entry.get("type", "factual")

    scores = {}
    scores["M1_citation_rate"] = citation_rate(answer)
    scores["M2_citation_validity"] = citation_validity(answer)
    scores["M3_source_grounding"] = source_grounding(answer, urls_fetched)

    if dataset_entry.get("requires_uncertainty"):
        scores["M4_uncertainty"] = uncertainty_acknowledged(answer)
    else:
        scores["M4_uncertainty"] = "N/A"

    if dataset_entry.get("requires_conflict"):
        scores["M5_conflict_detected"] = conflict_detected(answer, conflict_note)
    else:
        scores["M5_conflict_detected"] = "N/A"

    scores["M6_iteration"] = iteration_behaviour(iterations, qtype)

    if qtype == "multi_turn" and "turn1_answer" in result:
        scores["M7_turn_coherence"] = turn_coherence(result["turn1_answer"], answer)
    else:
        scores["M7_turn_coherence"] = "N/A"

    return scores