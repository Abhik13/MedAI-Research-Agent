"""
eval/harness.py
Evaluation harness for the Deep Research Agent.

Runs the agent on dataset.json, scores each output using metrics.py,
saves full artifacts per question, and produces a markdown summary.

Usage:
    python eval/harness.py

Output:
    eval/results/          — per-question JSON artifacts
    eval/eval_summary.md   — human-readable results table
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

from session.manager import init_db, create_session
from agent.loop import DeepResearchAgent
from eval.metrics import score_result

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DATASET_PATH = Path("eval/dataset.json")
RESULTS_DIR = Path("eval/results")
SUMMARY_PATH = Path("eval/eval_summary.md")

import config


def run_question(agent: DeepResearchAgent, question: str, session_id: str, history: list) -> dict:
    """Run one question through the agent, return state dict."""
    final_state = None
    for update in agent.run(question, history=history):
        if not isinstance(update, str):
            final_state = update

    if final_state is None:
        return {
            "final_answer": "Agent failed to return state.",
            "queries_issued": [],
            "urls_opened": [],
            "conflict_note": "None",
            "iterations": 0,
            "snippets_selected": [],
            "plan": "",
        }

    return {
        "final_answer": final_state.final_answer,
        "queries_issued": final_state.queries_issued,
        "urls_opened": final_state.urls_opened,
        "conflict_note": final_state.conflict_note,
        "iterations": final_state.iterations,
        "snippets_selected": [
            {
                "domain": c.domain,
                "url": c.url,
                "title": c.title,
                "score": round(c.score, 4),
                "text": c.text[:300],
            }
            for c in final_state.snippets_selected
        ],
        "plan": final_state.plan,
    }


def run_eval():
    """Main eval loop."""
    init_db()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    agent = DeepResearchAgent()

    all_results = []
    logger.info("Starting eval on %d questions", len(dataset))

    for entry in dataset:
        qid = entry["id"]
        qtype = entry["type"]
        logger.info("Running %s (%s)...", qid, qtype)

        result_record = {
            "id": qid,
            "type": qtype,
            "question": entry["question"],
            "timestamp": datetime.utcnow().isoformat(),
        }

        try:
            if qtype == "multi_turn":
                # ── Multi-turn: run two questions in same session ──────────────
                separator = entry.get("turn_separator", " | TURN_2: ")
                parts = entry["question"].split(separator)
                turn1_q = parts[0].replace("TURN_1: ", "").strip()
                turn2_q = parts[1].strip() if len(parts) > 1 else parts[0]

                session_id = create_session()

                # Turn 1
                logger.info("%s — Turn 1: %s", qid, turn1_q[:60])
                t1_result = run_question(agent, turn1_q, session_id, history=[])
                result_record["turn1_answer"] = t1_result["final_answer"]
                result_record["turn1_urls"] = t1_result["urls_opened"]

                time.sleep(config.EVAL_SLEEP_SECONDS)

                # Turn 2 — pass turn 1 as history
                history = [
                    {"role": "user", "content": turn1_q},
                    {"role": "assistant", "content": t1_result["final_answer"]},
                ]
                logger.info("%s — Turn 2: %s", qid, turn2_q[:60])
                t2_result = run_question(agent, turn2_q, session_id, history=history)

                result_record.update(t2_result)
                result_record["turn1_answer"] = t1_result["final_answer"]

            else:
                # ── Single question ───────────────────────────────────────────
                session_id = create_session()
                r = run_question(agent, entry["question"], session_id, history=[])
                result_record.update(r)

            # Score the result
            result_record["scores"] = score_result(result_record, entry)
            logger.info("%s complete — %d iterations, %d URLs",
                        qid, result_record.get("iterations", 0),
                        len(result_record.get("urls_opened", [])))

        except Exception as e:
            logger.error("%s failed: %s", qid, e)
            result_record["error"] = str(e)
            result_record["scores"] = {}

        # Save per-question artifact
        artifact_path = RESULTS_DIR / f"{qid}.json"
        artifact_path.write_text(
            json.dumps(result_record, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        all_results.append(result_record)

        # Sleep between questions to respect rate limits
        logger.info("Sleeping %.1fs before next question...", config.EVAL_SLEEP_SECONDS)
        time.sleep(config.EVAL_SLEEP_SECONDS)

    # ── Generate summary ──────────────────────────────────────────────────────
    summary = generate_summary(all_results, dataset)
    SUMMARY_PATH.write_text(summary, encoding="utf-8")
    logger.info("Eval complete. Summary written to %s", SUMMARY_PATH)
    print("\n" + summary)


def generate_summary(results: list, dataset: list) -> str:
    """Generate markdown summary table from all results."""
    lines = []
    lines.append("# Deep Research Agent — Evaluation Summary")
    lines.append(f"\nRun at: {datetime.utcnow().isoformat()} UTC")
    lines.append(f"Questions: {len(results)}")
    lines.append("")

    # ── Metric rationale ──────────────────────────────────────────────────────
    lines.append("## Metrics")
    lines.append("")
    lines.append("| Metric | What it measures | Why it matters |")
    lines.append("|--------|-----------------|----------------|")
    lines.append("| M1 Citation Rate | % answers with ≥1 inline citation | Hard minimum — uncited answers fail grounding |")
    lines.append("| M2 Citation Validity | % cited URLs that resolve (HTTP check) | Catches hallucinated URLs agent never fetched |")
    lines.append("| M3 Source Grounding | % cited domains in actual fetched URLs | Agent must write from sources it actually read |")
    lines.append("| M4 Uncertainty | Did agent admit uncertainty on IE questions | Tests hallucination resistance |")
    lines.append("| M5 Conflict Detection | Did agent flag disagreement on CS questions | Directly required by assignment spec |")
    lines.append("| M6 Iteration | Did complex queries trigger >1 iteration | Tests research loop actually works |")
    lines.append("| M7 Turn Coherence | Does turn 2 reference turn 1 context | Tests session memory works |")
    lines.append("")

    # ── Results table ─────────────────────────────────────────────────────────
    lines.append("## Results")
    lines.append("")
    lines.append("| ID | Type | M1 Cite | M2 Valid | M3 Ground | M4 Uncert | M5 Conflict | M6 Iter | M7 Coher | Iterations | URLs |")
    lines.append("|----|------|---------|----------|-----------|-----------|-------------|---------|----------|------------|------|")

    for r in results:
        qid = r["id"]
        qtype = r["type"]
        scores = r.get("scores", {})
        iterations = r.get("iterations", 0)
        urls = len(r.get("urls_opened", []))

        def fmt(val):
            if val == "N/A":
                return "—"
            if isinstance(val, int):
                return "✓" if val == 1 else "✗"
            if isinstance(val, dict):
                ratio = val.get("ratio")
                passed = val.get("pass")
                if ratio is not None:
                    return f"{ratio:.0%}"
                if passed is not None:
                    return "✓" if passed else "✗"
                return "?"
            return str(val)

        m1 = fmt(scores.get("M1_citation_rate", "?"))
        m2 = fmt(scores.get("M2_citation_validity", "?"))
        m3 = fmt(scores.get("M3_source_grounding", "?"))
        m4 = fmt(scores.get("M4_uncertainty", "N/A"))
        m5 = fmt(scores.get("M5_conflict_detected", "N/A"))
        m6 = fmt(scores.get("M6_iteration", "?"))
        m7 = fmt(scores.get("M7_turn_coherence", "N/A"))

        lines.append(f"| {qid} | {qtype} | {m1} | {m2} | {m3} | {m4} | {m5} | {m6} | {m7} | {iterations} | {urls} |")

    # ── Aggregate stats ───────────────────────────────────────────────────────
    lines.append("")
    lines.append("## Aggregate")
    lines.append("")

    scored = [r for r in results if r.get("scores")]

    def agg(metric_key, transform=None):
        vals = []
        for r in scored:
            v = r.get("scores", {}).get(metric_key)
            if v == "N/A" or v is None:
                continue
            if transform:
                v = transform(v)
            if isinstance(v, (int, float)):
                vals.append(v)
        if not vals:
            return "N/A"
        return f"{sum(vals)/len(vals):.0%}"

    lines.append(f"- **M1 Citation Rate:** {agg('M1_citation_rate')}")
    lines.append(f"- **M2 Citation Validity:** {agg('M2_citation_validity', lambda x: x.get('ratio', 0) if isinstance(x, dict) else 0)}")
    lines.append(f"- **M3 Source Grounding:** {agg('M3_source_grounding', lambda x: x.get('ratio', 0) if isinstance(x, dict) else 0)}")
    lines.append(f"- **M4 Uncertainty (IE questions):** {agg('M4_uncertainty')}")
    lines.append(f"- **M5 Conflict Detection (CS questions):** {agg('M5_conflict_detected')}")
    lines.append(f"- **M6 Iteration (complex questions):** {agg('M6_iteration', lambda x: int(x.get('pass', False)) if isinstance(x, dict) else 0)}")
    lines.append(f"- **M7 Turn Coherence (MT questions):** {agg('M7_turn_coherence')}")

    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"Per-question JSON artifacts saved to `eval/results/`")
    lines.append("Each artifact contains: question, plan, search_queries_issued, urls_fetched, snippets_selected, conflict_note, final_answer, scores.")

    return "\n".join(lines)


if __name__ == "__main__":
    run_eval()
