# Deep Research Agent — Evaluation Summary

Run at: 2026-05-22T14:13:42.198605 UTC
Questions: 12

## Metrics

| Metric | What it measures | Why it matters |
|--------|-----------------|----------------|
| M1 Citation Rate | % answers with ≥1 inline citation | Hard minimum — uncited answers fail grounding |
| M2 Citation Validity | % cited URLs that resolve (HTTP check) | Catches hallucinated URLs agent never fetched |
| M3 Source Grounding | % cited domains in actual fetched URLs | Agent must write from sources it actually read |
| M4 Uncertainty | Did agent admit uncertainty on IE questions | Tests hallucination resistance |
| M5 Conflict Detection | Did agent flag disagreement on CS questions | Directly required by assignment spec |
| M6 Iteration | Did complex queries trigger >1 iteration | Tests research loop actually works |
| M7 Turn Coherence | Does turn 2 reference turn 1 context | Tests session memory works |

## Results

| ID | Type | M1 Cite | M2 Valid | M3 Ground | M4 Uncert | M5 Conflict | M6 Iter | M7 Coher | Iterations | URLs |
|----|------|---------|----------|-----------|-----------|-------------|---------|----------|------------|------|
| F1 | factual | ✓ | 100% | 100% | — | — | ✓ | — | 3 | 25 |
| F2 | factual | ✓ | 85% | 100% | — | — | ✓ | — | 1 | 15 |
| CMP1 | comparison | ✓ | 83% | 100% | — | — | ✓ | — | 3 | 26 |
| CMP2 | comparison | ✓ | 67% | 100% | — | ✓ | ✓ | — | 3 | 20 |
| CMP3 | comparison | ✓ | 73% | 100% | — | — | ✗ | — | 1 | 13 |
| MH1 | multi_hop | ✓ | 100% | 100% | — | — | ✓ | — | 3 | 27 |
| MH2 | multi_hop | ✓ | 59% | 100% | — | — | ✗ | — | 1 | 13 |
| IE1 | insufficient_evidence | ✓ | 75% | 100% | ✓ | — | ✓ | — | 3 | 39 |
| IE2 | insufficient_evidence | ✓ | 47% | 100% | ✓ | — | ✓ | — | 3 | 36 |
| CS1 | conflicting_sources | ✗ | ? | ? | — | ✓ | ✗ | — | 1 | 14 |
| CS2 | conflicting_sources | ✗ | ? | ? | — | ✓ | ✗ | — | 1 | 5 |
| MT1 | multi_turn | ✗ | ? | ? | — | — | ✓ | ✗ | 1 | 5 |

## Aggregate

- **M1 Citation Rate:** 75%
- **M2 Citation Validity:** 77%
- **M3 Source Grounding:** 100%
- **M4 Uncertainty (IE questions):** 100%
- **M5 Conflict Detection (CS questions):** 100%
- **M6 Iteration (complex questions):** 67%
- **M7 Turn Coherence (MT questions):** 0%

## Artifacts
Per-question JSON artifacts saved to `eval/results/`
Each artifact contains: question, plan, search_queries_issued, urls_fetched, snippets_selected, conflict_note, final_answer, scores.