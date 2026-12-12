import argparse
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from desk.agent import DeskAgent, ReleaseLookup, local_model
from desk.search import E5, RunbookIndex

ROOT = Path(__file__).resolve().parents[1]
MODES = ("keyword", "semantic", "hybrid")


def evaluate(index: RunbookIndex, agent: DeskAgent, cases: dict) -> dict:
    ranks = {mode: [] for mode in MODES}
    timings = {mode: [] for mode in MODES}
    misses = []
    declines = 0
    answerable = cases["answerable"]
    for number, (source, question, fact) in enumerate(answerable, start=1):
        for mode in MODES:
            started = time.perf_counter()
            hits = [item.id for item in index.search(question, "birch", mode)]
            timings[mode].append((time.perf_counter() - started) * 1000)
            ranks[mode].append(hits.index(source) + 1 if source in hits else 0)
        answer = agent.run(question, "birch", "question")
        selected = [item.id for item in answer.sources]
        if selected != [source] or fact.casefold() not in answer.answer.casefold():
            misses.append({"case": number, "expected": source, "selected": selected, "status": answer.status})
    unsupported = []
    for number, question in enumerate(cases["unanswerable"], start=1):
        answer = agent.run(question, "birch", "question")
        if answer.status == "needs_review" and not answer.sources:
            declines += 1
        else:
            unsupported.append({"case": number, "selected": [item.id for item in answer.sources]})
    return {
        "active_search": "semantic",
        "retrieval": {
            mode: {
                "hits_at_5": sum(rank > 0 for rank in ranks[mode]),
                "hits_at_1": ranks[mode].count(1),
                "mrr_at_5": round(sum(1 / rank for rank in ranks[mode] if rank) / len(answerable), 3),
                "median_ms": round(statistics.median(timings[mode]), 2),
            }
            for mode in MODES
        },
        "answerable_cases": len(answerable),
        "correct_grounded_answers": len(answerable) - len(misses),
        "answer_misses": misses,
        "unanswerable_cases": len(cases["unanswerable"]),
        "correct_declines": declines,
        "unsupported_answers": unsupported,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare runbook retrieval and grounded answers.")
    parser.add_argument("--model-url", default="http://127.0.0.1:8081/v1")
    parser.add_argument("--cases", type=Path, default=ROOT / "data" / "questions.json")
    parser.add_argument("--output", type=Path, default=ROOT / ".local" / "evaluation.json")
    options = parser.parse_args()
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    cases = json.loads(options.cases.read_text(encoding="utf-8"))
    index = RunbookIndex(
        ROOT / ".local" / "eval-index", ROOT / "data" / "runbooks.json", E5(ROOT / ".local" / "models")
    )
    try:
        with httpx.Client(timeout=8, follow_redirects=False) as client:
            results = evaluate(index, DeskAgent(local_model(options.model_url), index, ReleaseLookup(client)), cases)
    finally:
        index.close()
    report = json.dumps(results, indent=2)
    options.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
