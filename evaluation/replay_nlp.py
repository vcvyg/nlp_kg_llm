"""Characterize the 2.0 linker, intent router and tool plan without a database or API."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

from qa_system import KBQAEngine

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "evaluation" / "nlp_routing_2_0.json"


def replay():
    # Use the real KBQA rules, with the clean CSV in place of a live Neo4j cache.
    # Never use benchmark gold_nodes or the historical pred_nodes as predictions.
    with (ROOT / "data/nlp_entities_clean.csv").open(encoding="utf-8-sig") as f:
        profiles = list(csv.DictReader(f))
    # Exercise the production alias/profile loaders while replacing just the
    # two Neo4j query results. Even a configured .env cannot trigger a DB call.
    with patch("qa_system.GraphDatabase.driver") as make_driver:
        engine = KBQAEngine(use_llm=False)
    try:
        session = make_driver.return_value.session.return_value.__enter__.return_value
        session.run.return_value = profiles
        results = []
        with (ROOT / "evaluation/benchmark_questions.csv").open(
            encoding="utf-8-sig"
        ) as f:
            for row in csv.DictReader(f):
                q = row["question"]
                names = engine.extract_entities(
                    q
                ) or engine._semantic_entity_candidates(q)
                intent = engine.match_intent(q, names)["intent"]
                plan = engine.agent_runtime.plan(q, names, intent)
                results.append(
                    {
                        "question": q,
                        "entities": names,
                        "intent": intent,
                        "tools": [call["name"] for call in plan],
                    }
                )
        return results
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dump", action="store_true", help="Print observed routing as JSON"
    )
    args = parser.parse_args()
    rows = replay()
    if args.dump:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    previous = json.loads(BASELINE.read_text(encoding="utf-8"))
    if rows != previous:
        raise SystemExit(
            "2.0 routing changed. Use --dump and compare with the saved baseline."
        )
    print(f"{len(rows)} routing traces matched (entity, intent, planned tools).")


if __name__ == "__main__":
    main()
