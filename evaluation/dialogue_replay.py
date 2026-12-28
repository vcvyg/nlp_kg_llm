"""Offline regression of constructed conversations using the CLI session factory."""

import argparse
import json
from pathlib import Path

from graphmind.__main__ import session_for
from graphmind.dialogue import Turn
from graphmind.domains import LOADERS
from graphmind.knowledge import build
from graphmind.query import Index

from .labor_retrieval import article_key, checksum

CASES = Path(__file__).with_name("dialogue_cases.json")


def check_turn(
    index: Index, turn: Turn, pending: str | None, number: int, expected: dict
) -> dict:
    """Compare direct support separately from related articles in the graph."""

    def key(node_id):
        return article_key(index.nodes[node_id])

    quotes = expected.get("quotes", {})
    actual = {
        "status": turn.status,
        "pending": pending,
        "facts": turn.facts,
        "changed": sorted(turn.changed),
        "support": sorted(key(i) for i in turn.support_ids),
    }
    wanted = {
        "status": expected["status"],
        "pending": expected.get("pending"),
        "facts": expected["facts"],
        "changed": sorted(expected.get("changed", [])),
        "support": sorted(expected.get("support", quotes)),
    }
    failures = [field for field in wanted if actual[field] != wanted[field]]
    excerpts = {key(i): text for i, text in turn.highlights}
    if (
        len(turn.highlights) != len(quotes)
        or excerpts.keys() != quotes.keys()
        or any(
            not fragment or fragment not in excerpts[k]
            for k, fragment in quotes.items()
        )
        or any(
            i not in turn.support_ids or text not in index.nodes[i].description
            for i, text in turn.highlights
        )
    ):
        failures.append("quotes")
    evidence = {node.id for node in turn.evidence}
    graph = {node.id for node in turn.evidence_graph.nodes}
    ranked = (
        {match.node_id for match in turn.ranking.matches} if turn.ranking else set()
    )
    if wanted["support"]:
        if not set(turn.support_ids) <= evidence & graph or ranked != evidence:
            failures.append("evidence")
    elif evidence or graph or turn.evidence_graph.links or turn.ranking:
        failures.append("stale_evidence")
    if expected.get("retract"):
        articles = {
            key(i)
            for i in evidence | graph | ranked
            if index.nodes[i].kind in ("Article", "Annex")
        }
        if articles.intersection(expected["retract"]):
            failures.append("retract")
    if expected.get("reset"):
        state = turn.situation
        if not state or state.superseded or any(e.turn != number for e in state.events):
            failures.append("reset")
    if expected.get("contains", "") not in turn.message:
        failures.append("contains")
    if "exclude" in expected and expected["exclude"] in turn.message:
        failures.append("exclude")
    return {
        "turn": number,
        **actual,
        "quotes": excerpts,
        "correction": bool(wanted["changed"]),
        "failed_checks": failures,
    }


def run(path: Path = CASES) -> dict:
    suite = json.loads(path.read_text(encoding="utf-8"))
    cases = suite["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("expected conversations with unique IDs")
    index = Index(build(LOADERS["labor_rights"]()))
    results = []
    for case in cases:
        if len(case["turns"]) < 2:
            raise ValueError("expected multi-turn conversation")
        session = session_for(index)
        turns = []
        for number, expected in enumerate(case["turns"], 1):
            turn = session.step(expected["text"])
            turns.append(check_turn(index, turn, session.pending, number, expected))
        results.append({"id": case["id"], "turns": turns})

    rows = [row for case in results for row in case["turns"]]
    corrections = [row for row in rows if row["correction"]]
    return {
        "snapshot": index.snapshot.version,
        "scope": suite["description"],
        "suite_sha256": checksum(path),
        "summary": {
            "conversations": len(results),
            "turns": len(rows),
            "passed": sum(not row["failed_checks"] for row in rows),
            "corrections": len(corrections),
            "correction_passed": sum(not row["failed_checks"] for row in corrections),
        },
        "cases": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.resolve() in {args.cases.resolve(), CASES.resolve()}:
        parser.error("结果文件不能覆盖输入用例")
    report = run(args.cases)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(report["scope"])
    print(json.dumps(report["summary"]))
    return int(report["summary"]["passed"] != report["summary"]["turns"])


if __name__ == "__main__":
    raise SystemExit(main())
