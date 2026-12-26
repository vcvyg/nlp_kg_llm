"""Offline retrieval-only comparison on a fixed, hand-authored Chinese probe set.

Run from the repository root with python -m evaluation.labor_retrieval.
Only --output writes a report. No dialogue policy or answer text is scored.
"""

import argparse
import hashlib
import json
from pathlib import Path

from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_search import make_retriever
from graphmind.knowledge import Node, build
from graphmind.query import Index

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "evaluation/labor_queries.json"
MODES = ("graph", "vector", "hybrid")
SPLITS = ("natural", "citation", "out_of_domain")
LIMIT = 5


def checksum(path: Path) -> str:
    # Normalize text line endings so reports survive CRLF checkouts.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def article_key(node: Node) -> str:
    if node.kind not in ("Article", "Annex"):
        raise ValueError(f"expected an article or annex, got {node.name}")
    props = dict(node.properties)
    return f"{props['document_id']}:{props['number']}"


def validate(questions: list[dict], index: Index) -> None:
    """Reject invalid gold labels before running any of the three methods."""
    allowed = {
        article_key(n) for n in index.snapshot.nodes if n.kind in ("Article", "Annex")
    }
    seen_ids, seen_queries = set(), set()
    for row in questions:
        key, query = row["id"], row["query"].strip()
        if not key or key in seen_ids or not query or query in seen_queries:
            raise ValueError(f"invalid or duplicate item {key}")
        seen_ids.add(key)
        seen_queries.add(query)
        split, gold = row["split"], row["gold"]
        if split not in SPLITS or (split == "out_of_domain") != (not gold):
            raise ValueError(f"invalid split or label count for {key}")
        if len(gold) != len(set(gold)) or set(gold) - allowed:
            raise ValueError(f"duplicate or unknown target for {key}")
    if {q["split"] for q in questions} != set(SPLITS):
        raise ValueError("missing evaluation split")


def metrics(rows: list[dict], mode: str) -> dict:
    """Macro average over questions. Empty positives contribute zero to all metrics."""
    n = len(rows)
    if rows[0]["split"] == "out_of_domain":
        empty = sum(not row[mode] for row in rows)
        return {"n": n, "empty_count": empty, "empty_rate": round(empty / n, 6)}
    ranks = [
        next(
            (
                i
                for i, candidate in enumerate(row[mode][:LIMIT], 1)
                if candidate in row["gold"]
            ),
            0,
        )
        for row in rows
    ]
    return {
        "n": n,
        "hits@1": round(sum(rank == 1 for rank in ranks) / n, 6),
        "hits@3": round(sum(0 < rank <= 3 for rank in ranks) / n, 6),
        "mrr@5": round(sum(1 / rank for rank in ranks if rank) / n, 6),
    }


def run() -> dict:
    suite = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    snapshot = build(dataset())
    index = Index(snapshot)
    validate(suite["queries"], index)
    retriever = make_retriever(index)
    rows = []
    for item in suite["queries"]:
        row = item.copy()
        for mode in MODES:
            # No topic, split or gold label may enter the search call.
            hits = retriever.search(item["query"], limit=LIMIT, mode=mode)
            ranking = [article_key(hit.node) for hit in hits]
            if len(set(ranking)) != len(ranking) or len(ranking) > LIMIT:
                raise ValueError(f"malformed ranking for {row['id']} ({mode})")
            row[mode] = ranking
        rows.append(row)
    scores = {}
    for split in SPLITS:
        subset = [row for row in rows if row["split"] == split]
        scores[split] = {mode: metrics(subset, mode) for mode in MODES}
    return {
        "scope": suite["description"],
        "scoring": "主指标只看自然问句。正例按首个目标排名计分，未命中计零。精确条号共用定位规则。域外空召回率按无候选的问题占比计算。",
        "suite_version": suite["version"],
        "suite_sha256": checksum(QUESTIONS),
        "snapshot": snapshot.version,
        "inputs_sha256": {
            name: checksum(ROOT / name)
            for name in (
                "graphmind/retrieval.py",
                "graphmind/domains/labor_search.py",
                "data/labor_rights/topics.json",
                "evaluation/labor_retrieval.py",
            )
        },
        "limit": LIMIT,
        "scores": scores,
        "top1_errors": {
            mode: [
                row["id"]
                for row in rows
                if (
                    bool(row[mode])
                    if not row["gold"]
                    else not set(row[mode][:1]).intersection(row["gold"])
                )
            ]
            for mode in MODES
        },
        "rankings": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="写入含每道题前五名候选的 JSON 报告"
    )
    args = parser.parse_args()
    report = run()
    print(json.dumps(report["scores"], ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
