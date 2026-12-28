"""Compare four article rankers on separate development and holdout suites.

Run python -S -m evaluation.ranking_comparison --output evaluation/ranking_results.json.
The search interface receives only the question, limit and mode.
"""

import argparse
import hashlib
import json
from pathlib import Path

from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_search import make_retriever
from graphmind.knowledge import build, key
from graphmind.query import Index
from graphmind.retrieval import Retriever

from . import labor_retrieval as baseline

MODES = (*baseline.MODES, "balanced")
HOLDOUT = baseline.QUESTIONS.with_name("labor_holdout.json")
INPUTS = (
    "graphmind/retrieval.py",
    "graphmind/query.py",
    "graphmind/knowledge.py",
    "graphmind/domains/labor_search.py",
    "data/labor_rights/topics.json",
    "evaluation/labor_retrieval.py",
    "evaluation/ranking_comparison.py",
)


def paired_top3(natural: list[dict], reference: str) -> dict:
    """Count each natural question once. A hit means any gold item is in the top 3."""
    outcomes = {
        (True, False): "wins",
        (False, True): "losses",
        (True, True): "both_hit",
        (False, False): "both_miss",
    }
    ids = {name: [] for name in outcomes.values()}
    for row in natural:
        labels = set(row["gold"])
        new = bool(labels.intersection(row["balanced"][:3]))
        old = bool(labels.intersection(row[reference][:3]))
        ids[outcomes[new, old]].append(row["id"])
    n = len(natural)
    counts = {k: len(v) for k, v in ids.items()}
    return {
        "n": n,
        **counts,
        "delta": round((counts["wins"] - counts["losses"]) / n, 6),
        "ids": ids,
    }


def _load(path: Path, index: Index) -> dict:
    # Hash the exact newline-normalized text used to build this suite.
    text = path.read_text(encoding="utf-8")
    suite = json.loads(text)
    baseline.validate(suite["queries"], index)
    suite["suite_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    return suite


def _evaluate(suite: dict, retriever: Retriever) -> dict:
    rows = []
    for item in suite["queries"]:
        row = item.copy()
        for mode in MODES:
            hits = retriever.search(item["query"], limit=baseline.LIMIT, mode=mode)
            ranking = [baseline.article_key(hit.node) for hit in hits]
            if len(ranking) > baseline.LIMIT or len(set(ranking)) != len(ranking):
                raise ValueError(f"malformed ranking for {item['id']} ({mode})")
            row[mode] = ranking
        rows.append(row)
    groups = {s: [r for r in rows if r["split"] == s] for s in baseline.SPLITS}
    return {
        "scope": suite["description"],
        "suite_version": suite["version"],
        "suite_sha256": suite["suite_sha256"],
        "scores": {
            split: {mode: baseline.metrics(group, mode) for mode in MODES}
            for split, group in groups.items()
        },
        "paired_top3": {
            method: paired_top3(groups["natural"], method)
            for method in ("hybrid", "vector")
        },
        "rankings": rows,
    }


def run(development: Path = baseline.QUESTIONS, holdout: Path = HOLDOUT) -> dict:
    snapshot = build(dataset())
    index = Index(snapshot)
    suites = {
        "development": _load(development, index),
        "holdout": _load(holdout, index),
    }
    seen = set()
    for name, suite in suites.items():
        for item in suite["queries"]:
            query = key(item["query"])
            if query in seen:
                raise ValueError(f"duplicate question at {name}/{item['id']}")
            seen.add(query)
    retriever = make_retriever(index)
    return {
        "snapshot": snapshot.version,
        "inputs_sha256": {p: baseline.checksum(baseline.ROOT / p) for p in INPUTS},
        "limit": baseline.LIMIT,
        "scoring": (
            "分题集独立统计。自然问句按前三条中任一标注目标命中计分。配对结果中，"
            "wins 表示仅 balanced 命中，losses 表示仅对照命中，delta 为命中率之差。"
            "精确引条和域外问题单列。结果仅衡量条文检索。"
        ),
        **{name: _evaluate(suite, retriever) for name, suite in suites.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="保存两组成绩、配对比较和逐题排名")
    args = parser.parse_args()
    if args.output and args.output.resolve() in (
        baseline.QUESTIONS.resolve(),
        HOLDOUT.resolve(),
    ):
        parser.error("不能覆盖题集")
    report = run()
    summary = {
        name: {k: report[name][k] for k in ("scores", "paired_top3")}
        for name in ("development", "holdout")
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
