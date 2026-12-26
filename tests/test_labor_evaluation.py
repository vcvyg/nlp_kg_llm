"""Validate the retrieval experiment independently of model quality or a target score."""

import json

import pytest

from evaluation.labor_retrieval import QUESTIONS, metrics, validate
from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_search import make_retriever
from graphmind.knowledge import build
from graphmind.query import Index


def test_positive_metrics_use_only_the_first_acceptable_rank():
    def row(*hits):
        return {"split": "natural", "gold": ["A", "B"], "vector": list(hits)}

    rows = [
        row("B", "A"),
        row("x", "y", "A"),
        row("x", "y", "z", "w", "B"),
        row(),
        row("a", "b", "c", "d", "e", "A"),
    ]
    assert metrics(rows, "vector") == {
        "n": 5,
        "hits@1": 0.2,
        "hits@3": 0.4,
        "mrr@5": round((1 + 1 / 3 + 1 / 5) / 5, 6),
    }


def test_negative_questions_have_their_own_denominator():
    rows = [
        {"split": "out_of_domain", "gold": [], "graph": hits}
        for hits in ([], ["wrong"])
    ]
    assert metrics(rows, "graph") == {"n": 2, "empty_count": 1, "empty_rate": 0.5}


def test_all_labels_resolve_and_inconsistent_inputs_fail():
    index = Index(build(dataset()))
    suite = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    questions = suite["queries"]
    validate(questions, index)
    for entry in questions:
        for label in entry["gold"]:
            assert suite["official_sources"][label.split(":")[0]].startswith("https://")
    for item in (
        questions[0],
        dict(questions[0], id="new"),
        dict(questions[0], id="new", query="new", gold=["unknown:123"]),
        dict(questions[0], id="new", query="new", gold=[]),
    ):
        with pytest.raises(ValueError):
            validate([*questions, item], index)
    # Exercise the public interface with a smoke input outside the frozen set.
    retriever = make_retriever(index)
    for mode in ("graph", "vector", "hybrid"):
        result = retriever.search("职业病防治法第二条", limit=5, mode=mode)
        assert [hit.node.name for hit in result] == ["职业病防治法第二条"]
