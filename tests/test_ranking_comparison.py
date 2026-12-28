"""Tiny artificial suites only. No benchmark questions are accessed."""

import json
from types import SimpleNamespace

import pytest

from evaluation import ranking_comparison as comparison
from graphmind.knowledge import Dataset, Entity, Source


def test_paired_counts_use_questions_not_number_of_relevant_articles():
    def pair(i, new, old):
        return {"id": i, "gold": ["a", "b"], "balanced": new, "hybrid": old}

    rows = [
        pair(1, ["x", "y", "b"], ["x", "y", "z", "a"]),
        pair(2, [], ["a", "b"]),
        pair(3, ["b"], ["a"]),
        pair(4, ["x"], []),
        pair(5, ["a", "b"], []),
    ]
    assert comparison.paired_top3(rows, "hybrid") == {
        "n": 5,
        "wins": 2,
        "losses": 1,
        "both_hit": 1,
        "both_miss": 1,
        "delta": 0.2,
        "ids": {"wins": [1, 5], "losses": [2], "both_hit": [3], "both_miss": [4]},
    }


@pytest.fixture
def suites(tmp_path, monkeypatch):
    source = Source("fixture", "v1", "page 1")
    node = Entity(
        "fixture",
        "Article",
        "body",
        source,
        properties=(("document_id", "doc"), ("number", "1")),
    )
    data = Dataset("sample", "1", frozenset({"Article"}), frozenset(), (node,), ())
    monkeypatch.setattr(comparison, "dataset", lambda: data)

    def write(tag):
        path = tmp_path / f"{tag}.json"
        rows = [
            {
                "id": i,
                "query": f"{tag} {i}",
                "split": split,
                "gold": [] if split == "out_of_domain" else ["doc:1"],
            }
            for i, split in enumerate(("natural", "citation", "out_of_domain"), 1)
        ]
        path.write_text(
            json.dumps({"version": 1, "description": tag, "queries": rows}),
            encoding="utf-8",
        )
        return path

    return write("dev"), write("test")


def test_independent_reports_and_no_label_leakage(suites, monkeypatch):
    calls = []

    def factory(index):
        hit = SimpleNamespace(node=index.snapshot.nodes[0])

        def search(text, *, limit, mode):
            calls.append((text, limit, mode))
            return [hit] if text in ("dev 1", "dev 2", "test 3") else []

        return SimpleNamespace(search=search)

    monkeypatch.setattr(comparison, "make_retriever", factory)
    report = comparison.run(*suites)
    assert calls == [
        (f"{tag} {i}", 5, mode)
        for tag in ("dev", "test")
        for i in (1, 2, 3)
        for mode in ("graph", "vector", "hybrid", "balanced")
    ]
    first, second = report["development"], report["holdout"]
    for group, path in zip((first, second), suites, strict=True):
        assert group["suite_sha256"] == comparison.baseline.checksum(path)
        assert group["paired_top3"]["vector"]["n"] == 1
    assert first["scores"]["natural"]["balanced"]["hits@3"] == 1
    assert second["scores"]["natural"]["balanced"]["hits@3"] == 0
    assert first["scores"]["out_of_domain"]["graph"]["empty_rate"] == 1
    assert second["scores"]["out_of_domain"]["graph"]["empty_rate"] == 0
    assert second["rankings"][2]["vector"] == ["doc:1"]


def test_duplicate_or_unknown_inputs_fail_before_search(suites, monkeypatch):
    monkeypatch.setattr(
        comparison, "make_retriever", lambda _: pytest.fail("early search")
    )
    dev, test = suites
    with pytest.raises(ValueError, match="duplicate question"):
        comparison.run(dev, dev)
    payload = json.loads(test.read_text(encoding="utf-8"))
    payload["queries"][0]["gold"] = ["missing:42"]
    test.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown target"):
        comparison.run(dev, test)
