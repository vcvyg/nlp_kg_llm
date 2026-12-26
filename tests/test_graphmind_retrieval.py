"""Evidence routing, ablations, identifier ambiguity and adapter isolation."""

from dataclasses import replace

import pytest

from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_search import make_retriever
from graphmind.knowledge import Dataset, Entity, Relation, Source, build
from graphmind.query import Index
from graphmind.retrieval import Retriever


@pytest.fixture(scope="module")
def search():
    return make_retriever(Index(build(dataset())))


def test_routes_retain_independent_ranks_and_explain_each_graph_hop(search):
    text = "休息日安排补休还有加班费吗？"
    graph = search.search(text, 100, "graph")
    vectors = search.search(text, 2000, "vector")
    fused = search.search(text, 2000)
    assert graph and vectors
    assert all(c.graph_rank is None and not c.via for c in vectors)
    assert all(c.vector_rank is None and c.similarity is None for c in graph)
    assert all(0.1 <= c.similarity <= 1.0 for c in vectors)
    assert {c.node.id for c in fused} == {c.node.id for c in graph + vectors}
    assert len(fused) == len({c.node.id for c in fused})
    assert fused[0].node.name == "劳动法第四十四条"
    assert fused[0].graph_rank and fused[0].vector_rank
    assert search.search(text, 3) == fused[:3]
    for c in fused:
        assert c.node.kind in {"Article", "Annex"}
        assert c.node.sources
        score = 0
        if c.graph_rank:
            assert c.via and graph[c.graph_rank - 1].node == c.node
            for topic in c.via:
                assert c.node in search.index.references(topic, "REFERENCES")
            score += 2 / (10 + c.graph_rank)
        if c.vector_rank:
            assert vectors[c.vector_rank - 1].node == c.node
            score += 1 / (10 + c.vector_rank)
        assert c.score == pytest.approx(score)


@pytest.mark.parametrize("mode", ["graph", "vector", "hybrid"])
def test_explicit_identifiers_are_hard_constraints(search, mode):
    for term in (
        "劳动法第44条",
        "《中华人民共和国劳动法》第四十四条",
        "查一下《劳动法》 第 ４４ 条 的原文",
    ):
        result = search.search(term, mode=mode)
        assert [c.node.name for c in result] == ["劳动法第四十四条"]
        assert not result[0].via
    pair = search.search("劳动法第10条与劳动合同法第10条", mode=mode)
    assert {c.node.name for c in pair} == {"劳动法第十条", "劳动合同法第十条"}
    for term in (
        "第四十四条怎么规定加班？",
        "劳动法第999条",
        "劳动法第44条和第45条",
        "不在这里的法第1条",
        "劳动争议解释(一)第32条第一款",
        "房屋租赁仲裁时效",
        "公司附近哪里有奶茶店",
        "   ",
    ):
        assert search.search(term, mode=mode) == []


def test_issue_aliases_must_traverse_existing_edges(search):
    # The full topic index remains on disk. A removed direct edge must stay absent.
    snap = search.index.snapshot
    stripped = replace(
        snap, edges=tuple(e for e in snap.edges if e.predicate != "REFERENCES")
    )
    resolver = make_retriever(Index(stripped))
    assert search.search("不服仲裁", mode="graph")
    assert resolver.search("不服仲裁", mode="graph") == []
    assert "加班工资" in search.search("加班费", mode="graph")[0].via
    assert search.search("通勤工伤", mode="graph")[0].via == ("通勤工伤",)
    assert search.search("女职工禁忌劳动", mode="graph")[0].node.kind == "Annex"
    assert search.search("加班", limit=0) == []
    with pytest.raises(ValueError, match="mode"):
        search.search("加班", mode="unsupported")


def test_retriever_supports_an_unrelated_domain_and_ambiguous_aliases():
    source = Source("devices.txt", "v1", "p1")
    parts = (
        Entity("故障排查", "Symptom", "", source, ("无响应",)),
        Entity("供电", "Page", "电源指示灯", source, ("手册",)),
        Entity("温度", "Page", "散热风扇转速", source, ("手册",)),
    )
    data = Dataset(
        "devices",
        "1",
        frozenset({"Symptom", "Page"}),
        frozenset({"SEE"}),
        parts,
        (Relation("故障排查", "SEE", "供电", source),),
    )
    index = Index(build(data))
    with pytest.raises(ValueError, match="labor_rights"):
        make_retriever(index)
    resolver = Retriever(
        index, topic_kind="Symptom", predicate="SEE", target_kinds=frozenset({"Page"})
    )
    assert not resolver.search("手册")
    assert resolver.search("设备无响应")[0].node.name == "供电"
    assert not resolver.search("散热风扇", mode="graph")
    vector = resolver.search("散热风扇")[0]
    assert vector.node.name == "温度" and vector.graph_rank is None
    assert not vector.via
