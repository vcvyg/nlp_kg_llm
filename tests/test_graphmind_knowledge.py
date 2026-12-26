import json
from dataclasses import replace

import pytest

from graphmind.domains import labor_rights, nlp
from graphmind.knowledge import Dataset, Entity, Relation, Source, build
from graphmind.query import Index

A = Source("test", "1", "a")
B = Source("test", "1", "b")


def sample():
    return Dataset(
        "demo",
        "1",
        frozenset({"T", "Other"}),
        frozenset({"POINTS_TO"}),
        (
            Entity(" Foo ", "T", "demo", A, ("foo1",)),
            Entity("foo", "T", "demo", B),
            Entity("Bar", "T", "", B),
        ),
        (
            Relation("Foo", "points-to", "Bar", A),
            Relation("FOO1", "points to", "Bar", B),
        ),
    )


def test_merge_by_domain_type_name_preserves_provenance():
    data = sample()
    snap = build(data)
    shuffled = replace(
        data, entities=data.entities[::-1], relations=data.relations[::-1]
    )
    assert snap.version == build(shuffled).version
    assert len(snap.nodes) == 2 and len(snap.edges) == 1
    assert snap.edges[0].sources == (A, B)
    assert Index(snap).lookup("foo1")[0].node.sources == (A, B)
    other = build(replace(data, domain="other"))
    assert {n.id for n in snap.nodes}.isdisjoint(n.id for n in other.nodes)


def test_versioned_export_is_idempotent(tmp_path):
    snap = build(sample())
    dest = snap.export(tmp_path)
    before = dest.stat().st_mtime_ns
    assert dest == snap.export(tmp_path)
    assert dest.stat().st_mtime_ns == before
    assert (
        dest.stem
        == json.loads(dest.read_text(encoding="utf8"))["version"]
        == snap.version
    )
    changed = build(replace(sample(), schema_version="2")).export(tmp_path)
    assert dest.exists() and dest != changed
    with pytest.raises(ValueError):
        replace(snap, domain="../escape").export(tmp_path)


def test_conflicting_entity_cannot_be_replaced_by_alias():
    data = sample()
    entities = data.entities + (
        Entity("Foo", "T", "different", B),
        Entity("Other", "T", "", A, ("Foo",)),
    )
    snap = build(replace(data, entities=entities))
    assert not snap.edges
    assert snap.stats["conflicting_entity"] == 3
    assert snap.stats["conflicting_endpoint"] == 1
    assert snap.stats["missing_endpoint"] == 1


def test_ambiguous_names_and_aliases_do_not_form_arbitrary_edges():
    data = sample()
    entities = data.entities + (Entity("Foo", "Other", "", B, ("foo1",)),)
    snap = build(replace(data, entities=entities))
    assert len(snap.nodes) == 3
    assert snap.stats["ambiguous_endpoint"] == 2
    assert not snap.edges
    assert not Index(snap).references("foo", "POINTS_TO")


def test_reject_bad_provenance_type_and_predicate():
    data = sample()
    entities = data.entities + (
        Entity("X", "T", "", Source("test", "1", " ")),
        Entity("Y", "Unknown", "", A),
        Entity("", "T", "", B),
    )
    relations = data.relations + (Relation("Foo", "made up", "Bar", A),)
    snap = build(replace(data, entities=entities, relations=relations))
    assert {issue.reason for issue in snap.issues} == {
        "invalid_source",
        "unknown_type",
        "invalid_entity",
        "unknown_relation",
    }
    assert snap.stats["quarantined"] == 4


def test_curated_data_is_not_silently_expanded():
    snap = build(nlp.dataset())
    assert len(snap.nodes) == 246 and len(snap.edges) == 372
    assert snap.stats["input_relations"] == 374
    assert snap.stats["linked_via_alias"] == 1
    assert snap.stats["isolated"] == 16
    assert [(i.reason, i.detail) for i in snap.issues] == [
        ("missing_endpoint", "CBOW"),
        ("missing_endpoint", "Skip-gram"),
    ]
    idx = Index(snap)
    assert idx.lookup("bert")[0].method == "name"
    hit = idx.lookup("指令微调")[0]
    assert hit.method == "alias" and hit.node.name == "Instruction Tuning"
    assert any(edge.right == hit.node.id for edge in snap.edges)
    assert idx.lookup("什么是注意力机制")[0].method == "ngram"
    assert not idx.references("什么是注意力机制", "CONTAINS")
    assert not idx.lookup(" ")


def test_labor_evidence_has_stable_article_locators():
    snap = build(labor_rights.dataset())
    assert not snap.issues and not snap.stats["isolated"]
    nodes = {n.id: n for n in snap.nodes}
    assert sum(n.kind == "Law" for n in snap.nodes) == 29
    articles = {n.id for n in snap.nodes if n.kind == "Article"}
    assert len(articles) == 1457
    linked = set()
    for edge in snap.edges:
        left, right = nodes[edge.left], nodes[edge.right]
        if edge.predicate == "REFERENCES":
            assert left.kind == "Issue" and right.kind in {"Article", "Annex"}
            assert edge.sources == right.sources
        else:
            assert edge.sources == left.sources
        if edge.predicate == "PART_OF" and left.kind == "Article":
            assert right.kind == "Law" and left.id not in linked
            linked.add(left.id)
            assert left.name == right.name + dict(left.properties)["label"]
            assert edge.sources[0].locator.startswith(right.sources[0].locator)
            assert edge.sources[0].document == right.sources[0].document
    assert linked == articles


def test_two_hop_graph_is_projected_from_edges_not_display_labels():
    data = labor_rights.dataset()
    snapshot = build(data)
    index = Index(snapshot)
    evidence, graph = index.trace("已签未取得文本", "REFERENCES", ("PART_OF",))
    assert {n.name for n in evidence} == {"劳动合同法第十六条", "劳动合同法第八十一条"}
    assert len(graph.nodes) == 4 and len(graph.links) == 4
    assert set(graph.links) <= set(snapshot.edges)
    assert set(graph.nodes) <= set(snapshot.nodes)
    assert all(
        e.predicate == "REFERENCES"
        for e in index.trace("已签未取得文本", "REFERENCES")[1].links
    )
    assert not index.trace("签了没拿到合同", "REFERENCES")[1].nodes

    # Removing the context hop cannot create new evidence or simulated graph links.
    direct = tuple(r for r in data.relations if r.predicate == "REFERENCES")
    other = Index(build(replace(data, relations=direct)))
    results, smaller = other.trace("已签未取得文本", "REFERENCES", ("PART_OF",))
    assert {n.id for n in results} == {n.id for n in evidence}
    assert len(smaller.links) == 2 and len(smaller.nodes) == 3
