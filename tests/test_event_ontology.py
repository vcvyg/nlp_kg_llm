"""A second domain, adversarial frames, scoped joins and a reproducible graph."""

import csv
import gzip
import json
from dataclasses import replace
from pathlib import Path

import pytest

from graphmind.domains import ENRICHERS, LOADERS, ONTOLOGIES, TAXONOMIES
from graphmind.enrichment import Fragment, enrich
from graphmind.event_graph import export, graph
from graphmind.knowledge import Node, Source, build, encode
from graphmind.ontology import Ontology, Predicate, draft, model, ref, select

ROOT = Path(__file__).resolve().parents[1] / "data/labor_rights/events"
D = "labor_rights"


@pytest.fixture(scope="module")
def corpus():
    g = build(LOADERS[D]())
    rows = tuple(enrich(g, ENRICHERS[D], TAXONOMIES[D]))
    return g, rows, model(rows, ONTOLOGIES[D])


def test_grounding_and_graph(corpus, tmp_path):
    g, rows, events = corpus
    data = graph(g, rows, ONTOLOGIES[D])
    assert data["stats"]["documents"] == 29
    assert data["stats"]["sources"] == 1458
    assert len({e.id for e in events}) == len(events)
    assert json.loads(
        gzip.decompress((ROOT / "graph.json.gz").read_bytes())
    ) == json.loads(encode(data))
    folder = export(data, g, tmp_path)
    for name in ("schema.json", "stats.json"):
        assert (ROOT / name).read_bytes() == (folder / name).read_bytes()
    texts = {n.id: n.description for n in g.nodes}
    assert len({e.source for e in events}) == data["stats"]["modeled"]
    for e in events:
        assert e.scope == "candidate"
        assert texts[e.source].startswith(e.action, e.action_start)
        for edge in e.relations:
            assert edge.value == texts[e.source][edge.start : edge.end]
            assert data["concepts"][edge.entity]["type"] == edge.entity_type
    with (folder / "relations.csv").open(encoding="utf-8-sig") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == data["stats"]["relations"]
    assert {(r["event"], r["mode"], r["action"]) for r in table} == {
        (e.id, e.mode, e.action) for e in events
    }
    with pytest.raises(ValueError):
        graph(g, rows, replace(ONTOLOGIES[D], domain="other"))


def test_roles_do_not_split_identity_or_join_different_events(corpus):
    _, _, events = corpus
    actors = {
        r.entity
        for e in events
        for r in e.relations
        if r.path[0] == "Who" and r.value == "用人单位"
    }
    assert len(actors) == 1
    roles = {r.predicate for e in events for r in e.relations if r.entity in actors}
    assert {"支付义务人", "缴费义务人", "禁止行为约束人"} <= roles
    fees = [e for e in events if e.locator == "《中华人民共和国社会保险法》第三十三条"]
    assert len(list(select(fees, action="缴纳"))) == 2
    assert not list(select(fees, predicates=["缴费义务人"], target="职工"))
    assert not list(select(fees, mode="否定", predicates=["缴费义务人"]))
    assert not list(select(fees, predicates=["缴费义务人", "否定主体"]))
    (application,) = select(
        events, predicates=["申请人"], target="近亲属", action="提出工伤认定申请"
    )
    assert {
        e.value
        for e in application.relations
        if e.predicate == "申请人" and e.alternative
    } == {"工伤职工", "近亲属", "工会组织"}
    assert {e.value for e in application.relations if e.predicate == "办理期限"} == {
        "1年内"
    }
    assert not any(e.predicate == "延期结果" for e in application.relations)


def test_negative_queries_use_bound_event_not_an_isolated_verb(corpus):
    _, _, events = corpus
    (event,) = select(
        [e for e in events if e.locator == "《中华人民共和国劳动合同法》第二十一条"],
        action="解除",
    )
    assert event.mode == "禁止" and event.cue.text == "不得"
    assert {e.predicate for e in event.relations} >= {
        "例外条件",
        "涉及条款",
        "适用期间",
        "禁止行为约束人",
    }
    assert not list(select([event], mode="许可"))
    assert not list(select([event], path=("Who",), target="劳动合同"))


def test_schema_prevents_context_and_role_errors(corpus):
    _, rows, _ = corpus
    row = next(
        r for r in rows if r.text.startswith("劳动合同被确认无效，劳动者已付出劳动的")
    )
    action = ref(row, "支付")
    employer = ref(row, "用人单位")
    duty = ref(row, "应当")

    def run(item):
        return model((row,), replace(ONTOLOGIES[D], find=lambda _: [item]))

    item = draft(row, "义务", action, [("支付义务人", employer)], cue=duty)
    assert run(item)[0].relations[0].entity_type == ("Who", "组织机构", "用工组织")
    for invalid in (
        replace(item, mode="禁止"),
        replace(item, action=ref(row, "确认")),
        replace(item, args=(("未登记谓词", employer),)),
        replace(item, args=(("裁判主体", employer),)),
        replace(item, args=(("支付义务人", action),)),
        replace(item, cue=replace(duty, source="elsewhere")),
        replace(item, alternatives=("支付义务人",)),
    ):
        with pytest.raises(ValueError):
            run(invalid)
    with pytest.raises(ValueError):
        ref(row, "许可")


def test_independent_sensor_domain():
    node = Node(
        "t",
        "sensor",
        "Instruction",
        "probe emits light",
        (),
        (),
        (Source("manual", "1", "p1"),),
    )
    row = Fragment(node, "manual", False, 0, len(node.description), "p1", None, (), ())
    event = ("What", "Event", "Signal")
    action = ("What", "Action", "Emit")
    actor = ("Who", "Equipment", "Sensor")
    pred = Predicate(("Who", "Origin", "Emitter"), (actor,), ("reported",), ("emits",))
    ontology = Ontology(
        "sensors",
        ("reported",),
        (event, action, actor),
        {"Emitter": pred},
        lambda parts: [
            draft(
                parts[0],
                "reported",
                ref(row, "emits"),
                [("Emitter", ref(row, "probe"))],
            )
        ],
        lambda p, v: actor,
        lambda a: action,
        lambda a: event,
    )
    (result,) = model((row,), ontology)
    assert result.action == "emits" and result.relations[0].entity_type == actor
    with pytest.raises(ValueError):
        replace(ontology, entities=(action, event))
