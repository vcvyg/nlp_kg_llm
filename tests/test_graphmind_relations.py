"""Public rules and request-local 5W1H relationships share only reviewed joins."""

from dataclasses import asdict

import pytest

from graphmind.dialogue import Conversation
from graphmind.domains import LOADERS, POLICIES, RULE_POLICIES, labor_demo
from graphmind.knowledge import build
from graphmind.query import Index
from graphmind.relations import Relations


@pytest.fixture(scope="module")
def index():
    return Index(build(LOADERS[labor_demo.DOMAIN]()))


def conversation(index):
    return Conversation(index, POLICIES[labor_demo.DOMAIN]())


def test_roles_conditions_and_verified_quote_across_turns(index):
    session = conversation(index)
    steps = [q for _, q in labor_demo.SCENARIOS[0][2]]
    first = session.step(steps[0]).relations
    assert first.match(right="t1e1", role="安排方")[0].left == "actor:公司"
    assert first.match(right="t1e1", role="员工")[0].left == "actor:我"
    assert {n.name for n in first.nodes if n.kind in ("Time", "Duration", "Place")} == {
        "周六",
        "三小时",
        "长沙",
    }
    assert not first.facts() and not first.match(predicate="requires")
    session.step(steps[1])
    third = session.step(steps[2])
    graph = third.relations
    assert graph.facts() == {"day_type": "rest_day", "compensatory": False}
    assert len(graph.match(predicate="qualifies", right="t1e1")) == 2
    assert {a.right for a in graph.match(predicate="requires")} == {
        a.right for a in graph.match(predicate="establishes")
    }
    (ref,) = graph.match(predicate="supported_by")
    assert ref.right == third.support_ids[0] and ref.quote.startswith("（二）")
    for arc in graph.links:
        if arc.source:
            assert (
                arc.source.text
                == steps[arc.turn - 1][arc.source.start : arc.source.end]
            )
    corrected = session.step(steps[3]).relations
    assert corrected.facts() == {"day_type": "holiday"}
    assert not any(n.id in ("t2e1", "t3e1") for n in corrected.nodes)
    (new,) = corrected.match(predicate="supported_by")
    assert (
        new.left != ref.left
        and new.right == ref.right
        and new.quote.startswith("（三）")
    )
    pending = session.step(steps[4]).relations
    assert not pending.match(predicate="supported_by")
    assert not pending.match(predicate="requires")
    assert not any(n.field == "compensatory" for n in pending.nodes)
    assert graph.match(predicate="supported_by") == (ref,)


def test_reports_remain_attributed(index):
    turn = conversation(index).step(
        "老板昨天在长沙通过微信通知我，因为项目结束，下个月不用来了。这算辞退吗？"
    )
    graph = turn.relations
    event = next(n for n in graph.nodes if n.kind == "Event")
    assert event.mode == "reported" and event.name == "到岗通知"
    names = {n.id: n.name for n in graph.nodes}
    assert {l.predicate: names[l.right] for l in graph.match(left=event.id)} == {
        "occurred_at": "昨天",
        "effective_at": "下个月",
        "located_at": "长沙",
        "stated_reason": "项目结束",
        "via": "通过微信",
        "content": "因为项目结束，下个月不用来了",
    }
    assert not graph.match(predicate="causes")
    assert not graph.facts() and not graph.match(predicate="supported_by")


def test_one_identity_two_roles_and_explicit_links(index):
    session = conversation(index)
    graph = session.step(
        "昨天我和公司在武汉通过电子签名签了劳动合同，然后单位通过微信给了我一份。"
    ).relations
    assert {e.role for e in graph.match(left="actor:公司")} == {"签约方", "交付方"}
    assert {e.role for e in graph.match(left="actor:我")} == {"签约方", "接收方"}
    assert graph.match(left="t1e1", predicate="before", right="t1e2")
    assert not graph.match(predicate="causes")
    changed = session.step("其实我没拿到合同").relations
    assert changed.facts() == {"signed": True, "received": False}
    assert (
        changed.match(left="t2e1", predicate="establishes")[0].source.text
        == "其实我没拿到合同"
    )
    assert not changed.match(predicate="before")
    assert not any(e.right == "t1e2" or e.left == "t1e2" for e in changed.links)
    cause = conversation(index).step("因为我加班了三小时，所以我离职了").relations
    assert cause.match(left="t1e1", predicate="causes", right="t1e2")


def test_unknown_conflict_switch_and_no_private_graph_writes(index):
    version = index.snapshot.version
    session = conversation(index)
    session.step("我手上没有劳动合同")
    unknown = session.step("不确定").relations
    assert not unknown.facts()
    assert any(n.polarity == "unknown" for n in unknown.nodes)
    before = session.step("我没签合同").relations
    conflict = session.step("我拿到了").relations
    assert before.facts() == conflict.facts() == {"signed": False}
    assert not conflict.match(predicate="supported_by")
    assert not session.step("加班费怎么算？").relations.nodes
    assert index.snapshot.version == version


def test_public_templates_join_live_branches_without_customer_data(index):
    rules = Relations.combine(
        Conversation(index, f()).reviewed_rules()
        for f in RULE_POLICIES[labor_demo.DOMAIN]
    )
    assert not rules.facts()
    assert all(not link.source and not link.turn for link in rules.links)
    ids = {n.id for n in rules.nodes}
    assert len(ids) == len(rules.nodes)
    assert all(e.left in ids and e.right in ids for e in rules.links)
    assert len(rules.match(predicate="about")) == 19
    for e in rules.match(predicate="supported_by"):
        assert e.right in index.nodes and e.quote in index.nodes[e.right].description
    for _, _, steps in labor_demo.SCENARIOS:
        session = conversation(index)
        for _, text in steps:
            turn = session.step(text)
            if turn.status == "references":
                assert turn.relations.match(predicate="requires")
                assert all(
                    e in rules.links for e in turn.relations.links if not e.source
                )
                assert {
                    e.right for e in turn.relations.match(predicate="supported_by")
                } == set(turn.support_ids)
                assert all("quote" in asdict(e) for e in turn.relations.links)
