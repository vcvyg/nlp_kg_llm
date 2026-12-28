"""Classification first. An event, a rule, and a cited passage have different subjects."""

import json
from pathlib import Path

import pytest

from graphmind.dialogue import Conversation
from graphmind.domains import LOADERS, POLICIES, RULE_POLICIES, TAXONOMIES, labor_demo
from graphmind.knowledge import build
from graphmind.query import Index
from graphmind.taxonomy import DIMENSIONS, Taxonomy, expand

DOMAIN = labor_demo.DOMAIN
CATALOG = TAXONOMIES[DOMAIN]


@pytest.fixture(scope="module")
def index():
    return Index(build(LOADERS[DOMAIN]()))


def test_register_before_binding():
    tree = CATALOG.tree()
    assert tuple(tree) == DIMENSIONS
    assert set(tree["Who"]) == {"事件主体", "事件受体", "涉及方", "主体提及"}
    assert {"事件", "行为", "具体条款"} <= tree["What"].keys()
    assert {"空间位置", "法条位置", "文本位置", "办理地域"} <= tree["Where"].keys()
    sample = Taxonomy([("Who", "参与者", "设备")])
    with pytest.raises(ValueError):
        sample.bind(("Who", "参与者", "未注册"), "event", "E", "X")
    with pytest.raises(ValueError):
        expand([], "What", kind="条文")
    result = sample.bind(("Who", "参与者", "设备"), "event", "E", "路由器")
    assert expand([result], "Who", "参与者", "设备") == (result,)
    assert (
        json.loads(
            (Path(__file__).parents[1] / "data/labor_rights/taxonomy.json").read_text(
                encoding="utf8"
            )
        )
        == tree
    )


def test_action_relative_roles_and_term_location(index):
    s = Conversation(index, POLICIES[DOMAIN]())
    steps = [q for _, q in labor_demo.SCENARIOS[0][2]]
    g = s.step(steps[0]).relations
    (acting,) = g.expand("Who", "事件主体", "执行人", action="工作行为")
    (receiving,) = g.expand("Who", "事件受体", action="安排工作")
    assert acting.target == receiving.target == "actor:我"
    assert (
        g.expand("Who", "事件主体", "安排方", action="安排工作")[0].target
        == "actor:公司"
    )
    assert not g.expand("Where", "法条位置")
    s.step(steps[1])
    turn = s.step(steps[2])
    g = turn.relations
    assert g.expand("Where", "空间位置")[0].value == "长沙"
    (selected,) = g.expand("Where", "法条位置", "项")
    (quote,) = g.expand("What", "具体条款", "引用原句")
    assert quote.subject == selected.subject == turn.support_ids[0]
    assert (
        quote.locator == selected.locator == "《中华人民共和国劳动法》第四十四条第二项"
    )
    assert selected.branch == quote.branch and selected.branch
    assert [b.value for b in g.expand("How", "计算标准", "工资比例")] == ["百分之二百"]
    assert all(v.scope == "article" for v in g.expand("Who", "事件主体", "支付义务人"))
    assert g.facts() == {"day_type": "rest_day", "compensatory": False}
    g = s.step(steps[3]).relations
    assert g.expand("Where", "法条位置", "项")[0].value == "第三项"
    assert not g.expand("How", branch=selected.branch)
    assert [b.value for b in g.expand("How", "计算标准", "工资比例")] == ["百分之三百"]
    g = s.step(steps[4]).relations
    assert all(b.scope == "event" for b in g.bindings)
    assert not g.expand("Where", "法条位置")


def test_reported_roles_do_not_create_law_bindings(index):
    s = Conversation(index, POLICIES[DOMAIN]())
    g = s.step(labor_demo.SCENARIOS[-1][2][0][1]).relations
    assert {(b.category, b.kind, b.value) for b in g.expand("Who")} == {
        ("事件主体", "通知方", "老板"),
        ("事件受体", "接收方", "我"),
        ("涉及方", "转达方", "人事"),
        ("涉及方", "抄送对象", "工会"),
    }
    assert not g.expand("What", "具体条款")
    assert g.expand("How", "实施方式", "通知渠道")[0].value == "用微信"
    assert g.expand("Why", "陈述原因")[0].value == "项目结束"
    assert not g.expand("Why", "匹配条件")
    assert not g.facts()


def test_corpus_locations_and_citation_isolation(index):
    rows = list(CATALOG.corpus(index))
    addresses = [v.locator for v in rows if v.kind == "分项正文"]
    assert len(addresses) == len(set(addresses)) > 2000
    assert "《中华人民共和国劳动法》第四十四条第三项" in addresses
    assert all(
        b.subject in index.nodes and (not b.target or b.target in index.nodes)
        for b in rows
    )
    assert not expand(rows, "Who", "事件主体", "支付义务人")
    for policy in RULE_POLICIES[DOMAIN]:
        g = Conversation(index, policy()).reviewed_rules()
        for row in g.bindings:
            assert row.branch
            assert row.scope != "event"
            if row.scope == "article":
                assert row.locator and g.match(
                    left=row.branch, predicate="supported_by", right=row.subject
                )
