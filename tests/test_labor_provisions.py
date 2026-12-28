"""Provisions are classified from pinned source segments, not the user's story."""

from dataclasses import replace

import pytest

from graphmind.dialogue import Conversation
from graphmind.domains import LOADERS, RULE_POLICIES
from graphmind.domains.labor_provisions import CATEGORIES, extract
from graphmind.knowledge import build
from graphmind.query import Index


@pytest.fixture(scope="module")
def index():
    return Index(build(LOADERS["labor_rights"]()))


def test_rule_coverage_and_literal_provenance(index):
    documents = set()
    kinds = set()
    articles = set()
    for policy in RULE_POLICIES["labor_rights"]:
        rules = Conversation(index, policy()).reviewed_rules()
        for link in rules.match(predicate="supported_by"):
            node = index.nodes[link.right]
            articles.add(node.id)
            documents.add(dict(node.properties)["document_id"])
            rows = extract(node, link.quote)
            assert rows and len(rows) == len(set(rows))
            for *kind, value in rows:
                assert value and value in node.description
                kinds.add(tuple(kind))
    assert len(articles) == 8 and len(documents) == 5
    assert kinds == set(CATEGORIES)


@pytest.mark.parametrize(
    "name,left,right,category",
    [
        ("劳动法第四十四条", "百分之二百", "百分之三百", "工资比例"),
        ("职工带薪年休假条例第三条", "年休假10天", "年休假5天", "年休假天数"),
        ("工伤保险条例第十七条", "30日内", "1年内", "申请时限"),
    ],
)
def test_branch_scope(index, name, left, right, category):
    n = index.lookup(name)[0].node
    assert not extract(n)
    for selected, other in [(left, right), (right, left)]:
        rows = extract(n, selected)
        assert len([v for _, _, k, v in rows if k == category]) == 1
        assert all(other not in v for _, _, _, v in rows)


def test_overtime_actors_are_from_shared_lead_only(index):
    n = index.lookup("劳动法第四十四条")[0].node
    rows = extract(n, "（二）")
    assert ("Who", "事件主体", "支付义务人", "用人单位") in rows
    assert ("Who", "事件受体", "报酬享有人", "劳动者") in rows
    assert ("How", "计算标准", "工资比例", "百分之二百") in rows
    assert not extract(n, "工资报酬")
    assert not extract(n, "任意无关内容")
    assert not extract(replace(n, description=n.description + "勘误"), "（二）")
    assert not extract(
        replace(n, sources=(replace(n.sources[0], version="new"),)), "（二）"
    )
    assert not extract(index.lookup("劳动法第四十三条")[0].node)
