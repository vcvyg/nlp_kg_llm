"""Check source offsets and the difference between a measure and an address."""

import csv
import json
import re
from pathlib import Path

import pytest

from graphmind.domains.labor_measures import CATEGORIES, find


@pytest.fixture(scope="module")
def corpus():
    path = Path(__file__).parents[1] / "data/labor_rights/graph/nodes.csv"
    rows = {}
    with path.open(encoding="utf8", newline="") as f:
        for node in csv.DictReader(f):
            if node["kind"] not in ("Article", "Annex"):
                continue
            props = json.loads(node["properties"])
            key = f"{props['document_id']}:{props['number']}"
            rows[key] = re.split(r"[。；;\s]+", node["description"])
    return rows


def mentions(text):
    return {(kind, text[a:b]) for _, _, kind, a, b in find(text)}


@pytest.mark.parametrize(
    "key,expected",
    [
        (
            "arb:48",
            {
                ("法定起点", "自收到仲裁裁决书之日起"),
                ("期限限制", "十五日内"),
                ("申请路径", "提起诉讼"),
            },
        ),
        ("arb:21", {("受理范围", "劳动合同履行地"), ("受理范围", "用人单位所在地")}),
        ("labor:36", {("工时限制", "每日工作时间不超过八小时"), ("周期", "每周")}),
        (
            "labor:44",
            {("比例下限", "不低于工资的百分之三百"), ("工作日类别", "法定休假日")},
        ),
        ("housing:39", {("金额界限", "5万元以上"), ("金额界限", "30万元以下")}),
        ("housing:28", {("审批备案", "经住房公积金管理委员会批准")}),
        ("child:2", {("年龄界限", "不满16周岁")}),
        ("holidays:3", {("月日", "6月1日"), ("年龄界限", "不满14周岁")}),
        ("injury:15", {("事件发生地", "工作岗位"), ("期限限制", "48小时之内")}),
        ("injury:37", {("伤残等级", "七级伤残"), ("工资月数", "13个月的本人工资")}),
        ("maternity:annex", {("负重标准", "超过20公斤"), ("次数", "6次以上")}),
        ("implementation:5", {("通知渠道", "书面通知"), ("订立形式", "书面劳动合同")}),
    ],
)
def test_literal_siblings_in_one_clause(corpus, key, expected):
    assert any(expected <= mentions(s) for s in corpus[key])


def test_categories_have_attested_spans(corpus):
    seen = set()
    for clauses in corpus.values():
        for text in clauses:
            spans = list(find(text))
            assert len(spans) == len(set(spans))
            for dim, cat, kind, a, b in spans:
                assert 0 <= a < b <= len(text)
                seen.add((dim, cat, kind))
    assert seen == set(CATEGORIES)


def test_no_durations_inside_dates_or_salary_bases():
    assert mentions("本法自2008年1月1日起施行") == {
        ("条文日期", "2008年1月1日"),
        ("施行时间", "自2008年1月1日起施行"),
    }
    assert mentions("原规定同时废止") == {("废止时间", "同时废止")}
    assert mentions("10月1日至3日") == {("月日", "10月1日至3日")}
    assert ("持续时长", "27个月") not in mentions("一级伤残为27个月的本人工资")
    assert ("持续时长", "十二个月") in mentions("解除劳动合同前十二个月的平均工资")


def test_negative_and_ambiguous_words():
    assert not list(find("（三）依照本法第四十七条第一款第三项的规定"))
    assert not list(find("第三人未在指定期限内履行无固定期限劳动合同"))
    assert not list(find("已经依法取得批准的单位通报和授权批准发布工作"))
    assert not list(find("自劳动关系建立，收到通知之日起"))
    assert ("次数", "一次") not in mentions("领取一次性伤残补助金")
    assert ("费率", "5‰") in mentions("按日加收5‰的滞纳金")
    assert ("百分比", "1.5%") in mentions("比例不得低于职工总数的1.5%")
    assert ("倍率", "二倍以上") in mentions("按应付金额二倍以上三倍以下支付")
