"""Scope, polarity and exact evidence offsets for normative candidates."""

import re

import pytest

from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_norms import CATEGORIES, find


def spans(text):
    return {(kind, text[start:end]) for _, _, kind, start, end in find(text)}


def test_definition_is_not_a_command():
    text = "本条例所称工资，是指农民工为用人单位提供劳动后应当获得的劳动报酬"
    assert spans(text) == {
        ("定义术语", "工资"),
        ("法定释义", "农民工为用人单位提供劳动后应当获得的劳动报酬"),
    }
    assert spans("保障农民工工资支付，适用本条例") == {
        ("适用范围", "保障农民工工资支付，适用本条例")
    }


def test_purpose_and_normative_source_are_distinct():
    assert spans(
        "为了促进就业，维护劳动者权益，根据《中华人民共和国劳动法》，制定本条例"
    ) == {
        ("制定目的", "为了促进就业，维护劳动者权益"),
        ("规范依据", "根据《中华人民共和国劳动法》"),
    }
    text = "（二）根据本条例第十八条的规定，拟订住房公积金的具体缴存比例"
    assert spans(text) == {("规范依据", "根据本条例第十八条的规定")}
    assert spans(
        "依照前款第六、七、八项规定提取职工住房公积金的，可以同时注销职工住房公积金账户"
    ) == {
        ("规范依据", "依照前款第六、七、八项规定"),
        ("前置条件", "依照前款第六、七、八项规定提取职工住房公积金的"),
        ("许可行为", "可以同时注销职工住房公积金账户"),
    }


def test_condition_claim_and_exception_do_not_collapse():
    text = "劳动者以用人单位未订立书面劳动合同为由，请求用人单位支付二倍工资的，人民法院依法予以支持，但用人单位举证证明存在下列情形之一的除外："
    assert spans(text) == {
        ("致因事由", "以用人单位未订立书面劳动合同为由"),
        ("前置条件", "请求用人单位支付二倍工资的"),
        ("肯定处理", "予以支持"),
        ("排除事由", "但用人单位举证证明存在下列情形之一的除外"),
    }
    assert spans("（四）用人单位解散的，但因合并或者分立需要解散的除外") == {
        ("前置条件", "用人单位解散的"),
        ("致因事由", "因合并或者分立需要解散"),
        ("排除事由", "但因合并或者分立需要解散的除外"),
    }


def test_rights_prohibitions_and_consequences_remain_local():
    assert spans(
        "职工、单位有权查询本人、本单位住房公积金的缴存、提取情况，住房公积金管理中心、受委托银行不得拒绝"
    ) == {
        ("法定权利", "有权查询本人、本单位住房公积金的缴存、提取情况"),
        ("禁止行为", "不得拒绝"),
    }
    assert spans("用人单位应当承担连带赔偿责任") == {
        ("法定义务", "应当承担连带赔偿责任"),
        ("民事责任", "承担连带赔偿责任"),
    }
    assert spans("责令限期改正，处5万元以上30万元以下的罚款") == {
        ("责令整改", "责令限期改正"),
        ("行政处罚", "处5万元以上30万元以下的罚款"),
    }
    assert spans("构成犯罪的，依法追究刑事责任") == {
        ("前置条件", "构成犯罪的"),
        ("刑事责任", "追究刑事责任"),
    }
    assert spans("一般每日不得超过一小时") == {("禁止行为", "不得超过一小时")}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("人民法院不予支持", {("否定处理", "不予支持")}),
        (
            "用人单位不得要求劳动者承担赔偿责任",
            {("禁止行为", "不得要求劳动者承担赔偿责任")},
        ),
        ("职工不再享有该项待遇", set()),
        ("无需向劳动者支付经济补偿", {("义务豁免", "无需向劳动者支付经济补偿")}),
        ("劳动者不应当承担赔偿责任", {("禁止行为", "不应当承担赔偿责任")}),
        ("用人单位不得认定为工伤", {("禁止行为", "不得认定为工伤")}),
        (
            "不得以性别为由拒绝录用妇女",
            {("禁止行为", "不得以性别为由拒绝录用妇女"), ("致因事由", "以性别为由")},
        ),
        ("有职业病危害因素", set()),
        ("根据实际情况", set()),
        ("按照合法、公平原则", set()),
        ("《禁止使用童工规定》同时废止", {("生效废止", "同时废止")}),
        (
            "被追加的当事人应当承担责任的",
            {("前置条件", "被追加的当事人应当承担责任的")},
        ),
    ],
)
def test_negative_or_quoted_mentions_do_not_create_affirmative_assertions(
    text, expected
):
    assert spans(text) == expected


def test_registered_kinds_have_literal_evidence_in_pinned_texts():
    used = set()
    for article in dataset().entities:
        if article.kind != "Article":
            continue
        for sentence in re.split(r"[。；;\s]+", article.description):
            matches = list(find(sentence))
            assert len(matches) == len(set(matches))
            for dim, category, kind, start, end in matches:
                used.add((dim, category, kind))
                assert 0 <= start < end <= len(sentence)
                assert sentence[start:end] not in {
                    "应当",
                    "不得",
                    "必须",
                    "有权",
                    "可以",
                    "禁止",
                    "享有",
                }
    assert used == set(CATEGORIES)
