"""Synthetic overtime scenarios exercise the real snapshot, including missing evidence."""

from dataclasses import replace

import pytest

from graphmind.dialogue import Conversation
from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_overtime import OvertimePolicy
from graphmind.events import When
from graphmind.knowledge import build
from graphmind.query import Index


@pytest.fixture(scope="module")
def index():
    return Index(build(dataset()))


@pytest.fixture
def chat(index):
    return Conversation(index, OvertimePolicy())


def test_overtime_correction_retires_dependent_evidence_and_reopens_question(chat):
    initial = "公司让我周六在长沙加班了三小时，加班费怎么算？"
    assert OvertimePolicy.matches(initial)
    first = chat.step(initial)
    assert first.status == "clarify" and chat.pending == "day_type"
    assert not first.facts and not first.evidence
    (activity,) = first.situation.events
    assert activity.what == "加班" and activity.where == "长沙"
    assert activity.when == When(occurred="周六", duration="三小时")
    assert [(p.role, p.mention) for p in activity.who] == [
        ("安排方", "公司"),
        ("员工", "我"),
    ]
    assert activity.source.text == initial[activity.source.start : activity.source.end]
    second = chat.step("是休息日")
    assert second.status == "clarify" and chat.pending == "compensatory"
    assert "暂时没补休" in second.message and not second.evidence
    third = chat.step("公司明确说不能补休")
    assert third.facts == {"day_type": "rest_day", "compensatory": False}
    assert "200%" in third.message
    fourth = chat.step("不对，是法定节假日")
    assert fourth.facts == {"day_type": "holiday"}
    assert "300%" in fourth.message and "200%" not in fourth.message
    assert set(fourth.situation.superseded) == set(third.situation.events[1:])
    assert fourth.situation.events[-1].replaces == second.situation.events[-1].id
    assert fourth.situation.events[0] == activity
    assert chat.step("还是说错了，是休息日").status == "clarify"
    assert chat.pending == "compensatory"
    last = chat.step("公司已安排补休")
    assert last.facts["compensatory"] is True and "200%" not in last.message
    assert last.status == "references"


@pytest.mark.parametrize(
    ("text", "rate"),
    [
        ("工作日延长工作时间，加班费怎么算？", "150%"),
        ("法定节假日加班了，可以补休吗？", "300%"),
        ("公司让我在休息日加班，单位不能安排补休。", "200%"),
        ("休息日加班，公司明确说无法安排补休", "200%"),
    ],
)
def test_rate_only_from_the_verified_article(chat, text, rate):
    result = chat.step(text)
    assert result.status == "references" and rate in result.message
    assert "标准工时制" in result.message and "单位安排" in result.message
    assert result.hypotheses == ("加班工资",)
    assert len(result.evidence) == 3 and len(result.evidence_graph.links) == 6
    assert {n.name for n in result.evidence if n.id in result.support_ids} == {
        "劳动法第四十四条"
    }
    assert not any(
        k in result.message for k in ("检索", "可查阅", "加班工资议题", "第四十四条")
    )


def test_overtime_extracts_only_sourced_details(chat):
    text = "昨天我在武汉因项目上线通过微信被老板要求加班两小时，加班费怎么算？"
    (event,) = chat.step(text).situation.events
    assert event.where == "武汉" and event.why == "项目上线" and event.how == "通过微信"
    assert event.when == When(occurred="昨天", duration="两小时")
    for p in event.who:
        assert p.mention in event.source.text
    simple = chat.step("工作日延时")
    assert simple.situation.events[-1].where is None


@pytest.mark.parametrize(
    "text",
    [
        "我休息日加班了，公司还没安排补休",
        "休息日加班，没补休",
        "休息日加班，单位说可以安排补休",
        "休息日加班，公司能不能安排补休？",
        "休息日加班，我自己没法补休",
    ],
)
def test_no_automatic_double_pay_when_leave_is_unresolved(chat, text):
    first = chat.step(text)
    assert first.status == "clarify" and chat.pending == "compensatory"
    assert first.facts == {"day_type": "rest_day"} and not first.evidence
    unknown = chat.step("不知道")
    assert unknown.status == "uncertain" and not unknown.support_ids
    assert "200%" not in unknown.message and unknown.facts["compensatory"] is None
    assert "200%" in chat.step("老板说不能安排补休").message


@pytest.mark.parametrize(
    "text",
    [
        "如果我在法定节假日加班，几倍工资？",
        "我没在工作日加班",
        "我休息日没有加班",
        "我朋友在法定节假日加班",
        "我是不定时工作制，法定节假日加班怎么算？",
        "我综合计算工时制工作日加班了",
        "我自愿在工作日加班",
    ],
)
def test_unknown_scope_does_not_assert_overtime(chat, text):
    result = chat.step(text)
    assert result.status == "out_of_scope"
    assert not result.evidence and not result.situation.events


def test_conflicts_do_not_replace_prior_facts(chat):
    first = chat.step("法定休假日加班费怎么算")
    for text in ("是休息日，也是工作日", "公司已安排补休，又说不能补休"):
        conflict = chat.step(text)
        assert conflict.status == "conflict" and not conflict.support_ids
        assert conflict.facts == first.facts
        assert conflict.situation == first.situation
    correction = chat.step("不对，是休息日，公司不能安排补休")
    assert "200%" in correction.message


def test_weekend_is_not_a_rest_day_and_unknown_can_be_revised(chat):
    assert chat.step("周末加班费怎么算").status == "clarify"
    uncertain = chat.step("不清楚")
    assert uncertain.status == "uncertain" and uncertain.facts == {"day_type": None}
    assert "150%" in chat.step("那天是工作日").message
    assert not OvertimePolicy.matches(
        "上个月我在武汉入职，后来我加班了三小时。我没签劳动合同。"
    )
    assert not OvertimePolicy.matches("我入职了，然后我加班了")


def test_answer_guard_checks_document_version_body_and_source(index):
    refs = index.references("加班工资", "REFERENCES")
    primary = next(n for n in refs if n.name == "劳动法第四十四条")
    context = tuple(n for n in refs if n is not primary)
    (src,) = primary.sources
    for invalid in (
        replace(primary, properties=(("document_id", "contract"),)),
        replace(primary, description=primary.description + "。"),
        replace(primary, sources=(replace(src, version="2001-01-01"),)),
        replace(primary, sources=(replace(src, document="https://example.com"),)),
        replace(primary, sources=(replace(src, locator="其他条文"),)),
    ):
        assert (
            OvertimePolicy.reply(
                "加班工资", (*context, invalid), {"day_type": "holiday"}
            )
            is None
        )
    reduced = replace(
        index.snapshot,
        edges=tuple(e for e in index.snapshot.edges if e.right != primary.id),
    )
    turn = Conversation(Index(reduced), OvertimePolicy()).step("法定节假日加班费怎么算")
    assert turn.status == "missing_evidence" and "300%" not in turn.message
    assert not turn.support_ids and not turn.evidence_graph.links


def test_break_date_is_not_the_overtime_date(chat):
    unknown = chat.step("公司让我在周六加班，安排工作日补休")
    assert chat.pending == "day_type" and not unknown.evidence
    holiday = chat.step("那天是法定节假日")
    assert "300%" in holiday.message
    revised = chat.step("不对，不是法定节假日")
    assert revised.facts["day_type"] is None and not revised.evidence


def test_cancelled_break_does_not_establish_the_rate(chat):
    first = chat.step("休息日加班，本来安排了补休但又取消了")
    assert first.status == "clarify" and not first.support_ids
    assert "200%" in chat.step("公司不能给我安排补休").message
