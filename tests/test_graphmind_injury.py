"""Synthetic filing questions over the two real, separately versioned provisions."""

from dataclasses import replace

import pytest

from graphmind.dialogue import Conversation
from graphmind.domains.labor_corpus import dataset
from graphmind.domains.labor_injury import InjuryPolicy
from graphmind.knowledge import build
from graphmind.query import Index

START = "申请工伤认定有时间限制吗？"


@pytest.fixture(scope="module")
def index():
    return Index(build(dataset()))


@pytest.fixture
def chat(index):
    return Conversation(index, InjuryPolicy())


def test_correction_changes_source_paragraph_and_support_set(chat):
    assert chat.step(START).status == "clarify" and chat.pending == "applicant"
    assert chat.step("我自己申请").status == "clarify" and chat.pending == "injury_type"
    personal = chat.step("事故受伤")
    assert personal.facts == {"applicant": "worker", "injury_type": "accident"}
    assert (
        "如果单位未按规定" in personal.message
        and "事故伤害发生之日起1年内" in personal.message
    )
    assert len(personal.highlights) == 2
    assert "被耽误的时间不计算" in personal.highlights[1][1]
    changed = chat.step("不对，由单位申请")
    assert changed.changed == ("applicant",)
    assert changed.support_ids == personal.support_ids[:1]
    assert "30日内" in changed.highlights[0][1] and "1年内" not in changed.message
    assert "经报社会保险行政部门同意" in changed.message
    assert changed.situation.superseded[0].source.text == "我自己申请"
    illness = chat.step("更正，是职业病")
    assert "被诊断、鉴定为职业病之日起30日内" in illness.message
    assert illness.changed == ("injury_type",)
    assert "事故伤害" not in illness.message


@pytest.mark.parametrize(
    ("role", "code", "count"),
    [
        ("单位申请", "employer", 1),
        ("我自己申请", "worker", 2),
        ("近亲属申请", "relative", 2),
        ("工会申请", "union", 1),
    ],
)
def test_each_applicant_has_a_conditional_answer(chat, role, code, count):
    first = chat.step("职业病申请工伤认定有期限吗？")
    assert first.status == "clarify" and chat.pending == "applicant"
    turn = chat.step(role)
    assert turn.status == "references" and turn.facts["applicant"] == code
    assert "职业病之日起" in turn.message
    assert len(turn.support_ids) == count
    assert {i for i, _ in turn.highlights} == set(turn.support_ids)
    for identifier, text in turn.highlights:
        assert text in next(n.description for n in turn.evidence if n.id == identifier)


def test_preserve_stated_injury_details_without_computing_deadlines(chat):
    original = (
        "我12月18日在长沙上班时摔伤了，公司没申请，我自己申请工伤认定有时间限制吗？"
    )
    result = chat.step(original)
    assert result.status == "references" and "12月" not in result.message
    injury, filing = result.situation.events
    assert injury.where == "长沙" and injury.when.occurred == "12月18日"
    assert filing.who[0].mention == "我自己"
    for event in (injury, filing):
        assert event.source.text == original[event.source.start : event.source.end]


def test_employer_assisting_employee_not_two_applicants(chat):
    turn = chat.step("我昨天发生事故，公司帮我申请工伤认定有期限吗？")
    assert turn.status == "references" and turn.facts["applicant"] == "employer"
    assert "30日内" in turn.message


def test_unknown_and_conflicts_do_not_restore_old_replies(chat):
    first = chat.step("我发生了事故，单位申请工伤认定有时限吗？")
    assert first.status == "references"
    conflict = chat.step("近亲属申请，工会申请")
    assert conflict.status == "conflict" and conflict.situation == first.situation
    assert not conflict.evidence
    correction = chat.step("不是公司，是我自己")
    assert (
        correction.facts["applicant"] == "worker" and correction.status == "references"
    )
    unknown = chat.step("不确定是职业病还是事故")
    assert unknown.status == "uncertain" and not unknown.support_ids
    assert unknown.facts["injury_type"] is None


@pytest.mark.parametrize(
    "text",
    [
        "工伤认定申请多久出结果？",
        "工伤赔偿要多久？",
        "工伤认定申请需要什么材料？",
        "工伤伤残鉴定要多久？",
        "认定工伤后申请理赔需要多久？",
        "劳动仲裁的申请时限？",
    ],
)
def test_no_confusion_with_processing_time_or_other_issues(text):
    assert not InjuryPolicy.matches(text)


def test_vague_applicant_never_activates_filing_period(chat):
    assert chat.step("我发生事故，工伤认定申请多久内要办？").status == "clarify"
    assert chat.pending == "applicant"
    assert chat.step("不知道").status == "uncertain"
    assert chat.step("单位申请").status == "references"


@pytest.mark.parametrize("case", ["body", "version", "missing", "wrong_url"])
def test_reviewed_text_and_source_required_per_branch(index, case):
    topic = "申请工伤认定"
    all_nodes = index.references(topic, "REFERENCES")
    exception = next(n for n in all_nodes if n.name == "工伤行政案件规定第七条")
    article = next(n for n in all_nodes if n.name == "工伤保险条例第十七条")

    def bad(node):
        if case == "missing":
            return ()
        if case == "body":
            return (replace(node, description="已修改"),)
        if case == "wrong_url":
            return (
                replace(node, sources=(replace(node.sources[0], document="other"),)),
            )
        return (replace(node, sources=(replace(node.sources[0], version="later"),)),)

    worker = {"injury_type": "accident", "applicant": "worker"}
    company = dict(worker, applicant="employer")
    assert not InjuryPolicy.reply(topic, (article, *bad(exception)), worker)
    assert InjuryPolicy.reply(topic, (article, *bad(exception)), company)
    assert not InjuryPolicy.reply(topic, (exception, *bad(article)), company)
