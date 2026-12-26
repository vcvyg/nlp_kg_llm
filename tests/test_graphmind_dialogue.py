from dataclasses import replace

import pytest

from graphmind.dialogue import Conversation
from graphmind.domains import labor_rights, nlp
from graphmind.domains.labor_rights import ContractPolicy
from graphmind.knowledge import build
from graphmind.query import Index


@pytest.fixture
def index():
    return Index(build(labor_rights.dataset()))


def titles(turn):
    return {node.name for node in turn.evidence}


def test_ambiguity_and_revision_recompute_only_this_session(index):
    session = Conversation(index, ContractPolicy())
    first = session.step("我手上没有劳动合同")
    assert first.status == "clarify" and session.pending == "signed"
    assert len(first.hypotheses) == 3 and first.facts == {}
    assert not first.evidence
    old = session.step("我没签合同")
    assert titles(old) == {"劳动合同法第十条"}
    new = session.step("不对，签过，但公司没给我一份")
    assert new.facts == {"signed": True, "received": False}
    assert new.changed == ("signed",)
    assert titles(new) == {"劳动合同法第十六条", "劳动合同法第八十一条"}
    assert old.facts == {"signed": False}
    assert titles(session.step("我拿到了")) == {"劳动合同法第十六条"}
    assert Conversation(index, ContractPolicy()).step("我没有合同").facts == {}


def test_ask_only_missing_facts_and_bind_short_answers(index):
    session = Conversation(index, ContractPolicy())
    assert session.step("我没有合同").status == "clarify"
    assert session.step("签过").status == "clarify"
    assert session.pending == "received"
    assert titles(session.step("没有")) == {
        "劳动合同法第十六条",
        "劳动合同法第八十一条",
    }
    second = Conversation(index, ContractPolicy())
    assert second.step("我没拿到劳动合同").status == "clarify"
    assert second.pending == "signed"
    assert titles(second.step("没有")) == {"劳动合同法第十条"}


def test_unknown_is_neither_no_nor_presumed_signed(index):
    session = Conversation(index, ContractPolicy())
    session.step("我手里没有合同")
    unknown = session.step("不清楚")
    assert unknown.status == "uncertain" and unknown.facts == {"signed": None}
    assert not unknown.evidence
    assert session.step("我签过").status == "clarify"
    assert session.step("忘了").status == "uncertain"
    assert session.step("我收到了").status == "references"


def test_question_limit_does_not_turn_guesses_into_answers(index):
    session = Conversation(index, ContractPolicy(), max_questions=1)
    assert session.step("我没有合同").status == "clarify"
    turn = session.step("签了")
    assert turn.status == "uncertain" and not turn.evidence


@pytest.mark.parametrize("text", ["我不知道签没签合同", "我不确定是否签过劳动合同"])
def test_explicit_uncertainty_is_not_a_denial(index, text):
    turn = Conversation(index, ContractPolicy()).step(text)
    assert turn.status == "uncertain" and not turn.evidence


@pytest.mark.parametrize(
    "text",
    [
        "上一家公司签了合同",
        "我朋友没签合同",
        "如果我没签合同呢",
        "我该拿多少赔偿金",
        "没签合同吗？",
        "我没签租房合同",
        "公司拿到了",
        "公司签过合同",
        "我没给公司合同",
    ],
)
def test_unsupported_input_cannot_inherit_previous_evidence(index, text):
    session = Conversation(index, ContractPolicy())
    prior = session.step("我没签过合同")
    assert titles(prior) == {"劳动合同法第十条"}
    now = session.step(text)
    assert now.status == "out_of_scope" and now.facts == prior.facts
    assert not now.evidence


def test_contradictory_statement_is_not_a_correction(index):
    session = Conversation(index, ContractPolicy())
    prior = session.step("我签了劳动合同，我拿到了")
    assert prior.facts == {"signed": True, "received": True}
    for text in ("我没签合同", "我没签合同，但签过"):
        turn = session.step(text)
        assert turn.status == "conflict" and not turn.evidence
        assert turn.facts == prior.facts


def test_no_evidence_and_wrong_domain():
    snapshot = build(replace(labor_rights.dataset(), relations=()))
    turn = Conversation(Index(snapshot), ContractPolicy()).step("我没签劳动合同")
    assert turn.status == "missing_evidence" and not turn.evidence
    with pytest.raises(ValueError):
        Conversation(Index(build(nlp.dataset())), ContractPolicy())


def test_short_answer_does_not_bind_across_a_change_of_subject(index):
    session = Conversation(index, ContractPolicy())
    assert session.step("我没有合同").status == "clarify"
    assert session.step("我说的是上一家公司").status == "out_of_scope"
    assert session.pending is None
    turn = session.step("没有")
    assert turn.facts == {} and not turn.evidence


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("我没签合同", "一个月内"),
        ("我签了合同，但公司没给我一份", "直接找人事"),
        ("我签了合同，拿到了", "保管好"),
    ],
)
def test_reply_answers_the_question_without_exposing_retrieval(
    index, statement, expected
):
    turn = Conversation(index, ContractPolicy()).step(statement)
    assert turn.status == "references" and turn.hypotheses and turn.evidence
    assert expected in turn.message
    assert turn.hypotheses[0] not in turn.message
    assert all(node.name not in turn.message for node in turn.evidence)
    assert "可查阅" not in turn.message


def test_related_article_alone_cannot_unlock_the_delivery_answer():
    data = labor_rights.dataset()
    incomplete = replace(
        data,
        relations=tuple(r for r in data.relations if r.right != "劳动合同法第十六条"),
    )
    turn = Conversation(Index(build(incomplete)), ContractPolicy()).step(
        "我签了合同，但公司没给我一份"
    )
    assert turn.status == "missing_evidence" and not turn.evidence
    assert "各留一份" not in turn.message
    assert "生成" not in turn.message


def test_notice_is_answered_without_a_logging_message(index):
    turn = Conversation(index, ContractPolicy()).step(
        "老板让我下个月不用来了，这算辞退吗？"
    )
    assert "不能确定" in turn.message and "已记录" not in turn.message
    assert turn.situation.events and not turn.evidence
