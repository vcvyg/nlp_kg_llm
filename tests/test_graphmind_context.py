"""Cross-adapter tests for contextual evidence, UI examples and replay."""

import asyncio
import json
import subprocess
import sys
from dataclasses import replace

import httpx
import pytest

from graphmind.dialogue import Conversation
from graphmind.domains import CONTROLS, LOADERS, POLICIES, PROMPTS, RETRIEVERS
from graphmind.knowledge import build
from graphmind.query import Index
from graphmind.web import create_app

DOMAIN = "labor_rights"
START = "申请工伤认定有时间限制吗？"


@pytest.fixture(scope="module")
def search():
    return RETRIEVERS[DOMAIN](Index(build(LOADERS[DOMAIN]())))


@pytest.fixture
def chat(search):
    return Conversation(search.index, POLICIES[DOMAIN](), retriever=search)


def test_correct_and_switch(chat):
    assert chat.step(START).ranking is None
    assert chat.step("我自己申请").ranking is None
    personal = chat.step("事故受伤")
    assert "工伤职工" in personal.ranking.terms
    updated = chat.step("不对，由单位申请")
    assert updated.ranking.terms == ("工伤认定申请", "用人单位", "事故伤害发生")
    assert personal.support_ids[:1] == updated.support_ids
    assert updated.highlights != personal.highlights
    assert chat.step("近亲属申请，工会申请").ranking is None
    assert chat.step("不确定是职业病还是事故").ranking is None
    assert chat.step("加班费怎么算？").ranking is None
    assert chat.step("是休息日").ranking is None
    assert "不能安排补休" in chat.step("公司明确说不能补休").ranking.terms
    holiday = chat.step("不对，是法定节假日")
    assert holiday.ranking.terms == ("加班工资", "法定休假日")
    assert holiday.facts == {"day_type": "holiday"}
    assert not chat.step("不对，是休息日").ranking


def test_only_rank_the_direct_neighborhood(chat, search):
    plain = Conversation(search.index, POLICIES[DOMAIN]())
    for statement in ("我每年有几天年假？", "连续工作满一年了", "累计工作12年"):
        expected = plain.step(statement)
        current = chat.step(statement)
    assert current.message == expected.message
    assert current.support_ids == expected.support_ids
    assert current.evidence_graph == expected.evidence_graph
    assert {n.id for n in current.evidence} == {n.id for n in expected.evidence}
    assert [m.node_id for m in current.ranking.matches] == [
        n.id for n in current.evidence
    ]
    assert any(m.graph_rank != i for i, m in enumerate(current.ranking.matches, 1))
    assert "12" not in "".join(current.ranking.terms)
    assert "累计工作满10年不满20年" in current.ranking.terms
    topic = current.hypotheses[0]
    assert not search.rank_context(topic, ("test",), current.evidence[1:])
    assert not search.rank_context(topic, (), current.evidence)
    unrelated = search.search("劳动合同法第十六条")[0].node
    assert not search.rank_context(topic, ("test",), (*current.evidence, unrelated))
    with pytest.raises(ValueError):
        Conversation(Index(search.index.snapshot), POLICIES[DOMAIN](), retriever=search)


def test_text_match_cannot_restore_a_missing_graph_edge(search):
    snapshot = search.index.snapshot
    article = search.search("工伤保险条例第十七条")[0].node
    index = Index(
        replace(
            snapshot, edges=tuple(e for e in snapshot.edges if e.right != article.id)
        )
    )
    other = RETRIEVERS[DOMAIN](index)
    assert other.search(article.name, mode="vector")
    session = Conversation(index, POLICIES[DOMAIN](), retriever=other)
    result = session.step("我发生了事故，单位申请工伤认定有时限吗？")
    assert result.status == "missing_evidence"
    assert not result.ranking and not result.evidence and not result.support_ids


def test_mixed_issue_and_relevant_corrections(chat):
    result = chat.step("劳动合同和申请工伤认定有时间限制吗？")
    assert (
        not result.ranking
        and START in CONTROLS[DOMAIN](chat.policy, result, chat.pending)[2]
    )
    chat.step(START)
    chat.step("单位申请")
    result = chat.step("事故受伤")
    options = CONTROLS[DOMAIN](chat.policy, result, chat.pending)[2]
    assert "不对，由单位申请" not in options
    assert "更正，是职业病" in options
    assert chat.step("更正，是职业病").ranking.terms[-1] == "诊断、鉴定为职业病"
    assert chat.step("我没签劳动合同").ranking.terms == ("未订立书面劳动合同",)


def test_all_openings_are_supported_and_search_terms_are_public(search):
    data = PROMPTS[DOMAIN](search.index)
    terms = set(data["search"])
    assert {"试用期工资", "年假", "工伤保险条例"} <= terms
    for prefix in data["starters"]:
        assert any(q.startswith(prefix) for q in data["dialogue"])
    for text in (*data["dialogue"], *data["patterns"]):
        session = Conversation(search.index, POLICIES[DOMAIN]())
        result = session.step(text.replace("{n}", "3"))
        assert result.status in {"clarify", "references"}, text


def test_balanced_cli_web_and_reports():
    term = "加班费怎么算？"
    cli = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-S",
                "-m",
                "graphmind",
                "retrieve",
                term,
                "--mode",
                "balanced",
            ],
            text=True,
        )
    )

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        ) as client:
            assert (await client.get("/completion.js")).status_code == 200
            assert (await client.get("/api/prompts/nlp")).status_code == 404
            assert (
                START
                in (await client.get("/api/prompts/labor_rights")).json()["dialogue"]
            )
            report = (
                await client.get("/api/evaluation/labor_rights?comparison=true")
            ).json()
            assert report["holdout"]["scores"]["natural"]["balanced"]["n"] == 40
            assert report["development"]["scores"]["natural"]["balanced"]["n"] == 36
            hits = (
                await client.post(
                    "/api/retrieve/labor_rights",
                    json={"term": term, "mode": "balanced"},
                )
            ).json()
            assert cli == hits and hits
            messages = [START, "我自己申请", "事故受伤", "不对，由单位申请"]
            data = (
                await client.post("/api/dialogue", json={"messages": messages})
            ).json()
            assert data["current"]["ranking"]["terms"] == [
                "工伤认定申请",
                "用人单位",
                "事故伤害发生",
            ]
            assert "不对，由单位申请" not in data["choices"]
            assert (
                data["current"]["situation"]["superseded"][0]["source"]["text"]
                == "我自己申请"
            )

    asyncio.run(exercise())
