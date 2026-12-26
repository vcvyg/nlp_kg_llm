"""Check strict attribution, isolation between topics and replay of the same input."""

import asyncio
import json
import subprocess
import sys
from dataclasses import replace

import httpx
import pytest

from graphmind.dialogue import Answer, Conversation
from graphmind.domains import LOADERS, POLICIES
from graphmind.domains.labor_leave import LeavePolicy
from graphmind.events import EventSchema, EventType, Extraction, Frame, Situation, Span
from graphmind.knowledge import build
from graphmind.query import Index
from graphmind.web import create_app


@pytest.fixture(scope="module")
def index():
    return Index(build(LOADERS["labor_rights"]()))


@pytest.fixture
def session(index):
    return Conversation(index, POLICIES["labor_rights"]())


@pytest.mark.parametrize(
    ("years", "days"),
    [
        ("1年", 5),
        ("9年", 5),
        ("10年", 10),
        ("十九年", 10),
        ("二十年", 15),
        ("240个月", 15),
    ],
)
def test_annual_thresholds_and_exact_support(session, years, days):
    first = session.step(f"我累计工作了{years}，年假能休几天？")
    assert session.pending == "continuous" and not first.evidence
    current = session.step("满了")
    assert current.status == "references" and f" {days} 天" in current.message
    assert len(current.support_ids) == 3
    ((node_id, excerpt),) = current.highlights
    assert f"年休假{days}天" in excerpt and node_id in current.support_ids
    assert excerpt in next(n.description for n in current.evidence if n.id == node_id)
    event = current.situation.events[0]
    assert event.when.duration == years and event.turn == 1


def test_cumulative_time_is_not_automatically_continuous(session):
    session.step("年假有几天？")
    session.step("连续工作满一年了")
    assert session.pending == "tenure"
    assert " 5 天" in session.step("3年").message
    corrected = session.step("不对，累计工作12年")
    assert corrected.changed == ("tenure",) and " 10 天" in corrected.message
    assert (
        corrected.situation.events[-1].replaces == corrected.situation.superseded[0].id
    )
    early = session.step("不对，连续工作还没满一年")
    assert early.status == "references" and not set(early.support_ids).intersection(
        [corrected.highlights[0][0]]
    )
    assert len(early.support_ids) == 1
    assert "暂时不满足" in early.message and "10 天" not in early.message


def test_annual_source_checks_fail_closed(index):
    articles = index.references("带薪年休假", "REFERENCES")
    facts = {"continuous": True, "tenure": "over20"}
    third = next(n for n in articles if n.name.endswith("第三条"))
    rest = tuple(n for n in articles if n.id != third.id)
    for candidates in (
        rest,
        (*rest, replace(third, description=third.description + "!")),
        (
            *rest,
            replace(third, sources=(replace(third.sources[0], document="changed"),)),
        ),
    ):
        assert LeavePolicy.reply("带薪年休假", candidates, facts) is None


def test_inconsistent_service_times_are_rejected_atomically(session):
    first = session.step("我连续工作了12年，年假几天？")
    assert first.status == "clarify" and session.pending == "tenure"
    conflict = session.step("累计工作3年")
    assert conflict.status == "conflict" and conflict.situation == first.situation
    assert conflict.facts == first.facts and not conflict.support_ids
    assert " 10 天" in session.step("累计工作15年").message


def test_overlapping_durations_and_uncertainty(session):
    assert session.step("年假几天？").status == "clarify"
    assert session.step("不清楚").status == "uncertain"
    conflict = session.step("连续工作满1年，累计工作3年，累计工作7年")
    assert conflict.status == "conflict" and not conflict.evidence
    for statement in [
        "我朋友连续工作了10年，年假有几天？",
        "我请了三个月病假，年假有几天？",
        "如果我连续工作满1年，累计工作3年，有几天年假？",
    ]:
        assert session.step(statement).status == "out_of_scope"


def test_route_changes_reset_pending_events_and_support_but_keep_turn_numbers(session):
    session.step("我没签合同")
    weekend = session.step("我周六加班了，加班费怎么算？")
    assert weekend.status == "clarify" and not weekend.facts and not weekend.evidence
    session.step("是休息日")
    assert "百分之二百" in session.step("公司明确说不能补休").highlights[0][1]
    holiday = session.step("不对，是法定节假日")
    assert "百分之三百" in holiday.highlights[0][1]
    assert "compensatory" not in holiday.facts
    annual = session.step("我连续工作满1年，累计工作10年，年假几天？")
    assert set(annual.facts) == {"continuous", "tenure"}
    assert {e.turn for e in annual.situation.events} == {6}
    assert not annual.situation.superseded
    assert set(annual.support_ids).isdisjoint(holiday.support_ids)
    other = session.step("我签过劳动合同")
    assert session.pending == "received" and other.facts == {"signed": True}
    assert not other.evidence and not other.highlights


def test_multiple_issues_do_not_share_conditions(session):
    session.step("我没有劳动合同")
    turn = session.step("休息日加班费和年假怎么算？")
    assert not turn.facts and not turn.support_ids and session.pending is None
    assert session.step("年假怎么算？").status == "clarify"
    assert session.pending == "continuous"


def test_categorical_conditions_validate_in_other_domains():
    schema = EventSchema(
        "device", {"接入": EventType(frozenset(), "link", frozenset({"wifi", "cable"}))}
    )
    sample = Frame("接入", Span(0, 2, "无线"), value="wifi")

    def apply(frame):
        return schema.apply(Situation("device"), Extraction((frame,)), "无线", 1)[1]

    assert apply(sample) == {"link": "wifi"}
    assert apply(replace(sample, mode="reported")) == {}
    assert apply(replace(sample, polarity="unknown", value=None)) == {"link": None}
    for bad in [
        replace(sample, value="other"),
        replace(sample, value=None),
        replace(sample, polarity="denied"),
    ]:
        with pytest.raises(ValueError):
            apply(bad)


def test_ungrounded_highlight_invalidates_answer(index):
    class IncorrectQuote(LeavePolicy):
        @staticmethod
        def reply(topic, evidence, facts):
            identifier = evidence[0].id
            return Answer("test", (identifier,), ((identifier, "invented"),))

    turn = Conversation(index, IncorrectQuote()).step(
        "连续工作满1年，累计工作10年，年假几天？"
    )
    assert turn.status == "missing_evidence" and not turn.highlights


def test_search_cli_web_equivalence_and_separation():
    query = "劳动合同法第十六条"
    command = [sys.executable, "-S", "-m", "graphmind", "retrieve", query]
    expected = json.loads(subprocess.check_output(command, text=True))

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        ) as client:
            report = await client.get("/api/evaluation/labor_rights")
            assert report.json()["scores"]["natural"]["graph"]["n"] == 36
            assert (await client.get("/api/evaluation/nlp")).status_code == 404
            url = "/api/retrieve/labor_rights"
            assert (await client.post(url, json={"term": query})).json() == expected
            for mode, missing in (("graph", "vector_rank"), ("vector", "graph_rank")):
                result = (
                    await client.post(
                        url, json={"term": "休息日加班可以补休吗", "mode": mode}
                    )
                ).json()
                assert result and all(row[missing] is None for row in result)
            for term in (" ", "长" * 301):
                assert (await client.post(url, json={"term": term})).status_code == 400
            assert (
                await client.post(url, json={"term": query, "mode": "other"})
            ).status_code == 422
            assert (
                await client.post("/api/retrieve/nlp", json={"term": query})
            ).status_code == 404
            data = (
                await client.post(
                    "/api/dialogue", json={"messages": ["我没有合同", "年假能休几天？"]}
                )
            ).json()
            assert data["pending"] == "continuous" and "signed" not in data["labels"]
            assert data["choices"] and not data["current"]["evidence"]
            assert not data["current"]["support_ids"] and "第十六条" not in str(data)

    asyncio.run(exercise())


def test_compact_question_does_not_assume_work_was_continuous(session):
    turn = session.step("我工作了三年能休几天年假？")
    assert turn.status == "clarify" and not turn.facts
    event = turn.situation.events[0]
    assert event.when.duration == "三年" and event.source.text == "我工作了三年"
    assert session.pending == "continuous"


def test_compact_question_with_cumulative_duration(session):
    turn = session.step("我累计工作十年年假有几天？")
    assert session.pending == "continuous" and turn.facts == {"tenure": "under20"}
    assert " 10 天" in session.step("是的").message
