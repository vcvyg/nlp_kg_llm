"""Offline 5W1H regression cases. All messages and domains are synthetic."""

import asyncio
import json
import subprocess
import sys
from dataclasses import replace
from typing import ClassVar

import httpx
import pytest

from graphmind.dialogue import Conversation, Hypothesis, Observation
from graphmind.domains import labor_rights
from graphmind.events import (
    Connection,
    EventSchema,
    EventType,
    Extraction,
    Frame,
    Participant,
    Situation,
    Span,
    When,
)
from graphmind.knowledge import Dataset, Entity, Relation, Source, build
from graphmind.query import Index
from graphmind.web import create_app

NOTICE = "老板昨天在长沙通过微信通知我，因为项目结束，下个月不用来了。这算辞退吗？"


@pytest.fixture
def chat():
    return Conversation(
        Index(build(labor_rights.dataset())), labor_rights.ContractPolicy()
    )


def test_notice_is_reported_speech_not_a_termination(chat):
    result = chat.step(NOTICE)
    assert result.status == "recorded" and result.intent == "是否结束用工"
    assert not result.facts and not result.evidence and chat.pending is None
    (notice,) = result.situation.events
    assert notice.what == "到岗通知" and notice.mode == "reported"
    assert [(p.entity, p.role) for p in notice.who] == [
        ("老板", "通知方"),
        ("我", "接收方"),
    ]
    assert notice.when == When(occurred="昨天", effective="下个月")
    assert (notice.where, notice.why, notice.how) == ("长沙", "项目结束", "通过微信")
    assert notice.content == "因为项目结束，下个月不用来了"
    assert notice.source.text == NOTICE.split("。")[0]
    assert chat.step("没有").status == "out_of_scope"


def test_missing_fields_are_not_filled_from_other_events(chat):
    first = chat.step("老板让我下个月不用来了")
    event = first.situation.events[0]
    assert event.when == When(effective="下个月")
    assert event.why is event.where is event.how is None
    later = chat.step("今天主管在武汉口头通知我明天不用来上班了")
    assert later.situation.events[0] == event
    assert later.situation.events[1].when == When(occurred="今天", effective="明天")
    assert len(first.situation.events) == 1


def test_shared_actors_separate_actions_and_original_offsets(chat):
    text = (
        "  昨天我和公司在武汉通过电子签名签了劳动合同， 然后 单位通过微信给了我一份。 "
    )
    result = chat.step(text)
    assert result.facts == {"signed": True, "received": True}
    assert {n.name for n in result.evidence} == {"劳动合同法第十六条"}
    signing, delivery = result.situation.events
    assert signing.what == "签订合同" and delivery.what == "取得合同文本"
    assert signing.when.occurred == "昨天" and delivery.when.occurred is None
    assert signing.where == "武汉" and delivery.where is None
    assert signing.how == "通过电子签名" and delivery.how == "通过微信"
    assert signing.who[1].entity == delivery.who[0].entity == "公司"
    assert delivery.who[0].mention == "单位" and delivery.who[1].entity == "我"
    (link,) = result.situation.links
    assert (link.left, link.predicate, link.right) == (
        signing.id,
        "before",
        delivery.id,
    )
    for item in (signing, delivery, link):
        assert item.source.text == text[item.source.start : item.source.end]
    assert signing.source.start == 2 and link.source.text == "， 然后"


def test_explicit_cause_is_distinct_from_mention_order(chat):
    graph = chat.step("因为我加班了三小时，所以我离职了").situation
    assert graph.events[0].when.duration == "三小时"
    assert [link.predicate for link in graph.links] == ["causes"]
    assert chat.step("我入职了，我加班了").situation.links == graph.links


def test_revision_replaces_just_one_condition_and_drops_dependent_links(chat):
    old = chat.step("我入职了，然后我签了合同，然后我拿到了")
    assert len(old.situation.links) == 2
    new = chat.step("不对，公司没给我一份")
    assert new.changed == ("received",)
    assert new.situation.events[:2] == old.situation.events[:2]
    assert new.situation.superseded == (old.situation.events[-1],)
    assert new.situation.links == old.situation.links[:1]
    corrected = new.situation.events[-1]
    assert corrected.version == 2 and corrected.turn == 2
    assert corrected.replaces == old.situation.events[-1].id
    assert corrected.polarity == "denied"
    assert {n.name for n in new.evidence} == {
        "劳动合同法第十六条",
        "劳动合同法第八十一条",
    }
    assert old.situation.events[-1].polarity == "affirmed"
    assert not chat.step(NOTICE).evidence


def test_short_answers_bind_only_to_a_pending_condition(chat):
    initial = chat.step("我手上没有劳动合同")
    assert initial.facts == {} and initial.situation.events[0].what == "持有合同"
    uncertain = chat.step("不清楚")
    assert uncertain.facts == {"signed": None}
    assert uncertain.situation.events[-1].polarity == "unknown"
    assert chat.step("我签过").status == "clarify"
    event = chat.step("没有").situation.events[-1]
    assert event.what == "取得合同文本" and event.polarity == "denied"
    assert event.source.text == "没有" and not event.who


@pytest.mark.parametrize(
    "text",
    [
        "我在长沙没签劳动合同",
        "我在武汉没有签合同，我该怎么办？",
        "我在长沙工作了三个月，公司一直没跟我签劳动合同",
    ],
)
def test_place_never_consumes_negation(chat, text):
    result = chat.step(text)
    assert result.facts == {"signed": False}
    assert result.situation.events[-1].polarity == "denied"


@pytest.mark.parametrize(
    "text",
    [
        "如果我昨天没签合同",
        "我在长沙没签租房合同",
        "我朋友在长沙签了劳动合同",
        "老板可能让我下个月不用来了",
        "我没签合同，另一家公司给了我一份",
        "公司拿到了合同",
        "我签了合同，但我没签合同",
        "我没签合同，但我拿到了",
        "我签了合同，今天我买了橘子",
        "我没签合同吗？",
    ],
)
def test_rejection_is_atomic_even_when_a_clause_matches(chat, text):
    old = chat.step("昨天我入职了")
    rejected = chat.step(text)
    assert rejected.status in {"out_of_scope", "conflict"}
    assert rejected.situation == old.situation and rejected.facts == {}
    assert not rejected.evidence
    assert chat.step("我没签合同").situation.events[-1].turn == 3


def test_explicit_question_does_not_reuse_unrelated_contract_evidence(chat):
    result = chat.step("我没签合同，老板让我下个月不用来了，这算辞退吗？")
    assert result.intent == "是否结束用工"
    assert result.facts == {"signed": False}
    assert result.status == "recorded" and not result.evidence


# A second adapter exercises the public protocol without using the labor rules.
REBOOT = EventSchema("devices", {"重启": EventType(frozenset({"设备"}), "restarted")})
SAMPLE = Frame(
    "重启", Span(0, 6, "路由器已重启"), (Participant("设备", "router", "路由器"),)
)


def test_another_domain_can_project_an_event_into_its_own_retrieval():
    class DevicePolicy:
        domain = "devices"
        event_schema = REBOOT
        predicate = "SEE"
        questions: ClassVar[dict[str, str]] = {"restarted": "重启了吗？"}
        hypotheses = (Hypothesis("排查", {"restarted": True}),)

        def parse(self, text, pending, started):
            return Observation({}, extraction=Extraction((SAMPLE,)))

        def check(self, facts):
            return ""

    source = Source("fixture", "v1", "page 1")
    data = Dataset(
        "devices",
        "1",
        frozenset({"Topic"}),
        frozenset({"SEE"}),
        (Entity("排查", "Topic", "", source), Entity("设备手册", "Topic", "", source)),
        (Relation("排查", "SEE", "设备手册", source),),
    )
    result = Conversation(Index(build(data)), DevicePolicy()).step(SAMPLE.source.text)
    assert result.facts == {"restarted": True}
    assert result.situation.domain == "devices"
    assert result.evidence[0].name == "设备手册"


@pytest.mark.parametrize("mode", ["reported", "inferred"])
def test_non_direct_claims_cannot_change_a_confirmed_condition(mode):
    old, _ = REBOOT.apply(
        Situation("devices"), Extraction((SAMPLE,)), SAMPLE.source.text, 1
    )
    indirect = replace(SAMPLE, mode=mode, polarity="denied")
    graph, updates = REBOOT.apply(old, Extraction((indirect,)), SAMPLE.source.text, 2)
    assert not updates and not graph.superseded
    assert graph.events[0] == old.events[0]


@pytest.mark.parametrize(
    "bad",
    [
        replace(SAMPLE, what="other"),
        replace(SAMPLE, source=Span(1, 6, SAMPLE.source.text)),
        replace(SAMPLE, where="invented"),
        replace(SAMPLE, who=(Participant("other", "router", "路由器"),)),
        replace(SAMPLE, polarity="unlikely"),
    ],
)
def test_domain_schema_rejects_invalid_or_ungrounded_frames(bad):
    with pytest.raises(ValueError):
        REBOOT.apply(Situation("devices"), Extraction((bad,)), SAMPLE.source.text, 1)


def test_domain_and_edge_validation():
    with pytest.raises(ValueError, match="domain"):
        REBOOT.apply(Situation("other"), Extraction((SAMPLE,)), SAMPLE.source.text, 1)
    edge = Connection(0, "before", 1, SAMPLE.source)
    with pytest.raises(ValueError, match="connection"):
        REBOOT.apply(
            Situation("devices"), Extraction((SAMPLE,), (edge,)), SAMPLE.source.text, 1
        )


def test_json_cli_and_stateless_web_replay_agree():
    messages = [NOTICE, "我没签合同", "不对，签过，但公司没给我一份"]
    output = subprocess.check_output(
        [sys.executable, "-S", "-m", "graphmind", "analyze", *messages], text=True
    )
    expected = json.loads(output)
    assert len(expected["situation"]["events"]) == 3
    assert expected["situation"]["superseded"][0]["turn"] == 2

    async def exercise():
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            route = "/api/dialogue"
            current = await client.post(route, json={"messages": messages})
            assert current.json()["current"] == expected
            other = await client.post(route, json={"messages": ["我签了合同"]})
            assert len(other.json()["current"]["situation"]["events"]) == 1
            assert "项目结束" not in other.text
            unsupported = await client.post(
                route, json={"domain": "nlp", "messages": messages}
            )
            assert unsupported.status_code == 400

    asyncio.run(exercise())


def test_statement_of_reason_before_subject_and_discontinuous_roles(chat):
    result = chat.step("因为订单减少，所以老板昨天在长沙通过微信通知我下个月不用来了。")
    (notice,) = result.situation.events
    assert notice.why == "订单减少" and not result.situation.links
    updated = chat.step("我昨天在长沙和公司签了合同，但没拿到副本。")
    signing = updated.situation.events[1]
    assert signing.where == "长沙" and signing.when.occurred == "昨天"
    assert [p.mention for p in signing.who] == ["我", "公司"]
    assert updated.facts == {"signed": True, "received": False}


def test_openapi_describes_the_same_events_as_the_cli():
    schemas = create_app().openapi()["components"]["schemas"]
    assert set(schemas["Event"]["properties"]) >= {
        "who",
        "what",
        "when",
        "where",
        "why",
        "how",
        "source",
        "mode",
        "polarity",
    }
    assert "effective" in schemas["When"]["properties"]
