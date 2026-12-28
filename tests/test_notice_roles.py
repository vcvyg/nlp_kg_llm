"""An intermediary or copied recipient does not replace an actor or a channel."""

import pytest

from graphmind.dialogue import Conversation
from graphmind.domains.labor_dialogue import LaborPolicy
from graphmind.domains.labor_events import observe
from graphmind.domains.labor_rights import dataset
from graphmind.knowledge import build
from graphmind.query import Index


@pytest.mark.parametrize(
    ("message", "role", "mention"),
    [
        ("老板通过人事通知我下个月不用来了", "转达方", "人事"),
        ("老板通知我下个月不用来了，抄送给工会", "抄送对象", "工会"),
        ("老板委托主管告诉我明天不用来了", "转达方", "主管"),
        ("老板通知我明天不用来了，同时抄送了HR", "抄送对象", "HR"),
    ],
)
def test_involved_party_requires_explicit_relation(message, role, mention):
    observation = observe(message, None, False)
    (event,) = observation.extraction.frames
    assert [(p.role, p.mention) for p in event.who] == [
        ("通知方", "老板"),
        ("接收方", "我"),
        (role, mention),
    ]
    assert event.source.text == message
    assert event.mode == "reported" and event.how is None
    assert not observation.facts and observation.record_only


def test_four_participants_keep_distinct_roles_and_original_offsets():
    text = "老板昨天在长沙通过人事用微信通知我，因为项目结束，下个月不用来了，并抄送给工会。这算辞退吗？"
    session = Conversation(Index(build(dataset())), LaborPolicy())
    turn = session.step(text)
    assert turn.status == "recorded"
    assert not turn.facts and not turn.support_ids and not turn.relations.facts()
    (event,) = turn.situation.events
    assert event.mode == "reported"
    assert event.source.text == text[: text.index("。")]
    assert event.content == "因为项目结束，下个月不用来了"
    assert (event.when.occurred, event.when.effective) == ("昨天", "下个月")
    assert (event.where, event.why, event.how) == ("长沙", "项目结束", "用微信")
    links = turn.relations.match(right=event.id, predicate="participates")
    assert {(edge.role, edge.left) for edge in links} == {
        ("通知方", "actor:老板"),
        ("接收方", "actor:我"),
        ("转达方", "actor:人事"),
        ("抄送对象", "actor:工会"),
    }
    assert all(edge.source == event.source for edge in links)


@pytest.mark.parametrize(
    "message",
    [
        "老板没通过人事通知我下个月不用来了",
        "老板通过人事没有通知我下个月不用来了",
        "老板通知我下个月不用来了，并未抄送给工会",
        "老板通知我下个月不用来了，抄送给别人",
        "老板可能通过人事通知我下个月不用来了",
        "通过人事通知我下个月不用来了",
        "我通过人事签了劳动合同",
        "老板通过人事给了我一份劳动合同",
    ],
)
def test_incomplete_negated_and_unrelated_clauses_are_not_confirmed(message):
    observation = observe(message, None, False)
    assert observation.stop and not observation.extraction and not observation.facts
