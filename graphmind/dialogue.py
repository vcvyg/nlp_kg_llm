"""Rule-based clarification over one short, caller-owned conversation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .events import Contradiction, EventSchema, Extraction, Situation
from .knowledge import Node
from .query import Index, Subgraph

EMPTY_GRAPH = Subgraph()


@dataclass(frozen=True)
class Hypothesis:
    topic: str
    conditions: dict[str, bool]


@dataclass(frozen=True)
class Observation:
    facts: dict[str, bool | None]
    stop: str = ""
    conflict: str = ""
    extraction: Extraction | None = None
    intent: str = ""
    record_only: str = ""


class Policy(Protocol):
    domain: str
    predicate: str
    questions: dict[str, str]
    hypotheses: tuple[Hypothesis, ...]

    def parse(self, text: str, pending: str | None, started: bool) -> Observation: ...

    def check(self, facts: dict[str, bool | None]) -> str: ...


@dataclass(frozen=True)
class Answer:
    """IDs identify the direct evidence actually used in a domain reply."""

    message: str
    support_ids: tuple[str, ...]


@dataclass(frozen=True)
class Turn:
    """Only message is conversational text. Other fields support inspection."""

    status: str
    message: str
    facts: dict[str, bool | None]
    changed: tuple[str, ...] = ()
    hypotheses: tuple[str, ...] = ()
    evidence: tuple[Node, ...] = ()
    situation: Situation | None = None
    intent: str = ""
    evidence_graph: Subgraph = EMPTY_GRAPH
    support_ids: tuple[str, ...] = ()


class Conversation:
    """Recompute candidates on every turn. No conversation data is sent to the index."""

    def __init__(self, index: Index, policy: Policy, max_questions: int = 2):
        if index.snapshot.domain != policy.domain:
            raise ValueError("policy and knowledge domain differ")
        self.index = index
        self.policy = policy
        self.facts: dict[str, bool | None] = {}
        self.pending = None
        self.asked: set[str] = set()
        self.max_questions = max_questions
        self.schema: EventSchema | None = getattr(policy, "event_schema", None)
        if self.schema and self.schema.domain != policy.domain:
            raise ValueError("policy and event domain differ")
        self.situation = Situation(policy.domain)
        self.turn = 0

    def step(self, text: str) -> Turn:
        self.turn += 1
        obs = self.policy.parse(text, self.pending, bool(self.facts or self.asked))
        self.pending = None

        def result(
            status,
            message,
            evidence=(),
            *,
            changed=(),
            topics=(),
            graph=EMPTY_GRAPH,
            support=(),
        ):
            return Turn(
                status,
                message,
                self.facts.copy(),
                changed,
                topics,
                evidence,
                self.situation,
                obs.intent,
                graph,
                support,
            )

        if obs.stop:
            return result("out_of_scope", obs.stop)
        if obs.conflict:
            return result("conflict", obs.conflict)

        candidate, updates = self.situation, obs.facts
        if self.schema and updates:
            raise ValueError("event policies must derive conditions from events")
        if obs.extraction is not None:
            if self.schema is None:
                raise ValueError("event observations require a schema")
            try:
                candidate, updates = self.schema.apply(
                    self.situation, obs.extraction, text, self.turn
                )
            except Contradiction:
                return result("conflict", "同一条消息里有两种说法，请确认后再说一次。")

        proposed = self.facts | updates
        conflict = self.policy.check(proposed)
        if conflict:
            return result("conflict", conflict)
        changed = tuple(
            k for k, v in updates.items() if k in self.facts and self.facts[k] != v
        )
        if obs.record_only:
            self.situation, self.facts = candidate, proposed
            return result("recorded", obs.record_only, changed=changed)

        possible = [
            h
            for h in self.policy.hypotheses
            if all(proposed.get(k) in (None, v) for k, v in h.conditions.items())
        ]
        if not possible:
            return result("conflict", "描述中的信息有冲突，请核对是否为同一份材料。")
        self.situation, self.facts = candidate, proposed
        topics = tuple(h.topic for h in possible)

        def decision(status, message):
            return result(status, message, changed=changed, topics=topics)

        unknown = {
            k for h in possible for k in h.conditions if self.facts.get(k) is None
        }
        if not unknown and len(possible) == 1:
            evidence, graph = self.index.trace(
                topics[0],
                self.policy.predicate,
                getattr(self.policy, "context_predicates", ()),
            )
            reply = self._answer(topics[0], evidence)
            if not reply:
                return decision(
                    "missing_evidence", "我暂时没法确认这种情况该怎么处理。"
                )
            return result(
                "references",
                reply.message,
                evidence,
                changed=changed,
                topics=topics,
                graph=graph,
                support=reply.support_ids,
            )

        # Choose the fact separating the most remaining pairs. Policy order breaks ties.
        def separation(field):
            values = [h.conditions.get(field) for h in possible]
            return values.count(True) * values.count(False)

        # Ask only about facts applicable to every remaining hypothesis.
        # Never presuppose a contested fact or repeat an explicit unknown.
        choices = [
            k
            for k in self.policy.questions
            if k in unknown
            and k not in self.asked
            and k not in self.facts
            and all(k in h.conditions for h in possible)
        ]
        if choices and len(self.asked) < self.max_questions:
            self.pending = max(choices, key=separation)
            self.asked.add(self.pending)
            return decision("clarify", self.policy.questions[self.pending])
        return decision(
            "uncertain",
            "现在还不能确定是哪种情况。等你确认了刚才提到的细节，我们再接着看。",
        )

    def _answer(self, topic: str, evidence: tuple[Node, ...]) -> Answer | None:
        if not evidence:
            return None
        renderer = getattr(self.policy, "answer", None)
        if renderer:
            reply = renderer(topic, evidence)
        else:
            reply = "\n".join(n.description or n.name for n in evidence)
        if not reply:
            return None
        # Preserve text-only adapters. They can opt into precise attribution.
        if isinstance(reply, str):
            return Answer(reply, () if renderer else tuple(n.id for n in evidence))
        if not reply.message or not set(reply.support_ids) <= {n.id for n in evidence}:
            return None
        return reply
