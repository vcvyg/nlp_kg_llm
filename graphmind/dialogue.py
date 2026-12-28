"""Rule-based clarification over one short, caller-owned conversation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .events import Contradiction, EventSchema, Extraction, Fact, Situation
from .knowledge import Node
from .query import Index, Subgraph
from .relations import Builder, Relations
from .retrieval import ContextRanking, Retriever

EMPTY_GRAPH = Subgraph()
EMPTY_RELATIONS = Relations()


@dataclass(frozen=True)
class Hypothesis:
    topic: str
    conditions: dict[str, bool | str]


@dataclass(frozen=True)
class Observation:
    facts: dict[str, Fact]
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

    def check(self, facts: dict[str, Fact]) -> str: ...


@dataclass(frozen=True)
class Answer:
    """IDs identify the direct evidence actually used in a domain reply."""

    message: str
    support_ids: tuple[str, ...]
    highlights: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Turn:
    """Only message is conversational text. Other fields support inspection."""

    status: str
    message: str
    facts: dict[str, Fact]
    changed: tuple[str, ...] = ()
    hypotheses: tuple[str, ...] = ()
    evidence: tuple[Node, ...] = ()
    situation: Situation | None = None
    intent: str = ""
    evidence_graph: Subgraph = EMPTY_GRAPH
    support_ids: tuple[str, ...] = ()
    highlights: tuple[tuple[str, str], ...] = ()
    ranking: ContextRanking | None = None
    relations: Relations = EMPTY_RELATIONS


class Conversation:
    """Recompute candidates on every turn. No conversation data is sent to the index."""

    def __init__(
        self,
        index: Index,
        policy: Policy,
        max_questions: int = 2,
        *,
        retriever: Retriever | None = None,
    ):
        if retriever is not None and retriever.index is not index:
            raise ValueError("conversation and retriever must share an index")
        self.retriever = retriever
        self.context_terms = getattr(policy, "context_terms", None)
        self.index = index
        self.select = getattr(policy, "select", None)
        self.turn = 0
        self.max_questions = max_questions
        self._activate(policy)

    def _activate(self, policy: Policy):
        if policy.domain != self.index.snapshot.domain:
            raise ValueError("policy and knowledge domain differ")
        self.policy = policy
        self.facts: dict[str, Fact] = {}
        self.pending = None
        self.asked: set[str] = set()
        self.schema: EventSchema | None = getattr(policy, "event_schema", None)
        if self.schema and self.schema.domain != policy.domain:
            raise ValueError("policy and event domain differ")
        self.situation = Situation(policy.domain)

    def step(self, text: str) -> Turn:
        self.turn += 1
        if self.select is not None:
            selected = self.select(text, type(self.policy))
            if selected is not type(self.policy):
                # A change of intent starts a new context. Keep original turn IDs
                # so evidence still points to the correct user message.
                self._activate(selected())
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
            highlights=(),
            ranking=None,
            matched=None,
        ):
            relations = Builder(self.policy)
            if self.schema:
                relations.observe(self.situation, self.schema)
            if matched is not None and support:
                relations.rule(matched, evidence, support, highlights, graph, message)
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
                highlights,
                ranking,
                relations.freeze(),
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

        changed = tuple(
            k for k, v in updates.items() if k in self.facts and self.facts[k] != v
        )
        invalidates = getattr(self.policy, "invalidates", {})
        expired = {
            child for k in changed for child in invalidates.get(k, ())
        } - updates.keys()
        proposed = {k: v for k, v in self.facts.items() if k not in expired} | updates
        conflict = self.policy.check(proposed)
        if conflict:
            return result("conflict", conflict)
        if expired and self.schema:
            candidate = self.schema.retire(candidate, expired)
        validate = getattr(self.policy, "validate_situation", None)
        if validate and (problem := validate(candidate)):
            return result("conflict", problem)
        if self.schema:
            # Unknown observations are explicit blockers, not positive or negative edges.
            facts_graph = Builder(self.policy)
            facts_graph.observe(candidate, self.schema)
            known = facts_graph.freeze().facts()
            if known != {k: v for k, v in proposed.items() if v is not None}:
                raise ValueError("event graph disagrees with active conditions")
            proposed = {k: None for k, v in proposed.items() if v is None} | known
        if obs.record_only:
            self.asked.difference_update(expired)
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
        self.asked.difference_update(expired)
        topics = tuple(dict.fromkeys(h.topic for h in possible))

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
            reply = self._answer(topics[0], evidence, self.facts)
            if not reply:
                return decision(
                    "missing_evidence", "我暂时没法确认这种情况该怎么处理。"
                )
            # Ranking affects presentation only. Determine support before sorting.
            ranking = None
            if self.retriever is not None and self.context_terms:
                terms = self.context_terms(topics[0], self.facts.copy())
                ranking = self.retriever.rank_context(topics[0], terms, evidence)
                if ranking:
                    nodes = {node.id: node for node in evidence}
                    evidence = tuple(nodes[m.node_id] for m in ranking.matches)
            return result(
                "references",
                reply.message,
                evidence,
                changed=changed,
                topics=topics,
                graph=graph,
                support=reply.support_ids,
                highlights=reply.highlights,
                ranking=ranking,
                matched=possible[0],
            )

        # Choose the fact separating the most remaining pairs. Policy order breaks ties.
        def separation(field):
            counts = Counter(h.conditions[field] for h in possible)
            return sum(n * (len(possible) - n) for n in counts.values()) // 2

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

    def _answer(
        self, topic: str, evidence: tuple[Node, ...], facts: dict[str, Fact]
    ) -> Answer | None:
        if not evidence:
            return None
        renderer = getattr(self.policy, "answer", None)
        contextual = getattr(self.policy, "reply", None)
        if contextual:
            reply = contextual(topic, evidence, facts.copy())
            if not isinstance(reply, Answer) or not reply.support_ids:
                return None
        elif renderer:
            reply = renderer(topic, evidence)
        else:
            reply = "\n".join(n.description or n.name for n in evidence)
        if not reply:
            return None
        # Preserve text-only adapters. They can opt into precise attribution.
        if isinstance(reply, str):
            return Answer(reply, () if renderer else tuple(n.id for n in evidence))
        bodies = {n.id: n.description for n in evidence}
        if not reply.message or not set(reply.support_ids) <= bodies.keys():
            return None
        if any(
            node_id not in reply.support_ids
            or not excerpt.strip()
            or excerpt not in bodies[node_id]
            for node_id, excerpt in reply.highlights
        ):
            return None
        return reply

    def reviewed_rules(self):
        """Compile each public hypothesis with the same evidence checks as live turns."""
        builder = Builder(self.policy)
        for h in self.policy.hypotheses:
            evidence, graph = self.index.trace(h.topic, self.policy.predicate)
            reply = self._answer(h.topic, evidence, h.conditions)
            if not reply or not reply.support_ids:
                raise ValueError(f"unverified rule: {h.topic}")
            builder.rule(
                h, evidence, reply.support_ids, reply.highlights, graph, reply.message
            )
        return builder.freeze()
