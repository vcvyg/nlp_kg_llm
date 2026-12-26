"""Rule-based clarification over one short, caller-owned conversation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .knowledge import Node
from .query import Index


@dataclass(frozen=True)
class Hypothesis:
    topic: str
    conditions: dict[str, bool]


@dataclass(frozen=True)
class Observation:
    facts: dict[str, bool | None]
    stop: str = ""
    conflict: str = ""


class Policy(Protocol):
    domain: str
    predicate: str
    questions: dict[str, str]
    hypotheses: tuple[Hypothesis, ...]

    def parse(self, text: str, pending: str | None, started: bool) -> Observation: ...

    def check(self, facts: dict[str, bool | None]) -> str: ...


@dataclass(frozen=True)
class Turn:
    status: str
    message: str
    facts: dict[str, bool | None]
    changed: tuple[str, ...] = ()
    hypotheses: tuple[str, ...] = ()
    evidence: tuple[Node, ...] = ()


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

    def step(self, text: str) -> Turn:
        obs = self.policy.parse(
            text.strip(), self.pending, bool(self.facts or self.asked)
        )
        if obs.stop:
            self.pending = None
            return Turn("out_of_scope", obs.stop, self.facts.copy())
        conflict = obs.conflict or self.policy.check(self.facts | obs.facts)
        if conflict:
            self.pending = None
            return Turn("conflict", conflict, self.facts.copy())
        changed = tuple(
            k for k, v in obs.facts.items() if k in self.facts and self.facts[k] != v
        )
        self.facts.update(obs.facts)
        self.pending = None
        possible = [
            h
            for h in self.policy.hypotheses
            if all(self.facts.get(k) in (None, v) for k, v in h.conditions.items())
        ]
        topics = tuple(h.topic for h in possible)

        def result(status, message, evidence=()):
            return Turn(status, message, self.facts.copy(), changed, topics, evidence)

        if not possible:
            return result("conflict", "描述中的信息有冲突，请核对是否为同一份材料。")
        unknown = {
            k for h in possible for k in h.conditions if self.facts.get(k) is None
        }
        if not unknown and len(possible) == 1:
            evidence = self.index.references(topics[0], self.policy.predicate)
            if not evidence:
                return result("missing_evidence", "没有可核对的依据，暂不生成结论。")
            return result(
                "references", f"可查阅与「{topics[0]}」相关的资料。", evidence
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
            return result("clarify", self.policy.questions[self.pending])
        return result(
            "uncertain",
            "现有信息不足以区分这些情形，暂不选择依据。可以直接补充或更正事实。",
        )
