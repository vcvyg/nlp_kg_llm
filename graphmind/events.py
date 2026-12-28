"""Domain-neutral 5W1H frames and immutable, request-local event graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Fact = bool | str | None
Polarity = Literal["affirmed", "denied", "unknown"]
Mode = Literal["stated", "reported", "inferred"]
VALUES = {"affirmed": True, "denied": False, "unknown": None}


@dataclass(frozen=True)
class Span:
    """Half-open Python character offsets into the unmodified message."""

    start: int
    end: int
    text: str

    def check(self, message: str):
        if not (
            0 <= self.start < self.end <= len(message)
            and self.text.strip()
            and self.text == message[self.start : self.end]
        ):
            raise ValueError("invalid event source")


@dataclass(frozen=True)
class Participant:
    role: str
    entity: str  # Canonical identity within this conversation only.
    mention: str


@dataclass(frozen=True)
class When:
    occurred: str | None = None
    effective: str | None = None
    duration: str | None = None


@dataclass(frozen=True)
class Frame:
    what: str
    source: Span
    who: tuple[Participant, ...] = ()
    when: When = When()
    where: str | None = None
    why: str | None = None
    how: str | None = None
    content: str | None = None
    polarity: Polarity = "affirmed"
    mode: Mode = "stated"
    value: str | None = None


@dataclass(frozen=True, kw_only=True)
class Event(Frame):
    id: str
    turn: int
    version: int
    replaces: str | None


@dataclass(frozen=True)
class Link:
    left: str
    predicate: str
    right: str
    source: Span


@dataclass(frozen=True)
class Situation:
    domain: str
    events: tuple[Event, ...] = ()
    links: tuple[Link, ...] = ()
    superseded: tuple[Event, ...] = ()


@dataclass(frozen=True)
class Connection:
    """Endpoints are zero-based positions in this extraction, never arbitrary IDs."""

    left: int
    predicate: str
    right: int
    source: Span


@dataclass(frozen=True)
class Extraction:
    frames: tuple[Frame, ...]
    connections: tuple[Connection, ...] = ()


@dataclass(frozen=True)
class EventType:
    roles: frozenset[str]
    # Only direct observations of a single, revisable condition can drive retrieval.
    condition: str | None = None
    values: frozenset[str] = frozenset()


class Contradiction(ValueError):
    """Two different answers for a single condition within one turn."""


@dataclass(frozen=True)
class EventSchema:
    domain: str
    kinds: dict[str, EventType]
    predicates: frozenset[str] = frozenset()

    def _validate(self, frame: Frame, message: str):
        frame.source.check(message)
        spec = self.kinds.get(frame.what)
        if (
            not spec
            or frame.polarity not in VALUES
            or frame.mode not in ("stated", "reported", "inferred")
        ):
            raise ValueError("invalid event type, polarity or mode")
        if spec.values:
            if not spec.condition or not (
                (frame.polarity == "unknown" and frame.value is None)
                or (frame.polarity == "affirmed" and frame.value in spec.values)
            ):
                raise ValueError("invalid categorical condition")
        elif frame.value is not None:
            raise ValueError("undeclared categorical condition")
        for person in frame.who:
            if person.role not in spec.roles or not person.entity.strip():
                raise ValueError("invalid event role or entity")
        # Normalized IDs may differ from the text. Extracted values must be grounded.
        fields = (
            *[p.mention for p in frame.who],
            frame.when.occurred,
            frame.when.effective,
            frame.when.duration,
            frame.where,
            frame.why,
            frame.how,
            frame.content,
        )
        if any(
            v is not None and (not v.strip() or v not in frame.source.text)
            for v in fields
        ):
            raise ValueError("event detail absent from source")

    def condition_for(self, frame: Frame) -> str | None:
        return self.kinds[frame.what].condition if frame.mode == "stated" else None

    def retire(self, situation: Situation, fields: set[str]) -> Situation:
        """Archive superseded conditions and remove their incident links."""
        retired = tuple(e for e in situation.events if self.condition_for(e) in fields)
        ids = {e.id for e in retired}
        return Situation(
            situation.domain,
            tuple(e for e in situation.events if e.id not in ids),
            tuple(
                l for l in situation.links if l.left not in ids and l.right not in ids
            ),
            situation.superseded + retired,
        )

    def apply(
        self, previous: Situation, extraction: Extraction, message: str, turn: int
    ) -> tuple[Situation, dict[str, Fact]]:
        """Build a candidate snapshot. The caller commits only after policy checks."""
        if previous.domain != self.domain:
            raise ValueError("event graph and schema domains differ")
        active = list(previous.events)
        retired = list(previous.superseded)
        links = list(previous.links)
        facts = {}
        batch = []
        for i, frame in enumerate(extraction.frames):
            self._validate(frame, message)
            key = self.condition_for(frame)
            old = None
            if key:
                value = (
                    frame.value if frame.value is not None else VALUES[frame.polarity]
                )
                if key in facts and facts[key] != value:
                    raise Contradiction(key)
                facts[key] = value
                old = next((e for e in active if self.condition_for(e) == key), None)
                if old:
                    active.remove(old)
                    retired.append(old)
            event = Event(
                **vars(frame),
                id=f"t{turn}e{i + 1}",
                turn=turn,
                version=old.version + 1 if old else 1,
                replaces=old.id if old else None,
            )
            active.append(event)
            batch.append(event)

        for edge in extraction.connections:
            edge.source.check(message)
            if (
                edge.predicate not in self.predicates
                or edge.left == edge.right
                or not 0 <= edge.left < len(batch)
                or not 0 <= edge.right < len(batch)
            ):
                raise ValueError("invalid event connection")
            left, right = batch[edge.left], batch[edge.right]
            links.append(Link(left.id, edge.predicate, right.id, edge.source))
        # Never carry a relation over to a revision without fresh supporting text.
        ids = {e.id for e in active}
        live = tuple(link for link in links if link.left in ids and link.right in ids)
        return Situation(self.domain, tuple(active), live, tuple(retired)), facts
