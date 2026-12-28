"""Source-grounded event graphs. Domain rules propose, the schema admits edges."""

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .enrichment import Fragment
from .knowledge import digest
from .taxonomy import DIMENSIONS, Path


@dataclass(frozen=True)
class Span:
    source: str
    text: str
    start: int
    end: int


def ref(row: Fragment, literal: str, start=None) -> Span:
    """Anchor a mention, including repeated mentions, in normalized code points."""
    offset = row.text.find(literal) if start is None else start
    if (
        not literal.strip()
        or type(offset) is not int
        or offset < 0
        or not row.text.startswith(literal, offset)
    ):
        raise ValueError(f"unanchored evidence in {row.locator}: {literal!r}")
    absolute = row.start + offset
    return Span(row.node.id, literal, absolute, absolute + len(literal))


@dataclass(frozen=True)
class Draft:
    row: Fragment
    mode: str
    action: Span
    args: tuple[tuple[str, Span], ...]
    cue: Span | None
    alternatives: tuple[str, ...]


def draft(row, mode, action, args, *, cue=None, alternatives=()):
    return Draft(row, mode, action, tuple(args), cue, tuple(alternatives))


@dataclass(frozen=True)
class Predicate:
    path: Path
    targets: tuple[Path, ...]
    modes: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    local: bool = False


@dataclass(frozen=True)
class Ontology:
    domain: str
    modes: tuple[str, ...]
    entities: tuple[Path, ...]
    predicates: dict[str, Predicate]
    find: Callable
    classify: Callable
    action_type: Callable
    event_type: Callable

    def __post_init__(self):
        if len(set(self.entities)) != len(self.entities) or not self.modes:
            raise ValueError("invalid entity catalog or empty modes")
        paths = [*self.entities, *(p.path for p in self.predicates.values())]
        if any(d not in DIMENSIONS or not g or not t for d, g, t in paths):
            raise ValueError("invalid ontology path")
        for name, p in self.predicates.items():
            if (
                p.path[2] != name
                or not p.targets
                or not set(p.targets) <= set(self.entities)
                or any(t[0] != p.path[0] for t in p.targets)
                or not set(p.modes) <= set(self.modes)
            ):
                raise ValueError(f"invalid predicate declaration {name}")

    def catalog(self):
        return {
            "domain": self.domain,
            "modes": self.modes,
            "entities": self.entities,
            "predicates": {k: asdict(v) for k, v in self.predicates.items()},
        }


@dataclass(frozen=True)
class Relation:
    predicate: str
    path: Path
    entity: str
    entity_type: Path
    value: str
    start: int
    end: int
    locator: str
    alternative: bool


@dataclass(frozen=True)
class Event:
    id: str
    source: str
    locator: str
    start: int
    end: int
    event_type: Path
    mode: str
    action: str
    action_type: Path
    action_start: int
    cue: Span | None
    relations: tuple[Relation, ...]
    scope: str = "candidate"


def _compile(item, parts, schema):
    row = item.row
    if row not in parts or item.mode not in schema.modes or not item.args:
        raise ValueError("unknown event mode, source or missing arguments")

    def evidence(span):
        if (
            span.source != row.node.id
            or not span.text.strip()
            or row.node.description[span.start : span.end] != span.text
        ):
            raise ValueError("evidence outside the source")
        for part in parts:
            if part.start <= span.start < span.end <= part.end:
                return part.locator
        raise ValueError("evidence crosses a fragment boundary")

    evidence(item.action)
    if item.cue is not None:
        evidence(item.cue)
    action = item.action.text
    act_type = schema.action_type(action)
    event_type = schema.event_type(action)
    if act_type not in schema.entities or event_type not in schema.entities:
        raise ValueError("unknown action or event type")
    args = tuple(dict.fromkeys(item.args))
    if not any(
        row.start <= span.start < span.end <= row.end
        for span in (item.action, *(s for _, s in args))
    ):
        raise ValueError("event must be anchored to its own fragment")
    counts = Counter(k for k, _ in args)
    if any(counts[k] < 2 for k in item.alternatives):
        raise ValueError("alternative group needs multiple members")
    edges = []
    for predicate, span in args:
        locator = evidence(span)
        rule = schema.predicates.get(predicate)
        if (
            not rule
            or (rule.modes and item.mode not in rule.modes)
            or (rule.actions and action not in rule.actions)
        ):
            raise ValueError(
                f"incompatible predicate {predicate}, {action}, {item.mode} in {row.locator}"
            )
        target = schema.classify(predicate, span.text)
        if target not in rule.targets:
            raise ValueError(f"invalid target {target} for {predicate}")
        # Concepts are shared across roles. A mention is always scoped to an event.
        entity = digest(
            [schema.domain, target, span.text, row.node.id if rule.local else None]
        )[:24]
        edges.append(
            Relation(
                predicate,
                rule.path,
                entity,
                target,
                span.text,
                span.start,
                span.end,
                locator,
                predicate in item.alternatives,
            )
        )
    uid = digest(
        [
            schema.domain,
            row.node.id,
            row.start,
            item.action.start,
            action,
            item.mode,
            [(e.predicate, e.start, e.end, e.alternative) for e in edges],
        ]
    )[:24]
    return Event(
        uid,
        row.node.id,
        row.locator,
        row.start,
        row.end,
        event_type,
        item.mode,
        action,
        act_type,
        item.action.start,
        item.cue,
        tuple(edges),
    )


def model(rows, ontology):
    """Resolve one source at a time. An event is the unit of filtering and export."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.node.id].append(row)
    results = {}
    for group in groups.values():
        parts = tuple(sorted(group, key=lambda r: r.start))
        if any(p.node != parts[0].node for p in parts):
            raise ValueError("mixed source versions")
        for item in ontology.find(parts):
            event = _compile(item, parts, ontology)
            if results.setdefault(event.id, event) != event:
                raise ValueError("conflicting event identity")
    return tuple(results.values())


def select(events, *, mode=None, action=None, predicates=(), path=(), target=None):
    """AND across predicates on a single event. Path and target match the same edge."""
    for event in events:
        if (mode and event.mode != mode) or (action and event.action != action):
            continue
        if not set(predicates) <= {r.predicate for r in event.relations}:
            continue
        if any(
            (not predicates or r.predicate in predicates)
            and r.path[: len(path)] == tuple(path)
            and (not target or r.value == target)
            for r in event.relations
        ):
            yield event
