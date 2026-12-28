"""Typed, request-local edges joining 5W1H observations to reviewed rule branches."""

from __future__ import annotations

from dataclasses import dataclass

from .events import EventSchema, Fact, Situation, Span
from .knowledge import digest
from .taxonomy import Binding, expand


@dataclass(frozen=True)
class Vertex:
    id: str
    kind: str
    name: str
    # A negative, uncertain or reported event must remain distinguishable in a query.
    polarity: str = ""
    mode: str = ""
    field: str = ""
    value: Fact = None


@dataclass(frozen=True)
class Arc:
    left: str
    predicate: str
    right: str
    role: str = ""
    turn: int | None = None
    source: Span | None = None
    quote: str = ""


@dataclass(frozen=True)
class Relations:
    nodes: tuple[Vertex, ...] = ()
    links: tuple[Arc, ...] = ()

    bindings: tuple[Binding, ...] = ()

    def expand(self, dimension, category=None, kind=None, **filters):
        return expand(self.bindings, dimension, category, kind, **filters)

    def match(self, *, left=None, predicate=None, right=None, role=None):
        """Filter on either endpoint. Roles are scoped to the participation, not identity."""
        return tuple(
            edge
            for edge in self.links
            if (left is None or left == edge.left)
            and (right is None or right == edge.right)
            and (predicate is None or predicate == edge.predicate)
            and (role is None or role == edge.role)
        )

    @classmethod
    def combine(cls, graphs):
        """Union public rule projections. A shared ID must have one meaning."""
        nodes, links, bindings = {}, {}, {}
        for graph in graphs:
            for node in graph.nodes:
                if nodes.setdefault(node.id, node) != node:
                    raise ValueError("conflicting graph definitions")
            links.update(dict.fromkeys(graph.links))
            bindings.update(dict.fromkeys(graph.bindings))
        return cls(tuple(nodes.values()), tuple(links), tuple(bindings))

    def facts(self):
        """Only direct observations can supply facts. Requirements alone never do."""
        ids = {e.right for e in self.links if e.predicate == "establishes"}
        return {n.field: n.value for n in self.nodes if n.id in ids}


class Builder:
    def __init__(self, policy):
        self.policy = policy
        self.taxonomy = getattr(policy, "taxonomy", None)
        self.bindings = []
        self.nodes = {}
        self.links = {}

    def node(self, vertex):
        if self.nodes.setdefault(vertex.id, vertex) != vertex:
            raise ValueError("conflicting relation node")
        return vertex.id

    def edge(self, left, predicate, right, **attrs):
        if left not in self.nodes or right not in self.nodes:
            raise ValueError("missing relation endpoint")
        self.links[Arc(left, predicate, right, **attrs)] = None

    def condition(self, field, value):
        label = getattr(self.policy, "labels", {}).get(field, field)
        display = {True: "是", False: "否"}.get(
            value, getattr(self.policy, "values", {}).get(value, value)
        )
        uid = "condition:" + digest([self.policy.domain, field, value])
        return self.node(
            Vertex(uid, "Condition", f"{label} · {display}", field=field, value=value)
        )

    def observe(self, situation: Situation, schema: EventSchema):
        if schema.domain != situation.domain or self.policy.domain != situation.domain:
            raise ValueError("relation domain mismatch")
        events = {e.id: e for e in situation.events}
        for e in events.values():
            if self.taxonomy:
                self.bindings.extend(self.taxonomy.event(e))
            self.node(Vertex(e.id, "Event", e.what, e.polarity, e.mode))
        for e in events.values():
            origin = {"turn": e.turn, "source": e.source}
            for person in e.who:
                actor = self.node(
                    Vertex("actor:" + person.entity, "Participant", person.entity)
                )
                self.edge(actor, "participates", e.id, role=person.role, **origin)
            for predicate, kind, text in (
                ("occurred_at", "Time", e.when.occurred),
                ("effective_at", "Time", e.when.effective),
                ("lasted", "Duration", e.when.duration),
                ("located_at", "Place", e.where),
                ("stated_reason", "Reason", e.why),
                ("via", "Method", e.how),
                ("content", "Content", e.content),
            ):
                if text:
                    # Two occurrences of "昨天" are not automatically the same instant.
                    target = self.node(Vertex(e.id + ":" + predicate, kind, text))
                    self.edge(e.id, predicate, target, **origin)
            field = schema.condition_for(e)
            if not field or e.polarity == "unknown":
                continue
            value = e.value if e.value is not None else e.polarity == "affirmed"
            target = self.condition(field, value)
            if self.taxonomy:
                self.bindings.append(
                    self.taxonomy.condition(
                        e.id, field, self.nodes[target].name, target
                    )
                )
            self.edge(e.id, "establishes", target, **origin)
            # A domain can scope a follow-up to a single unambiguous activity.
            anchor = getattr(self.policy, "qualifies", {}).get(field)
            matches = [
                a
                for a in events.values()
                if a.what == anchor and a.mode == "stated" and a.polarity == "affirmed"
            ]
            if len(matches) == 1 and matches[0].id != e.id:
                self.edge(e.id, "qualifies", matches[0].id, **origin)
        for link in situation.links:
            if self.taxonomy:
                self.bindings.append(self.taxonomy.connection(link))
            self.edge(
                link.left,
                link.predicate,
                link.right,
                turn=events[link.left].turn,
                source=link.source,
            )

    def rule(self, hypothesis, evidence, support, highlights, graph, message):
        """Join by canonical condition ID and exact snapshot IDs, never name similarity."""
        uid = "rule:" + digest(
            [self.policy.domain, hypothesis.topic, hypothesis.conditions]
        )
        if self.taxonomy:
            self.bindings.extend(
                self.taxonomy.rule(
                    uid, hypothesis, evidence, support, highlights, message
                )
            )
        rule = self.node(Vertex(uid, "Rule", hypothesis.topic))
        for field, value in sorted(hypothesis.conditions.items()):
            target = self.condition(field, value)
            if self.taxonomy:
                self.bindings.append(
                    self.taxonomy.condition(
                        rule, field, self.nodes[target].name, target, rule
                    )
                )
            self.edge(rule, "requires", target)
        # Keep conditional language intact. These are policy replies, not user claims.
        answer = self.node(Vertex("response:" + digest(message), "Response", message))
        self.edge(rule, "responds_with", answer)
        quotes = dict(highlights)
        for n in evidence:
            if n.id in support:
                target = self.node(Vertex(n.id, "Evidence", n.name))
                self.edge(rule, "supported_by", target, quote=quotes.get(n.id, ""))
        for edge in graph.links:
            if edge.predicate == self.policy.predicate and edge.right in support:
                topic = next(n for n in graph.nodes if n.id == edge.left)
                self.edge(
                    rule, "about", self.node(Vertex(topic.id, "Topic", topic.name))
                )

    def freeze(self):
        for item in self.bindings:
            if item.subject not in self.nodes or (
                item.target and item.target not in self.nodes
            ):
                raise ValueError("unbound semantic classification")
        return Relations(
            tuple(self.nodes.values()),
            tuple(self.links),
            tuple(dict.fromkeys(self.bindings)),
        )
