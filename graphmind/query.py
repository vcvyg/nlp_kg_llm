"""Immutable-snapshot lookup. A similarity hit is only a search candidate."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

from .knowledge import Edge, Node, Snapshot, key
from .text import cosine, vectorize


@dataclass(frozen=True)
class Hit:
    node: Node
    method: str
    score: float


@dataclass(frozen=True)
class Subgraph:
    """A projection of snapshot records. Links retain their own source locators."""

    nodes: tuple[Node, ...] = ()
    links: tuple[Edge, ...] = ()


class Index:
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.nodes = {n.id: n for n in snapshot.nodes}
        self.names = defaultdict(set)
        self.aliases = defaultdict(set)
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)
        for node in snapshot.nodes:
            self.names[key(node.name)].add(node.id)
            for alias in node.aliases:
                self.aliases[key(alias)].add(node.id)
        for edge in snapshot.edges:
            self.outgoing[edge.left].append(edge)
            self.incoming[edge.right].append(edge)

    @cached_property
    def vectors(self):
        # Exact search, browsing and policy traces need no n-gram index.
        return {
            n.id: vectorize(" ".join((n.name, *n.aliases, n.description)))
            for n in self.snapshot.nodes
        }

    def neighborhood(
        self, node_id: str, offset: int, limit: int
    ) -> tuple[Subgraph, int]:
        """Page by adjacent node, keeping parallel edges and their original direction."""
        center = self.nodes[node_id]
        links = defaultdict(list)
        for edge in self.outgoing.get(node_id, ()):
            links[edge.right].append(edge)
        for edge in self.incoming.get(node_id, ()):
            if edge.left != node_id:
                links[edge.left].append(edge)
        adjacent = sorted(links, key=lambda i: (self.nodes[i].kind, self.nodes[i].name))
        page = adjacent[offset : offset + limit]
        return Subgraph(
            (center, *(self.nodes[i] for i in page if i != node_id)),
            tuple(edge for i in page for edge in links[i]),
        ), len(links)

    def topology(self) -> dict:
        """Small projection for drawing. Never copy the text corpus to the canvas."""
        ids = {node.id: i for i, node in enumerate(self.snapshot.nodes)}
        return {
            "nodes": [
                {"id": n.id, "name": n.name, "kind": n.kind}
                for n in self.snapshot.nodes
            ],
            "links": [
                (ids[e.left], e.predicate, ids[e.right]) for e in self.snapshot.edges
            ],
        }

    def lookup(self, text: str, limit: int = 5) -> list[Hit]:
        term = key(text)
        if not term or limit <= 0:
            return []
        for method, mapping in (("name", self.names), ("alias", self.aliases)):
            if ids := mapping.get(term):
                return [Hit(self.nodes[i], method, 1.0) for i in sorted(ids)[:limit]]
        query = vectorize(term)
        scores = [
            Hit(node, "ngram", cosine(query, self.vectors[node.id]))
            for node in self.snapshot.nodes
        ]
        scores.sort(key=lambda h: (-h.score, h.node.name))
        return [h for h in scores[:limit] if h.score > 0]

    def neighbors(
        self, node_id: str, predicate: str | None = None
    ) -> list[tuple[Edge, Node]]:
        return [
            (edge, self.nodes[edge.right])
            for edge in self.outgoing.get(node_id, ())
            if predicate is None or predicate == edge.predicate
        ]

    def trace(
        self, name: str, predicate: str, context_predicates: tuple[str, ...] = ()
    ) -> tuple[tuple[Node, ...], Subgraph]:
        """Return direct evidence and its exact edges, plus one optional context hop."""
        ids = self.names.get(key(name), set())
        if len(ids) != 1:
            return (), Subgraph()
        root = next(iter(ids))
        direct = self.neighbors(root, predicate)
        if not direct:
            return (), Subgraph()

        evidence = tuple(node for _, node in direct)
        nodes = {root: self.nodes[root], **{n.id: n for n in evidence}}
        links = dict.fromkeys(edge for edge, _ in direct)
        # Context describes provenance. It never expands the answer's evidence set.
        for node in evidence:
            for relation in context_predicates:
                for edge, target in self.neighbors(node.id, relation):
                    links[edge] = None
                    nodes[target.id] = target
        return evidence, Subgraph(tuple(nodes.values()), tuple(links))

    def references(self, name: str, predicate: str) -> tuple[Node, ...]:
        return self.trace(name, predicate)[0]
