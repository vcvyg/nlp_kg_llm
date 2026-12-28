"""Offline retrieval candidates. Ranking never grants permission to answer."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

from .knowledge import Node, key
from .query import Index


@dataclass(frozen=True)
class Candidate:
    node: Node
    score: float
    graph_rank: int | None
    vector_rank: int | None
    via: tuple[str, ...]
    similarity: float | None


@dataclass(frozen=True)
class ContextMatch:
    node_id: str
    graph_rank: int
    vector_rank: int | None
    similarity: float | None


@dataclass(frozen=True)
class ContextRanking:
    terms: tuple[str, ...]
    matches: tuple[ContextMatch, ...]


def _score(graph: int | None, vector: int | None, balanced: bool) -> float:
    # The original experiment used a two-to-one graph preference. Keep it
    # intact for reproducing older scores and comparing identical candidates.
    k, weight = (1, 1) if balanced else (10, 2)
    return (weight / (k + graph) if graph else 0) + (1 / (k + vector) if vector else 0)


@dataclass(frozen=True)
class SearchQuery:
    """An adapter can add topic names, or restrict all paths to exact targets."""

    text: str
    topics: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()


def _grams(text: str) -> Counter[str]:
    return Counter(
        word[i : i + n]
        for word in re.findall(r"[^\W_]+", key(text))
        for n in (2, 3)
        for i in range(len(word) - n + 1)
    )


class _SparseIndex:
    """Sublinear TF, smoothed IDF and unit-length vectors. No graph features."""

    def __init__(self, nodes: list[Node]):
        bags = {n.id: _grams(n.name + " " + n.description) for n in nodes}
        df = Counter(g for bag in bags.values() for g in bag)
        self.idf = {
            g: 1 + math.log((1 + len(bags)) / (1 + count)) for g, count in df.items()
        }
        self.postings = defaultdict(list)
        for identifier, bag in bags.items():
            for gram, weight in self._weights(bag):
                self.postings[gram].append((identifier, weight))

    def _weights(self, bag):
        weights = {
            g: (1 + math.log(count)) * self.idf[g]
            for g, count in bag.items()
            if g in self.idf
        }
        norm = math.sqrt(sum(v * v for v in weights.values()))
        return ((g, v / norm) for g, v in weights.items())

    def search(self, text: str, allowed: set[str] | None, threshold: float):
        scores = defaultdict(float)
        for g, weight in self._weights(_grams(text)):
            for identifier, value in self.postings[g]:
                if allowed is None or identifier in allowed:
                    scores[identifier] += value * weight
        return {i: min(score, 1.0) for i, score in scores.items() if score >= threshold}


class Retriever:
    """Resolve topics through one directed edge, or rank target text by cosine."""

    def __init__(
        self,
        index: Index,
        *,
        topic_kind: str,
        predicate: str,
        target_kinds: frozenset[str],
        prepare: Callable[[str], SearchQuery | None] = SearchQuery,
        priority: Callable[[str, Node], int] = lambda topic, node: 0,
        min_similarity: float = 0.10,
    ):
        self.index = index
        self.predicate = predicate
        self.prepare = prepare
        self.priority = priority
        self.min_similarity = min_similarity
        self.targets = {}
        self.topic_terms = defaultdict(set)
        self.target_terms = defaultdict(set)
        for node in index.snapshot.nodes:
            if node.kind in target_kinds:
                self.targets[node.id] = node
                terms = self.target_terms
            elif node.kind == topic_kind:
                terms = self.topic_terms
            else:
                continue
            for term in (node.name, *node.aliases):
                terms[key(term)].add(node.id)

    @cached_property
    def _sparse(self):
        return _SparseIndex(list(self.targets.values()))

    def _topics(self, query: SearchQuery):
        text = key(query.text)
        # Longest non-overlapping matches avoid expanding every substring of a topic.
        matches = sorted(
            (term for term in self.topic_terms if term in text),
            key=lambda term: (-len(term), text.index(term), term),
        )
        selected = []
        for term in matches:
            if term in text:
                text = text.replace(term, "\0")
                selected.append(term)
        result = []
        for term in (*query.topics, *selected):
            identifiers = self.topic_terms.get(key(term), ())
            if len(identifiers) == 1:
                node = self.index.nodes[next(iter(identifiers))]
                if node not in result:
                    result.append(node)
        return result

    def _graph(self, query: SearchQuery):
        via = defaultdict(list)
        positions = {}
        for rank, topic in enumerate(self._topics(query)):
            for _, node in self.index.neighbors(topic.id, self.predicate):
                if node.id in self.targets:
                    via[node.id].append(topic.name)
                    positions.setdefault(
                        node.id,
                        (rank, self.priority(topic.name, node), node.name, node.id),
                    )
        return {i: tuple(via[i]) for i in sorted(positions, key=positions.__getitem__)}

    def rank_context(
        self, topic: str, terms: tuple[str, ...], evidence: tuple[Node, ...]
    ) -> ContextRanking | None:
        """Rerank a single validated graph hop. No query expansion or public writes."""
        if not terms or not evidence:
            return None
        allowed = {node.id for node in evidence}
        # Never rank a text match outside the direct neighborhood.
        actual = {
            n.id
            for n in self.index.references(topic, self.predicate)
            if n.id in self.targets
        }
        if actual != allowed:
            return None
        ordered = sorted(
            evidence, key=lambda n: (self.priority(topic, n), n.name, n.id)
        )
        similarities = self._sparse.search(
            " ".join(terms), allowed, self.min_similarity
        )
        vectors = {
            i: r
            for r, i in enumerate(
                sorted(
                    similarities,
                    key=lambda i: (-similarities[i], self.targets[i].name, i),
                ),
                1,
            )
        }
        matches = [
            ContextMatch(n.id, rank, vectors.get(n.id), similarities.get(n.id))
            for rank, n in enumerate(ordered, 1)
        ]
        matches.sort(
            key=lambda m: (
                -_score(m.graph_rank, m.vector_rank, True),
                m.vector_rank or math.inf,
                m.graph_rank,
            )
        )
        return ContextRanking(terms, tuple(matches))

    def search(
        self, text: str, limit: int = 5, mode: str = "hybrid"
    ) -> list[Candidate]:
        """One-based reciprocal ranks. Both fusion modes see exactly the same hits."""
        if mode not in {"graph", "vector", "hybrid", "balanced"}:
            raise ValueError("unknown retrieval mode")
        if limit <= 0 or not text.strip():
            return []
        query = self.prepare(text)
        if not query:
            return []
        exact = {}
        for term in query.targets or (
            (query.text,) if key(query.text) in self.target_terms else ()
        ):
            ids = self.target_terms.get(key(term), ())
            if len(ids) != 1:
                return []
            exact[next(iter(ids))] = ()
        graph = {} if mode == "vector" else exact or self._graph(query)
        ranks = {i: n for n, i in enumerate(graph, 1)}
        similarities = {}
        if mode != "graph":
            # Strict identifiers constrain both routes. Never substitute a nearby ID.
            similarities = self._sparse.search(
                query.text,
                set(exact) if exact else None,
                0.0 if exact else self.min_similarity,
            )
        order = sorted(
            similarities, key=lambda i: (-similarities[i], self.targets[i].name, i)
        )
        vectors = {i: n for n, i in enumerate(order, 1)}

        def candidate(i):
            score = _score(ranks.get(i), vectors.get(i), mode == "balanced")
            return Candidate(
                self.targets[i],
                score,
                ranks.get(i),
                vectors.get(i),
                graph.get(i, ()),
                similarities.get(i),
            )

        candidates = [candidate(i) for i in ranks.keys() | vectors.keys()]
        if mode == "balanced":
            candidates.sort(
                key=lambda c: (
                    -c.score,
                    c.vector_rank or math.inf,
                    c.node.name,
                    c.node.id,
                )
            )
        else:
            candidates.sort(key=lambda c: (-c.score, c.node.name, c.node.id))
        return candidates[:limit]
