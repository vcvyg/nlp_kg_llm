"""Compile explicit, sourced records into a deterministic offline snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


def clean(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def key(value: str) -> str:
    return clean(value).casefold()


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True, order=True)
class Source:
    document: str
    version: str
    locator: str

    def valid(self):
        return all(
            clean(v) and "�" not in v
            for v in (self.document, self.version, self.locator)
        )


@dataclass(frozen=True)
class Entity:
    name: str
    kind: str
    description: str
    source: Source
    aliases: tuple[str, ...] = ()
    properties: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Relation:
    left: str
    predicate: str
    right: str
    source: Source


@dataclass(frozen=True)
class Dataset:
    domain: str
    schema_version: str
    types: frozenset[str]
    predicates: frozenset[str]
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]


@dataclass(frozen=True)
class Node:
    id: str
    name: str
    kind: str
    description: str
    aliases: tuple[str, ...]
    properties: tuple[tuple[str, str], ...]
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class Edge:
    left: str
    predicate: str
    right: str
    sources: tuple[Source, ...]


@dataclass(frozen=True)
class Issue:
    reason: str
    detail: str
    source: Source


@dataclass(frozen=True)
class Snapshot:
    domain: str
    schema_version: str
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    issues: tuple[Issue, ...]
    stats: dict[str, int]

    @property
    def version(self) -> str:
        return digest(asdict(self))

    def export(self, root: Path) -> Path:
        """Write only upon explicit request. Never rewrite old CSVs or a live graph."""
        validate_domain(self.domain)
        payload = asdict(self)
        version = digest(payload)
        directory = root / self.domain
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{version}.json"
        data = (encode(dict(version=version, **payload)) + "\n").encode()
        if target.exists() and target.read_bytes() == data:
            return target
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            try:
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
        try:
            os.replace(tmp_path, target)
        finally:
            tmp_path.unlink(missing_ok=True)
        return target


def validate_domain(name: str):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("invalid domain")


def build(dataset: Dataset) -> Snapshot:
    """Accept explicit edges only. Conflicts remain visible and never create new facts."""
    validate_domain(dataset.domain)
    if not clean(dataset.schema_version):
        raise ValueError("missing schema version")
    issues = []
    grouped = defaultdict(list)
    for item in dataset.entities:
        name = clean(item.name)
        if not item.source.valid():
            issues.append(Issue("invalid_source", name, item.source))
        elif not name or "�" in name or "�" in item.description:
            issues.append(Issue("invalid_entity", name, item.source))
        elif any(not clean(k) or "�" in k or "�" in v for k, v in item.properties):
            issues.append(Issue("invalid_property", name, item.source))
        elif item.kind not in dataset.types:
            issues.append(Issue("unknown_type", item.kind, item.source))
        else:
            grouped[(item.kind, key(name))].append(item)

    nodes = []
    names, aliases = defaultdict(set), defaultdict(set)
    conflicting_names = set()
    for (kind, norm), rows in sorted(grouped.items()):
        identity = digest([dataset.domain, kind, norm])
        descriptions = {
            clean(row.description) for row in rows if clean(row.description)
        }
        properties = defaultdict(set)
        for row in rows:
            for field, value in row.properties:
                if clean(value):
                    properties[clean(field)].add(clean(value))
        if len(descriptions) > 1 or any(
            len(values) > 1 for values in properties.values()
        ):
            conflicting_names.add(norm)
            issues.extend(Issue("conflicting_entity", norm, row.source) for row in rows)
            continue
        name = min(clean(row.name) for row in rows)
        variants = tuple(
            sorted(
                {
                    clean(a)
                    for row in rows
                    for a in row.aliases
                    if clean(a) and "�" not in a and key(a) != norm
                }
            )
        )
        node = Node(
            identity,
            name,
            kind,
            next(iter(descriptions), ""),
            variants,
            tuple(sorted((k, next(iter(v))) for k, v in properties.items())),
            tuple(sorted({row.source for row in rows})),
        )
        nodes.append(node)
        names[norm].add(identity)
        for alias in variants:
            aliases[key(alias)].add(identity)

    edges_by_key = defaultdict(set)
    recovered = 0
    for row in dataset.relations:
        predicate = clean(row.predicate).upper().replace(" ", "_").replace("-", "_")
        if not row.source.valid():
            issues.append(Issue("invalid_source", predicate, row.source))
            continue
        if predicate not in dataset.predicates:
            issues.append(Issue("unknown_relation", predicate, row.source))
            continue
        endpoints = []
        via_alias = False
        for value in (row.left, row.right):
            norm = key(value)
            if norm in conflicting_names:
                issues.append(Issue("conflicting_endpoint", value, row.source))
                break
            candidates = names.get(norm) or aliases.get(norm)
            if not candidates or len(candidates) != 1:
                reason = "ambiguous_endpoint" if candidates else "missing_endpoint"
                issues.append(Issue(reason, value, row.source))
                break
            endpoints.append(next(iter(candidates)))
            via_alias |= norm not in names
        else:
            recovered += int(via_alias)
            edges_by_key[(endpoints[0], predicate, endpoints[1])].add(row.source)

    edges = tuple(
        Edge(*triple, tuple(sorted(refs)))
        for triple, refs in sorted(edges_by_key.items())
    )
    touched = {identifier for edge in edges for identifier in (edge.left, edge.right)}
    stats = {
        "input_entities": len(dataset.entities),
        "input_relations": len(dataset.relations),
        "nodes": len(nodes),
        "edges": len(edges),
        "isolated": len(nodes) - len(touched),
        "linked_via_alias": recovered,
        "quarantined": len(issues),
    }
    stats.update(Counter(issue.reason for issue in issues))
    issues.sort(key=lambda i: (i.reason, i.detail, i.source))
    return Snapshot(
        dataset.domain,
        dataset.schema_version,
        tuple(nodes),
        edges,
        tuple(issues),
        stats,
    )
