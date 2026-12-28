"""Optional second pass over a validated Snapshot. Candidates never mutate it."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .knowledge import Node, digest, encode
from .taxonomy import DIMENSIONS, Binding


@dataclass(frozen=True)
class Fragment:
    node: Node
    document: str
    has_reviewed_passage: bool
    start: int
    end: int
    locator: str
    parent: int | None
    # Local half-open intervals. Links reference occurrences, not global labels.
    hits: tuple[tuple[str, str, str, int, int], ...]
    links: tuple[tuple[int, str, int], ...]

    @property
    def id(self):
        return f"{self.node.id}@{self.start}"

    @property
    def text(self):
        return self.node.description[self.start : self.end]

    def bindings(self):
        for dim, group, kind, begin, end in self.hits:
            value = self.text[begin:end]
            # Type and literal identify a vocabulary entry, not a real-world person.
            target = digest([dim, group, kind, value])[:24]
            yield Binding(
                dim,
                group,
                kind,
                "candidate",
                self.id,
                target,
                value,
                locator=self.locator,
            )


def _span(start, end, text):
    if not (
        type(start) is int
        and type(end) is int
        and 0 <= start < end <= len(text)
        and text[start:end].strip()
    ):
        raise ValueError("invalid evidence span")


def enrich(snapshot, adapter, taxonomy):
    """Adapters declare vocabulary, boundaries, selectors and local relation rules."""
    if snapshot.domain != adapter.domain:
        raise ValueError("wrong extraction domain")
    allowed = set(adapter.CATEGORIES)
    if not allowed <= set(taxonomy.paths):
        raise ValueError("unregistered extraction path")
    for node in snapshot.nodes:
        if not adapter.select(node):
            continue
        if len(node.sources) != 1 or not node.sources[0].valid():
            raise ValueError("ambiguous source")
        document, reviewed = adapter.metadata(node)
        starts = set()
        last = 0
        for start, end, locator, parent in adapter.segments(node):
            _span(start, end, node.description)
            if (
                start < last
                or not locator
                or (parent is not None and parent not in starts)
            ):
                raise ValueError("invalid fragment boundary or context")
            last = end
            starts.add(start)
            text = node.description[start:end]
            matches = set()
            for *path, left, right in adapter.find(text):
                if tuple(path) not in allowed:
                    raise ValueError("undeclared extraction type")
                _span(left, right, text)
                matches.add((*path, left, right))
            hits = tuple(sorted(matches, key=lambda h: (h[3], -h[4], h[:3])))
            links = tuple(sorted(set(adapter.links(text, hits))))
            for i, predicate, j in links:
                if not (
                    0 <= i < len(hits)
                    and 0 <= j < len(hits)
                    and i != j
                    and predicate.strip()
                ):
                    raise ValueError("invalid local relation")
            yield Fragment(
                node, document, reviewed, start, end, locator, parent, hits, links
            )
        if not starts:
            raise ValueError("selected source has no fragments")


def compact(rows):
    """Position-only projection. The corresponding snapshot supplies the source texts."""
    paths = sorted({h[:3] for row in rows for h in row.hits})
    ids = {path: i for i, path in enumerate(paths)}
    fragments = defaultdict(list)
    for row in rows:
        fragments[row.node.id].append(
            [
                row.start,
                row.end,
                row.locator.removeprefix(row.node.sources[0].locator),
                row.parent,
                [[ids[h[:3]], h[3], h[4]] for h in row.hits],
                row.links,
            ]
        )
    return {"paths": paths, "fragments": dict(fragments)}


def coverage(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.node.id].append(row)
    for parts in groups.values():
        first = parts[0]
        dims = [{h[0] for h in part.hits} for part in parts]
        yield dict(
            document=first.document,
            kind=first.node.kind,
            id=first.node.id,
            locator=first.node.sources[0].locator,
            has_reviewed_passage=first.has_reviewed_passage,
            fragments=len(parts),
            empty_fragments=dims.count(set()),
            candidates=sum(len(p.hits) for p in parts),
            links=sum(len(p.links) for p in parts),
            max_dimensions=max(map(len, dims)),
            **{d: sum(d in s for s in dims) for d in DIMENSIONS},
        )


def summary(rows):
    result = {}
    grouped = defaultdict(list)
    for record in coverage(rows):
        grouped[record["kind"]].append(record)
    for key, records in grouped.items():
        parts = [r for r in rows if r.node.kind == key]
        result[key] = dict(
            documents=len({r["document"] for r in records}),
            sources=len(records),
            hit=sum(bool(r["candidates"]) for r in records),
            new_hit=sum(
                bool(r["candidates"]) and not r["has_reviewed_passage"] for r in records
            ),
            dimensions={d: sum(bool(r[d]) for r in records) for d in DIMENSIONS},
            max_dimensions=dict(
                sorted(Counter(r["max_dimensions"] for r in records).items())
            ),
            with_links=sum(bool(r["links"]) for r in records),
            types=len({h[:3] for p in parts for h in p.hits}),
            entities=len(
                {(*h[:3], p.text[h[3] : h[4]]) for p in parts for h in p.hits}
            ),
            **{
                k: sum(r[k] for r in records)
                for k in ("fragments", "empty_fragments", "candidates", "links")
            },
        )
    return result


def _csv(directory, name, fields, rows):
    with (directory / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def export(snapshot, rows, root: Path):
    """Write an immutable, source-linked graph plus a source-level review queue."""
    stats = summary(rows)
    version = snapshot.version
    projection = compact(rows)
    fingerprint = digest([version, projection])
    target = root / fingerprint
    target.mkdir(parents=True, exist_ok=False)
    entities, relations, fragments = {}, [], []
    for r in rows:
        source = r.node.sources[0]
        parent = f"{r.node.id}@{r.parent}" if r.parent is not None else ""
        fragments.append(
            (
                r.id,
                r.node.id,
                parent,
                r.locator,
                r.start,
                r.end,
                r.text,
                source.document,
                source.version,
            )
        )
        entries = tuple(r.bindings())
        for i, b in enumerate(entries):
            entities[b.target] = (b.dimension, b.category, b.kind, b.value)
            relations.append(
                (
                    r.id,
                    r.id,
                    "/".join(entities[b.target][:3]),
                    b.target,
                    "",
                    r.start + r.hits[i][3],
                    r.start + r.hits[i][4],
                    b.scope,
                )
            )
        for i, predicate, j in r.links:
            relations.append(
                (
                    r.id,
                    entries[i].target,
                    predicate,
                    entries[j].target,
                    r.start + r.hits[i][3],
                    r.start + r.hits[j][3],
                    r.start + r.hits[j][4],
                    "candidate",
                )
            )
    _csv(
        target,
        "entities.csv",
        ("id", "dimension", "category", "kind", "value"),
        ((k, *v) for k, v in sorted(entities.items())),
    )
    _csv(
        target,
        "relations.csv",
        (
            "fragment",
            "from",
            "predicate",
            "to",
            "from_start",
            "to_start",
            "to_end",
            "scope",
        ),
        relations,
    )
    _csv(
        target,
        "fragments.csv",
        (
            "id",
            "source_node",
            "parent",
            "locator",
            "start",
            "end",
            "text",
            "url",
            "version",
        ),
        fragments,
    )
    records = sorted(
        coverage(rows),
        key=lambda r: (
            r["max_dimensions"],
            -r["empty_fragments"],
            r["document"],
            r["id"],
        ),
    )
    if records:
        _csv(
            target,
            "coverage.csv",
            records[0].keys(),
            (record.values() for record in records),
        )
    documents = defaultdict(list)
    for record in records:
        documents[(record["document"], record["kind"])].append(record)
    _csv(
        target,
        "documents.csv",
        ("document", "kind", "sources", "hit", "with_links", *DIMENSIONS),
        (
            (
                name,
                kind,
                len(group),
                sum(bool(x["candidates"]) for x in group),
                sum(bool(x["links"]) for x in group),
                *(sum(bool(x[d]) for x in group) for d in DIMENSIONS),
            )
            for (name, kind), group in sorted(documents.items())
        ),
    )
    report = {
        "domain": snapshot.domain,
        "snapshot": version,
        "extraction": fingerprint,
        "stats": stats,
    }
    (target / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    payload = encode({**report, **projection}).encode()
    (target / "candidates.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    return report
