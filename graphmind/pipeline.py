"""Local, pinned inputs in, domain records out. No model or database required."""

import csv
import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .knowledge import Dataset, Snapshot, Source, clean, encode, validate_domain


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    entry: dict
    as_of: str


@dataclass(frozen=True)
class Segment:
    key: str
    text: str
    source: Source
    fields: dict[str, str]


def ingest(
    root: Path,
    domain: str,
    split: Callable[[Document], Iterable[Segment]],
    extract: Callable[[dict[str, Segment]], Dataset],
) -> Dataset:
    """Fail closed on corrupt inputs or duplicated keys before resolving graph edges."""
    validate_domain(domain)
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["domain"] != domain or not manifest["documents"]:
        raise ValueError("wrong or empty corpus")
    ids, paths = set(), set()
    segments = {}
    for entry in manifest["documents"]:
        identifier = entry["id"]
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or path in paths:
            raise ValueError(f"invalid input path: {path.name}")
        if not clean(identifier) or identifier in ids:
            raise ValueError(f"invalid document id: {identifier}")
        ids.add(identifier)
        paths.add(path)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"checksum mismatch: {identifier}")
        doc = Document(identifier, raw.decode("utf-8-sig"), entry, manifest["as_of"])
        before = len(segments)
        for part in split(doc):
            if not clean(part.key) or part.key in segments:
                raise ValueError(f"invalid segment key: {part.key}")
            if not part.source.valid() or not clean(part.text) or "�" in part.text:
                raise ValueError(f"invalid content: {part.key}")
            segments[part.key] = part
        if len(segments) == before:
            raise ValueError(f"no segments: {identifier}")
    data = extract(segments)
    if data.domain != domain:
        raise ValueError("adapter domain mismatch")
    return data


def export_tables(snapshot: Snapshot, directory: Path) -> None:
    """Portable, lossless graph tables, with compact row keys local to this build."""
    if snapshot.issues:
        raise ValueError("resolve quarantined records before publishing tables")
    directory.mkdir(parents=True, exist_ok=True)
    nodes = {n.id: i for i, n in enumerate(snapshot.nodes, 1)}
    sources = {
        s: i
        for i, s in enumerate(
            sorted(
                {s for item in (*snapshot.nodes, *snapshot.edges) for s in item.sources}
            ),
            1,
        )
    }

    def refs(item):
        return "|".join(str(sources[s]) for s in item.sources)

    def write(name, header, rows):
        with (directory / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)

    write(
        "sources.csv",
        "row document version locator",
        ((i, s.document, s.version, s.locator) for s, i in sources.items()),
    )
    write(
        "nodes.csv",
        "row id kind name description aliases properties sources",
        (
            (
                nodes[n.id],
                n.id,
                n.kind,
                n.name,
                n.description,
                encode(n.aliases),
                encode(dict(n.properties)),
                refs(n),
            )
            for n in snapshot.nodes
        ),
    )
    write(
        "edges.csv",
        "left predicate right sources",
        ((nodes[e.left], e.predicate, nodes[e.right], refs(e)) for e in snapshot.edges),
    )
    (directory / "version.json").write_text(
        encode(
            {
                "domain": snapshot.domain,
                "schema": snapshot.schema_version,
                "version": snapshot.version,
                "stats": snapshot.stats,
            }
        )
        + "\n",
        encoding="utf-8",
    )
