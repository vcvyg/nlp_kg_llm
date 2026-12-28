"""Publish an event graph tied to a source snapshot, separately from reviewed answers."""

import csv
import gzip
import json
from collections import Counter
from dataclasses import asdict

from .knowledge import digest, encode
from .ontology import model


def graph(snapshot, rows, schema):
    if snapshot.domain != schema.domain:
        raise ValueError("wrong ontology for snapshot")
    nodes = {node.id: node for node in snapshot.nodes}
    if any(nodes.get(r.node.id) != r.node for r in rows):
        raise ValueError("foreign evidence")
    events = model(rows, schema)
    sources = {}
    for row in rows:
        node = row.node
        if node.id not in sources:
            sources[node.id] = {
                "name": node.name,
                "kind": node.kind,
                "document": row.document,
                "origin": asdict(node.sources[0]),
                "events": 0,
                "relations": 0,
            }
    concepts = {}
    for e in events:
        sources[e.source]["events"] += 1
        sources[e.source]["relations"] += len(e.relations)
        for r in e.relations:
            concepts[r.entity] = {"type": r.entity_type, "value": r.value}
    stats = {
        "sources": len(sources),
        "modeled": sum(bool(s["events"]) for s in sources.values()),
        "documents": len({s["document"] for s in sources.values() if s["events"]}),
        "events": len(events),
        "single_argument_events": sum(len(e.relations) == 1 for e in events),
        "relations": sum(len(e.relations) for e in events),
        "concepts": len(concepts),
        "modes": dict(sorted(Counter(e.mode for e in events).items())),
        "predicates": dict(
            sorted(Counter(r.predicate for e in events for r in e.relations).items())
        ),
    }
    data = {
        "domain": schema.domain,
        "snapshot": snapshot.version,
        "schema": schema.catalog(),
        "stats": stats,
        "sources": sources,
        "concepts": concepts,
        "events": [asdict(e) for e in events],
    }
    data["version"] = digest(data)
    return data


def export(data, snapshot, root):
    if data["snapshot"] != snapshot.version:
        raise ValueError("wrong snapshot")
    folder = root / data["version"]
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "graph.json.gz").write_bytes(
        gzip.compress(encode(data).encode(), mtime=0)
    )
    for name in ("schema", "stats"):
        (folder / f"{name}.json").write_text(
            json.dumps(data[name], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    texts = {n.id: n.description for n in snapshot.nodes}

    def table(name, header, rows):
        with (folder / f"{name}.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(header.split())
            writer.writerows(rows)

    table(
        "sources",
        "id kind name locator url version events relations body",
        (
            (
                k,
                v["kind"],
                v["name"],
                v["origin"]["locator"],
                v["origin"]["document"],
                v["origin"]["version"],
                v["events"],
                v["relations"],
                texts[k],
            )
            for k, v in sorted(
                data["sources"].items(), key=lambda kv: (kv[1]["events"], kv[1]["name"])
            )
        ),
    )
    table(
        "entities",
        "id dimension class type value",
        ((k, *v["type"], v["value"]) for k, v in sorted(data["concepts"].items())),
    )
    table(
        "events",
        "id scope event_type mode action action_start cue cue_start source locator start end fragment",
        (
            (
                e["id"],
                e["scope"],
                "/".join(e["event_type"]),
                e["mode"],
                e["action"],
                e["action_start"],
                (e["cue"] or {}).get("text", ""),
                (e["cue"] or {}).get("start", ""),
                e["source"],
                e["locator"],
                e["start"],
                e["end"],
                texts[e["source"]][e["start"] : e["end"]],
            )
            for e in data["events"]
        ),
    )
    # Each standalone edge retains its event, including modality and source.
    table(
        "relations",
        "event mode action dimension category predicate entity value alternative source locator start end",
        (
            (
                e["id"],
                e["mode"],
                e["action"],
                *r["path"],
                r["entity"],
                r["value"],
                r["alternative"],
                e["source"],
                r["locator"],
                r["start"],
                r["end"],
            )
            for e in data["events"]
            for r in e["relations"]
        ),
    )
    return folder
