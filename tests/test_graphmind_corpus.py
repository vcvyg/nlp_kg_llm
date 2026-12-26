"""Pinned corpus integrity, adapter isolation and source-preserving exploration."""

import asyncio
import csv
import hashlib
import json
from collections import Counter
from dataclasses import replace

import httpx
import pytest

from graphmind.domains import labor_corpus
from graphmind.domains.labor_rights import ContractPolicy
from graphmind.knowledge import Dataset, Entity, Relation, Source, build
from graphmind.pipeline import Document, Segment, export_tables, ingest
from graphmind.query import Index
from graphmind.web import create_app


@pytest.fixture(scope="module")
def index():
    return Index(build(labor_corpus.dataset()))


def test_public_tables_round_trip_and_rebuild(index, tmp_path):
    snap = index.snapshot
    export_tables(snap, tmp_path)
    for filename in ("version.json", "nodes.csv", "edges.csv", "sources.csv"):
        assert (tmp_path / filename).read_bytes() == (
            labor_corpus.ROOT / "graph" / filename
        ).read_bytes()
    assert Counter(n.kind for n in snap.nodes) == {
        "Law": 29,
        "Article": 1457,
        "Annex": 1,
        "Chapter": 149,
        "Actor": 13,
        "Concept": 22,
        "Issue": 67,
    }
    assert Counter(e.predicate for e in snap.edges) == {
        "PART_OF": 1607,
        "IN_CHAPTER": 1307,
        "CITES": 125,
        "MENTIONS": 1745,
        "REFERENCES": 178,
        "REPEALS_PARA_1": 1,
    }

    def rows(name):
        with (tmp_path / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    nodes = {r["row"]: r["id"] for r in rows("nodes.csv")}
    sources = {
        r["row"]: Source(r["document"], r["version"], r["locator"])
        for r in rows("sources.csv")
    }
    edges = [
        (
            nodes[r["left"]],
            r["predicate"],
            nodes[r["right"]],
            tuple(sources[i] for i in r["sources"].split("|")),
        )
        for r in rows("edges.csv")
    ]
    assert edges == [(e.left, e.predicate, e.right, e.sources) for e in snap.edges]


def test_disambiguation_and_multi_document_topic(index):
    a = index.lookup("劳动合同法第10条")[0].node
    b = index.lookup("《中华人民共和国劳动法》第十条")[0].node
    assert a.id != b.id and a.name == "劳动合同法第十条" and b.name == "劳动法第十条"
    assert "一个月内" in a.description and "一个月内" not in b.description
    assert not index.references("第十条", "PART_OF")
    topic = index.lookup("加班费")[0]
    assert topic.method == "alias"
    refs, graph = index.trace(topic.node.name, "REFERENCES", ("PART_OF",))
    assert {n.name for n in refs} == {
        "劳动法第四十四条",
        "劳动合同法第三十一条",
        "劳动争议解释（一）第四十二条",
    }
    assert len(graph.nodes) == 7 and len(graph.links) == 6
    for edge in index.snapshot.edges:
        if edge.predicate == "MENTIONS":
            assert index.nodes[edge.right].name in index.nodes[edge.left].description
    assert "劳动合同法第八十二条" in {
        n.name for n in index.references("劳动合同法实施条例第六条", "CITES")
    }
    assert not ContractPolicy.answer(
        "未订立书面合同",
        (
            b,
            replace(a, description=a.description + "变更"),
        ),
    )


def test_partial_repeal_and_annex(index):
    article = index.lookup("劳动争议解释（一）第32条")[0].node
    assert article.sources[0].locator.endswith("第三十二条第二款")
    assert "按劳务关系处理" not in article.description
    assert "停薪留职" in article.description
    assert "按劳务关系处理" in (labor_corpus.ROOT / "raw/spc1.md").read_text(
        encoding="utf-8"
    )
    assert index.references("劳动争议解释（二）第二十一条", "REPEALS_PARA_1") == (
        article,
    )
    annex = index.references("女职工禁忌劳动", "REFERENCES")[0]
    assert annex.kind == "Annex" and "禁忌" in annex.description
    assert (
        "附录" not in index.lookup("女职工劳动保护特别规定第16条")[0].node.description
    )
    assert "PAGE" not in index.lookup("安全生产法第119条")[0].node.description


def test_missing_or_reordered_article_fails_before_graph_build():
    manifest = json.loads(
        (labor_corpus.ROOT / "manifest.json").read_text(encoding="utf-8")
    )
    entry = next(r for r in manifest["documents"] if r["id"] == "contract")
    original = (labor_corpus.ROOT / entry["path"]).read_text(encoding="utf-8")
    doc = Document("contract", original, entry, manifest["as_of"])
    for bad in (
        replace(doc, text=original.replace("第十条", "第九条", 1)),
        replace(doc, text=original.split("第九十八条")[0]),
        replace(doc, as_of="2012-12-29"),
    ):
        with pytest.raises(ValueError):
            list(labor_corpus.split(bad))


def test_same_ingestion_pipeline_for_equipment_manual(tmp_path):
    raw = b"switch\nlamp\n"
    (tmp_path / "manual.txt").write_bytes(raw)
    entry = {
        "id": "pilot",
        "path": "manual.txt",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    manifest = {"domain": "device", "as_of": "2026-01-01", "documents": [entry]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    def split(doc):
        for i, word in enumerate(doc.text.splitlines(), 1):
            yield Segment(
                word, word, Source(doc.entry["path"], doc.as_of, f"line {i}"), {}
            )

    def extract(parts):
        return Dataset(
            "device",
            "1",
            frozenset({"Part"}),
            frozenset({"CONTROLS"}),
            tuple(Entity(k, "Part", v.text, v.source) for k, v in parts.items()),
            (Relation("switch", "CONTROLS", "lamp", parts["switch"].source),),
        )

    snap = build(ingest(tmp_path, "device", split, extract))
    assert Index(snap).references("switch", "CONTROLS")[0].name == "lamp"
    with pytest.raises(ValueError, match="segment key"):
        ingest(tmp_path, "device", lambda d: [*split(d), *split(d)], extract)
    (tmp_path / "manual.txt").write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        ingest(tmp_path, "device", split, extract)
    entry["path"] = "../manual.txt"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="path"):
        ingest(tmp_path, "device", split, extract)


def test_browser_map_and_bidirectional_paging(index):
    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        ) as client:
            result = (await client.get("/api/map/labor_rights")).json()
            ids = [n["id"] for n in result["nodes"]]
            assert [(ids[a], r, ids[b]) for a, r, b in result["links"]] == [
                (e.left, e.predicate, e.right) for e in index.snapshot.edges
            ]
            url = "/api/explore/labor_rights"
            for args in (
                {},
                {"term": " "},
                {"term": "a", "node_id": "b"},
                {"node_id": "bad"},
                {"term": "a", "offset": -1},
            ):
                assert (await client.get(url, params=args)).status_code in (
                    400,
                    404,
                    422,
                )
            assert (await client.get(url, params={"term": "￥！"})).json()[
                "nodes"
            ] == []
            page = (await client.get(url, params={"term": "劳动合同法"})).json()
            law = page["nodes"][0]
            assert page["total"] == 106 and len(page["nodes"]) == 7
            assert all(e["right"] == law["id"] for e in page["links"])
            nxt = (
                await client.get(url, params={"node_id": law["id"], "offset": 6})
            ).json()
            assert {n["id"] for n in page["nodes"]} & {
                n["id"] for n in nxt["nodes"]
            } == {law["id"]}

    asyncio.run(exercise())
