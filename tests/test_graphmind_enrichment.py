"""Check the source projection, relation scopes and adapter boundary."""

import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from graphmind.domains import ENRICHERS, LOADERS, TAXONOMIES
from graphmind.enrichment import compact, coverage, enrich, export, summary
from graphmind.knowledge import Node, Source, build, encode
from graphmind.taxonomy import Taxonomy

ROOT = Path(__file__).resolve().parents[1] / "data/labor_rights/semantics"


@pytest.fixture(scope="module")
def corpus():
    snap = build(LOADERS["labor_rights"]())
    return snap, tuple(enrich(snap, ENRICHERS[snap.domain], TAXONOMIES[snap.domain]))


def test_all_sources_and_published_projection(corpus, tmp_path):
    snapshot, rows = corpus
    stats = summary(rows)
    a = stats["Article"]
    assert a["documents"] == 29 and a["hit"] == a["sources"] == 1457
    assert a["new_hit"] == 1449 and stats["Annex"]["sources"] == 1
    assert a["empty_fragments"] == 0
    assert {r.node.id for r in rows} == {
        n.id for n in snapshot.nodes if n.kind in {"Article", "Annex"}
    }
    projection = compact(rows)
    assert set(projection["paths"]) == set(ENRICHERS[snapshot.domain].CATEGORIES)
    report = export(snapshot, rows, tmp_path)
    generated = tmp_path / report["extraction"]
    for filename in ("summary.json", "documents.csv"):
        assert (generated / filename).read_bytes() == (ROOT / filename).read_bytes()
    for folder in (generated, ROOT):
        data = json.loads(gzip.decompress((folder / "candidates.json.gz").read_bytes()))
        assert encode(data) == encode({**report, **projection})
    with (generated / "relations.csv").open(encoding="utf-8-sig") as f:
        relations = list(csv.DictReader(f))
    assert all(e["scope"] == "candidate" for e in relations)
    assert len(relations) == sum(len(r.hits) + len(r.links) for r in rows)
    with pytest.raises(FileExistsError):
        export(snapshot, rows, tmp_path)


def test_grounding_and_separation(corpus):
    _, rows = corpus
    for r in rows:
        assert r.text in r.node.description
        assert not any(c in r.text for c in "。；; ")
        for b, h in zip(r.bindings(), r.hits, strict=True):
            assert r.node.description[r.start + h[3] : r.start + h[4]] == b.value
            assert b.subject == r.id and b.scope == "candidate" and not b.branch
        for i, predicate, j in r.links:
            if predicate == "指向受体":
                assert r.hits[j][4] <= r.hits[i][3] and r.hits[j][1] == "事件受体"
            else:
                assert r.hits[i][4] <= r.hits[j][3]
    ids = {record["id"] for record in coverage(rows) if record["has_reviewed_passage"]}
    assert len(ids) == 8
    selected = [r for r in rows if r.node.name == "劳动法第四十四条"]
    assert len(selected) == 4
    assert all(r.parent == selected[0].start for r in selected[1:])
    assert [
        next(
            b.value
            for b in r.bindings()
            if "百分之" in b.value and b.dimension == "How"
        )
        for r in selected[1:]
    ] == [
        "不低于工资的百分之一百五十",
        "不低于工资的百分之二百",
        "不低于工资的百分之三百",
    ]
    assert all(
        "第三十二条第二款" in r.locator
        for r in rows
        if r.node.name == "劳动争议解释（一）第三十二条"
    )


def test_role_verb_and_object(corpus):
    _, rows = corpus
    r = next(r for r in rows if r.text == "用人单位应当建立职业健康监护档案")
    b = list(r.bindings())
    assert [(b[i].value, p, b[j].value) for i, p, j in r.links] == [
        ("用人单位", "关联行为", "建立"),
        ("建立", "作用对象", "职业健康监护档案"),
    ]
    assert not r.has_reviewed_passage
    adapter = ENRICHERS["labor_rights"]
    text = "用人单位应当向劳动者支付劳动报酬"
    hits = sorted(adapter.find(text), key=lambda h: (h[3], -h[4], h[:3]))
    assert {p for _, p, _ in adapter.links(text, hits)} == {
        "关联行为",
        "作用对象",
        "指向受体",
    }
    text = "失业人员应当缴纳的基本医疗保险费从失业保险基金中支付"
    assert not any(h[1] in {"事件主体", "权利义务"} for h in adapter.find(text))
    for text in (
        "告知社会保险经办机构",
        "支付劳动合同约定的数额",
        "申请住房公积金管理中心办理手续",
        "《保障农民工工资支付条例》",
        "不得解除，劳动合同另有约定的除外",
    ):
        hits = sorted(adapter.find(text), key=lambda h: h[3])
        assert not list(adapter.links(text, hits))


def test_equipment_domain_and_rejected_evidence():
    src = Source("manual", "2026", "page 2")
    node = Node("sensor", "manual", "Instruction", "红灯闪烁", (), (), (src,))
    snap = SimpleNamespace(domain="hardware", nodes=(node,))
    path = ("What", "信号", "告警")
    taxonomy = Taxonomy([path])
    adapter = SimpleNamespace(
        domain="hardware",
        CATEGORIES=(path,),
        select=lambda n: True,
        metadata=lambda n: ("manual", False),
        segments=lambda n: [(0, 4, "page 2", None)],
        find=lambda text: [(*path, 0, 2)] * 2,
        links=lambda text, hits: [],
    )
    (r,) = enrich(snap, adapter, taxonomy)
    assert [b.value for b in r.bindings()] == ["红灯"]
    for field, invalid in [
        ("domain", "wrong"),
        ("CATEGORIES", (("When", "设备", "状态"),)),
        ("find", lambda t: [(*path, 0, 5)]),
        ("find", lambda t: [(*path, 0, 0)]),
        ("find", lambda t: [("What", "信号", "故障", 0, 1)]),
        ("segments", lambda n: [(0, 3, "p", None), (2, 4, "p", None)]),
        ("segments", lambda n: [(0, 3, "p", 1)]),
        ("links", lambda t, hits: [(0, "connect", 2)]),
    ]:
        invalid_adapter = SimpleNamespace(**{**vars(adapter), field: invalid})
        with pytest.raises(ValueError):
            list(enrich(snap, invalid_adapter, taxonomy))
