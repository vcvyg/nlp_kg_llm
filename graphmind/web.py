"""Optional localhost workbench. Indexes are shared, conversations are not."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, StrictStr

from .dialogue import Conversation, Turn
from .domains import (
    COMPARISONS,
    CONTROLS,
    LOADERS,
    POLICIES,
    PROMPTS,
    REPORTS,
    RETRIEVERS,
)
from .knowledge import build
from .query import Index, Subgraph
from .retrieval import Candidate


class DialogueInput(BaseModel):
    messages: list[StrictStr]
    domain: StrictStr = "labor_rights"


class DialogueOutput(BaseModel):
    history: list[str]
    current: Turn
    pending: str | None
    labels: dict[str, str]
    values: dict[str, str]
    choices: list[str]


class SearchInput(BaseModel):
    term: StrictStr


class RetrievalInput(SearchInput):
    mode: Literal["graph", "vector", "hybrid", "balanced"] = "hybrid"


def create_app() -> FastAPI:
    app = FastAPI(title="GraphMind · 本机实验台", docs_url=None, redoc_url=None)
    indexes = {name: Index(build(load())) for name, load in LOADERS.items()}
    retrievers = {
        domain: factory(indexes[domain]) for domain, factory in RETRIEVERS.items()
    }
    html = Path(__file__).with_name("workbench.html").read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def home():
        return html

    @app.get("/graph.js")
    def graph_script():
        script = Path(__file__).with_name("graph.js").read_text(encoding="utf-8")
        return Response(script, media_type="text/javascript")

    @app.get("/completion.js")
    def completion_script():
        script = Path(__file__).with_name("completion.js").read_text(encoding="utf-8")
        return Response(script, media_type="text/javascript")

    @app.get("/api/prompts/{domain}")
    def prompts(domain: str):
        if domain not in PROMPTS or domain not in indexes:
            raise HTTPException(404, "该领域未启用输入提示。")
        return PROMPTS[domain](indexes[domain])

    @app.get("/api/audit")
    def audit():
        return {
            name: {
                "version": idx.snapshot.version,
                "stats": idx.snapshot.stats,
                "issues": [asdict(i) for i in idx.snapshot.issues],
            }
            for name, idx in indexes.items()
        }

    @app.get("/api/graph/{domain}", response_model=Subgraph)
    def domain_graph(domain: str):
        # Public snapshots only. Never add conversation events or candidate edges.
        if domain not in POLICIES or domain not in indexes:
            raise HTTPException(404, "该领域未开放对话图谱。")
        snapshot = indexes[domain].snapshot
        return Subgraph(snapshot.nodes, snapshot.edges)

    @app.get("/api/map/{domain}")
    def graph_map(domain: str):
        if domain not in indexes:
            raise HTTPException(404, "未知领域。")
        return indexes[domain].topology()

    @app.get("/api/explore/{domain}")
    def explore(
        domain: str,
        term: str = Query("", max_length=100),
        node_id: str = "",
        offset: int = Query(0, ge=0),
        limit: int = Query(6, ge=1, le=20),
    ):
        if domain not in indexes:
            raise HTTPException(404, "未知领域。")
        idx = indexes[domain]
        if bool(term.strip()) == bool(node_id):
            raise HTTPException(400, "请提供检索词或节点 ID。")
        hits = idx.lookup(term) if term else []
        if term and not hits:
            return {"candidates": [], "total": 0, "nodes": [], "links": []}
        focus = hits[0].node.id if hits else node_id
        if focus not in idx.nodes:
            raise HTTPException(404, "未知节点。")
        group, total = idx.neighborhood(focus, offset, limit)
        return {
            "candidates": [
                {"name": h.node.name, "id": h.node.id, "method": h.method} for h in hits
            ],
            "total": total,
            "nodes": [
                {
                    "id": n.id,
                    "name": n.name,
                    "kind": n.kind,
                    "properties": dict(n.properties),
                    "description": n.description,
                    "sources": n.sources[:3],
                    "source_count": len(n.sources),
                }
                for n in group.nodes
            ],
            "links": group.links,
        }

    @app.get("/api/evaluation/{domain}")
    def report(domain: str, comparison: bool = False):
        reports = COMPARISONS if comparison else REPORTS
        if domain not in reports or domain not in indexes:
            raise HTTPException(404, "暂无对照报告。")
        path = Path(__file__).resolve().parents[1] / "evaluation" / reports[domain]
        if not path.is_file():
            raise HTTPException(404, "暂无对照报告。")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["snapshot"] != indexes[domain].snapshot.version:
            raise HTTPException(409, "评测报告与当前图谱版本不同。")
        return data

    @app.post("/api/retrieve/{domain}", response_model=list[Candidate])
    def retrieve(domain: str, payload: RetrievalInput):
        if domain not in retrievers:
            raise HTTPException(404, "该领域未启用双路检索。")
        if not payload.term.strip() or len(payload.term) > 300:
            raise HTTPException(400, "请输入 1 至 300 字的检索词。")
        return retrievers[domain].search(payload.term, mode=payload.mode)

    @app.post("/api/dialogue", response_model=DialogueOutput)
    def dialogue(payload: DialogueInput):
        if not 1 <= len(payload.messages) <= 8 or any(
            not t.strip() or len(t) > 300 for t in payload.messages
        ):
            raise HTTPException(400, "请提交 1 至 8 条非空陈述，每条不超过 300 字。")
        if payload.domain not in POLICIES:
            raise HTTPException(400, "该领域未启用对话。")
        session = Conversation(
            indexes[payload.domain],
            POLICIES[payload.domain](),
            retriever=retrievers.get(payload.domain),
        )
        turns = [session.step(t) for t in payload.messages]
        controls = CONTROLS.get(payload.domain)
        labels, values, choices = (
            controls(session.policy, turns[-1], session.pending)
            if controls
            else ({}, {}, ())
        )
        # Previous turns retain their messages, never superseded references.
        return {
            "history": [t.message for t in turns[:-1]],
            "labels": labels,
            "values": values,
            "choices": choices,
            "current": turns[-1],
            "pending": session.pending if turns[-1].status == "clarify" else None,
        }

    @app.post("/api/lookup")
    def lookup(payload: SearchInput):
        if not payload.term.strip() or len(payload.term) > 100:
            raise HTTPException(400, "请输入 1 至 100 字的检索词。")
        idx = indexes["nlp"]
        return [
            {
                "name": hit.node.name,
                "description": hit.node.description,
                "method": hit.method,
                "score": round(hit.score, 4),
                "neighbors": [
                    {
                        "predicate": edge.predicate,
                        "target": other.name,
                        "sources": edge.sources,
                    }
                    for edge, other in idx.neighbors(hit.node.id)
                ],
            }
            for hit in idx.lookup(payload.term)
        ]

    return app
