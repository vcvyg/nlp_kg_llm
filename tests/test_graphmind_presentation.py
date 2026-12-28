"""Portable launch, snapshot integrity and consistent presentation boundaries."""

import asyncio
import json
import subprocess
import sys
from dataclasses import asdict
from http.client import HTTPConnection
from threading import Thread

import httpx
import pytest

from graphmind.domains import LOADERS, RETRIEVERS, labor_demo
from graphmind.knowledge import build
from graphmind.presentation import make_server, render, results
from graphmind.query import Index
from graphmind.session import respond
from graphmind.web import create_app


@pytest.fixture(scope="module")
def engine():
    domain = labor_demo.DOMAIN
    index = Index(build(LOADERS[domain]()))
    return index, RETRIEVERS[domain](index)


def embedded(html):
    return json.loads(
        html.split('<script id="data" type="application/json">', 1)[1].split(
            "</script>", 1
        )[0]
    )


def test_portable_export_and_live_engine_match(engine, tmp_path):
    output = tmp_path / "no network.html"
    subprocess.run(
        [sys.executable, "-S", "-m", "graphmind", "defense", "--export", str(output)],
        check=True,
    )
    text = output.read_text(encoding="utf-8")
    assert "<script src=" not in text
    report = embedded(text)
    assert not report["live"] and not report["model"] and not report["prompts"]
    assert report["version"] == engine[0].snapshot.version
    assert len(report["graph"]["nodes"]) == len(engine[0].snapshot.nodes)
    assert len(report["graph"]["links"]) == len(engine[0].snapshot.edges)
    evidence = [n["evidence"] for n in report["graph"]["nodes"] if "evidence" in n]
    assert len(evidence) == 1458
    assert any(len(part[5]) >= 3 for n in evidence for part in n["parts"])
    assert len(report["cases"]) == 5
    assert report["reports"]["dialogue"]["turns"] == 53
    assert report["reports"]["ranking"]["holdout"]["graph"]["n"] == 40
    for case in report["cases"]:
        messages = []
        for row in case["rows"]:
            messages.append(row["question"])
            current = respond(*engine, messages)["current"]
            assert row["current"] == json.loads(json.dumps(asdict(current)))
    final = report["cases"][0]["rows"][-1]["current"]
    assert not final["support_ids"] and not final["evidence_graph"]["nodes"]
    assert final["status"] == "clarify"


def test_snapshot_mismatch_and_safe_embedding(engine, tmp_path):
    (tmp_path / "dialogue_results.json").write_text(
        '{"snapshot":"stale"}', encoding="utf-8"
    )
    assert results(engine[0], tmp_path) == {}
    payload = "</script><script>alert(1)</script>"
    html = render(*engine, labor_demo, live=True, model=payload)
    assert payload not in html and embedded(html)["model"] == payload


def test_localhost_model_is_explicit_and_requires_confirmation(engine):
    calls = []

    class Model:
        def chat(self, messages):
            calls.append(messages)
            return "overtime"

    with make_server(*engine, "page", 0, Model(), labor_demo.model_options()) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def request(messages, route="dialogue", origin=None):
            client = HTTPConnection(*server.server_address, timeout=3)
            body = json.dumps({"domain": labor_demo.DOMAIN, "messages": messages})
            client.request(
                "POST",
                "/api/" + route,
                body,
                {
                    "Content-Type": "application/json",
                    "Origin": origin or f"http://127.0.0.1:{server.server_port}",
                },
            )
            result = client.getresponse()
            packet = json.loads(result.read())
            client.close()
            return result.status, packet

        try:
            assert request([""])[0] == 400
            assert request(["1"] * 9)[0] == 400
            assert request(["x" * 301])[0] == 400
            assert request(["x"], origin="https://example.org")[0] == 403
            assert request(["加班费怎么算？"], "rephrase")[0] == 409
            turns = ["我没签劳动合同", "我吃了三个苹果"]
            code, before = request(turns)
            assert code == 200 and before["current"]["status"] == "out_of_scope"
            assert not calls
            assert request(turns, "rephrase") == (200, {"proposal": "加班费怎么算？"})
            assert len(calls) == 1 and calls[0][-1]["content"] == turns[-1]
            assert turns[0] not in str(calls)
            assert request(turns)[1] == before
        finally:
            server.shutdown()
            worker.join()


def test_workbench_link_and_live_input():
    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        ) as client:
            assert 'href="/defense"' in (await client.get("/")).text
            data = embedded((await client.get("/defense")).text)
            assert data["live"] and data["workbench"] and data["prompts"]["dialogue"]
            assert not data["model"]
            messages = [r["question"] for r in data["cases"][0]["rows"][:4]]
            packet = (
                await client.post("/api/dialogue", json={"messages": messages})
            ).json()
            assert packet["current"] == data["cases"][0]["rows"][3]["current"]

    asyncio.run(check())
