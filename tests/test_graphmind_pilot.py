"""Verify the public API, CLI, and the behavior of the legacy router."""

import asyncio
import json
import subprocess
import sys

import httpx

from evaluation.replay_nlp import BASELINE, ROOT, replay
from graphmind.web import create_app


def test_nlp_2_0_routing_trace_is_unchanged():
    expected = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert len(expected) == 30
    assert replay() == expected


def test_demo_needs_no_site_packages():
    proc = subprocess.run(
        [sys.executable, "-S", "-m", "graphmind", "demo"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf8",
        check=True,
    )
    assert "Instruction Tuning" in proc.stdout
    assert "[clarify]" in proc.stdout
    assert "已更正" in proc.stdout and "第八十一条" in proc.stdout


def test_workbench_contract():
    async def exercise():
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            assert "GraphMind" in (await client.get("/")).text
            audit = (await client.get("/api/audit")).json()
            assert audit["nlp"]["stats"]["edges"] == 372
            hit = (await client.post("/api/lookup", json={"term": "指令微调"})).json()[
                0
            ]
            assert hit["name"] == "Instruction Tuning" and hit["method"] == "alias"
            messages = ["我没有合同", "我没签合同", "不对，签过，但公司没给我一份"]
            response = await client.post("/api/dialogue", json={"messages": messages})
            assert response.status_code == 200
            assert "第十条" not in response.text
            payload = response.json()
            assert payload["history"][0].endswith("吗？")
            assert "一个月内" in payload["history"][1]
            assert "各留一份" in payload["current"]["message"]
            assert payload["current"]["hypotheses"] == ["已签未取得文本"]
            for reply in [*payload["history"], payload["current"]["message"]]:
                assert "可查阅" not in reply and "相关的资料" not in reply
                assert "未订立书面合同" not in reply and "已签未取得文本" not in reply
            assert payload["current"]["changed"] == ["signed"]
            assert len(response.json()["current"]["evidence"]) == 2
            fresh = await client.post("/api/dialogue", json={"messages": messages[:1]})
            assert fresh.json()["pending"] == "signed"
            assert fresh.json()["current"]["facts"] == {}
            for bad in ([], [" "], ["长" * 301], messages * 3):
                response = await client.post("/api/dialogue", json={"messages": bad})
                assert response.status_code == 400

    asyncio.run(exercise())


def test_graph_and_evidence_follow_the_same_turn():
    async def exercise():
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:

            async def step(*messages):
                response = await client.post(
                    "/api/dialogue", json={"messages": messages}
                )
                assert response.status_code == 200
                return response.json()["current"]

            endpoint = "/api/graph/labor_rights"
            full = (await client.get(endpoint)).json()
            assert len(full["nodes"]) == 1738 and len(full["links"]) == 4963
            assert (await client.get("/api/graph/not_registered")).status_code == 404
            assert (await client.get("/graph.js")).status_code == 200
            old = await step("我没签合同")
            assert len(old["evidence_graph"]["links"]) == 2
            turn = await step("我没签合同", "不对，签过，但公司没给我一份")
            graph = turn["evidence_graph"]
            names = {n["id"]: n["name"] for n in graph["nodes"]}
            assert {names[n] for n in turn["support_ids"]} == {"劳动合同法第十六条"}
            assert {n["name"] for n in turn["evidence"]} == {
                "劳动合同法第十六条",
                "劳动合同法第八十一条",
            }
            assert set(old["support_ids"]).isdisjoint(names)
            assert all(e in full["links"] for e in graph["links"])
            assert {
                (names[e["left"]], e["predicate"], names[e["right"]])
                for e in graph["links"]
            } == {
                ("已签未取得文本", "REFERENCES", "劳动合同法第十六条"),
                ("已签未取得文本", "REFERENCES", "劳动合同法第八十一条"),
                ("劳动合同法第十六条", "PART_OF", "劳动合同法"),
                ("劳动合同法第八十一条", "PART_OF", "劳动合同法"),
            }
            for messages in [
                ["我没有合同"],
                ["我没有合同", "不清楚"],
                ["我没签合同", "老板让我下个月不用来了"],
                ["我没签合同", "我签了合同但我没签合同"],
                ["我没签合同", "我没签租房合同"],
            ]:
                empty = await step(*messages)
                assert not empty["evidence"] and not empty["support_ids"]
                assert empty["evidence_graph"] == {"nodes": [], "links": []}
            assert (await client.get(endpoint)).json() == full

    asyncio.run(exercise())
