"""No paid calls. Exercise the production transport and loopback server with fixtures."""

import io
import json
from http.client import HTTPConnection
from threading import Thread
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from graphmind.cloud import CloudError, CloudModel, _NoRedirect
from graphmind.domains import LOADERS, RETRIEVERS, labor_demo
from graphmind.knowledge import build
from graphmind.presentation import make_server, render
from graphmind.query import Index
from graphmind.selection import build_messages, parse_selection


def sample(text="1", finish="stop"):
    return io.BytesIO(
        json.dumps(
            {
                "model": "test-v1",
                "choices": [{"message": {"content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": 24, "completion_tokens": 1},
            }
        ).encode()
    )


@pytest.mark.parametrize(
    "name,host", [("openai", "api.openai.com"), ("siliconflow", "api.siliconflow.cn")]
)
def test_transport(monkeypatch, name, host):
    monkeypatch.setenv(name.upper() + "_API_KEY", "dummy-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/")
    monkeypatch.setenv("OPENAI_MODEL", "legacy")
    client = CloudModel(name)
    fake = Mock(return_value=sample())
    monkeypatch.setattr(client._http, "open", fake)
    answer = client.complete(build_messages("问题", [("资料", "文" * 501)]))
    request = fake.call_args.args[0]
    assert request.full_url == "https://" + host + "/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer dummy-value"
    assert "Authorization" not in request.headers
    assert _NoRedirect().redirect_request() is None
    body = json.loads(request.data)
    assert (
        json.loads(body["messages"][1]["content"])["candidates"][0]["excerpt"]
        == "文" * 500
    )
    assert "dummy-value" not in str(body) and body["model"] != "legacy"
    assert (
        answer.text == "1" and answer.input_tokens == 24 and answer.output_tokens == 1
    )
    if name == "openai":
        assert not body["store"] and body["max_completion_tokens"] == 64
        assert "enable_thinking" not in body
    else:
        assert not body["enable_thinking"] and body["max_tokens"] == 64
        assert "store" not in body


def test_redacted_failure(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-value")
    client = CloudModel("openai")
    for effect, code in [
        (HTTPError("invalid", 401, "dummy-value", {}, None), "http_401"),
        (TimeoutError("dummy-value"), "transport"),
        (sample(finish="length"), "incomplete"),
        (io.BytesIO(b"<html>dummy-value"), "malformed"),
        (io.BytesIO(b"x" * 65537), "oversize"),
    ]:
        fake = Mock(side_effect=[effect])
        monkeypatch.setattr(client._http, "open", fake)
        with pytest.raises(CloudError) as error:
            client.complete([])
        assert str(error.value) == code and fake.call_count == 1


def test_single_number_only():
    assert [
        parse_selection(s, 2)
        for s in ("0", "1\n", "2", "3", "01", "1.解释", "１", None)
    ] == [0, 1, 2, None, None, None, None, None]


def test_selection_is_isolated(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-value")
    client = CloudModel("openai")
    fake = Mock(
        side_effect=[sample("1"), sample("2.解释"), sample("0"), TimeoutError()]
    )
    monkeypatch.setattr(client._http, "open", fake)
    index = Index(build(LOADERS[labor_demo.DOMAIN]()))
    retriever = RETRIEVERS[labor_demo.DOMAIN](index)
    html = render(
        index, retriever, labor_demo, live=True, model=client.model, cloud="openai"
    )
    assert "dummy-value" not in html
    with make_server(
        index, retriever, html, 0, client, labor_demo.model_options()
    ) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def send(path, texts):
            conn = HTTPConnection(*server.server_address, timeout=5)
            conn.request(
                "POST",
                "/api/" + path,
                json.dumps(
                    {
                        "messages": texts,
                        "domain": labor_demo.DOMAIN,
                        "candidates": ["untrusted"],
                    }
                ),
                {
                    "Content-Type": "application/json",
                    "Origin": f"http://127.0.0.1:{server.server_port}",
                },
            )
            r = conn.getresponse()
            obj = json.loads(r.read())
            conn.close()
            return r.status, obj

        try:
            prompt = ["周日是我的休息日，公司叫我去加班又没法补休，工资最低给几倍？"]
            old = send("dialogue", prompt)
            assert old[0] == 200
            assert send("select", prompt + ["是休息日"])[0] == 409
            assert not fake.called
            for p in [1, None, 0]:
                status, data = send("select", prompt)
                assert status == 200 and data["position"] == p
                assert len(data["titles"]) == 3
                assert b"untrusted" not in fake.call_args.args[0].data
            assert send("select", prompt) == (502, {})
            assert send("dialogue", prompt) == old and fake.call_count == 4
        finally:
            server.shutdown()
            worker.join()


def test_intent_report_matches_offline_run():
    from pathlib import Path

    from evaluation.intent_comparison import run

    stored = Path(__file__).resolve().parents[1] / "evaluation" / "intent_results.json"
    assert json.loads(stored.read_text(encoding="utf-8")) == run()


@pytest.mark.parametrize("provider", ["openai", "siliconflow"])
def test_key_is_required_even_with_configured_model(monkeypatch, provider):
    monkeypatch.delenv(provider.upper() + "_API_KEY", raising=False)
    with pytest.raises(ValueError, match=provider.upper() + "_API_KEY"):
        CloudModel(provider)
