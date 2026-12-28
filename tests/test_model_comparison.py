"""Paired model comparison tests use only fixed offline results and fake clients."""

import json
import sys
from types import SimpleNamespace

import pytest

from evaluation import model_comparison as mc


class Fake:
    def __init__(self, choices):
        self.choices = iter(choices)
        self.messages = []

    def complete(self, messages, *, max_tokens):
        assert max_tokens == 64
        self.messages.append(messages)
        text = next(self.choices)
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(
            text=text, model="demo", input_tokens=20, output_tokens=4
        )


def test_dry_run_reproduces_holdout_without_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr(
        mc, "CloudModel", lambda *_: pytest.fail("network adapter loaded")
    )
    target = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["cli", "--limit", "40", "--output", str(target)])
    mc.main()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["status"] == "dry_run"
    assert data["calls_per_provider"] == 72
    assert len(data["rows"]) == 80
    for mode, hits, ceiling in (("vector", 21, 25), ("balanced", 19, 26)):
        assert data["summary"][mode] == {
            "n": 40,
            "original_hits": hits,
            "top3_hits": ceiling,
            "providers": {},
        }
    with pytest.raises(SystemExit):
        mc.main()  # Existing report remains untouched.


def test_same_candidates_no_labels_and_no_untrusted_text_in_report():
    report, prompts = mc.prepare(2)
    assert [r["id"] for r in report["rows"]] == ["H08", "H08", "H26", "H26"]
    for messages in prompts.values():
        s = json.dumps(messages, ensure_ascii=False)
        assert "labor:44" not in s and "housing:17" not in s and "gold" not in s
    a = Fake(["0", "2", "3", "arbitrary model payload"])
    b = Fake(["1", "1", "1", "1"])
    mc.evaluate(report, prompts, {"a": a, "b": b})
    assert a.messages == b.messages == list(prompts.values())
    assert report["status"] == "complete"
    assert "arbitrary model payload" not in json.dumps(report)
    for mode, gain in (("vector", "H26"), ("balanced", "H08")):
        result = report["summary"][mode]["providers"]["a"]
        assert result["score"] == {
            "hits": 1,
            "rate": 0.5,
            "gains": [gain],
            "losses": [],
        }
        assert result["input_tokens"] == 40 and result["output_tokens"] == 8
        assert result["mean_latency_ms"] >= 0
    assert report["rows"][0]["results"]["a"]["status"] == "abstained"
    assert report["rows"][-1]["results"]["a"]["status"] == "invalid"


def test_failure_stops_provider_and_suppresses_partial_score():
    report, prompts = mc.prepare(2)
    error = mc.CloudError("auth")
    error.args = ("sensitive detail",)
    a = Fake(["bad", error])
    b = Fake(["bad"] * 4)
    mc.evaluate(report, prompts, {"a": a, "b": b})
    assert len(a.messages) == 2 and len(b.messages) == 4
    assert report["status"] == "incomplete" and report["errors"] == {"a": "auth"}
    assert "sensitive detail" not in json.dumps(report)
    for summary in report["summary"].values():
        assert summary["providers"]["a"]["score"] is None
        assert summary["providers"]["b"]["score"]["hits"] == 0


def test_missing_second_key_prevents_first_call(monkeypatch, capsys):
    a = Fake([])

    def factory(name):
        if name == list(mc.PROVIDERS)[1]:
            raise ValueError("secret text")
        return a

    monkeypatch.setattr(mc, "CloudModel", factory)
    monkeypatch.setattr(sys, "argv", ["cli", "--live"])
    with pytest.raises(SystemExit) as exc:
        mc.main()
    assert exc.value.code == 2 and not a.messages
    assert "secret text" not in capsys.readouterr().err
