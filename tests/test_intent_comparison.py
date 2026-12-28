"""Exercise intent evaluation with synthetic provider responses only."""

import json
import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation import intent_comparison as bench


def answer(text):
    return SimpleNamespace(
        text=text, input_tokens=10, output_tokens=1, model="test-model"
    )


def test_offline_rule_baseline_and_fixture_coverage(monkeypatch):
    constructor = Mock(side_effect=AssertionError("unexpected cloud adapter"))
    monkeypatch.setattr(bench, "CloudModel", constructor)
    report = bench.run()
    assert not report["live"] and report["providers"] == {}
    rows = report["rules"]["rows"]
    assert len({r["id"] for r in rows}) == len({r["question"] for r in rows}) == 24
    assert Counter(r["gold"] for r in rows) == {
        **dict.fromkeys(bench.OPTIONS, 4),
        "NONE": 8,
    }
    assert report["rules"]["all"]["n"] == len(rows)
    assert rows[0]["status"] == "out_of_scope"
    assert rows[3]["prediction"] == "injury"
    constructor.assert_not_called()


def test_paired_live_same_prompts_invalid_is_not_refusal(monkeypatch):
    models = {provider: Mock() for provider in bench.PROVIDERS}
    for model in models.values():
        model.complete.side_effect = [
            answer(" overtime\n"),
            answer("NONE"),
            answer("NONE 改写内容不能保存"),
            answer("leave"),
        ]
    monkeypatch.setattr(bench, "CloudModel", models.__getitem__)
    report = bench.run(live=True)
    assert report["limit"] == 4
    assert set(report["providers"]) == {"openai", "siliconflow"}
    assert "改写内容不能保存" not in json.dumps(report, ensure_ascii=False)
    for name, result in report["providers"].items():
        assert result["error"] is None
        assert result["all"] == {
            "n": 4,
            "correct": 1,
            "invalid": 1,
            "should_reject": 1,
            "correct_rejections": 0,
            "wrong_suggestions": 1,
            "correct_suggestions": 1,
        }
        assert result["eligible_for_suggestion"]["n"] == 3
        assert result["totals"]["input_tokens"] == 40
        assert result["totals"]["output_tokens"] == 4
        assert result["totals"]["latency_ms"] >= 0
        calls = models[name].complete.call_args_list
        assert len(calls) == 4
        for call, (_, _, text) in zip(calls, bench.CASES):
            assert call.args[0] == bench.build_messages(text, bench.OPTIONS)
            assert call.kwargs == {"max_tokens": 16}


def test_missing_second_key_prevents_all_requests(monkeypatch):
    client = Mock()
    factory = Mock(side_effect=[client, ValueError("missing credential")])
    monkeypatch.setattr(bench, "CloudModel", factory)
    with pytest.raises(ValueError, match="missing credential"):
        bench.run(live=True)
    client.complete.assert_not_called()


def test_partial_failure_no_retry_or_misleading_score(monkeypatch, tmp_path):
    client = Mock()
    client.complete.side_effect = [answer("NONE"), bench.CloudError("timeout")]
    factory = Mock(return_value=client)
    monkeypatch.setattr(bench, "CloudModel", factory)
    path = tmp_path / "logs" / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "intent_comparison",
            "--live",
            "--provider",
            "openai",
            "--output",
            str(path),
        ],
    )
    with pytest.raises(SystemExit, match="timeout"):
        bench.main()
    factory.assert_called_once_with("openai")
    assert client.complete.call_count == 2
    result = json.loads(path.read_text(encoding="utf-8"))["providers"]["openai"]
    assert result["completed"] == 1
    assert result["error"] == {"id": "I02", "code": "timeout"}
    assert result["all"] is None and result["eligible_for_suggestion"] is None


@pytest.mark.parametrize("limit", [-1, 0, len(bench.CASES) + 1])
def test_limit_checked_before_live_calls(limit, monkeypatch):
    factory = Mock()
    monkeypatch.setattr(bench, "CloudModel", factory)
    with pytest.raises(ValueError, match="limit"):
        bench.run(live=True, limit=limit)
    factory.assert_not_called()
