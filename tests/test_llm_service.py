from typing import Any

import llm_service
from llm_service import AnthropicProvider, LLMProvider, LLMService


class CapturingProvider(LLMProvider):
    def __init__(self, response: str) -> None:
        self.response = response
        self.messages: list[dict[str, str]] = []

    def chat(self, messages, **kwargs):
        self.messages = messages
        return self.response

    def is_available(self):
        return True


def service_with(provider: LLMProvider) -> LLMService:
    service = object.__new__(LLMService)
    service.provider = provider
    return service


def test_anthropic_provider_forwards_non_system_messages(monkeypatch):
    captured: dict[str, Any] = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"content": [{"text": "ok"}]}

    def fake_post(url, headers, json, timeout):
        captured.update({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr(llm_service.requests, "post", fake_post)
    provider = AnthropicProvider(api_key="test-key")

    result = provider.chat(
        [
            {"role": "system", "content": "grounded only"},
            {"role": "user", "content": "What is BERT?"},
        ]
    )

    assert result == "ok"
    assert captured["json"]["system"] == "grounded only"
    assert captured["json"]["messages"] == [
        {"role": "user", "content": "What is BERT?"}
    ]


def test_knowledge_extraction_uses_extraction_prompt_without_undefined_variables():
    provider = CapturingProvider(
        '{"entities":[{"name":"BERT","type":"Model","description":"model"}],'
        '"relations":[]}'
    )
    service = service_with(provider)

    result = service.extract_entities_and_relations("BERT is a model")

    assert result["entities"][0]["name"] == "BERT"
    assert "知识图谱构建专家" in provider.messages[0]["content"]
    assert "意图理解模块" not in provider.messages[0]["content"]


def test_answer_prompt_requires_clear_graph_and_general_knowledge_separation():
    provider = CapturingProvider("通识补充（非图谱证据）：约 1.1 亿参数。")
    service = service_with(provider)

    service.generate_answer(
        "BERT 的参数量是多少？",
        query_results=[{"name": "BERT", "description": "双向预训练模型"}],
        entities=["BERT"],
        hit_entities=["BERT"],
        missing_entities=[],
    )

    prompt = provider.messages[0]["content"]
    assert "可以用通识知识补充" in prompt
    assert "非图谱证据" in prompt
    assert "不得把通识补充伪装成图谱结论" in prompt


def test_general_knowledge_lane_does_not_claim_graph_provenance():
    provider = CapturingProvider("BERT Base 常见版本约为 1.1 亿参数。")
    service = service_with(provider)

    answer = service.generate_general_knowledge_answer(
        "BERT 的参数量是多少？", ["BERT"]
    )

    assert "1.1 亿参数" in answer
    prompt = provider.messages[0]["content"]
    assert "不要声称内容来自知识图谱" in prompt
    assert "不要编造引用" in prompt
