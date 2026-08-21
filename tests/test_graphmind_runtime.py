from typing import ClassVar

from graphmind_runtime import GraphMindRuntime


class FakeEngine:
    PROFILES: ClassVar[dict[str, dict[str, str]]] = {
        "BERT": {
            "name": "BERT",
            "type": "Model",
            "description": "BERT 是基于 Transformer 编码器的双向预训练语言模型。",
            "characteristics": "双向上下文表示与掩码语言模型预训练",
        },
        "Transformer": {
            "name": "Transformer",
            "type": "Model",
            "description": "Transformer 是以自注意力为核心的序列建模架构。",
            "characteristics": "并行计算与长距离依赖建模",
        },
    }

    def search_entities(self, query, limit=5):
        return [self.PROFILES[query]] if query in self.PROFILES else []

    def get_entity_subgraph(self, entity, depth=1, limit=30):
        if entity not in self.PROFILES:
            return {"nodes": [], "links": []}
        nodes = [
            {"id": "BERT", **self.PROFILES["BERT"]},
            {"id": "Transformer", **self.PROFILES["Transformer"]},
        ]
        return {
            "nodes": nodes,
            "links": [
                {"source": "BERT", "target": "Transformer", "relation": "BASED_ON"}
            ],
        }

    def find_relation_path(self, source, target, max_hops=4):
        if {source, target} != {"BERT", "Transformer"}:
            return {"nodes": [], "links": []}
        return self.get_entity_subgraph("BERT")

    def semantic_search(self, question, limit=6):
        matches = []
        for profile in self.PROFILES.values():
            if profile["name"].lower() in question.lower():
                matches.append({**profile, "score": 0.88})
        return matches[:limit]

    def general_knowledge_fallback(
        self, question, entities, intent, current_answer, allow_llm=True
    ):
        if "参数量" in question:
            return "通识上常见的 BERT Base 约为 1.1 亿参数，但具体版本应以模型卡为准。"
        return current_answer or "通识中暂未找到可确认的说明。"


def raw_response(answer, entities, intent):
    return {
        "answer": answer,
        "entities": entities,
        "relations": [],
        "intent": intent,
        "matched_nodes": entities,
    }


def test_relation_question_returns_path_citation_and_trace():
    runtime = GraphMindRuntime(FakeEngine())

    result = runtime.enrich_response(
        "BERT 和 Transformer 是什么关系？",
        raw_response("BERT 基于 Transformer。", ["BERT", "Transformer"], "related"),
    )

    assert result["status"] == "grounded"
    assert result["stop_reason"] == "evidence_sufficient"
    assert any(item["kind"] == "path" for item in result["citations"])
    assert result["evidence_graph"]["links"][0]["relation"] == "BASED_ON"
    assert "[E1]" in result["answer"]
    assert {step["stage"] for step in result["tool_trace"]} >= {"plan", "tool", "gate"}


def test_definition_question_accepts_entity_description():
    runtime = GraphMindRuntime(FakeEngine())

    result = runtime.enrich_response(
        "什么是 BERT？",
        raw_response("BERT 是一种预训练语言模型。", ["BERT"], "definition"),
    )

    assert result["status"] == "grounded"
    assert result["evidence_score"] >= 0.8
    assert result["citations"][0]["source"].startswith("neo4j://node/")


def test_unknown_property_is_answered_as_labelled_mixed_knowledge():
    runtime = GraphMindRuntime(FakeEngine())

    result = runtime.enrich_response(
        "BERT 的参数量是多少？",
        raw_response("BERT 有很多参数。", ["BERT"], "general"),
    )

    assert result["status"] == "mixed"
    assert result["citations"]
    assert "不是由当前知识图谱证据直接支持" in result["answer"]
    assert "1.1 亿参数" in result["answer"]


def test_unknown_entity_is_answered_as_labelled_general_knowledge():
    runtime = GraphMindRuntime(FakeEngine())

    result = runtime.enrich_response(
        "什么是并不存在的模型 XQZ？",
        raw_response("无法确认。", [], "definition"),
    )

    assert result["status"] == "general_knowledge"
    assert result["evidence_graph"] == {"nodes": [], "links": []}
    assert "不是由当前知识图谱证据直接支持" in result["answer"]


def test_plan_uses_bounded_path_and_multi_hop_tools():
    runtime = GraphMindRuntime(FakeEngine())

    plan = runtime.plan(
        "BERT 和 Transformer 的路径分别是什么？",
        ["BERT", "Transformer"],
        "related",
    )

    names = [call["name"] for call in plan]
    assert "find_relation_path" in names
    assert "multi_hop_query" in names
    assert names[-1] == "semantic_search"
    assert len(plan) <= 8
