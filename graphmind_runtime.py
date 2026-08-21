"""GraphMind agent runtime built on top of the existing KBQA engine.

The runtime deliberately owns orchestration and evidence policy while the
existing engine remains responsible for entity linking, Neo4j access, session
memory, answer formatting, and optional LLM calls.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar


class GraphMindRuntime:
    """Plan bounded tools and attach grounded evidence to a KBQA response."""

    TOOL_DEFINITIONS: ClassVar[list[dict[str, Any]]] = [
        {
            "name": "search_entity",
            "description": "Resolve an entity name or alias and retrieve its graph properties.",
            "input_schema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "get_neighbors",
            "description": "Retrieve a bounded one-hop evidence subgraph.",
            "input_schema": {
                "type": "object",
                "properties": {"entity": {"type": "string"}},
                "required": ["entity"],
            },
        },
        {
            "name": "find_relation_path",
            "description": "Find an explainable path between two graph entities.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "max_hops": {"type": "integer", "minimum": 1, "maximum": 4},
                },
                "required": ["source", "target"],
            },
        },
        {
            "name": "multi_hop_query",
            "description": "Expand a bounded two-hop evidence subgraph around an entity.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "max_hops": {"type": "integer", "minimum": 1, "maximum": 2},
                    "limit": {"type": "integer", "minimum": 5, "maximum": 60},
                },
                "required": ["entity"],
            },
        },
        {
            "name": "semantic_search",
            "description": "Retrieve semantically related graph-node descriptions.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 8},
                },
                "required": ["query"],
            },
        },
    ]

    EXPECTED_RELATIONS: ClassVar[dict[str, set[str]]] = {
        "application": {"APPLIED_TO", "SUPPORTS", "USES"},
        "evolution": {"EVOLVED_FROM", "IS_SUBCLASS_OF", "IS_PART_OF"},
        "inventor": {"DEVELOPED_BY", "INVENTED_BY", "PUBLISHED_BY", "WORKS_FOR"},
        "contains": {"CONTAINS", "USES", "IS_PART_OF"},
        "related": {"RELATED_TO"},
    }
    MULTI_HOP_MARKERS = ("哪些", "并且", "同时", "多跳", "路径", "分别", "which", " and ")
    DEFINITION_MARKERS = ("什么是", "是什么", "介绍", "解释", "define", "what is")
    STOP_TERMS: ClassVar[set[str]] = {
        "什么",
        "怎么",
        "如何",
        "哪些",
        "是否",
        "这个",
        "那个",
        "它们",
        "它的",
        "可以",
        "相关",
        "关系",
        "请问",
        "一下",
        "模型",
        "方法",
        "技术",
        "what",
        "which",
        "with",
        "about",
    }

    def __init__(self, engine: Any, max_evidence: int = 8) -> None:
        self.engine = engine
        self.max_evidence = max(1, min(max_evidence, 12))

    @classmethod
    def tool_definitions(cls) -> list[dict[str, Any]]:
        return cls.TOOL_DEFINITIONS

    def enrich_response(
        self,
        question: str,
        response: dict[str, Any],
    ) -> dict[str, Any]:
        entities = self._unique_strings(response.get("entities") or [])[:4]
        intent = str(response.get("intent") or "general")
        plan = self.plan(question, entities, intent)
        trace: list[dict[str, Any]] = [
            {
                "stage": "plan",
                "summary": f"Planned {len(plan)} bounded tool calls",
                "detail": {"tools": [call["name"] for call in plan], "intent": intent},
            }
        ]

        evidence: list[dict[str, Any]] = []
        for call in plan:
            started = time.perf_counter()
            try:
                items = self.execute(call)
                evidence.extend(items)
                error = None
            except Exception as exc:  # noqa: BLE001 - tool isolation is intentional
                items = []
                error = f"{type(exc).__name__}: {exc}"
            trace.append(
                {
                    "stage": "tool",
                    "summary": f"{call['name']}: {len(items)} evidence items",
                    "detail": {
                        "arguments": call["arguments"],
                        "reason": call["reason"],
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        "error": error,
                    },
                }
            )

        evidence = self._fuse_evidence(evidence)
        accepted, gate_reason = self.select_grounded_evidence(
            question=question,
            entities=entities,
            intent=intent,
            evidence=evidence,
        )
        grounded = bool(accepted)
        trace.append(
            {
                "stage": "gate",
                "summary": "Evidence accepted" if grounded else "Evidence rejected",
                "detail": {
                    "reason": gate_reason,
                    "retrieved": len(evidence),
                    "accepted": len(accepted),
                },
            }
        )

        if not grounded:
            rewritten = self._rewrite_query(question, entities)
            if rewritten != question:
                retry_call = {
                    "name": "semantic_search",
                    "arguments": {"query": rewritten, "limit": 6},
                    "reason": "Evidence Gate requested one bounded semantic retry",
                }
                try:
                    retry_items = self.execute(retry_call)
                    retry_error = None
                except Exception as exc:  # noqa: BLE001 - retry must not abort the answer
                    retry_items = []
                    retry_error = f"{type(exc).__name__}: {exc}"
                evidence = self._fuse_evidence([*evidence, *retry_items])
                accepted, gate_reason = self.select_grounded_evidence(
                    question=rewritten,
                    entities=entities,
                    intent=intent,
                    evidence=evidence,
                )
                grounded = bool(accepted)
                trace.append(
                    {
                        "stage": "rewrite",
                        "summary": "Retried with a cleaned evidence query",
                        "detail": {
                            "query": rewritten,
                            "accepted": len(accepted),
                            "reason": gate_reason,
                            "error": retry_error,
                        },
                    }
                )

        accepted = accepted[: self.max_evidence]
        accepted = [dict(item, id=f"E{index}") for index, item in enumerate(accepted, 1)]
        if grounded:
            answer = str(response.get("answer") or "").strip()
            citation_suffix = " ".join(f"[{item['id']}]" for item in accepted[:4])
            if answer and citation_suffix and not re.search(r"\[E\d+\]", answer):
                response["answer"] = f"{answer}\n\n证据：{citation_suffix}"
            response["status"] = "grounded"
            response["stop_reason"] = "evidence_sufficient"
            response["knowledge_notice"] = None
        else:
            fallback_answer = str(response.get("answer") or "").strip()
            fallback_error = None
            fallback_available = bool(response.get("_general_knowledge_ready"))
            fallback = getattr(self.engine, "general_knowledge_fallback", None)
            if callable(fallback) and not response.get("_general_knowledge_ready"):
                try:
                    fallback_result = fallback(
                        question=question,
                        entities=entities,
                        intent=intent,
                        current_answer=fallback_answer,
                        allow_llm=response.get("_agent_mode") != "rule",
                    )
                    if isinstance(fallback_result, dict):
                        fallback_answer = str(fallback_result.get("answer") or "").strip()
                        fallback_available = bool(fallback_result.get("available"))
                    else:
                        fallback_answer = str(fallback_result or "").strip()
                        fallback_available = bool(fallback_answer)
                except Exception as exc:  # noqa: BLE001 - fallback remains optional
                    fallback_error = f"{type(exc).__name__}: {exc}"

            context_items = [
                item
                for item in evidence
                if item.get("kind") in {"entity", "text"}
                and float(item.get("score") or 0.0) >= 0.55
            ][:2]
            accepted = [
                dict(item, id=f"E{index}") for index, item in enumerate(context_items, 1)
            ]
            has_graph_context = bool(accepted)
            if fallback_available:
                notice = (
                    "⚠️ 以下包含通识知识补充，不是由当前知识图谱证据直接支持，"
                    "内容可能不准确或已过时，请结合权威资料核验。"
                )
            else:
                notice = (
                    "⚠️ 当前图谱证据不足，且未配置可用的大模型通识回答服务；"
                    "下面仅保留现有检索说明。"
                )
            if not fallback_answer:
                fallback_answer = "当前未获得可用的通识回答，请补充资料来源后再试。"
            response["answer"] = (
                fallback_answer
                if "不是由当前知识图谱证据直接支持" in fallback_answer
                else f"{notice}\n\n{fallback_answer}"
            )
            if fallback_available:
                response["status"] = "mixed" if has_graph_context else "general_knowledge"
                response["stop_reason"] = (
                    "graph_context_plus_general_knowledge"
                    if has_graph_context
                    else "general_knowledge_fallback"
                )
            else:
                response["status"] = (
                    "graph_context_only" if has_graph_context else "general_knowledge_unavailable"
                )
                response["stop_reason"] = "general_knowledge_provider_unavailable"
            response["knowledge_notice"] = notice
            trace.append(
                {
                    "stage": "fallback",
                    "summary": "Used clearly labelled general knowledge",
                    "detail": {
                        "graph_context_items": len(accepted),
                        "general_knowledge_available": fallback_available,
                        "error": fallback_error,
                    },
                }
            )

        response["citations"] = [self._citation(item) for item in accepted]
        response["evidence_graph"] = self._evidence_graph(accepted)
        response["tool_trace"] = trace
        response["evidence_score"] = round(
            sum(item["score"] for item in accepted) / len(accepted), 3
        ) if accepted else 0.0
        return response

    def plan(self, question: str, entities: Sequence[str], intent: str) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        for entity in entities[:4]:
            calls.append(
                {
                    "name": "search_entity",
                    "arguments": {"query": entity},
                    "reason": f"Resolve {entity} to graph properties",
                }
            )

        lower = f" {question.lower()} "
        multi_hop = any(marker in lower for marker in self.MULTI_HOP_MARKERS)
        if len(entities) >= 2 and (intent in {"related", "comparison"} or multi_hop):
            target = entities[-1]
            for source in entities[:-1][:3]:
                calls.append(
                    {
                        "name": "find_relation_path",
                        "arguments": {"source": source, "target": target, "max_hops": 4},
                        "reason": f"Find an explainable path from {source} to {target}",
                    }
                )

        if multi_hop and entities:
            for entity in entities[:2]:
                calls.append(
                    {
                        "name": "multi_hop_query",
                        "arguments": {"entity": entity, "max_hops": 2, "limit": 40},
                        "reason": f"Expand a bounded multi-hop subgraph around {entity}",
                    }
                )
        else:
            for entity in entities[:2]:
                calls.append(
                    {
                        "name": "get_neighbors",
                        "arguments": {"entity": entity},
                        "reason": f"Retrieve direct graph evidence around {entity}",
                    }
                )

        calls.append(
            {
                "name": "semantic_search",
                "arguments": {"query": question, "limit": 6},
                "reason": "Retrieve descriptive evidence beyond explicit entity matches",
            }
        )
        return calls

    def execute(self, call: dict[str, Any]) -> list[dict[str, Any]]:
        name = call["name"]
        arguments = call.get("arguments") or {}
        if name == "search_entity":
            return self._entity_evidence(str(arguments["query"]))
        if name == "get_neighbors":
            payload = self.engine.get_entity_subgraph(
                str(arguments["entity"]), depth=1, limit=30
            )
            return self._graph_evidence(payload, kind="relation", score=0.82)
        if name == "find_relation_path":
            hops = max(1, min(int(arguments.get("max_hops", 4)), 4))
            payload = self.engine.find_relation_path(
                str(arguments["source"]), str(arguments["target"]), max_hops=hops
            )
            return self._graph_evidence(payload, kind="path", score=0.96)
        if name == "multi_hop_query":
            hops = max(1, min(int(arguments.get("max_hops", 2)), 2))
            limit = max(5, min(int(arguments.get("limit", 40)), 60))
            payload = self.engine.get_entity_subgraph(
                str(arguments["entity"]), depth=hops, limit=limit
            )
            return self._graph_evidence(payload, kind="path", score=0.72)
        if name == "semantic_search":
            limit = max(1, min(int(arguments.get("limit", 6)), 8))
            return [
                {
                    "kind": "text",
                    "content": self._profile_content(item),
                    "score": min(1.0, float(item.get("score") or 0.0)),
                    "source": f"semantic://node/{item.get('name', '')}",
                    "nodes": [self._profile_node(item)],
                    "links": [],
                    "relation": None,
                }
                for item in self.engine.semantic_search(str(arguments["query"]), limit=limit)
            ]
        raise ValueError(f"Unknown tool: {name}")

    def select_grounded_evidence(
        self,
        question: str,
        entities: Sequence[str],
        intent: str,
        evidence: Sequence[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], str]:
        ranked = sorted(evidence, key=lambda item: float(item.get("score") or 0.0), reverse=True)
        if not ranked:
            return [], "no evidence was retrieved"

        expected = self.EXPECTED_RELATIONS.get(intent, set())
        if intent in {"related", "comparison"}:
            paths = [item for item in ranked if item.get("kind") == "path" and item.get("links")]
            if paths:
                return paths[: self.max_evidence], "an entity-to-entity path was found"

        if expected:
            relation_hits = [
                item for item in ranked if str(item.get("relation") or "").upper() in expected
            ]
            if relation_hits:
                return relation_hits[: self.max_evidence], f"matched intent relations: {sorted(expected)}"

        lower_question = question.lower()
        if intent == "definition" or any(marker in lower_question for marker in self.DEFINITION_MARKERS):
            definitions = [
                item
                for item in ranked
                if item.get("kind") in {"entity", "text"}
                and len(str(item.get("content") or "")) >= 18
                and float(item.get("score") or 0.0) >= 0.55
            ]
            if definitions:
                return definitions[:3], "entity definition evidence was found"

        property_markers = {
            "formula": ("公式", "表达式", "计算", "formula", "equation"),
            "characteristic": ("特点", "特性", "优点", "缺点", "优势", "局限", "characteristic"),
        }
        if intent in property_markers:
            markers = property_markers[intent]
            property_hits = [
                item
                for item in ranked
                if any(marker in str(item.get("content") or "").lower() for marker in markers)
            ]
            if property_hits:
                return property_hits[:3], f"matched the requested {intent} property"

        relevant = []
        for item in ranked:
            relevance = self._relevance(question, str(item.get("content") or ""), entities)
            if relevance >= 0.16 and float(item.get("score") or 0.0) >= 0.4:
                relevant.append(dict(item, relevance=round(relevance, 3)))
        if len(relevant) >= 2:
            return relevant[: self.max_evidence], "multiple query-relevant evidence items were found"
        return [], "retrieved evidence does not cover the requested relation or property"

    def _entity_evidence(self, query: str) -> list[dict[str, Any]]:
        results = self.engine.search_entities(query, limit=5)
        evidence = []
        for item in results:
            exact = str(item.get("name") or "").lower() == query.lower()
            evidence.append(
                {
                    "kind": "entity",
                    "content": self._profile_content(item),
                    "score": 0.92 if exact else 0.68,
                    "source": f"neo4j://node/{item.get('name', '')}",
                    "nodes": [self._profile_node(item)],
                    "links": [],
                    "relation": None,
                }
            )
        return evidence

    def _graph_evidence(
        self, payload: dict[str, Any], kind: str, score: float
    ) -> list[dict[str, Any]]:
        nodes = payload.get("nodes") or []
        links = payload.get("links") or []
        by_id = {str(node.get("id")): node for node in nodes}
        evidence = []
        for link in links:
            source_node = by_id.get(str(link.get("source")))
            target_node = by_id.get(str(link.get("target")))
            if not source_node or not target_node:
                continue
            relation = str(link.get("relation") or link.get("value") or "RELATED_TO")
            source_name = str(source_node.get("name") or link.get("source"))
            target_name = str(target_node.get("name") or link.get("target"))
            normalised_link = {
                "source": source_name,
                "target": target_name,
                "relation": relation,
            }
            evidence.append(
                {
                    "kind": kind,
                    "content": f"{source_name} -[{relation}]-> {target_name}",
                    "score": score,
                    "source": f"neo4j://edge/{source_name}/{relation}/{target_name}",
                    "nodes": [self._profile_node(source_node), self._profile_node(target_node)],
                    "links": [normalised_link],
                    "relation": relation,
                }
            )
        return evidence

    @staticmethod
    def _profile_node(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": str(item.get("id") or item.get("name") or ""),
            "name": str(item.get("name") or ""),
            "type": str(item.get("type") or item.get("category") or "Concept"),
            "description": str(item.get("description") or "")[:500],
        }

    @staticmethod
    def _profile_content(item: dict[str, Any]) -> str:
        fields = [
            f"{item.get('name', '')}（{item.get('type') or item.get('category') or 'Concept'}）",
            str(item.get("description") or ""),
            str(item.get("characteristics") or ""),
            str(item.get("formula") or ""),
        ]
        return "：".join(part.strip() for part in fields if part and part.strip())[:900]

    @staticmethod
    def _unique_strings(values: Iterable[Any]) -> list[str]:
        result = []
        seen = set()
        for raw in values:
            value = str(raw or "").strip()
            key = value.lower()
            if value and key not in seen:
                seen.add(key)
                result.append(value)
        return result

    def _fuse_evidence(self, evidence: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        by_source: dict[str, dict[str, Any]] = {}
        for item in evidence:
            source = str(item.get("source") or "")
            previous = by_source.get(source)
            if previous is None or float(item.get("score") or 0.0) > float(
                previous.get("score") or 0.0
            ):
                by_source[source] = item
        return sorted(
            by_source.values(), key=lambda item: float(item.get("score") or 0.0), reverse=True
        )

    @classmethod
    def _tokens(cls, text: str) -> set:
        lowered = (text or "").lower()
        tokens = set(re.findall(r"[a-z][a-z0-9_+.-]{2,}", lowered))
        for chunk in re.findall(r"[\u4e00-\u9fff]+", lowered):
            if len(chunk) == 1:
                tokens.add(chunk)
            else:
                tokens.update(chunk[index : index + 2] for index in range(len(chunk) - 1))
        return {token for token in tokens if token not in cls.STOP_TERMS}

    @classmethod
    def _relevance(cls, question: str, content: str, entities: Sequence[str]) -> float:
        stripped_question = question
        stripped_content = content
        for entity in sorted(entities, key=len, reverse=True):
            stripped_question = re.sub(re.escape(entity), " ", stripped_question, flags=re.IGNORECASE)
            stripped_content = re.sub(re.escape(entity), " ", stripped_content, flags=re.IGNORECASE)
        question_tokens = cls._tokens(stripped_question)
        if not question_tokens:
            return 0.0
        content_tokens = cls._tokens(stripped_content)
        return len(question_tokens & content_tokens) / len(question_tokens)

    @staticmethod
    def _rewrite_query(question: str, entities: Sequence[str]) -> str:
        rewritten = (question or "").strip().rstrip("？?")
        for prefix in ("请问一下", "请问", "我想知道", "能不能告诉我"):
            if rewritten.startswith(prefix):
                rewritten = rewritten[len(prefix) :].strip("，, ")
        if entities and not any(entity.lower() in rewritten.lower() for entity in entities):
            rewritten = f"{' '.join(entities)} {rewritten}".strip()
        return rewritten

    @staticmethod
    def _citation(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": item["id"],
            "kind": item.get("kind"),
            "content": item.get("content"),
            "score": round(float(item.get("score") or 0.0), 3),
            "source": item.get("source"),
        }

    @staticmethod
    def _evidence_graph(evidence: Sequence[dict[str, Any]]) -> dict[str, Any]:
        nodes: dict[str, dict[str, Any]] = {}
        links: dict[tuple[str, str, str], dict[str, Any]] = {}
        for item in evidence:
            for node in item.get("nodes") or []:
                key = str(node.get("name") or node.get("id") or "")
                if key:
                    nodes[key] = node
            for link in item.get("links") or []:
                key = (
                    str(link.get("source") or ""),
                    str(link.get("target") or ""),
                    str(link.get("relation") or ""),
                )
                links[key] = link
        return {"nodes": list(nodes.values()), "links": list(links.values())}
