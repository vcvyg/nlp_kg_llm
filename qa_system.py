"""
智能问答系统

提供：
1. 图谱查询与可视化接口
2. 会话级上下文记忆
3. 更稳的意图识别
4. 图谱 + 大模型融合问答
"""

from collections import deque
from contextlib import asynccontextmanager
import logging
import os
import re
import time
from threading import Lock
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from neo4j import GraphDatabase
from pydantic import BaseModel, Field

from config import ENTITY_COLORS, GRAPH_VIZ_CONFIG, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from graphmind_runtime import GraphMindRuntime

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
SAFE_GRAPH_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
CP1252_REVERSE = {
    "\u20ac": 0x80,
    "\u201a": 0x82,
    "\u0192": 0x83,
    "\u201e": 0x84,
    "\u2026": 0x85,
    "\u2020": 0x86,
    "\u2021": 0x87,
    "\u02c6": 0x88,
    "\u2030": 0x89,
    "\u0160": 0x8A,
    "\u2039": 0x8B,
    "\u0152": 0x8C,
    "\u017d": 0x8E,
    "\u2018": 0x91,
    "\u2019": 0x92,
    "\u201c": 0x93,
    "\u201d": 0x94,
    "\u2022": 0x95,
    "\u2013": 0x96,
    "\u2014": 0x97,
    "\u02dc": 0x98,
    "\u2122": 0x99,
    "\u0161": 0x9A,
    "\u203a": 0x9B,
    "\u0153": 0x9C,
    "\u017e": 0x9E,
    "\u0178": 0x9F,
}

try:
    from llm_service import LLMService, get_llm_service

    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    LLMService = None  # type: ignore
    logger.warning("LLM service not available, using rule-based QA only")


class QuestionRequest(BaseModel):
    question: str
    session_id: Optional[str] = None


class AnswerResponse(BaseModel):
    answer: str
    entities: List[str]
    relations: List[Dict]
    session_id: Optional[str] = None
    cypher: Optional[str] = None
    intent: Optional[str] = None
    focus_entity: Optional[str] = None
    llm_enhanced: bool = False
    graph_record_count: Optional[int] = None
    graph_hit: Optional[bool] = None
    query_stage: Optional[str] = None
    matched_nodes: Optional[List[str]] = None
    status: str = "grounded"
    stop_reason: Optional[str] = None
    evidence_score: float = 0.0
    knowledge_notice: Optional[str] = None
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_graph: Dict[str, Any] = Field(default_factory=lambda: {"nodes": [], "links": []})


class KBQAEngine:
    def __init__(self, use_llm: bool = True):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

        self.use_llm = use_llm and LLM_AVAILABLE
        self.llm_service: Optional[LLMService] = None
        if self.use_llm:
            try:
                self.llm_service = get_llm_service()
                if not self.llm_service.is_available():
                    self.use_llm = False
                    logger.warning("LLM service not available")
            except Exception as exc:
                self.use_llm = False
                logger.warning(f"Failed to initialize LLM: {exc}")

        self._entity_cache: Optional[List[str]] = None
        self._entity_alias_map: Optional[Dict[str, str]] = None
        self._entity_profile_cache: Optional[List[Dict[str, Any]]] = None

        self._session_store: Dict[str, Dict[str, Any]] = {}
        self._session_lock = Lock()
        self._session_ttl_seconds = 60 * 60
        self._session_history_limit = 8
        self.agent_runtime = GraphMindRuntime(self)

    def _clean_filter_values(
        self,
        values: Optional[List[str]],
        allowed_values: Set[str],
        kind: str,
    ) -> Optional[List[str]]:
        if not values:
            return None

        cleaned: List[str] = []
        for raw_value in values:
            value = (raw_value or "").strip()
            if not value:
                continue
            if not SAFE_GRAPH_IDENTIFIER.fullmatch(value) or value not in allowed_values:
                logger.warning("Ignored invalid %s filter: %r", kind, raw_value)
                continue
            if value not in cleaned:
                cleaned.append(value)

        return cleaned

    def close(self):
        self.driver.close()

    # ==================== Graph ====================

    def _build_graph_payload(
        self,
        nodes_map: Dict[str, Dict[str, Any]],
        links_raw: List[Dict[str, Any]],
        center_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        seen_link = set()
        links = []
        for link in links_raw:
            key = (link["source"], link["target"], link["relation"])
            if key in seen_link:
                continue
            if link["source"] not in nodes_map or link["target"] not in nodes_map:
                continue
            seen_link.add(key)
            links.append(
                {
                    "source": link["source"],
                    "target": link["target"],
                    "relation": link["relation"],
                    "value": link["relation"],
                }
            )

        degree: Dict[str, int] = {}
        for link in links:
            degree[link["source"]] = degree.get(link["source"], 0) + 1
            degree[link["target"]] = degree.get(link["target"], 0) + 1

        min_size = GRAPH_VIZ_CONFIG["min_symbol_size"]
        max_size = GRAPH_VIZ_CONFIG["max_symbol_size"]

        nodes = []
        categories_set = set()
        for node in nodes_map.values():
            node_type = node.get("category") or "Concept"
            node_name = self._clean_text_value(node["name"])
            categories_set.add(node_type)
            size = min(max_size, min_size + degree.get(node["id"], 0) * 2.5)
            is_center = bool(center_name and node["name"].lower() == center_name.lower())
            if is_center:
                size = max_size
            nodes.append(
                {
                    "id": node["id"],
                    "name": node_name,
                    "category": node_type,
                    "type": node_type,
                    "description": self._clean_text_value(node.get("description") or ""),
                    "symbolSize": size,
                    "value": degree.get(node["id"], 0),
                    "isCenter": is_center,
                }
            )

        categories = [
            {"name": cat, "itemStyle": {"color": ENTITY_COLORS.get(cat, "#999")}}
            for cat in sorted(categories_set)
        ]
        return {
            "nodes": nodes,
            "links": links,
            "categories": categories,
            "total_nodes": len(nodes),
            "total_links": len(links),
        }

    def get_full_graph(
        self,
        limit: int = 250,
        types: Optional[List[str]] = None,
        relations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        with self.driver.session() as session:
            allowed_labels = {record["label"] for record in session.run("CALL db.labels()")}
            allowed_relations = {
                record["relationshipType"]
                for record in session.run("CALL db.relationshipTypes()")
            }
            type_filters = self._clean_filter_values(types, allowed_labels, "label")
            relation_filters = self._clean_filter_values(relations, allowed_relations, "relationship")

            nodes_cypher = """
                MATCH (n)
                WHERE $types IS NULL OR any(label IN labels(n) WHERE label IN $types)
                RETURN id(n) AS nid, n.name AS name, labels(n)[0] AS type, n.description AS description
                LIMIT $limit
            """
            nodes_map: Dict[str, Dict[str, Any]] = {}
            for record in session.run(nodes_cypher, types=type_filters, limit=int(limit)):
                if not record["name"]:
                    continue
                nid = str(record["nid"])
                nodes_map[nid] = {
                    "id": nid,
                    "name": record["name"],
                    "category": record["type"] or "Concept",
                    "description": record["description"] or "",
                }

            ids = [int(nid) for nid in nodes_map.keys()]
            if not ids:
                return self._build_graph_payload(nodes_map, [])

            links_cypher = """
                MATCH (n)-[r]->(m)
                WHERE id(n) IN $ids AND id(m) IN $ids
                  AND ($relations IS NULL OR type(r) IN $relations)
                RETURN id(n) AS src, id(m) AS tgt, type(r) AS relation
            """
            links_raw = [
                {
                    "source": str(record["src"]),
                    "target": str(record["tgt"]),
                    "relation": record["relation"],
                }
                for record in session.run(links_cypher, ids=ids, relations=relation_filters)
            ]

            return self._build_graph_payload(nodes_map, links_raw)

    def get_entity_subgraph(self, entity_name: str, depth: int = 1, limit: int = 60) -> Dict[str, Any]:
        depth = max(1, min(GRAPH_VIZ_CONFIG["max_depth"], depth))
        with self.driver.session() as session:
            center = session.run(
                """
                MATCH (n)
                WHERE toLower(n.name) = toLower($name)
                RETURN id(n) AS nid, n.name AS name, labels(n)[0] AS type, n.description AS description
                LIMIT 1
                """,
                name=entity_name,
            ).single()
            if not center:
                center = session.run(
                    """
                    MATCH (n)
                    WHERE toLower(n.name) CONTAINS toLower($name)
                    RETURN id(n) AS nid, n.name AS name, labels(n)[0] AS type, n.description AS description
                    LIMIT 1
                    """,
                    name=entity_name,
                ).single()
            if not center:
                return {"nodes": [], "links": [], "categories": [], "total_nodes": 0, "total_links": 0, "center": entity_name}

            center_id = str(center["nid"])
            center_real_name = center["name"]
            nodes_map: Dict[str, Dict[str, Any]] = {
                center_id: {
                    "id": center_id,
                    "name": center["name"],
                    "category": center["type"] or "Concept",
                    "description": center["description"] or "",
                }
            }

            node_rows = session.run(
                f"""
                MATCH (center)-[*1..{depth}]-(related)
                WHERE id(center) = $cid
                RETURN DISTINCT id(related) AS nid, related.name AS name,
                       labels(related)[0] AS type, related.description AS description
                LIMIT {int(limit)}
                """,
                cid=center["nid"],
            )
            for record in node_rows:
                if not record["name"]:
                    continue
                nid = str(record["nid"])
                nodes_map[nid] = {
                    "id": nid,
                    "name": record["name"],
                    "category": record["type"] or "Concept",
                    "description": record["description"] or "",
                }

            ids = [int(nid) for nid in nodes_map.keys()]
            links_raw = [
                {
                    "source": str(record["src"]),
                    "target": str(record["tgt"]),
                    "relation": record["relation"],
                }
                for record in session.run(
                    """
                    MATCH (a)-[r]->(b)
                    WHERE id(a) IN $ids AND id(b) IN $ids
                    RETURN id(a) AS src, id(b) AS tgt, type(r) AS relation
                    """,
                    ids=ids,
                )
            ]

            payload = self._build_graph_payload(nodes_map, links_raw, center_name=center_real_name)
            payload["center"] = center_real_name
            return payload

    def find_relation_path(
        self,
        source_name: str,
        target_name: str,
        max_hops: int = 4,
    ) -> Dict[str, Any]:
        """Return one bounded, explainable path between two named entities."""
        hops = max(1, min(int(max_hops), 4))
        with self.driver.session() as session:
            record = session.run(
                f"""
                MATCH (source), (target)
                WHERE toLower(source.name) = toLower($source)
                  AND toLower(target.name) = toLower($target)
                MATCH path = shortestPath((source)-[*1..{hops}]-(target))
                RETURN path
                LIMIT 1
                """,
                source=source_name,
                target=target_name,
            ).single()
        if not record or not record.get("path"):
            return {
                "nodes": [],
                "links": [],
                "categories": [],
                "total_nodes": 0,
                "total_links": 0,
            }

        path = record["path"]
        nodes_map: Dict[str, Dict[str, Any]] = {}
        for node in path.nodes:
            name = node.get("name")
            if not name:
                continue
            labels = list(getattr(node, "labels", []))
            nodes_map[name] = {
                "id": name,
                "name": name,
                "category": labels[0] if labels else node.get("type") or "Concept",
                "description": node.get("description") or "",
            }

        links_raw = []
        for relation in path.relationships:
            source = relation.start_node.get("name")
            target = relation.end_node.get("name")
            if source in nodes_map and target in nodes_map:
                links_raw.append(
                    {
                        "source": source,
                        "target": target,
                        "relation": relation.type,
                    }
                )
        return self._build_graph_payload(nodes_map, links_raw)

    def get_all_types(self) -> Dict[str, Any]:
        with self.driver.session() as session:
            labels = [record["label"] for record in session.run("CALL db.labels()")]
            relations = [record["relationshipType"] for record in session.run("CALL db.relationshipTypes()")]

            type_counts = {}
            for record in session.run(
                """
                MATCH (n)
                UNWIND labels(n) AS label
                RETURN label, count(n) AS c
                """
            ):
                type_counts[record["label"]] = record["c"]

            relation_counts = {}
            for record in session.run(
                """
                MATCH ()-[r]->()
                RETURN type(r) AS relation, count(r) AS c
                """
            ):
                relation_counts[record["relation"]] = record["c"]

            return {
                "entity_types": sorted(labels),
                "relation_types": sorted(relations),
                "entity_colors": ENTITY_COLORS,
                "type_counts": type_counts,
                "relation_counts": relation_counts,
            }

    def search_entities(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self.driver.session() as session:
            records = session.run(
                """
                MATCH (n)
                WHERE toLower(n.name) CONTAINS toLower($q)
                RETURN n.name AS name, labels(n)[0] AS type,
                       n.description AS description, n.aliases AS aliases,
                       n.characteristics AS characteristics, n.formula AS formula
                LIMIT $limit
                """,
                q=query,
                limit=limit,
            )
            return [
                {
                    "name": record["name"],
                    "type": record["type"] or "Concept",
                    "description": self._clean_text_value(record["description"] or ""),
                    "aliases": record.get("aliases") or "",
                    "characteristics": self._clean_text_value(record.get("characteristics") or ""),
                    "formula": self._clean_text_value(record.get("formula") or ""),
                    "color": ENTITY_COLORS.get(record["type"] or "Concept", "#999"),
                }
                for record in records
                if record["name"]
            ]

    def get_all_entities(self) -> List[str]:
        if self._entity_cache is None:
            with self.driver.session() as session:
                self._entity_cache = [
                    record["name"]
                    for record in session.run("MATCH (n) RETURN DISTINCT n.name AS name LIMIT 1000")
                    if record["name"]
                ]
        return self._entity_cache

    def refresh_entity_cache(self) -> List[str]:
        self._entity_cache = None
        self._entity_alias_map = None
        self._entity_profile_cache = None
        return self.get_all_entities()

    def _get_entity_alias_map(self) -> Dict[str, str]:
        if self._entity_alias_map is None:
            alias_map: Dict[str, str] = {}
            try:
                with self.driver.session() as session:
                    records = session.run("MATCH (n) RETURN n.name AS name, n.aliases AS aliases LIMIT 1000")
                    for record in records:
                        name = record["name"]
                        if not name:
                            continue
                        alias_map[name.lower()] = name
                        aliases = record.get("aliases") or ""
                        for alias in aliases.split(","):
                            alias = alias.strip()
                            if alias and len(alias) >= 2:
                                alias_map[alias.lower()] = name
            except Exception as exc:
                logger.warning(f"Failed to load entity alias map: {exc}")
            self._entity_alias_map = alias_map
        return self._entity_alias_map

    def _get_entity_profiles(self) -> List[Dict[str, Any]]:
        if self._entity_profile_cache is None:
            profiles: List[Dict[str, Any]] = []
            try:
                with self.driver.session() as session:
                    records = session.run(
                        """
                        MATCH (n)
                        RETURN n.name AS name,
                               labels(n)[0] AS type,
                               n.description AS description,
                               n.aliases AS aliases,
                               n.characteristics AS characteristics,
                               n.formula AS formula
                        LIMIT 1500
                        """
                    )
                    for record in records:
                        name = record["name"]
                        if not name:
                            continue
                        text = " ".join(
                            str(part or "")
                            for part in [
                                name,
                                record["type"],
                                record["aliases"],
                                record["description"],
                                record["characteristics"],
                                record["formula"],
                            ]
                        )
                        profiles.append(
                            {
                                "name": name,
                                "type": record["type"] or "Concept",
                                "aliases": record["aliases"] or "",
                                "description": self._clean_text_value(record["description"] or ""),
                                "characteristics": self._clean_text_value(
                                    record["characteristics"] or ""
                                ),
                                "formula": self._clean_text_value(record["formula"] or ""),
                                "vector": self._vectorize_text(text),
                            }
                        )
            except Exception as exc:
                logger.warning(f"Failed to load entity profiles: {exc}")
            self._entity_profile_cache = profiles
        return self._entity_profile_cache

    # ==================== Session ====================

    def _cleanup_expired_sessions(self):
        now = time.time()
        expired = [
            session_id
            for session_id, context in self._session_store.items()
            if now - context.get("updated_at", 0) > self._session_ttl_seconds
        ]
        for session_id in expired:
            self._session_store.pop(session_id, None)

    def _get_session_context(self, session_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if not session_id:
            return None
        with self._session_lock:
            self._cleanup_expired_sessions()
            context = self._session_store.get(session_id)
            if context is None:
                context = {
                    "history": deque(maxlen=self._session_history_limit),
                    "recent_entities": [],
                    "recent_graph_entities": [],
                    "last_intent": None,
                    "focus_entity": None,
                    "updated_at": time.time(),
                }
                self._session_store[session_id] = context
            context["updated_at"] = time.time()
            return context

    def _remember_session(
        self,
        session_id: Optional[str],
        question: str,
        answer: str,
        entities: List[str],
        intent: str,
        graph_entities: Optional[List[str]] = None,
        focus_entity: Optional[str] = None,
    ):
        if not session_id:
            return
        with self._session_lock:
            self._cleanup_expired_sessions()
            context = self._session_store.setdefault(
                session_id,
                {
                    "history": deque(maxlen=self._session_history_limit),
                    "recent_entities": [],
                    "recent_graph_entities": [],
                    "last_intent": None,
                    "focus_entity": None,
                    "updated_at": time.time(),
                },
            )
            history: Deque[Dict[str, str]] = context["history"]
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
            context["recent_entities"] = self._merge_entities(entities, context.get("recent_entities", []))[:6]
            context["recent_graph_entities"] = self._merge_entities(
                graph_entities or [],
                context.get("recent_graph_entities", []),
            )[:6]
            context["last_intent"] = intent
            context["focus_entity"] = focus_entity
            context["updated_at"] = time.time()

    def _history_as_text(self, session_ctx: Optional[Dict[str, Any]], max_messages: int = 4) -> str:
        if not session_ctx:
            return ""
        history = list(session_ctx.get("history", []))[-max_messages:]
        if not history:
            return ""
        lines = []
        for item in history:
            role = "user" if item.get("role") == "user" else "assistant"
            lines.append(f"{role}: {item.get('content', '')}")
        return "\n".join(lines)

    # ==================== NLP helpers ====================

    def _merge_entities(self, *entity_groups: List[str]) -> List[str]:
        merged: List[str] = []
        seen = set()
        for group in entity_groups:
            for entity in group or []:
                value = (entity or "").strip()
                if not value:
                    continue
                key = value.lower()
                if key in seen:
                    continue
                seen.add(key)
                merged.append(value)
        return merged

    def _canonicalize_entity(self, name: str) -> str:
        if not name:
            return ""
        return self._get_entity_alias_map().get(name.strip().lower(), name.strip())

    def _normalize_question(self, question: str) -> str:
        return re.sub(r"\s+", "", (question or "").strip().lower())

    def _is_follow_up_question(self, question: str) -> bool:
        normalized = self._normalize_question(question)
        markers = [
            "\u5b83",
            "\u5b83\u7684",
            "\u8fd9\u4e2a",
            "\u8fd9\u4e2a\u6a21\u578b",
            "\u8fd9\u4e2a\u65b9\u6cd5",
            "\u90a3\u4e2a",
            "\u90a3\u5b83",
            "\u524d\u8005",
            "\u540e\u8005",
            "\u521a\u624d",
            "\u4e0a\u9762",
            "\u524d\u9762",
            "\u7ee7\u7eed",
            "\u53e6\u5916",
            "\u7136\u540e",
            "\u5206\u522b",
        ]
        return any(marker in normalized for marker in markers)

    def _is_entity_only_question(self, question: str, entities: List[str]) -> bool:
        if len(entities) != 1:
            return False
        question_clean = re.sub(r"[^\w\u4e00-\u9fff]+", "", question or "")
        if not question_clean:
            return False

        candidates = [entities[0]]
        alias_map = self._get_entity_alias_map()
        canonical = self._canonicalize_entity(entities[0])
        for alias, mapped_name in alias_map.items():
            if self._canonicalize_entity(mapped_name) == canonical:
                candidates.append(alias)

        normalized_question = question_clean.lower()
        for candidate in candidates:
            candidate_clean = re.sub(r"[^\w\u4e00-\u9fff]+", "", candidate or "").lower()
            if candidate_clean and normalized_question == candidate_clean:
                return True
            if candidate_clean and candidate_clean in normalized_question:
                residual = normalized_question.replace(candidate_clean, "")
                if residual in {"\u6a21\u578b", "\u673a\u5236", "\u7b97\u6cd5", "\u65b9\u6cd5", "\u6280\u672f", "model"}:
                    return True
        return False

    def _escape_cypher_string(self, text: str) -> str:
        return (text or "").replace("\\", "\\\\").replace("'", "\\'")

    def _cjk_count(self, text: str) -> int:
        return sum(1 for char in text if "\u4e00" <= char <= "\u9fff")

    def _mojibake_score(self, text: str) -> int:
        markers = "åæçèéäöüïðÐÂÃ¢€œ€�™¤"
        return sum(text.count(marker) for marker in markers)

    def _repair_mojibake(self, text: str) -> str:
        raw_bytes = bytearray()
        for char in text:
            codepoint = ord(char)
            if codepoint <= 0xFF:
                raw_bytes.append(codepoint)
            elif char in CP1252_REVERSE:
                raw_bytes.append(CP1252_REVERSE[char])
            else:
                return text

        try:
            candidate = bytes(raw_bytes).decode("utf-8")
        except UnicodeDecodeError:
            return text

        if self._cjk_count(candidate) > self._cjk_count(text) and (
            self._mojibake_score(candidate) <= self._mojibake_score(text)
        ):
            return candidate
        return text

    def _clean_text_value(self, text: Any) -> Any:
        if not isinstance(text, str):
            return text

        text = self._repair_mojibake(text)
        cleaned = text.replace("\u00a0", " ").replace("\u3000", " ")
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r" *\n *", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        punctuation_rules = [
            (r"[\uFF0C,]{2,}", "\uFF0C"),
            (r"[\u3002]{2,}", "\u3002"),
            (r"[\uFF01!]{2,}", "\uFF01"),
            (r"[\uFF1F?]{2,}", "\uFF1F"),
            (r"[\uFF1B;]{2,}", "\uFF1B"),
            (r"[\uFF1A:]{2,}", "\uFF1A"),
        ]
        for pattern, replacement in punctuation_rules:
            cleaned = re.sub(pattern, replacement, cleaned)

        cleaned = re.sub(r"\s*([\uFF0C\u3002\uFF01\uFF1F\uFF1B\uFF1A])\s*", r"\1", cleaned)
        cleaned = re.sub(r"\s*([,;:!?])\s*", r"\1 ", cleaned)
        cleaned = re.sub(r" +\n", "\n", cleaned)
        cleaned = re.sub(r"\n +", "\n", cleaned)
        cleaned = re.sub(r" {2,}", " ", cleaned)
        return cleaned.strip()

    def _clean_record_texts(self, record: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = {}
        for key, value in record.items():
            if isinstance(value, str):
                cleaned[key] = self._clean_text_value(value)
            else:
                cleaned[key] = value
        return cleaned

    def extract_entities(self, question: str) -> List[str]:
        question_clean = (question or "").strip()
        question_lower = question_clean.lower()
        alias_map = self._get_entity_alias_map()
        sorted_aliases = sorted(alias_map.items(), key=lambda item: len(item[0]), reverse=True)

        entities = []
        matched_positions = set()
        for alias_lower, canonical_name in sorted_aliases:
            if len(alias_lower) < 2:
                continue
            start = question_lower.find(alias_lower)
            if start == -1:
                continue
            end = start + len(alias_lower)
            if any(pos in matched_positions for pos in range(start, end)):
                continue
            entities.append(canonical_name)
            matched_positions.update(range(start, end))
        return self._merge_entities(entities)

    def _tokenize_for_intent(self, text: str) -> List[str]:
        if not text:
            return []
        raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\+_\.]*|[\u4e00-\u9fff]+", text.lower())
        tokens: List[str] = []
        cjk_stop_chars = set("\u7684\u4e86\u5417\u5462\u554a\u5427")
        for token in raw_tokens:
            if re.fullmatch(r"[\u4e00-\u9fff]+", token):
                if len(token) == 1:
                    if token not in cjk_stop_chars:
                        tokens.append(token)
                    continue
                tokens.append(token)
                for n in (2, 3):
                    if len(token) >= n:
                        tokens.extend(token[i : i + n] for i in range(len(token) - n + 1))
            else:
                tokens.append(token)
                for piece in re.split(r"[\-\+_\.]+", token):
                    if piece and piece != token:
                        tokens.append(piece)
        return tokens

    def _vectorize_text(self, text: str) -> Dict[str, float]:
        vector: Dict[str, float] = {}
        for token in self._tokenize_for_intent(text):
            weight = 1.0
            if re.fullmatch(r"[\u4e00-\u9fff]{2,3}", token):
                weight = 1.4
            elif re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-\+_\.]*", token):
                weight = 1.2
            vector[token] = vector.get(token, 0.0) + weight
        return vector

    def _cosine_similarity(self, v1: Dict[str, float], v2: Dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        dot = sum(v1.get(key, 0.0) * v2.get(key, 0.0) for key in set(v1) | set(v2))
        norm1 = sum(value * value for value in v1.values()) ** 0.5
        norm2 = sum(value * value for value in v2.values()) ** 0.5
        if not norm1 or not norm2:
            return 0.0
        return dot / (norm1 * norm2)

    def _question_without_entities(self, question: str, entities: List[str]) -> str:
        text = (question or "").lower()
        if not text or not entities:
            return text

        alias_map = self._get_entity_alias_map()
        aliases: List[str] = []
        entity_names = {self._canonicalize_entity(entity) for entity in entities}
        for alias, mapped_name in alias_map.items():
            if self._canonicalize_entity(mapped_name) in entity_names:
                aliases.append(alias)
        aliases.extend(entity.lower() for entity in entities)

        for alias in sorted(set(aliases), key=len, reverse=True):
            if alias:
                text = text.replace(alias, " ")
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _semantic_entity_candidates(self, question: str, limit: int = 2, min_score: float = 0.34) -> List[str]:
        query_vec = self._vectorize_text(question)
        if not query_vec:
            return []

        generic_names = {
            "\u6a21\u578b",
            "\u7b97\u6cd5",
            "\u65b9\u6cd5",
            "\u4efb\u52a1",
            "\u7cfb\u7edf",
            "\u6280\u672f",
            "model",
            "algorithm",
        }
        question_lower = (question or "").lower()
        normalized_question = self._normalize_question(question)
        asks_for_model_for_task = any(
            token in normalized_question
            for token in ["\u7528\u4ec0\u4e48\u6a21\u578b", "\u7528\u54ea\u4e9b\u6a21\u578b", "\u4ec0\u4e48\u6a21\u578b", "\u9002\u5408\u4ec0\u4e48\u6a21\u578b"]
        )
        scored: List[Tuple[float, str]] = []
        for profile in self._get_entity_profiles():
            name = profile["name"]
            if name.lower() in generic_names:
                continue
            score = self._cosine_similarity(query_vec, profile.get("vector", {}))
            name_lower = name.lower()
            aliases = [item.strip().lower() for item in (profile.get("aliases") or "").split(",") if item.strip()]
            if name_lower and name_lower in question_lower:
                score += 0.35
            elif any(alias and alias in question_lower for alias in aliases):
                score += 0.3
            elif re.fullmatch(r"[\u4e00-\u9fff]+", name) and len(name) >= 3:
                chunks = [name[i : i + 2] for i in range(len(name) - 1)]
                if any(chunk in question for chunk in chunks):
                    score += 0.22
            if asks_for_model_for_task and profile.get("type") == "Task":
                score += 0.16
            if asks_for_model_for_task and "\u6a21\u578b" in name and name.lower() not in question_lower:
                score -= 0.14
            if score >= min_score:
                scored.append((score, name))

        scored.sort(key=lambda item: item[0], reverse=True)
        return self._merge_entities([name for _, name in scored[:limit]])

    def semantic_search(
        self,
        question: str,
        limit: int = 6,
        min_score: float = 0.18,
    ) -> List[Dict[str, Any]]:
        """Return scored node profiles for the Agent semantic_search tool."""
        query_vector = self._vectorize_text(question)
        if not query_vector:
            return []
        question_lower = (question or "").lower()
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for profile in self._get_entity_profiles():
            score = self._cosine_similarity(query_vector, profile.get("vector", {}))
            name_lower = str(profile.get("name") or "").lower()
            aliases = [
                item.strip().lower()
                for item in str(profile.get("aliases") or "").split(",")
                if item.strip()
            ]
            if name_lower and name_lower in question_lower:
                score += 0.35
            elif any(alias in question_lower for alias in aliases):
                score += 0.3
            if score >= min_score:
                scored.append((min(1.0, score), profile))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [dict(profile, score=round(score, 4)) for score, profile in scored[:limit]]

    def _intent_prototypes(self) -> Dict[str, List[str]]:
        return {
            "definition": [
                "\u4ec0\u4e48\u662f Transformer",
                "OpenAI \u662f\u4ec0\u4e48",
                "Attention \u673a\u5236\u662f\u4ec0\u4e48",
                "\u4ec0\u4e48\u662f\u673a\u5668\u7ffb\u8bd1",
                "\u4ecb\u7ecd\u4e00\u4e0b BERT",
                "Alec Radford \u662f\u4ec0\u4e48\u4eba\u7269",
                "\u89e3\u91ca\u4e00\u4e0b\u6ce8\u610f\u529b\u673a\u5236",
                "Transformer",
            ],
            "application": [
                "Transformer \u6709\u4ec0\u4e48\u5e94\u7528",
                "BERT \u53ef\u4ee5\u505a\u4ec0\u4e48\u4efb\u52a1",
                "LSTM \u9002\u7528\u4e8e\u54ea\u4e9b\u573a\u666f",
                "GPT \u80fd\u7528\u6765\u505a\u4ec0\u4e48",
                "\u673a\u5668\u7ffb\u8bd1\u7528\u4ec0\u4e48\u6a21\u578b",
                "\u505a\u6587\u672c\u5206\u7c7b\u7528\u54ea\u4e9b\u6a21\u578b",
                "\u95ee\u7b54\u7cfb\u7edf\u9002\u5408\u4ec0\u4e48\u6280\u672f",
            ],
            "evolution": [
                "BERT \u57fa\u4e8e\u4ec0\u4e48\u53d1\u5c55\u800c\u6765",
                "GPT \u6e90\u81ea\u4ec0\u4e48\u6a21\u578b",
                "Transformer \u662f\u4ece\u4ec0\u4e48\u6f14\u5316\u6765\u7684",
                "\u5b83\u7684\u524d\u8eab\u662f\u4ec0\u4e48",
            ],
            "inventor": [
                "GPT \u662f\u8c01\u5f00\u53d1\u7684",
                "OpenAI \u5f00\u53d1\u4e86\u4ec0\u4e48",
                "BERT \u662f\u8c01\u63d0\u51fa\u7684",
                "Transformer \u662f\u54ea\u4e2a\u56e2\u961f\u505a\u7684",
                "\u8c01\u53d1\u660e\u4e86 LSTM",
                "\u8fd9\u4e2a\u6a21\u578b\u7684\u4f5c\u8005\u662f\u8c01",
            ],
            "contains": [
                "Transformer \u7531\u54ea\u4e9b\u90e8\u5206\u7ec4\u6210",
                "\u6ce8\u610f\u529b\u673a\u5236\u5305\u542b\u4ec0\u4e48",
                "BERT \u7528\u4e86\u54ea\u4e9b\u6a21\u5757",
                "\u5b83\u7684\u7ed3\u6784\u662f\u4ec0\u4e48",
                "Transformer \u7684\u57fa\u672c\u67b6\u6784",
                "Transformer \u7684\u6838\u5fc3\u67b6\u6784",
            ],
            "comparison": [
                "Transformer \u548c BERT \u6709\u4ec0\u4e48\u533a\u522b",
                "GPT \u548c BERT \u5bf9\u6bd4",
                "LSTM \u548c Transformer \u54ea\u4e2a\u66f4\u597d",
                "\u4e24\u8005\u5dee\u5f02\u662f\u4ec0\u4e48",
            ],
            "related": [
                "BERT \u548c Transformer \u662f\u4ec0\u4e48\u5173\u7cfb",
                "GPT \u548c\u5f3a\u5316\u5b66\u4e60\u6709\u4ec0\u4e48\u8054\u7cfb",
                "\u6ce8\u610f\u529b\u673a\u5236\u548c Transformer \u7684\u5173\u7cfb",
                "\u5b83\u4eec\u4e4b\u95f4\u6709\u5173\u8054\u5417",
            ],
            "formula": [
                "Attention \u516c\u5f0f\u662f\u4ec0\u4e48",
                "Transformer \u7684\u8ba1\u7b97\u516c\u5f0f",
                "\u8fd9\u4e2a\u7b97\u6cd5\u600e\u4e48\u8ba1\u7b97",
                "\u6570\u5b66\u8868\u8fbe\u5f0f\u662f\u4ec0\u4e48",
            ],
            "characteristic": [
                "BERT \u6709\u4ec0\u4e48\u7279\u70b9",
                "Transformer \u7684\u4f18\u7f3a\u70b9",
                "\u8fd9\u4e2a\u6a21\u578b\u7684\u6838\u5fc3\u7279\u6027",
                "GPT \u7684\u4f18\u52bf\u548c\u5c40\u9650",
            ],
            "general": [
                "NLP \u9886\u57df\u6709\u54ea\u4e9b\u91cd\u8981\u91cc\u7a0b\u7891",
                "\u81ea\u7136\u8bed\u8a00\u5904\u7406\u7684\u53d1\u5c55\u8d8b\u52bf",
                "\u5927\u6a21\u578b\u672a\u6765\u4f1a\u600e\u6837",
            ],
        }

    def _intent_similarity_scores(self, question: str, entities: Optional[List[str]] = None) -> Dict[str, float]:
        candidate_texts = [question]
        stripped = self._question_without_entities(question, entities or [])
        if stripped and stripped != (question or "").lower():
            candidate_texts.append(stripped)
        question_vectors = [self._vectorize_text(text) for text in candidate_texts if text]
        scores: Dict[str, float] = {}
        for intent, examples in self._intent_prototypes().items():
            best = 0.0
            for example in examples:
                example_vec = self._vectorize_text(example)
                for question_vec in question_vectors:
                    best = max(best, self._cosine_similarity(question_vec, example_vec))
            scores[intent] = best
        return scores

    def match_intent(
        self,
        question: str,
        entities: Optional[List[str]] = None,
        session_ctx: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        entities = entities or []
        normalized = self._normalize_question(question)
        scores: Dict[str, float] = {}
        reasons: Dict[str, str] = {}

        def push(intent: str, score: float, reason: str):
            if score > scores.get(intent, 0.0):
                scores[intent] = score
                reasons[intent] = reason

        semantic_scores = self._intent_similarity_scores(question, entities)

        keyword_groups = {
            "application": [
                "\u5e94\u7528",
                "\u7528\u4e8e",
                "\u7528\u6765",
                "\u573a\u666f",
                "\u4efb\u52a1",
                "\u4f5c\u7528",
                "\u80fd\u505a\u4ec0\u4e48",
                "\u53ef\u4ee5\u505a\u4ec0\u4e48",
                "\u7528\u4ec0\u4e48\u6a21\u578b",
                "\u7528\u54ea\u4e9b\u6a21\u578b",
                "\u9002\u5408\u4ec0\u4e48\u6a21\u578b",
            ],
            "evolution": ["\u57fa\u4e8e", "\u6f14\u5316", "\u6f14\u8fdb", "\u53d1\u5c55\u800c\u6765", "\u6765\u6e90", "\u6e90\u4e8e", "\u524d\u8eab", "\u7ee7\u627f"],
            "inventor": [
                "\u8c01\u5f00\u53d1",
                "\u8c01\u63d0\u51fa",
                "\u8c01\u53d1\u660e",
                "\u8c01\u505a\u7684",
                "\u54ea\u4e2a\u56e2\u961f",
                "\u54ea\u4e2a\u516c\u53f8",
                "\u54ea\u4e2a\u673a\u6784",
                "\u4f5c\u8005",
                "\u63d0\u51fa\u8005",
                "\u5f00\u53d1\u8005",
                "\u53d1\u660e\u8005",
                "\u7814\u53d1\u65b9",
            ],
            "contains": ["\u7ec4\u6210", "\u5305\u542b", "\u5305\u62ec", "\u6a21\u5757", "\u7ed3\u6784", "\u67b6\u6784", "\u6846\u67b6", "\u90e8\u5206", "\u57fa\u672c\u67b6\u6784", "\u6838\u5fc3\u67b6\u6784", "\u7531\u4ec0\u4e48\u6784\u6210", "\u7528\u4e86\u54ea\u4e9b"],
            "comparison": ["\u533a\u522b", "\u4e0d\u540c", "\u6bd4\u8f83", "\u5bf9\u6bd4", "\u54ea\u4e2a\u66f4\u597d", "\u4f18\u7f3a\u70b9", "\u5dee\u5f02"],
            "related": ["\u5173\u7cfb", "\u8054\u7cfb", "\u5173\u8054", "\u76f8\u5173", "\u4e4b\u95f4"],
            "formula": ["\u516c\u5f0f", "\u8ba1\u7b97", "\u8868\u8fbe\u5f0f", "\u6570\u5b66\u5f62\u5f0f"],
            "characteristic": ["\u7279\u70b9", "\u7279\u6027", "\u4f18\u7f3a\u70b9", "\u4f18\u52bf", "\u5c40\u9650", "\u7f3a\u70b9"],
        }
        keyword_base = {
            "application": 0.91,
            "evolution": 0.9,
            "inventor": 0.95,
            "contains": 0.88,
            "comparison": 0.93 if len(entities) >= 2 else 0.72,
            "related": 0.85 if len(entities) >= 2 else 0.62,
            "formula": 0.92,
            "characteristic": 0.9,
        }

        for intent, keywords in keyword_groups.items():
            if any(token in normalized for token in keywords):
                push(intent, keyword_base[intent], f"keyword:{intent}")

        explicit_contains = any(
            token in normalized
            for token in [
                "\u67b6\u6784",
                "\u6846\u67b6",
                "\u7ed3\u6784",
                "\u57fa\u672c\u67b6\u6784",
                "\u6838\u5fc3\u67b6\u6784",
                "\u57fa\u672c\u7ec4\u6210",
                "\u7ec4\u6210",
                "\u7531\u54ea\u4e9b\u90e8\u5206\u7ec4\u6210",
            ]
        )
        if explicit_contains:
            push("contains", 0.96, "explicit_structure_wording")

        explicit_definition = (
            any(normalized.startswith(prefix) for prefix in ["\u4ec0\u4e48\u662f", "\u4ecb\u7ecd", "\u89e3\u91ca", "\u600e\u4e48\u7406\u89e3", "\u804a\u804a", "\u8bf4\u8bf4", "\u8bb2\u8bb2"])
            or any(normalized.endswith(suffix) for suffix in ["\u662f\u4ec0\u4e48", "\u662f\u5565", "\u4ec0\u4e48\u610f\u601d", "\u5b9a\u4e49", "\u6982\u5ff5", "\u600e\u4e48\u7406\u89e3"])
        )
        if explicit_definition:
            push("definition", 0.76, "explicit_definition")
        elif self._is_entity_only_question(question, entities):
            push("definition", 0.78, "entity_only")

        for intent, sim in semantic_scores.items():
            if sim < 0.18:
                continue
            semantic_score = min(0.82, 0.18 + sim * 0.62)
            if intent == "definition" and not explicit_definition and not self._is_entity_only_question(question, entities):
                semantic_score = min(semantic_score, 0.4)
            if intent in {"comparison", "related"} and len(entities) >= 2:
                semantic_score += 0.06
            push(intent, round(semantic_score, 3), f"semantic:{sim:.3f}")

        if (
            self._is_follow_up_question(question)
            and session_ctx
            and session_ctx.get("last_intent")
            and not explicit_definition
            and not explicit_contains
            and max(scores.values(), default=0.0) < 0.7
        ):
            last_intent = session_ctx["last_intent"]
            if last_intent in {"application", "evolution", "inventor", "contains", "comparison", "related"}:
                push(last_intent, 0.42, "follow_up_context")

        if not scores:
            if len(entities) >= 2:
                push("related", 0.4, "multiple_entities")
            elif entities:
                push("general", 0.34, "single_entity")
            else:
                push("general", 0.2, "fallback_general")

        if scores.get("definition", 0.0) >= 0.7:
            for strong_intent in ["inventor", "application", "comparison", "contains", "evolution", "related"]:
                if scores.get(strong_intent, 0.0) >= 0.72:
                    scores["definition"] = min(scores["definition"], 0.45)
                    reasons["definition"] = "definition_downgraded_by_stronger_signal"
                    break

        best_intent = max(scores.items(), key=lambda item: item[1])[0]
        template_map = {
            "definition": "definition",
            "application": "applied_to",
            "evolution": "evolved_from",
            "inventor": "invented_by",
            "contains": "contains",
            "formula": "formula",
            "characteristic": "characteristic",
            "comparison": "comparison",
            "related": "related",
            "general": "general",
        }
        return {
            "intent": best_intent,
            "template": template_map.get(best_intent, "general"),
            "confidence": round(scores.get(best_intent, 0.0), 3),
            "reason": reasons.get(best_intent, ""),
            "semantic_scores": {key: round(value, 3) for key, value in semantic_scores.items()},
        }

    def _resolve_context_entities(
        self,
        question: str,
        entities: List[str],
        session_ctx: Optional[Dict[str, Any]],
        intent_info: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        entities = [self._canonicalize_entity(entity) for entity in entities or [] if entity]
        if not session_ctx:
            return entities

        recent_entities = session_ctx.get("recent_entities", []) or []
        if not recent_entities:
            return entities

        follow_up = self._is_follow_up_question(question)
        intent = (intent_info or {}).get("intent", "general")
        normalized = self._normalize_question(question)
        has_pronoun = any(token in normalized for token in ["\u5b83", "\u8fd9\u4e2a", "\u90a3\u4e2a", "\u524d\u8005", "\u540e\u8005", "\u5206\u522b"])

        if not entities and follow_up:
            if intent in {"comparison", "related"}:
                return recent_entities[:2]
            return recent_entities[:1] or recent_entities[:2]

        if entities and follow_up and (has_pronoun or (intent in {"comparison", "related"} and len(entities) < 2)):
            return self._merge_entities(recent_entities, entities)[:3]

        return entities

    def _compose_llm_question(self, question: str, session_ctx: Optional[Dict[str, Any]]) -> str:
        history_text = self._history_as_text(session_ctx)
        if not history_text:
            return question
        return f"\u5bf9\u8bdd\u5386\u53f2:\n{history_text}\n\n\u5f53\u524d\u95ee\u9898: {question}"

    # ==================== QA core ====================

    def _fallback_cypher(self, entity: str, intent: str) -> str:
        safe = self._escape_cypher_string(entity)
        definition_query = (
            f"MATCH (n) WHERE toLower(n.name) = toLower('{safe}') "
            "OPTIONAL MATCH (n)-[r]-(m) "
            "RETURN n.name AS name, n.description AS description, n.formula AS formula, "
            "n.aliases AS aliases, n.characteristics AS characteristics, labels(n)[0] AS type, "
            "type(r) AS relation, m.name AS related_name LIMIT 20"
        )
        cypher_map = {
            "definition": definition_query,
            "general": definition_query,
            "comparison": definition_query,
            "application": (
                f"MATCH (n) WHERE toLower(n.name) = toLower('{safe}') "
                "OPTIONAL MATCH (n)-[outRel:APPLIED_TO]->(outNode) "
                "OPTIONAL MATCH (inNode)-[inRel:APPLIED_TO]->(n) "
                "WITH n, "
                "[item IN collect({name: outNode.name, description: outNode.description, type: CASE WHEN outNode IS NULL THEN null ELSE labels(outNode)[0] END, relation: type(outRel)}) WHERE item.name IS NOT NULL] AS outgoing, "
                "[item IN collect({name: inNode.name, description: inNode.description, type: CASE WHEN inNode IS NULL THEN null ELSE labels(inNode)[0] END, relation: type(inRel)}) WHERE item.name IS NOT NULL] AS incoming "
                "WITH n, CASE WHEN labels(n)[0] = 'Task' THEN incoming ELSE outgoing END AS rows "
                "UNWIND rows AS row "
                "RETURN row.name AS name, row.description AS description, row.type AS type, "
                "labels(n)[0] AS subject_type, row.relation AS relation LIMIT 10"
            ),
            "evolution": (
                f"MATCH (n)-[r:EVOLVED_FROM|BASED_ON]->(m) WHERE toLower(n.name) = toLower('{safe}') "
                "RETURN m.name AS name, m.description AS description, type(r) AS relation LIMIT 10"
            ),
            "inventor": (
                f"MATCH (n)-[r:DEVELOPED_BY|INVENTED_BY]->(m) WHERE toLower(n.name) = toLower('{safe}') "
                "RETURN m.name AS name, m.description AS description, type(r) AS relation LIMIT 10"
            ),
            "contains": (
                f"MATCH (n)-[r:CONTAINS|USES]->(m) WHERE toLower(n.name) = toLower('{safe}') "
                "RETURN m.name AS name, m.description AS description, type(r) AS relation LIMIT 10"
            ),
            "related": (
                f"MATCH (n)-[r]-(m) WHERE toLower(n.name) = toLower('{safe}') "
                "RETURN m.name AS name, type(r) AS relation, m.description AS description LIMIT 10"
            ),
            "formula": definition_query,
            "characteristic": definition_query,
        }
        return cypher_map.get(intent, definition_query)

    def _simple_entity_query(self, entity: str) -> List[Dict[str, Any]]:
        safe = self._escape_cypher_string(entity)
        cypher = f"""
            MATCH (n)
            WHERE toLower(n.name) CONTAINS toLower('{safe}')
            OPTIONAL MATCH (n)-[r]-(m)
            RETURN n.name AS name, n.description AS description, n.formula AS formula,
                   n.aliases AS aliases, n.characteristics AS characteristics,
                   labels(n)[0] AS type, type(r) AS relation, m.name AS related_name
            LIMIT 10
        """
        return self.execute_cypher(cypher)

    def execute_cypher(self, cypher: str) -> List[Dict[str, Any]]:
        logger.info(f"Executing Cypher: {cypher}")
        with self.driver.session() as session:
            records = []
            for record in session.run(cypher):
                result: Dict[str, Any] = {}
                for key, value in dict(record).items():
                    if hasattr(value, "element_id"):
                        props = dict(value)
                        props["_labels"] = list(value.labels)
                        result[key] = props
                    else:
                        result[key] = value
                records.append(self._clean_record_texts(result))
            return records

    def _run_graph_queries(
        self,
        entities: List[str],
        intent: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, str]:
        all_results: List[Dict[str, Any]] = []
        entity_status: List[Dict[str, Any]] = []
        used_cyphers: List[str] = []

        for entity in entities:
            cypher = self._fallback_cypher(entity, intent)
            stage = "template_cypher"
            try:
                entity_results = self.execute_cypher(cypher)
                if not entity_results:
                    entity_results = self._simple_entity_query(entity)
                    stage = "simple"
            except Exception as exc:
                logger.warning(f"Cypher error for [{entity}]: {exc}")
                entity_results = self._simple_entity_query(entity)
                stage = "exception_simple_fallback"

            for record in entity_results:
                item = dict(record)
                item["_query_entity"] = entity
                all_results.append(item)

            entity_status.append(
                {
                    "entity": entity,
                    "record_count": len(entity_results),
                    "graph_hit": len(entity_results) > 0,
                    "stage": stage,
                }
            )
            used_cyphers.append(f"[{entity}] {cypher}")

        query_stage = "multi_entity" if len(entities) > 1 else (entity_status[0]["stage"] if entity_status else "none")
        return all_results, entity_status, "\n---\n".join(used_cyphers), query_stage

    def _build_relations(self, entities: List[str], results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        relations = []
        for record in results:
            relation = record.get("relation")
            target = record.get("related_name") or record.get("name")
            if not relation or not target:
                continue
            source = record.get("_query_entity", entities[0] if entities else "")
            if source and self._canonicalize_entity(target) == self._canonicalize_entity(source):
                continue
            relations.append(
                {
                    "source": source,
                    "relation": relation,
                    "target": self._clean_text_value(target),
                }
            )
        return relations

    def _derive_graph_focus(
        self,
        question: str,
        answer: str,
        entities: List[str],
        results: List[Dict[str, Any]],
        session_ctx: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[str], Optional[str]]:
        result_nodes = []
        for record in results:
            for key in ("name", "related_name"):
                value = record.get(key)
                if value:
                    result_nodes.append(value)

        matched_nodes = self._merge_entities(
            result_nodes,
            self.extract_entities(question),
            self.extract_entities(answer),
        )
        if not matched_nodes and session_ctx:
            matched_nodes = self._merge_entities(session_ctx.get("recent_graph_entities", []))

        focus_entity = None
        for candidate in self._merge_entities(entities, self.extract_entities(question), self.extract_entities(answer), result_nodes, matched_nodes):
            if candidate in matched_nodes:
                focus_entity = candidate
                break
        if not focus_entity and matched_nodes:
            focus_entity = matched_nodes[0]
        return matched_nodes[:8], focus_entity

    def _records_for_entity(self, results: List[Dict[str, Any]], entity: str) -> List[Dict[str, Any]]:
        canonical = self._canonicalize_entity(entity)
        entity_records = []
        for record in results:
            query_entity = self._canonicalize_entity(record.get("_query_entity", ""))
            if query_entity == canonical:
                entity_records.append(record)
        return entity_records

    def _normalize_display_name(self, value: str) -> str:
        item = (value or "").strip()
        if not item:
            return ""

        alias_groups = {
            "self_attention": {
                "aliases": {"self-attention", "\u81ea\u6ce8\u610f\u529b\u673a\u5236"},
                "display": "\u81ea\u6ce8\u610f\u529b\u673a\u5236\uff08Self-Attention\uff09",
            },
            "multi_head_attention": {
                "aliases": {"multi-head attention", "\u591a\u5934\u6ce8\u610f\u529b"},
                "display": "\u591a\u5934\u6ce8\u610f\u529b\uff08Multi-Head Attention\uff09",
            },
            "encoder_decoder": {
                "aliases": {"encoder-decoder", "\u7f16\u7801\u5668-\u89e3\u7801\u5668", "\u7f16\u7801\u5668-\u89e3\u7801\u5668\u67b6\u6784"},
                "display": "\u7f16\u7801\u5668-\u89e3\u7801\u5668\u67b6\u6784",
            },
        }

        lowered = item.lower()
        for group in alias_groups.values():
            if lowered in group["aliases"]:
                return group["display"]
        return item

    def _dedupe_names(self, values: List[str]) -> List[str]:
        ordered: List[str] = []
        seen = set()
        for value in values:
            item = self._normalize_display_name(value)
            if not item:
                continue
            key = item.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(item)
        return ordered

    def _format_name_list(self, values: List[str], limit: int = 4) -> str:
        names = self._dedupe_names(values)
        if not names:
            return ""
        visible = names[:limit]
        suffix = "\u7b49" if len(names) > limit else ""
        return "\u3001".join(visible) + suffix

    def _select_subject_record(self, entity: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        canonical = self._canonicalize_entity(entity)
        for record in records:
            if self._canonicalize_entity(record.get("name", "")) == canonical:
                return record
        return records[0] if records else {}

    def _relation_buckets(self, records: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        buckets: Dict[str, List[str]] = {}
        for record in records:
            relation = (record.get("relation") or "").strip()
            query_entity = self._canonicalize_entity(record.get("_query_entity", ""))
            related_name = (record.get("related_name") or "").strip()
            name_value = (record.get("name") or "").strip()
            candidate = related_name or name_value
            if query_entity and candidate and self._canonicalize_entity(candidate) == query_entity:
                candidate = ""
            if not relation or not candidate:
                continue
            buckets.setdefault(relation, []).append(candidate)
        return {relation: self._dedupe_names(names) for relation, names in buckets.items()}

    def _entity_traits(self, description: str, relation_buckets: Dict[str, List[str]]) -> List[str]:
        desc = (description or "").lower()
        contains_names = " ".join(relation_buckets.get("CONTAINS", [])).lower()
        uses_names = " ".join(relation_buckets.get("USES", [])).lower()

        traits: List[str] = []
        if "encoder" in desc or "\u7f16\u7801\u5668" in description:
            if "\u53cc\u5411" in description:
                traits.append("\u66f4\u504f\u5411\u53cc\u5411\u7f16\u7801\u7406\u89e3")
            else:
                traits.append("\u66f4\u504f\u5411\u7f16\u7801\u5668\u8868\u793a\u5b66\u4e60")
        if "decoder" in desc or "\u89e3\u7801\u5668" in description or "\u89e3\u7801\u5668" in contains_names:
            traits.append("\u66f4\u504f\u5411\u89e3\u7801\u5668\u5f0f\u751f\u6210")
        if "\u751f\u6210" in description or "\u56e0\u679c\u8bed\u8a00\u6a21\u578b" in contains_names or "language model" in uses_names:
            traits.append("\u66f4\u9002\u5408\u751f\u6210\u5f0f\u4efb\u52a1")
        if "\u6ce8\u610f\u529b\u673a\u5236" in description or "\u81ea\u6ce8\u610f\u529b" in description:
            traits.append("\u66f4\u50cf\u5e95\u5c42\u67b6\u6784")
        if "\u9884\u8bad\u7ec3\u6a21\u578b" in description:
            traits.append("\u66f4\u50cf\u5177\u4f53\u9884\u8bad\u7ec3\u6a21\u578b")
        return self._dedupe_names(traits)

    def _pick_relation_evidence(self, relation_buckets: Dict[str, List[str]]) -> Tuple[str, List[str]]:
        for relation in ["EVOLVED_FROM", "CONTAINS", "USES"]:
            names = relation_buckets.get(relation, [])
            if names:
                return relation, names
        return "", []

    def _architecture_component_names(self, relation_buckets: Dict[str, List[str]]) -> List[str]:
        candidates = self._dedupe_names(
            relation_buckets.get("CONTAINS", []) + relation_buckets.get("USES", [])
        )
        if not candidates:
            return []

        components: List[str] = []
        for key in [
            "Encoder-Decoder",
            "编码器",
            "解码器",
            "Self-Attention",
            "自注意力机制",
            "Multi-Head Attention",
            "多头注意力",
            "位置编码",
            "前馈神经网络",
            "词向量",
            "Word Embedding",
            "WordPiece",
            "掩码语言模型",
            "GELU",
        ]:
            display_key = self._normalize_display_name(key)
            if display_key in candidates and display_key not in components:
                components.append(display_key)
        return components

    def _contains_summary(self, target: str, entity_records: List[Dict[str, Any]], question: str) -> str:
        relation_buckets = self._relation_buckets(entity_records)
        contains_names = relation_buckets.get("CONTAINS", [])
        uses_names = relation_buckets.get("USES", [])
        normalized = self._normalize_question(question)

        architecture_keywords = ["\u67b6\u6784", "\u6846\u67b6", "\u7ed3\u6784", "\u57fa\u672c", "\u6838\u5fc3"]
        if any(token in normalized for token in architecture_keywords):
            priority_contains = self._architecture_component_names(relation_buckets)
            extra_uses = []
            for key in contains_names + uses_names:
                if key not in priority_contains and key not in extra_uses:
                    extra_uses.append(key)
            for key in ["\u6b8b\u5dee\u8fde\u63a5", "\u5c42\u5f52\u4e00\u5316", "Softmax"]:
                if key in uses_names and key not in extra_uses:
                    extra_uses.append(key)

            if priority_contains:
                answer = (
                    f"{target} \u7684\u57fa\u672c\u67b6\u6784\u53ef\u4ee5\u6982\u62ec\u4e3a "
                    f"{self._format_name_list(priority_contains, limit=6)}\u3002"
                )
                if extra_uses:
                    answer += f" \u7ed3\u6784\u4e0a\u8fd8\u5e38\u4f1a\u642d\u914d {self._format_name_list(extra_uses, limit=4)} \u8fd9\u4e9b\u5173\u952e\u673a\u5236\u6216\u7ec4\u4ef6\u3002"
                return answer

        if contains_names:
            answer = f"{target} \u7684\u6838\u5fc3\u7ec4\u6210\u6216\u76f8\u5173\u6a21\u5757\u5305\u62ec {self._format_name_list(contains_names, limit=6)}\u3002"
            if uses_names:
                answer += f" \u76f8\u5173\u652f\u6491\u7ec4\u4ef6\u8fd8\u6709 {self._format_name_list(uses_names, limit=4)}\u3002"
            return answer

        if uses_names:
            return f"{target} \u5f53\u524d\u5728\u56fe\u8c31\u4e2d\u76f4\u63a5\u5173\u8054\u5230\u7684\u5173\u952e\u673a\u5236\u5305\u62ec {self._format_name_list(uses_names, limit=5)}\u3002"

        return f"{target} \u7684\u7ed3\u6784\u4fe1\u606f\u6682\u65f6\u4e3b\u8981\u4f53\u73b0\u5728\u76f8\u5173\u8282\u70b9\u5173\u8054\u4e2d\u3002"

    def _append_missing_entity_hint(self, answer: str, entity_status: Optional[List[Dict[str, Any]]] = None) -> str:
        missing = [item["entity"] for item in (entity_status or []) if not item.get("graph_hit")]
        if not missing:
            return answer
        return f"{answer} \u56fe\u8c31\u4e2d\u6682\u65f6\u6ca1\u6709\u67e5\u5230 {self._format_name_list(missing, limit=3)} \u7684\u76f4\u63a5\u8bb0\u5f55\u3002"

    def _should_use_llm_for_answer(
        self,
        intent: str,
        results: List[Dict[str, Any]],
        entity_status: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        if not self.use_llm or not self.llm_service:
            return False
        if not results:
            return True

        statuses = entity_status or []
        if not statuses:
            return intent in {"general", "contains", "application", "evolution", "inventor", "related"}

        # If we only fell back to a loose entity lookup, the graph did not answer the asked relation.
        if intent in {"contains", "application", "evolution", "inventor", "related", "formula", "characteristic"}:
            if any(item.get("stage") != "template_cypher" for item in statuses):
                return True

        if intent == "contains":
            relation_buckets = self._relation_buckets(results)
            core_components = self._architecture_component_names(relation_buckets)
            all_components = self._dedupe_names(
                relation_buckets.get("CONTAINS", []) + relation_buckets.get("USES", [])
            )
            if len(core_components) < 2 and len(all_components) < 4:
                return True

        if intent == "formula":
            return not any((record.get("formula") or "").strip() for record in results)
        if intent == "characteristic":
            return not any((record.get("characteristics") or "").strip() for record in results)

        return intent == "general" and not any(item.get("graph_hit") for item in statuses)

    def _build_llm_answer_context(
        self,
        question: str,
        intent: str,
        entities: List[str],
        results: List[Dict[str, Any]],
        entity_status: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Keep LLM fallback focused when the graph has the entity but misses the asked relation."""
        if intent not in {"formula", "contains", "characteristic"}:
            return results

        focused: List[Dict[str, Any]] = []
        for entity in entities:
            entity_records = self._records_for_entity(results, entity) or results
            subject = self._select_subject_record(entity, entity_records)
            if not subject:
                continue
            focused.append(
                {
                    "name": subject.get("name") or entity,
                    "type": subject.get("type") or subject.get("subject_type") or "",
                    "description": subject.get("description") or "",
                    "formula": subject.get("formula") or "",
                    "characteristics": subject.get("characteristics") or "",
                    "_note": (
                        "The graph found this entity, but the exact property/relation asked by the user "
                        "is missing or insufficient. Do not infer or fill in that missing property."
                    ),
                }
            )

        return focused or results[:3]

    def _llm_answer_looks_broken(self, answer: str, question: str = "", intent: str = "") -> bool:
        text = (answer or "").strip()
        if not text:
            return True
        if "\ufffd" in text:
            return True
        if len(text) > 1600:
            return True
        if text.count('"') > 18 or text.count("\\") > 8:
            return True
        if re.search(r"(.{1,8})\1{8,}", text):
            return True
        if any(fragment in text for fragment in ["\u7531\u7531", "\u56e2\u961f\u961f", "\u90e8\u5206\u90e8\u5206", "\u5e38\u89c1\u7684\u7684", "\u7ec4\u7ec7\uff0c\uff0c"]):
            return True
        if len(re.findall(r"[A-Za-z]\s*[A-Za-z]?\u7531", text)) > 8:
            return True
        if intent == "formula" or "\u516c\u5f0f" in (question or ""):
            has_formula_signal = any(
                marker in text
                for marker in ["=", "\\(", "\\[", "softmax", "P(", "\u635f\u5931", "\u76ee\u6807\u51fd\u6570", "\u6ca1\u6709\u5355\u4e00", "\u6ca1\u6709\u56fa\u5b9a"]
            )
            if not has_formula_signal:
                return True
        return False

    def _general_knowledge_fallback_answer(self, question: str, entities: List[str], intent: str) -> Optional[str]:
        if not entities:
            return None
        target = entities[0]
        canonical = self._canonicalize_entity(target).lower()

        if intent == "formula":
            if canonical in {"\u6ce8\u610f\u529b\u673a\u5236", "attention", "attention mechanism"}:
                return (
                    "\u6ce8\u610f\u529b\u673a\u5236\u5e38\u7528\u7684\u7f29\u653e\u70b9\u79ef\u6ce8\u610f\u529b\u516c\u5f0f\u662f "
                    "\\(Attention(Q,K,V)=softmax(QK^T/\\sqrt{d_k})V\\)\u3002"
                    "\u5176\u4e2d Q\u3001K\u3001V \u5206\u522b\u662f\u67e5\u8be2\u3001\u952e\u548c\u503c\u5411\u91cf\uff0c"
                    "\\(d_k\\) \u7528\u4e8e\u7f29\u653e\u70b9\u79ef\u5206\u6570\u3002"
                )
            if canonical == "gpt":
                return (
                    "GPT \u6ca1\u6709\u5355\u4e00\u56fa\u5b9a\u516c\u5f0f\uff0c\u5b83\u662f decoder-only Transformer \u67b6\u6784\u3002"
                    "\u66f4\u5e38\u89c1\u7684\u8868\u8fbe\u662f\u81ea\u56de\u5f52\u8bed\u8a00\u5efa\u6a21\u76ee\u6807\uff1a"
                    "\\(L=-\\sum_t \\log P(x_t|x_{<t})\\)\uff0c\u5e76\u5728\u6bcf\u5c42\u4f7f\u7528\u56e0\u679c\u81ea\u6ce8\u610f\u529b\u548c\u524d\u9988\u7f51\u7edc\u3002"
                )
            if canonical == "bert":
                return (
                    "BERT \u6ca1\u6709\u5355\u4e00\u56fa\u5b9a\u516c\u5f0f\uff0c\u5b83\u662f\u57fa\u4e8e Transformer Encoder \u7684\u9884\u8bad\u7ec3\u67b6\u6784\u3002"
                    "\u5e38\u89c1\u8bad\u7ec3\u76ee\u6807\u662f\u63a9\u7801\u8bed\u8a00\u6a21\u578b\uff08MLM\uff09\u635f\u5931\uff0c"
                    "\u53ef\u6982\u62ec\u4e3a \\(L_{MLM}=-\\sum_{i\\in M}\\log P(x_i|x_{\\setminus M})\\)\u3002"
                )
            if canonical == "lstm":
                return (
                    "LSTM \u7684\u5178\u578b\u516c\u5f0f\u5305\u62ec\u9057\u5fd8\u95e8 \\(f_t=\\sigma(W_f[h_{t-1},x_t]+b_f)\\)\u3001"
                    "\u8f93\u5165\u95e8 \\(i_t=\\sigma(W_i[h_{t-1},x_t]+b_i)\\)\u3001"
                    "\u5019\u9009\u72b6\u6001 \\(\\tilde{C}_t=tanh(W_C[h_{t-1},x_t]+b_C)\\)\u3001"
                    "\u72b6\u6001\u66f4\u65b0 \\(C_t=f_t*C_{t-1}+i_t*\\tilde{C}_t\\)\u3002"
                )
            return f"{target} \u901a\u5e38\u4e0d\u662f\u7528\u5355\u4e00\u516c\u5f0f\u5b8c\u6574\u8868\u793a\uff0c\u66f4\u5e38\u89c1\u7684\u662f\u7528\u8bad\u7ec3\u76ee\u6807\u3001\u635f\u5931\u51fd\u6570\u548c\u6838\u5fc3\u8ba1\u7b97\u6a21\u5757\u6765\u63cf\u8ff0\u3002"

        if intent == "contains":
            if canonical == "gpt":
                return "GPT \u7684\u67b6\u6784\u901a\u5e38\u662f decoder-only Transformer\uff0c\u4e3b\u8981\u5305\u62ec token/position embedding\u3001\u56e0\u679c\u81ea\u6ce8\u610f\u529b\u5c42\u3001\u524d\u9988\u7f51\u7edc\u3001\u6b8b\u5dee\u8fde\u63a5\u3001LayerNorm \u548c\u8bed\u8a00\u6a21\u578b\u8f93\u51fa\u5934\u3002"
            if canonical == "bert":
                return "BERT \u7684\u67b6\u6784\u662f Transformer Encoder \u5806\u53e0\uff0c\u4e3b\u8981\u5305\u62ec token embedding\u3001segment embedding\u3001position embedding\u3001\u591a\u5934\u81ea\u6ce8\u610f\u529b\u3001\u524d\u9988\u7f51\u7edc\u3001LayerNorm \u548c\u7528\u4e8e\u9884\u8bad\u7ec3\u4efb\u52a1\u7684\u8f93\u51fa\u5c42\u3002"
            if canonical == "openai":
                return "OpenAI \u662f\u7814\u7a76\u673a\u6784\uff0c\u4e0d\u662f\u6a21\u578b\u6216\u7b97\u6cd5\uff0c\u56e0\u6b64\u4e0d\u9002\u5408\u6309\u201c\u6a21\u5757\u67b6\u6784\u201d\u62c6\u5206\u3002\u5982\u679c\u6309\u7ec4\u7ec7\u529f\u80fd\u7406\u89e3\uff0c\u5b83\u901a\u5e38\u53ef\u5206\u4e3a\u57fa\u7840\u7814\u7a76\u3001\u6a21\u578b\u8bad\u7ec3\u3001\u5b89\u5168\u5bf9\u9f50\u3001\u5de5\u7a0b\u5e73\u53f0\u548c\u4ea7\u54c1\u843d\u5730\u7b49\u90e8\u5206\u3002"
        return None

    def _llm_unavailable_answer(
        self,
        question: str,
        entities: List[str],
        results: List[Dict[str, Any]],
        intent: str,
    ) -> str:
        target = entities[0] if entities else "\u8be5\u95ee\u9898"

        if intent == "contains":
            relation_buckets = self._relation_buckets(results)
            partial = (
                self._architecture_component_names(relation_buckets)
                or relation_buckets.get("CONTAINS", [])
                or relation_buckets.get("USES", [])
            )
            if partial:
                return (
                    f"\u56fe\u8c31\u91cc\u53ea\u627e\u5230 {target} \u7684\u90e8\u5206\u76f8\u5173\u4fe1\u606f\uff0c"
                    f"\u6bd4\u5982 {self._format_name_list(partial, limit=5)}\uff0c"
                    "\u4f46\u8fd9\u4e9b\u8fd8\u4e0d\u8db3\u4ee5\u5b8c\u6574\u56de\u7b54\u201c\u67b6\u6784/\u7ed3\u6784\u201d\u95ee\u9898\uff0c"
                    "\u800c\u4e14\u5f53\u524d\u5927\u6a21\u578b\u670d\u52a1\u6682\u65f6\u4e0d\u53ef\u7528\u3002"
                )
            return (
                f"\u56fe\u8c31\u91cc\u6682\u65f6\u6ca1\u6709 {target} \u7684\u5b8c\u6574\u67b6\u6784\u4fe1\u606f\uff0c"
                "\u672c\u6765\u5e94\u8be5\u8f6c\u7ed9\u5927\u6a21\u578b\u8865\u7b54\uff0c"
                "\u4f46\u5f53\u524d\u5927\u6a21\u578b\u670d\u52a1\u4e0d\u53ef\u7528\u3002"
            )

        return (
            f"\u56fe\u8c31\u91cc\u73b0\u6709\u4fe1\u606f\u8fd8\u4e0d\u8db3\u4ee5\u51c6\u786e\u56de\u7b54\u201c{question}\u201d\uff0c"
            "\u672c\u6765\u5e94\u8be5\u8f6c\u7ed9\u5927\u6a21\u578b\u8865\u7b54\uff0c"
            "\u4f46\u5f53\u524d\u5927\u6a21\u578b\u670d\u52a1\u6682\u65f6\u4e0d\u53ef\u7528\u3002"
        )

    def format_answer(
        self,
        question: str,
        entities: List[str],
        results: List[Dict[str, Any]],
        intent: str,
        entity_status: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        target = entities[0] if entities else "\u8be5\u95ee\u9898"
        if not results:
            if entities:
                return f"\u56fe\u8c31\u91cc\u6682\u65f6\u6ca1\u6709\u67e5\u5230\u201c{target}\u201d\u7684\u76f4\u63a5\u8bb0\u5f55\uff0c\u53ef\u4ee5\u6362\u4e00\u79cd\u95ee\u6cd5\uff0c\u6216\u8005\u7ee7\u7eed\u8ffd\u95ee\u5b83\u7684\u5e94\u7528\u3001\u6765\u6e90\u3001\u7ed3\u6784\u7b49\u4fe1\u606f\u3002"
            return "\u6211\u6682\u65f6\u8fd8\u6ca1\u6709\u5b9a\u4f4d\u5230\u660e\u786e\u5b9e\u4f53\uff0c\u53ef\u4ee5\u6362\u6210\u201c\u4ec0\u4e48\u662f BERT\u201d\u201cTransformer \u6709\u4ec0\u4e48\u5e94\u7528\u201d\u8fd9\u7c7b\u95ee\u6cd5\u3002"

        related_names_all = self._dedupe_names([record.get("related_name") for record in results if record.get("related_name")])
        record_names_all = self._dedupe_names([record.get("name") for record in results if record.get("name")])

        if intent == "comparison" and len(entities) >= 2:
            left, right = entities[:2]
            left_records = self._records_for_entity(results, left)
            right_records = self._records_for_entity(results, right)
            left_subject = self._select_subject_record(left, left_records)
            right_subject = self._select_subject_record(right, right_records)
            left_desc = (left_subject.get("description") or "").strip()
            right_desc = (right_subject.get("description") or "").strip()
            left_relations = self._relation_buckets(left_records)
            right_relations = self._relation_buckets(right_records)
            left_names = self._dedupe_names([item.get("name") or item.get("related_name") for item in left_records])
            right_names = self._dedupe_names([item.get("name") or item.get("related_name") for item in right_records])
            shared = [name for name in left_names if name in right_names and name.lower() not in {left.lower(), right.lower()}]
            left_only = [name for name in left_names if name not in shared and name.lower() != left.lower()]
            right_only = [name for name in right_names if name not in shared and name.lower() != right.lower()]
            pieces = []

            left_desc_lower = left_desc.lower()
            right_desc_lower = right_desc.lower()
            if left.lower() in right_desc_lower:
                if "encoder" in right_desc_lower or "\u7f16\u7801\u5668" in right_desc:
                    pieces.append(f"{right} \u66f4\u50cf\u662f\u57fa\u4e8e {left} \u53d1\u5c55\u51fa\u6765\u7684\u7f16\u7801\u5668\u9884\u8bad\u7ec3\u6a21\u578b\u3002")
                elif "decoder" in right_desc_lower or "\u89e3\u7801\u5668" in right_desc:
                    pieces.append(f"{right} \u66f4\u50cf\u662f\u57fa\u4e8e {left} \u53d1\u5c55\u51fa\u6765\u7684\u89e3\u7801\u5668\u751f\u6210\u6a21\u578b\u3002")
                else:
                    pieces.append(f"{right} \u662f\u57fa\u4e8e {left} \u5ef6\u5c55\u51fa\u6765\u7684\u5177\u4f53\u6a21\u578b\u3002")
            elif right.lower() in left_desc_lower:
                if "encoder" in left_desc_lower or "\u7f16\u7801\u5668" in left_desc:
                    pieces.append(f"{left} \u66f4\u50cf\u662f\u57fa\u4e8e {right} \u53d1\u5c55\u51fa\u6765\u7684\u7f16\u7801\u5668\u9884\u8bad\u7ec3\u6a21\u578b\u3002")
                elif "decoder" in left_desc_lower or "\u89e3\u7801\u5668" in left_desc:
                    pieces.append(f"{left} \u66f4\u50cf\u662f\u57fa\u4e8e {right} \u53d1\u5c55\u51fa\u6765\u7684\u89e3\u7801\u5668\u751f\u6210\u6a21\u578b\u3002")
                else:
                    pieces.append(f"{left} \u662f\u57fa\u4e8e {right} \u5ef6\u5c55\u51fa\u6765\u7684\u5177\u4f53\u6a21\u578b\u3002")

            left_traits = self._entity_traits(left_desc, left_relations)
            right_traits = self._entity_traits(right_desc, right_relations)
            if left_traits and right_traits:
                pieces.append(f"{left}{left_traits[0]}\uff0c{right}{right_traits[0]}\u3002")

            left_relation, left_evidence = self._pick_relation_evidence(left_relations)
            right_relation, right_evidence = self._pick_relation_evidence(right_relations)
            if left_evidence and right_evidence:
                relation_labels = {
                    "EVOLVED_FROM": "\u6f14\u5316\u94fe",
                    "CONTAINS": "\u7ed3\u6784\u6216\u7ec4\u6210",
                    "USES": "\u5e94\u7528\u6216\u80fd\u529b",
                }
                left_label = relation_labels.get(left_relation, "\u5173\u8054")
                right_label = relation_labels.get(right_relation, "\u5173\u8054")
                pieces.append(
                    f"\u4ece\u56fe\u8c31\u5173\u8054\u770b\uff0c{left} \u7684{left_label}\u66f4\u591a\u6307\u5411 {self._format_name_list(left_evidence)}\uff1b"
                    f"{right} \u5219\u66f4\u591a\u6307\u5411 {self._format_name_list(right_evidence)}\u3002"
                )

            if shared and not pieces:
                pieces.append(f"{left} \u548c {right} \u90fd\u4e0e {self._format_name_list(shared)} \u6709\u5173\u8054\u3002")
            if left_only and not left_evidence:
                pieces.append(f"\u66f4\u504f\u5411 {left} \u7684\u76f8\u5173\u8282\u70b9\u6709 {self._format_name_list(left_only)}\u3002")
            if right_only and not right_evidence:
                pieces.append(f"\u66f4\u504f\u5411 {right} \u7684\u76f8\u5173\u8282\u70b9\u6709 {self._format_name_list(right_only)}\u3002")
            if not pieces:
                pieces.append(f"\u56fe\u8c31\u4e2d\u5df2\u7ecf\u627e\u5230 {left} \u548c {right} \u7684\u76f8\u5173\u8bb0\u5f55\uff0c\u4f46\u5f53\u524d\u5173\u7cfb\u8fd8\u4e0d\u8db3\u4ee5\u76f4\u63a5\u6982\u62ec\u5b8c\u6574\u5dee\u5f02\u3002")
            return self._append_missing_entity_hint(" ".join(pieces), entity_status)

        entity_records = self._records_for_entity(results, target) or results
        subject_record = self._select_subject_record(target, entity_records)
        subject_name = subject_record.get("name") or target
        description = (subject_record.get("description") or "").strip()
        node_type = (subject_record.get("type") or "").strip()
        subject_type = (
            (subject_record.get("subject_type") or "").strip()
            or node_type
            or next((record.get("subject_type", "") for record in entity_records if record.get("subject_type")), "")
        )
        related_names = self._dedupe_names([record.get("related_name") for record in entity_records if record.get("related_name")])
        record_names = self._dedupe_names([record.get("name") for record in entity_records if record.get("name") and record.get("name") != subject_name])

        if intent == "definition":
            if description and node_type:
                answer = f"{subject_name} \u5c5e\u4e8e {node_type}\u3002{description}"
            elif description:
                answer = f"{subject_name}\uff1a{description}"
            elif node_type:
                answer = f"{subject_name} \u5c5e\u4e8e {node_type}\u3002"
            else:
                answer = f"\u56fe\u8c31\u4e2d\u5df2\u627e\u5230 {subject_name} \u7684\u8282\u70b9\u8bb0\u5f55\u3002"
            if related_names:
                if answer[-1] not in "\u3002\uff01\uff1f":
                    answer += "\u3002"
                answer += f" \u5b83\u8fd8\u4e0e {self._format_name_list(related_names)} \u76f4\u63a5\u76f8\u5173\u3002"
            return self._append_missing_entity_hint(answer, entity_status)

        if intent == "formula":
            formula = (subject_record.get("formula") or "").strip()
            if formula:
                answer = f"{subject_name} \u7684\u5178\u578b\u516c\u5f0f\u6216\u8868\u8fbe\u5f0f\u662f\uff1a{formula}\u3002"
            elif description:
                answer = f"\u56fe\u8c31\u6682\u65f6\u6ca1\u6709\u5355\u72ec\u8bb0\u5f55 {subject_name} \u7684\u516c\u5f0f\uff0c\u4f46\u5df2\u77e5\u5b83\u7684\u6982\u5ff5\u4fe1\u606f\uff1a{description}"
            else:
                answer = f"\u56fe\u8c31\u6682\u65f6\u6ca1\u6709\u627e\u5230 {subject_name} \u7684\u516c\u5f0f\u8bb0\u5f55\u3002"
            return self._append_missing_entity_hint(answer, entity_status)

        if intent == "characteristic":
            characteristics = (subject_record.get("characteristics") or "").strip()
            if characteristics:
                answer = f"{subject_name} \u7684\u6838\u5fc3\u7279\u70b9\u5305\u62ec\uff1a{characteristics}"
            elif description:
                answer = f"{subject_name} \u7684\u8981\u70b9\u53ef\u4ee5\u4ece\u5b9a\u4e49\u7406\u89e3\uff1a{description}"
            elif related_names:
                answer = f"\u56fe\u8c31\u6ca1\u6709\u5355\u72ec\u5199\u51fa {subject_name} \u7684\u7279\u70b9\uff0c\u4f46\u5b83\u4e0e {self._format_name_list(related_names, limit=5)} \u76f4\u63a5\u76f8\u5173\u3002"
            else:
                answer = f"\u56fe\u8c31\u6682\u65f6\u6ca1\u6709\u627e\u5230 {subject_name} \u7684\u7279\u70b9\u8bb0\u5f55\u3002"
            return self._append_missing_entity_hint(answer, entity_status)

        if intent == "inventor":
            organizations = self._dedupe_names(
                [record.get("name") for record in entity_records if record.get("relation") == "DEVELOPED_BY"]
            )
            authors = self._dedupe_names(
                [record.get("name") for record in entity_records if record.get("relation") == "INVENTED_BY"]
            )

            if organizations and authors:
                answer = (
                    f"{target} \u7531 {self._format_name_list(organizations, limit=3)} \u63d0\u51fa\u6216\u5f00\u53d1\uff0c"
                    f"\u76f8\u5173\u4f5c\u8005\u5305\u62ec {self._format_name_list(authors, limit=4)}\u3002"
                )
            elif organizations:
                answer = f"{target} \u7531 {self._format_name_list(organizations, limit=4)} \u63d0\u51fa\u6216\u5f00\u53d1\u3002"
            elif authors:
                answer = f"{target} \u7684\u76f8\u5173\u63d0\u51fa\u8005\u6216\u4f5c\u8005\u5305\u62ec {self._format_name_list(authors, limit=4)}\u3002"
            else:
                developers = record_names or record_names_all
                answer = f"{target} \u7684\u76f8\u5173\u63d0\u51fa\u8005\u6216\u7814\u53d1\u65b9\u5305\u62ec {self._format_name_list(developers, limit=5)}\u3002"
            return self._append_missing_entity_hint(answer, entity_status)

        if intent == "application":
            applications = record_names or related_names or record_names_all
            normalized_question = self._normalize_question(question)
            asks_for_model = any(token in normalized_question for token in ["\u7528\u4ec0\u4e48\u6a21\u578b", "\u7528\u54ea\u4e9b\u6a21\u578b", "\u4ec0\u4e48\u6a21\u578b"])
            if subject_type == "Task" or asks_for_model:
                answer = f"{target} \u5e38\u7528\u6216\u76f8\u5173\u7684\u6a21\u578b/\u6280\u672f\u5305\u62ec {self._format_name_list(applications, limit=6)}\u3002"
            else:
                answer = f"{target} \u7684\u5e38\u89c1\u5e94\u7528\u65b9\u5411\u5305\u62ec {self._format_name_list(applications, limit=5)}\u3002"
            return self._append_missing_entity_hint(answer, entity_status)

        if intent == "evolution":
            origins = record_names or related_names or record_names_all
            answer = f"{target} \u4e3b\u8981\u4e0e {self._format_name_list(origins, limit=5)} \u5b58\u5728\u6765\u6e90\u6216\u6f14\u5316\u5173\u7cfb\u3002"
            return self._append_missing_entity_hint(answer, entity_status)

        if intent == "contains":
            answer = self._contains_summary(target, entity_records, question)
            return self._append_missing_entity_hint(answer, entity_status)

        if intent == "related":
            related = related_names or record_names or record_names_all or related_names_all
            answer = f"\u4e0e {target} \u76f4\u63a5\u76f8\u5173\u7684\u8282\u70b9\u5305\u62ec {self._format_name_list(related, limit=6)}\u3002"
            return self._append_missing_entity_hint(answer, entity_status)

        summary_names = related_names or record_names or related_names_all or record_names_all
        if description or node_type:
            if description and node_type:
                answer = f"{subject_name} \u5c5e\u4e8e {node_type}\u3002{description}"
            elif description:
                answer = f"{subject_name}\uff1a{description}"
            else:
                answer = f"{subject_name} \u5c5e\u4e8e {node_type}\u3002"
            if summary_names:
                if answer[-1] not in "\u3002\uff01\uff1f":
                    answer += "\u3002"
                answer += f" \u56fe\u8c31\u4e2d\u7684\u76f8\u5173\u8282\u70b9\u8fd8\u6709 {self._format_name_list(summary_names, limit=6)}\u3002"
        else:
            answer = f"\u56fe\u8c31\u4e2d\u4e0e {target} \u76f8\u5173\u7684\u91cd\u70b9\u8282\u70b9\u6709 {self._format_name_list(summary_names, limit=6)}\u3002"
        return self._append_missing_entity_hint(answer, entity_status)


    def answer_question_llm(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        if not self.use_llm or not self.llm_service:
            return self.answer_question_rule_based(question, session_id=session_id)

        session_ctx = self._get_session_context(session_id)
        raw_entities = self.extract_entities(question)
        if not raw_entities:
            raw_entities = self._semantic_entity_candidates(question)
        intent_info = self.match_intent(question, raw_entities, session_ctx=session_ctx)
        entities = self._resolve_context_entities(question, raw_entities, session_ctx, intent_info)
        llm_question = self._compose_llm_question(question, session_ctx)
        llm_used_for_intent = False

        try:
            should_use_llm_understanding = (
                not entities
                or intent_info.get("confidence", 0) < 0.5
                or (intent_info.get("intent") in {"general", "definition"} and not raw_entities)
            )
            understanding = None
            if should_use_llm_understanding:
                understanding = self.llm_service.understand_question(llm_question, self.get_all_entities())
                llm_entities = [self._canonicalize_entity(entity) for entity in understanding.get("entities", [])]
                entities = self._resolve_context_entities(
                    question,
                    self._merge_entities(entities, llm_entities),
                    session_ctx,
                    intent_info,
                )
                llm_intent = understanding.get("intent", "general")
                local_intent = intent_info.get("intent", "general")
                local_confidence = intent_info.get("confidence", 0)
                protected_definition = local_intent == "definition" and (
                    intent_info.get("reason") in {"entity_only", "explicit_definition"} or self._is_entity_only_question(question, entities)
                )
                should_accept_llm_intent = False
                if llm_intent and llm_intent != "general":
                    should_accept_llm_intent = (
                        local_confidence < 0.56
                        or local_intent == "general"
                        or (local_intent == "definition" and not protected_definition and local_confidence < 0.7)
                    )
                elif llm_intent == "general":
                    should_accept_llm_intent = local_intent == "general" and local_confidence < 0.5

                if llm_intent and should_accept_llm_intent:
                    intent_info = {
                        "intent": llm_intent,
                        "template": llm_intent,
                        "confidence": 0.66,
                        "reason": "llm_understanding",
                    }
                    llm_used_for_intent = True

            intent = intent_info.get("intent", "general")

            if not entities:
                answer = self.llm_service.generate_answer(
                    llm_question,
                    [],
                    [],
                    hit_entities=[],
                    missing_entities=[],
                    entity_status=[],
                )
                answer = self._clean_text_value(answer)
                matched_nodes, focus_entity = self._derive_graph_focus(question, answer, [], [], session_ctx=session_ctx)
                remembered_entities = understanding.get("entities", []) if understanding else []
                self._remember_session(
                    session_id,
                    question,
                    answer,
                    remembered_entities,
                    intent,
                    graph_entities=matched_nodes,
                    focus_entity=focus_entity,
                )
                return {
                    "answer": answer,
                    "entities": remembered_entities,
                    "relations": [],
                    "session_id": session_id,
                    "cypher": None,
                    "intent": intent,
                    "focus_entity": focus_entity,
                    "llm_enhanced": True,
                    "graph_record_count": 0,
                    "graph_hit": False,
                    "query_stage": "llm_direct",
                    "matched_nodes": matched_nodes,
                    "_general_knowledge_ready": True,
                }

            results, entity_status, cypher, query_stage = self._run_graph_queries(entities, intent)
            hit_entities = [item["entity"] for item in entity_status if item["graph_hit"]]
            missing_entities = [item["entity"] for item in entity_status if not item["graph_hit"]]

            llm_used_for_answer = False
            llm_needed_for_answer = self._should_use_llm_for_answer(intent, results, entity_status)
            if llm_needed_for_answer:
                try:
                    llm_results = self._build_llm_answer_context(question, intent, entities, results, entity_status)
                    answer = self.llm_service.generate_answer(
                        llm_question,
                        llm_results,
                        entities,
                        hit_entities=hit_entities,
                        missing_entities=missing_entities,
                        entity_status=entity_status,
                        allow_fallback=False,
                    )
                    if self._llm_answer_looks_broken(answer, question, intent):
                        logger.warning("LLM answer looked broken; retrying with minimal context")
                        answer = self.llm_service.generate_answer(
                            llm_question,
                            [],
                            entities,
                            hit_entities=hit_entities,
                            missing_entities=missing_entities,
                            entity_status=entity_status,
                            allow_fallback=False,
                        )
                    if self._llm_answer_looks_broken(answer, question, intent):
                        fallback_answer = self._general_knowledge_fallback_answer(question, entities, intent)
                        if fallback_answer:
                            answer = fallback_answer
                        else:
                            raise ValueError("LLM answer quality check failed")
                    llm_used_for_answer = True
                except Exception as exc:
                    logger.warning(f"LLM answer generation failed, fallback to template: {exc}")
                    answer = self._llm_unavailable_answer(question, entities, results, intent)
            else:
                answer = self.format_answer(question, entities, results, intent, entity_status=entity_status)

            answer = self._clean_text_value(answer)
            relations = self._build_relations(entities, results)
            matched_nodes, focus_entity = self._derive_graph_focus(question, answer, entities, results, session_ctx=session_ctx)
            self._remember_session(
                session_id,
                question,
                answer,
                entities,
                intent,
                graph_entities=matched_nodes,
                focus_entity=focus_entity,
            )
            return {
                "answer": answer,
                "entities": entities,
                "relations": relations,
                "session_id": session_id,
                "cypher": cypher,
                "intent": intent,
                "focus_entity": focus_entity,
                "llm_enhanced": bool(llm_used_for_intent or llm_used_for_answer),
                "graph_record_count": len(results),
                "graph_hit": len(results) > 0,
                "query_stage": query_stage,
                "matched_nodes": matched_nodes,
                "_general_knowledge_ready": bool(llm_used_for_answer),
            }
        except Exception as exc:
            logger.error(f"LLM QA error: {exc}, falling back to rule-based")
            return self.answer_question_rule_based(question, session_id=session_id)

    def answer_question_rule_based(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        session_ctx = self._get_session_context(session_id)
        raw_entities = self.extract_entities(question)
        if not raw_entities:
            raw_entities = self._semantic_entity_candidates(question)
        intent_info = self.match_intent(question, raw_entities, session_ctx=session_ctx)
        entities = self._resolve_context_entities(question, raw_entities, session_ctx, intent_info)
        intent = intent_info.get("intent", "general")

        if not entities:
            answer = "\u6211\u6682\u65f6\u8fd8\u6ca1\u6709\u5b9a\u4f4d\u5230\u660e\u786e\u5b9e\u4f53\uff0c\u53ef\u4ee5\u6362\u6210\u201c\u4ec0\u4e48\u662f BERT\u201d\u201cTransformer \u6709\u4ec0\u4e48\u5e94\u7528\u201d\u8fd9\u7c7b\u95ee\u6cd5\uff0c\u6216\u8005\u57fa\u4e8e\u4e0a\u4e00\u8f6e\u7ee7\u7eed\u8ffd\u95ee\u3002"
            answer = self._clean_text_value(answer)
            self._remember_session(session_id, question, answer, [], intent)
            return {
                "answer": answer,
                "entities": [],
                "relations": [],
                "session_id": session_id,
                "cypher": None,
                "intent": intent,
                "focus_entity": None,
                "llm_enhanced": False,
                "graph_record_count": 0,
                "graph_hit": False,
                "query_stage": "none",
                "matched_nodes": [],
            }

        results, entity_status, cypher, query_stage = self._run_graph_queries(entities, intent)
        answer = self.format_answer(question, entities, results, intent, entity_status=entity_status)
        answer = self._clean_text_value(answer)
        relations = self._build_relations(entities, results)
        matched_nodes, focus_entity = self._derive_graph_focus(question, answer, entities, results, session_ctx=session_ctx)
        self._remember_session(
            session_id,
            question,
            answer,
            entities,
            intent,
            graph_entities=matched_nodes,
            focus_entity=focus_entity,
        )
        return {
            "answer": answer,
            "entities": entities,
            "relations": relations,
            "session_id": session_id,
            "cypher": cypher,
            "intent": intent,
            "focus_entity": focus_entity,
            "llm_enhanced": False,
            "graph_record_count": len(results),
            "graph_hit": len(results) > 0,
            "query_stage": query_stage,
            "matched_nodes": matched_nodes,
        }


    def answer_question_agent(
        self,
        question: str,
        session_id: Optional[str] = None,
        mode: str = "auto",
    ) -> Dict[str, Any]:
        logger.info("Question [%s]: %s", mode, question)
        if mode == "smart":
            raw_response = self.answer_question_llm(question, session_id=session_id)
        elif mode == "rule":
            raw_response = self.answer_question_rule_based(question, session_id=session_id)
        elif self.use_llm and self.llm_service:
            raw_response = self.answer_question_llm(question, session_id=session_id)
        else:
            raw_response = self.answer_question_rule_based(question, session_id=session_id)
        raw_response["_agent_mode"] = mode
        return self.agent_runtime.enrich_response(question, raw_response)

    def general_knowledge_fallback(
        self,
        question: str,
        entities: List[str],
        intent: str,
        current_answer: str,
        allow_llm: bool = True,
    ) -> Dict[str, Any]:
        """Answer beyond the graph while keeping provenance explicit."""
        if allow_llm and self.llm_service and self.llm_service.is_available():
            return {
                "answer": self.llm_service.generate_general_knowledge_answer(question, entities),
                "available": True,
            }
        deterministic = self._general_knowledge_fallback_answer(question, entities, intent)
        return {
            "answer": deterministic or current_answer,
            "available": bool(deterministic),
        }

    def answer_question(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        return self.answer_question_agent(question, session_id=session_id, mode="auto")


kbqa_engine: Optional[KBQAEngine] = None
kbqa_engine_error: Optional[str] = None
kbqa_engine_lock = Lock()


def initialize_kbqa_engine() -> Optional[KBQAEngine]:
    global kbqa_engine, kbqa_engine_error

    if kbqa_engine is not None:
        return kbqa_engine

    with kbqa_engine_lock:
        if kbqa_engine is not None:
            return kbqa_engine
        try:
            kbqa_engine = KBQAEngine()
            kbqa_engine_error = None
        except Exception as exc:
            kbqa_engine_error = str(exc)
            logger.exception("Failed to initialize KBQA engine")
            return None
        return kbqa_engine


def require_kbqa_engine() -> KBQAEngine:
    engine = initialize_kbqa_engine()
    if engine is None:
        detail = kbqa_engine_error or "KBQA engine is not initialized"
        raise HTTPException(status_code=503, detail=f"KBQA engine unavailable: {detail}")
    return engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_kbqa_engine()
    yield
    try:
        if kbqa_engine is not None:
            kbqa_engine.close()
    except Exception:
        pass


app = FastAPI(title="GraphMind GraphRAG Agent", version="3.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return api_info()


@app.get("/api", include_in_schema=False)
def api_info():
    engine = kbqa_engine
    return {
        "message": "GraphMind GraphRAG 知识 Agent",
        "version": "3.0.0",
        "engine_ready": engine is not None,
        "engine_error": kbqa_engine_error,
        "llm_enabled": bool(engine and engine.use_llm),
        "endpoints": {
            "ask": "/api/ask",
            "ask_smart": "/api/ask/smart",
            "ask_rule": "/api/ask/rule",
            "stats": "/api/stats",
            "entities": "/api/entities",
            "graph": "/api/graph",
            "entity_subgraph": "/api/graph/entity/{name}",
            "types": "/api/types",
            "search": "/api/search",
            "tools": "/api/tools",
            "health": "/api/health",
        },
    }


@app.get("/api/health")
def api_health():
    engine = kbqa_engine
    db_ready = False
    db_error = None
    if engine is not None:
        try:
            with engine.driver.session() as session:
                db_ready = session.run("RETURN 1 AS ok").single()["ok"] == 1
        except Exception as exc:
            db_error = str(exc)
    return {
        "status": "online" if engine is not None and db_ready else "degraded",
        "engine_ready": engine is not None,
        "engine_error": kbqa_engine_error,
        "db_ready": db_ready,
        "db_error": db_error,
        "llm_enabled": bool(engine and engine.use_llm),
    }


@app.post("/api/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    engine = require_kbqa_engine()
    try:
        return AnswerResponse(**engine.answer_question(request.question, session_id=request.session_id))
    except Exception as exc:
        logger.error(f"Error processing question: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ask/smart", response_model=AnswerResponse)
def ask_question_smart(request: QuestionRequest):
    engine = require_kbqa_engine()
    try:
        if not engine.use_llm:
            raise HTTPException(status_code=503, detail="LLM service not available")
        return AnswerResponse(
            **engine.answer_question_agent(
                request.question,
                session_id=request.session_id,
                mode="smart",
            )
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error in smart QA: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ask/rule", response_model=AnswerResponse)
def ask_question_rule(request: QuestionRequest):
    engine = require_kbqa_engine()
    try:
        return AnswerResponse(
            **engine.answer_question_agent(
                request.question,
                session_id=request.session_id,
                mode="rule",
            )
        )
    except Exception as exc:
        logger.error(f"Error in rule-based QA: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/entities")
def get_entities():
    engine = require_kbqa_engine()
    try:
        entities = engine.get_all_entities()
        return {"entities": entities, "count": len(entities)}
    except Exception as exc:
        logger.error(f"Error getting entities: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/tools")
def get_agent_tools():
    return {"tools": GraphMindRuntime.tool_definitions()}


@app.get("/api/stats")
def get_stats():
    engine = require_kbqa_engine()
    try:
        with engine.driver.session() as session:
            node_count = session.run("MATCH (n) RETURN count(n) AS count").single()["count"]
            relation_count = session.run("MATCH ()-[r]->() RETURN count(r) AS count").single()["count"]
        return {
            "nodes": node_count,
            "relationships": relation_count,
            "status": "online",
            "llm_enabled": engine.use_llm,
        }
    except Exception as exc:
        logger.error(f"Error getting stats: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/graph")
def api_graph(
    limit: int = Query(250, ge=1, le=1000),
    types: Optional[str] = Query(None),
    relations: Optional[str] = Query(None),
):
    engine = require_kbqa_engine()
    try:
        type_list = [item.strip() for item in types.split(",")] if types else None
        relation_list = [item.strip() for item in relations.split(",")] if relations else None
        return engine.get_full_graph(limit=limit, types=type_list, relations=relation_list)
    except Exception as exc:
        logger.error(f"Error getting full graph: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/graph/entity/{entity_name}")
def api_entity_subgraph(
    entity_name: str,
    depth: int = Query(1, ge=1, le=3),
    limit: int = Query(60, ge=1, le=300),
):
    engine = require_kbqa_engine()
    try:
        return engine.get_entity_subgraph(entity_name, depth=depth, limit=limit)
    except Exception as exc:
        logger.error(f"Error getting entity subgraph: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/types")
def api_types():
    engine = require_kbqa_engine()
    try:
        return engine.get_all_types()
    except Exception as exc:
        logger.error(f"Error getting types: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1),
    limit: int = Query(20, ge=1, le=100),
):
    engine = require_kbqa_engine()
    try:
        results = engine.search_entities(q, limit=limit)
        return {"results": results, "count": len(results)}
    except Exception as exc:
        logger.error(f"Error searching: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("qa_system:app", host="0.0.0.0", port=8000, reload=False)
