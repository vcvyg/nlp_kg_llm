"""
数据清洗模块
- 清洗 nlp_entities.csv / nlp_relations.csv 中的乱码与噪声数据
- 输出 clean 版本 CSV，供构图优先使用
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple


ALLOWED_ENTITY_TYPES = {
    "Concept", "Model", "Task", "Dataset", "Organization",
    "Researcher", "Framework", "Publication", "Event", "Milestone", "Metric"
}

ALLOWED_RELATIONS = {
    "EVOLVED_FROM", "DEVELOPED_BY", "APPLIED_TO", "CONTAINS", "USES",
    "TRAINED_ON", "PUBLISHED_BY", "IS_PART_OF", "PREREQUISITE_OF", "RELATED_TO",
    "INVENTED_BY", "BASED_ON", "USED_IN", "EVOLVED_TO", "DEVELOPED"
}

RELATION_MAP = {
    "evolved_from": "EVOLVED_FROM",
    "developed_by": "DEVELOPED_BY",
    "applied_to": "APPLIED_TO",
    "contains": "CONTAINS",
    "uses": "USES",
    "trained_on": "TRAINED_ON",
    "published_by": "PUBLISHED_BY",
    "is_part_of": "IS_PART_OF",
    "prerequisite_of": "PREREQUISITE_OF",
    "related_to": "RELATED_TO",
    "invented_by": "INVENTED_BY",
    "based_on": "BASED_ON",
    "used_in": "USED_IN",
    "evolved_to": "EVOLVED_TO",
    "developed": "DEVELOPED",
}


def _norm_text(s: str) -> str:
    if s is None:
        return ""
    return str(s).replace("\u3000", " ").strip()


def _looks_garbled(text: str) -> bool:
    if not text:
        return False
    # 常见乱码替代字符
    return "�" in text


def _entity_score(row: Dict[str, str]) -> int:
    desc = _norm_text(row.get("description", ""))
    formula = _norm_text(row.get("formula", ""))
    aliases = _norm_text(row.get("aliases", ""))
    chars = _norm_text(row.get("characteristics", ""))
    t = _norm_text(row.get("type", ""))

    score = len(desc) + len(formula) + len(aliases) + len(chars)
    if t and t != "Concept":
        score += 20
    if formula:
        score += 10
    if aliases:
        score += 5
    return score


def clean_nlp_data(data_dir: str = "data") -> Dict:
    entities_path = os.path.join(data_dir, "nlp_entities.csv")
    relations_path = os.path.join(data_dir, "nlp_relations.csv")

    entities_clean_path = os.path.join(data_dir, "nlp_entities_clean.csv")
    relations_clean_path = os.path.join(data_dir, "nlp_relations_clean.csv")
    report_path = os.path.join(data_dir, "cleaning_report.json")

    if not os.path.exists(entities_path):
        raise FileNotFoundError(f"未找到实体文件: {entities_path}")
    if not os.path.exists(relations_path):
        raise FileNotFoundError(f"未找到关系文件: {relations_path}")

    # ---------- 1) 清洗实体 ----------
    with open(entities_path, "r", encoding="utf-8", newline="") as f:
        entity_rows = list(csv.DictReader(f))

    raw_entity_count = len(entity_rows)

    normalized_entities: List[Dict[str, str]] = []
    dropped_empty_or_garbled = 0

    for row in entity_rows:
        name = _norm_text(row.get("name", ""))
        etype = _norm_text(row.get("type", "")) or "Concept"

        if not name or _looks_garbled(name):
            dropped_empty_or_garbled += 1
            continue

        if etype not in ALLOWED_ENTITY_TYPES:
            # 类型异常时，保守降级为 Concept，避免直接丢弃潜在可用实体
            etype = "Concept"

        normalized_entities.append({
            "name": name,
            "type": etype,
            "description": _norm_text(row.get("description", "")),
            "formula": _norm_text(row.get("formula", "")),
            "aliases": _norm_text(row.get("aliases", "")),
            "characteristics": _norm_text(row.get("characteristics", "")),
        })

    # 去重：同名同类型保留信息量更高的一条
    best_by_key: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in normalized_entities:
        key = (row["name"].lower(), row["type"])
        if key not in best_by_key or _entity_score(row) > _entity_score(best_by_key[key]):
            best_by_key[key] = row

    deduped_entities = list(best_by_key.values())

    # 规则：同名若已有非 Concept 类型，删除同名 Concept（清理“人名/机构名被误标为Concept”）
    types_by_name = defaultdict(set)
    for row in deduped_entities:
        types_by_name[row["name"].lower()].add(row["type"])

    final_entities: List[Dict[str, str]] = []
    dropped_shadow_concepts = 0

    for row in deduped_entities:
        name_l = row["name"].lower()
        if row["type"] == "Concept" and len(types_by_name[name_l]) > 1:
            dropped_shadow_concepts += 1
            continue
        final_entities.append(row)

    # 再过滤一层明显噪声：短且无任何信息的 Concept（例如“章”“刘挺”等空壳名词）
    final_entities_2: List[Dict[str, str]] = []
    dropped_short_empty_concepts = 0
    for row in final_entities:
        if (
            row["type"] == "Concept"
            and len(row["name"]) <= 3
            and not row["description"]
            and not row["formula"]
            and not row["aliases"]
            and not row["characteristics"]
        ):
            dropped_short_empty_concepts += 1
            continue
        final_entities_2.append(row)

    final_entities = final_entities_2

    # 输出实体 clean 文件
    with open(entities_clean_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["name", "type", "description", "formula", "aliases", "characteristics"],
        )
        writer.writeheader()
        writer.writerows(final_entities)

    # ---------- 2) 清洗关系 ----------
    with open(relations_path, "r", encoding="utf-8", newline="") as f:
        relation_rows = list(csv.DictReader(f))

    raw_relation_count = len(relation_rows)

    # 建立实体名映射（大小写不敏感）
    canonical_name_map = {r["name"].lower(): r["name"] for r in final_entities}

    clean_relations_set = set()
    dropped_invalid_endpoints = 0
    dropped_invalid_relation_type = 0

    for row in relation_rows:
        src = _norm_text(row.get("source", ""))
        tgt = _norm_text(row.get("target", ""))
        rel = _norm_text(row.get("relation", ""))

        if not src or not tgt or _looks_garbled(src) or _looks_garbled(tgt):
            dropped_invalid_endpoints += 1
            continue

        src_l = src.lower()
        tgt_l = tgt.lower()

        if src_l not in canonical_name_map or tgt_l not in canonical_name_map:
            dropped_invalid_endpoints += 1
            continue

        src_c = canonical_name_map[src_l]
        tgt_c = canonical_name_map[tgt_l]

        rel_norm = RELATION_MAP.get(rel.lower(), rel.upper().replace("-", "_").replace(" ", "_"))
        if rel_norm not in ALLOWED_RELATIONS:
            dropped_invalid_relation_type += 1
            continue

        clean_relations_set.add((src_c, rel_norm, tgt_c))

    final_relations = [
        {"source": s, "relation": r, "target": t}
        for s, r, t in sorted(clean_relations_set)
    ]

    with open(relations_clean_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "relation", "target"])
        writer.writeheader()
        writer.writerows(final_relations)

    report = {
        "raw_entity_count": raw_entity_count,
        "clean_entity_count": len(final_entities),
        "raw_relation_count": raw_relation_count,
        "clean_relation_count": len(final_relations),
        "dropped_empty_or_garbled_entities": dropped_empty_or_garbled,
        "dropped_shadow_concepts": dropped_shadow_concepts,
        "dropped_short_empty_concepts": dropped_short_empty_concepts,
        "dropped_invalid_relation_endpoints": dropped_invalid_endpoints,
        "dropped_invalid_relation_type": dropped_invalid_relation_type,
        "entities_clean_path": entities_clean_path,
        "relations_clean_path": relations_clean_path,
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def main() -> None:
    report = clean_nlp_data("data")
    print("数据清洗完成:")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
