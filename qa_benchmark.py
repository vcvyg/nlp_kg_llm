"""
QA 批量验收脚本
- 目标：统计图谱命中率 / 兜底率，并输出逐题结果
- 支持：
  1) local 模式：直接调用 qa_system.kbqa_engine（不依赖启动 API 服务）
  2) http 模式：请求已启动的 /api/ask 或 /api/ask/rule

用法示例：
  python qa_benchmark.py
  python qa_benchmark.py --mode http --base-url http://127.0.0.1:8080 --endpoint /api/ask
  python qa_benchmark.py --only hit
  python qa_benchmark.py --only miss
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple


QUESTION_BANK: Dict[str, List[str]] = {
    # 预期：图谱命中
    "hit": [
        "什么是GPT？",
        "GPT是谁开发的？",
        "GPT主要应用于哪些任务？",
        "什么是BERT？",
        "BERT主要应用于哪些任务？",
        "BERT是哪个公司提出的？",
        "什么是Transformer？",
        "Transformer应用于哪些任务？",
        "Transformer和Self-Attention有什么关系？",
        "什么是LSTM？",
        "LSTM适用于哪些NLP任务？",
        "什么是RLHF？",
    ],
    # 预期：图谱缺失，走大模型兜底
    "miss": [
        "什么是Qwen？",
        "DeepSeek是什么模型？",
        "什么是Mamba架构？",
        "LoRA是什么？",
        "QLoRA和LoRA有什么区别？",
        "什么是RAG？",
        "什么是MoE（Mixture of Experts）？",
        "什么是DPO？",
        "什么是SFT？",
        "Mamba和Transformer有什么区别？",
    ],
    # 预期：混合（部分命中，部分兜底）
    "mixed": [
        "GPT和Qwen分别是谁开发的？",
        "Transformer和Mamba的区别是什么？",
        "BERT和QLoRA分别用于什么场景？",
    ],
}


@dataclass
class QAResult:
    group: str
    question: str
    expected_graph_hit: Optional[bool]
    graph_hit: bool
    graph_record_count: int
    query_stage: str
    entities: List[str]
    cypher_head: str
    answer_head: str
    llm_enhanced: bool
    ok: Optional[bool]
    error: Optional[str] = None


def _infer_graph_hit(payload: Dict) -> Tuple[bool, int]:
    """兼容老/新响应字段推断是否命中图谱。"""
    if payload.get("graph_hit") is not None:
        cnt = int(payload.get("graph_record_count") or 0)
        return bool(payload.get("graph_hit")), cnt

    # 兼容旧版：优先用 graph_record_count，否则回退 relations
    if payload.get("graph_record_count") is not None:
        cnt = int(payload.get("graph_record_count") or 0)
        return cnt > 0, cnt

    relations = payload.get("relations") or []
    cnt = len(relations)
    return cnt > 0, cnt


def _call_local(question: str, use_rule: bool = False) -> Dict:
    from qa_system import kbqa_engine  # 延迟导入，避免启动慢

    if use_rule:
        return kbqa_engine.answer_question_rule_based(question)
    return kbqa_engine.answer_question(question)


def _call_http(question: str, base_url: str, endpoint: str, timeout: int = 120) -> Dict:
    import requests

    url = base_url.rstrip("/") + endpoint
    resp = requests.post(url, json={"question": question}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def run_benchmark(
    mode: str,
    only: str,
    base_url: str,
    endpoint: str,
    use_rule: bool,
) -> List[QAResult]:
    selected_groups = list(QUESTION_BANK.keys()) if only == "all" else [only]

    results: List[QAResult] = []

    for group in selected_groups:
        questions = QUESTION_BANK[group]
        expected = True if group == "hit" else False if group == "miss" else None

        print(f"\n=== 组别: {group} | 题数: {len(questions)} ===")
        for idx, q in enumerate(questions, 1):
            try:
                if mode == "local":
                    payload = _call_local(q, use_rule=use_rule)
                else:
                    payload = _call_http(q, base_url=base_url, endpoint=endpoint)

                graph_hit, graph_record_count = _infer_graph_hit(payload)
                query_stage = payload.get("query_stage") or "unknown"
                entities = payload.get("entities") or []
                cypher = (payload.get("cypher") or "").replace("\n", " ").strip()
                answer = (payload.get("answer") or "").replace("\n", " ").strip()
                llm_enhanced = bool(payload.get("llm_enhanced", False))

                ok = None if expected is None else (graph_hit == expected)

                row = QAResult(
                    group=group,
                    question=q,
                    expected_graph_hit=expected,
                    graph_hit=graph_hit,
                    graph_record_count=graph_record_count,
                    query_stage=query_stage,
                    entities=entities,
                    cypher_head=cypher[:160],
                    answer_head=answer[:120],
                    llm_enhanced=llm_enhanced,
                    ok=ok,
                    error=None,
                )
                results.append(row)

                exp_txt = "混合" if expected is None else ("命中" if expected else "兜底")
                got_txt = "命中" if graph_hit else "兜底"
                ok_txt = "-" if ok is None else ("✓" if ok else "✗")
                print(
                    f"[{idx:02d}] {ok_txt} 预期={exp_txt} 实际={got_txt} "
                    f"records={graph_record_count} stage={query_stage} entities={entities[:3]}"
                )

            except Exception as e:
                row = QAResult(
                    group=group,
                    question=q,
                    expected_graph_hit=expected,
                    graph_hit=False,
                    graph_record_count=0,
                    query_stage="error",
                    entities=[],
                    cypher_head="",
                    answer_head="",
                    llm_enhanced=not use_rule,
                    ok=False if expected is not None else None,
                    error=str(e),
                )
                results.append(row)
                print(f"[{idx:02d}] ✗ ERROR: {e}")

    return results


def print_summary(results: List[QAResult]) -> None:
    if not results:
        print("无结果。")
        return

    total = len(results)
    hit_count = sum(1 for r in results if r.graph_hit)
    fallback_count = total - hit_count

    print("\n" + "=" * 72)
    print("总体统计")
    print("=" * 72)
    print(f"总问题数: {total}")
    print(f"图谱命中数: {hit_count} ({hit_count / total:.1%})")
    print(f"兜底回答数: {fallback_count} ({fallback_count / total:.1%})")

    # 对有明确预期的问题计算准确率（hit + miss）
    eval_rows = [r for r in results if r.expected_graph_hit is not None]
    if eval_rows:
        ok_rows = [r for r in eval_rows if r.ok]
        print(f"命中/兜底分流准确率: {len(ok_rows)}/{len(eval_rows)} ({len(ok_rows)/len(eval_rows):.1%})")

    for group in ["hit", "miss", "mixed"]:
        rows = [r for r in results if r.group == group]
        if not rows:
            continue
        g_total = len(rows)
        g_hit = sum(1 for r in rows if r.graph_hit)
        g_eval = [r for r in rows if r.expected_graph_hit is not None]
        g_ok = sum(1 for r in g_eval if r.ok)

        print("-" * 72)
        print(f"组别 {group}: 总数={g_total}, 图谱命中={g_hit} ({g_hit/g_total:.1%})")
        if g_eval:
            print(f"组别 {group} 分流准确率: {g_ok}/{len(g_eval)} ({g_ok/len(g_eval):.1%})")

    # 输出失败明细
    bad = [r for r in eval_rows if not r.ok]
    if bad:
        print("-" * 72)
        print("不符合预期的问题：")
        for r in bad:
            exp_txt = "命中" if r.expected_graph_hit else "兜底"
            got_txt = "命中" if r.graph_hit else "兜底"
            print(f"- [{r.group}] 预期={exp_txt} 实际={got_txt} | {r.question}")


def save_report(results: List[QAResult], out_dir: str = "reports") -> str:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"qa_benchmark_report_{ts}.json")
    payload = [asdict(r) for r in results]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="知识图谱问答批量验收脚本")
    parser.add_argument("--mode", choices=["local", "http"], default="local", help="执行模式")
    parser.add_argument("--only", choices=["all", "hit", "miss", "mixed"], default="all", help="只跑某一组")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="HTTP模式下API地址")
    parser.add_argument("--endpoint", default="/api/ask", help="HTTP模式下接口路径")
    parser.add_argument("--rule", action="store_true", help="local模式下使用规则问答（不走LLM增强）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("开始执行 QA 批量验收...")
    print(
        f"mode={args.mode}, only={args.only}, base_url={args.base_url}, "
        f"endpoint={args.endpoint}, rule={args.rule}"
    )

    results = run_benchmark(
        mode=args.mode,
        only=args.only,
        base_url=args.base_url,
        endpoint=args.endpoint,
        use_rule=args.rule,
    )
    print_summary(results)
    report_path = save_report(results)
    print(f"\n报告已保存: {report_path}")


if __name__ == "__main__":
    main()
