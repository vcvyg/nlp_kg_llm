# -*- coding: utf-8 -*-
"""测试 QA 系统修复效果 - 含 LLM 兜底场景"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from qa_system import KBQAEngine

# 也测试 LLM 模式
engine = KBQAEngine(use_llm=True)

test_cases = [
    # 之前失败的三种格式
    ("语义分析是什么", "X是什么格式"),
    ("什么是 语义分析", "什么是X格式"),
    ("语义分析", "裸实体名"),
    # 正常功能
    ("BERT是谁开发的", "查开发者"),
    ("Transformer", "裸英文实体"),
    ("LSTM有什么应用", "查应用"),
    # LLM兜底场景 - 图谱里不存在的随意提问
    ("深度学习和机器学习有什么区别", "关系比较"),
    ("NLP领域有哪些重要的里程碑", "开放性问题"),
]

print("=" * 70)
print("QA System Fix Test (with LLM fallback)")
print(f"LLM enabled: {engine.use_llm}")
print("=" * 70)

for i, (q, desc) in enumerate(test_cases, 1):
    print(f"\n{'─'*60}")
    print(f"Test {i} [{desc}]: \"{q}\"")
    r = engine.answer_question(q)
    
    has_answer = "抱歉" not in r['answer'][:10] and "无法" not in r['answer'][:10]
    status = "PASS" if has_answer else "FAIL"
    
    print(f"  Status: {status}")
    print(f"  Entities: {r['entities']}")
    print(f"  Stage: {r.get('query_stage', 'N/A')}")
    print(f"  LLM used: {r.get('llm_enhanced', False)}")
    answer_preview = r['answer'][:150].replace('\n', ' | ')
    print(f"  Answer: {answer_preview}")

engine.close()
print(f"\n{'='*70}")
print("All tests complete.")
