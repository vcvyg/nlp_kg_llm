# 知识图谱节点与关系质量全面修复方案

## 问题诊断

经过全面分析，你的 CSV 数据存在 **5 类严重质量问题**：

### 📊 数据现状

| 指标 | 数值 | 问题 |
|------|------|------|
| 实体总数 | 1,615 | 其中大量垃圾实体 |
| 关系总数 | 2,307 | 其中大量噪声关系 |
| 孤立实体（无关系） | **601** (39%) | 没有任何连接，等于废数据 |
| 关系中出现但实体表不存在 | **2,353** | 比实体数都多！大量关系指向幽灵节点 |
| 自引用关系 | 6 | 自己指向自己 |
| 关系类型混乱 | 32种（大小写不统一） | 应该只有 ~15 种标准类型 |

### 🔴 5 大根因

**1. LLM 把整段原文当实体/关系的 source/target**  
关系数据里出现了如 `1．语料库的建设语料库（corpus）指存放语言材料的数据库...` 这样**几百字的长段落**作为关系的 source 或 target，这不是实体，是原文句子。
> 根因：PDF教材文本（`1_nlp-final.txt`，900KB）直接分 chunk 喂给 LLM，Qwen2.5-7B 小模型理解力不足，会把整段文字当作"实体"输出。

**2. 大量无意义短名实体**  
如 `敦`、`麻`、`篇`、`奥秘`、`祝福`、`真是太` 等——来自中文教材的 jieba 分词噪声。

**3. 关系类型大小写严重混乱**  
`uses` vs `USES` vs `USE`、`evolved_from` vs `EVOLVED_FROM`、`applied_to` vs `APPLIED_TO` — 同一个关系有 2-3 种写法。

**4. 孤立实体占 39%**  
601 个实体完全没有任何关系连接，在图谱中是死节点。

**5. 清洗后关系太少**  
原始 2,307 条关系 → 清洗后只剩 ~400 条有效关系（因为大量关系两端的"实体"根本不存在于实体表中）。

---

## 解决方案

**核心思路**：不再依赖 LLM 从大段 PDF 文本中盲提取（小模型效果差），而是用**高质量的手工知识库 + 精准的结构化数据生成**来重建整个图谱数据。

### Phase 1: 创建高质量实体知识库
> 目标：**200-250 个精准实体**，每个都有类型、描述、别名

#### [NEW] [nlp_knowledge_base.py](file:///d:/知识工程课程设计/nlp_knowledge_base.py)
- 纯 Python 数据文件，包含 **所有实体的完整定义**
- 每个实体包含：name, type, description, aliases, characteristics, formula
- 覆盖 config.py 中定义的 15 种实体类型
- 按照教材章节结构组织，确保知识点全面覆盖
- 包含：核心概念(~50)，模型(~40)，任务(~30)，数据集(~20)，机构(~20)，学者(~15)，框架(~15)，论文(~10)，里程碑(~10)，指标(~10)，组件(~10)

### Phase 2: 创建高质量关系知识库
> 目标：**800-1200 条精准关系**，覆盖 17 种关系类型

在同一文件 `nlp_knowledge_base.py` 中：
- 模型演进链（~50 条）：EVOLVED_FROM
- 模型→应用（~120 条）：APPLIED_TO
- 模型→机构（~40 条）：DEVELOPED_BY
- 模型→数据集（~60 条）：TRAINED_ON / EVALUATED_BY
- 概念包含（~80 条）：CONTAINS
- 概念使用（~60 条）：USES
- 任务前置（~30 条）：PREREQUISITE_OF
- 学者→机构（~20 条）：WORKS_FOR
- 学者→发明（~15 条）：INVENTED_BY
- 论文→机构（~15 条）：PUBLISHED_BY
- 框架支持（~30 条）：INTEGRATED_INTO / SUPPORTS
- 数据集→任务（~40 条）：BENCHMARKS / APPLIED_TO
- 任务相关（~20 条）：RELATED_TO
- 模型→组件（~40 条）：CONTAINS
- 概念子类（~30 条）：IS_SUBCLASS_OF
- 机构研究领域（~30 条）：RESEARCHES
- 竞品对标（~15 条）：COMPETED_WITH

### Phase 3: 重写数据生成器
#### [MODIFY] [data_generator.py](file:///d:/知识工程课程设计/data_generator.py)
- 从 `nlp_knowledge_base.py` 读取数据
- 自动推导额外的逻辑关系（如：A evolved_from B + B evolved_from C → A 和 C 相关）
- 确保所有关系的两端实体都存在于实体表中
- 输出 `nlp_entities.csv` 和 `nlp_relations.csv`

### Phase 4: 简化构建流程
#### [MODIFY] [main.py](file:///d:/知识工程课程设计/main.py)  
#### [MODIFY] [kg_builder.py](file:///d:/知识工程课程设计/kg_builder.py)
- 构建流程以 `nlp_knowledge_base.py` 生成的 CSV 为主数据源
- 移除对 LLM chunk 提取的依赖（保留 LLM 用于 QA 问答）
- 保留手工核心实体/关系作为高优先级基层
- 统一关系类型为大写 + 下划线格式

---

## User Review Required

> [!IMPORTANT]
> **这个方案会替换掉现有的 `nlp_entities.csv` 和 `nlp_relations.csv`**。
> 现有数据质量极差（39% 孤立节点 + 大量垃圾文本实体），几乎没有保留价值。
> 新数据将是 100% 干净的手工策划数据。

> [!WARNING]  
> 你的 SiliconFlow Qwen2.5-7B 模型能力有限，不适合从大段 PDF 原文中提取结构化知识。
> 建议：**保留 LLM 仅用于问答系统的回答生成**，不再用于实体/关系提取。

---

## 验证计划

### 自动测试
1. 运行数据生成器，检查：
   - 实体数 ≥ 200
   - 关系数 ≥ 800
   - 孤立实体 = 0
   - 无自引用关系
   - 关系类型全部大写统一
   - 所有关系两端实体都存在于实体表
2. 导入 Neo4j 后检查统计信息

### 人工验证
- 在 Neo4j Browser 中浏览图谱结构
- 测试 QA 系统的回答质量
