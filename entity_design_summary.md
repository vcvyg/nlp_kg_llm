# NLP 知识图谱 — 实体设计总结

基于 [nlp_knowledge_base.py](file:///d:/知识工程课程设计/nlp_knowledge_base.py) 和 [data_generator.py](file:///d:/知识工程课程设计/data_generator.py) 的完整分析。

---

## 一、实体类别（Classes）

共 **11** 种实体类型：

| 类别 | 英文标签 | 数量 | 说明 |
|------|---------|------|------|
| 核心概念 | `Concept` | ~55 | 注意力机制、词向量、预训练等基础概念 |
| 模型架构 | `Model` | ~45 | Transformer、BERT、GPT 系列等 |
| 任务领域 | `Task` | ~30 | NER、机器翻译、情感分析等 |
| 数据集/基准 | `Dataset` | ~18 | SQuAD、GLUE、CommonCrawl 等 |
| 机构组织 | `Organization` | ~16 | Google、OpenAI、Meta AI 等 |
| 研究者 | `Researcher` | ~13 | Vaswani、Hinton、LeCun 等 |
| 框架工具 | `Framework` | ~12 | PyTorch、TensorFlow、spaCy 等 |
| 出版文献 | `Publication` | ~9 | Attention Is All You Need 等 |
| 评测指标 | `Metric` | ~11 | BLEU、ROUGE、F1 Score 等 |
| 事件 | `Event` | 预留 | 约束已创建，暂无实例 |
| 里程碑 | `Milestone` | 预留 | 约束已创建，暂无实例 |

> [!NOTE]
> 精编知识库定义了约 **270+** 个显式实体（含兜底补全），经 `data_generator.py` 逻辑扩展后最终写入 Neo4j。

---

## 二、关系类型（Relations）

共 **14** 种关系类型：

| 关系类型 | 含义 | 典型示例 | 数量级 |
|---------|------|---------|-------|
| `EVOLVED_FROM` | 演进/继承自 | BERT → Transformer, GPT-2 → GPT | ~45 |
| `APPLIED_TO` | 应用于某任务 | BERT → 命名实体识别, LSTM → 词性标注 | ~55 |
| `DEVELOPED_BY` | 由某机构开发 | Transformer → Google, GPT → OpenAI | ~35 |
| `CONTAINS` | 包含/组成成分 | Transformer → 自注意力机制, LSTM → 遗忘门 | ~30 |
| `USES` | 使用某技术 | BERT → WordPiece, ChatGPT → RLHF | ~18 |
| `TRAINED_ON` | 在某数据集上训练 | BERT → BooksCorpus, GPT-3 → CommonCrawl | ~12 |
| `EVALUATED_BY` | 由某基准/指标评测 | BERT → GLUE, 机器翻译 → BLEU | ~20 |
| `PREREQUISITE_OF` | 前置知识/依赖 | 分词 → 词性标注, 注意力机制 → Transformer | ~16 |
| `WORKS_FOR` | 任职于 | Vaswani → Google, LeCun → Meta AI | ~12 |
| `INVENTED_BY` | 由某人发明 | Transformer → Vaswani, BERT → Devlin | ~4 |
| `PUBLISHED_BY` | 由某机构发表 | Attention Is All You Need → Google | ~8 |
| `SUPPORTS` | 框架支持模型/任务 | PyTorch → Transformer, spaCy → NER | ~18 |
| `BENCHMARKS` | 数据集测评某任务 | SQuAD → 阅读理解, WMT → 机器翻译 | ~14 |
| `RELATED_TO` | 相关关系（泛化） | NLP → 知识图谱, 对话系统 → 问答系统 | ~20 |

> [!IMPORTANT]
> `data_generator.py` 通过 **逻辑推理** 自动扩展关系（传递开发公司、任务继承、同公司模型互联、概念间稠密互联等），最终关系数从 ~420 条暴涨至 **2000+** 条。额外引入了 `IS_SUBCLASS_OF` 和 `IS_PART_OF` 两种关系。

---

## 三、实体属性（Attributes）

每个实体节点包含 **6** 个属性字段：

| 属性 | 字段名 | 说明 | 示例 |
|------|--------|------|------|
| 名称 | `name` | 实体唯一标识 | `"Transformer"`, `"BERT"` |
| 类别 | `type` | 实体所属类别标签 | `"Model"`, `"Concept"` |
| 描述 | `description` | 实体的详细说明 | `"完全基于Self-Attention机制构建的..."` |
| 公式 | `formula` | 数学公式（可选） | `"Attention(Q,K,V) = softmax(QK^T/√d_k)V"` |
| 别名 | `aliases` | 中英文别名 | `"NLP"`, `"Bidirectional Encoder..."` |
| 特征 | `characteristics` | 核心特点/特性 | `"摒弃了RNN，支持大规模并行训练"` |

Neo4j 导入时还会额外添加：
- `source`: 标记数据来源（`'manual'` / `'llm_extracted'`）

---

## 四、典型实例（Instances）

### 4.1 核心概念（Concept）示例

| 实例名 | 别名 | 描述摘要 | 公式 |
|--------|------|---------|------|
| 自然语言处理 | NLP | 计算机科学与AI的子领域，实现人机自然语言通信 | — |
| 自注意力机制 | Self-Attention | 计算序列中每个元素与所有元素间关联度的机制 | `softmax(QK^T/√d_k)V` |
| 词向量 | Word Embedding | 将词语映射到实数向量空间 | — |
| 预训练 | Pre-training | 大规模无标注语料上训练模型学习通用语言表示 | — |
| LoRA | Low-Rank Adaptation | 低秩自适应微调法 | — |
| 大语言模型 | LLM | 参数跨越数十至数千亿的高阶计算聚合物 | — |

### 4.2 模型架构（Model）示例

| 实例名 | 别名 | 开发者 | 演进自 |
|--------|------|--------|-------|
| Transformer | — | Google | 注意力机制 |
| BERT | Bidirectional Encoder Representations from Transformers | Google | Transformer |
| GPT | Generative Pre-trained Transformer | OpenAI | Transformer |
| GPT-4 | — | OpenAI | GPT-3 |
| ChatGPT | — | OpenAI | GPT-3/GPT-3.5 |
| LSTM | Long Short-Term Memory | — | RNN |
| LLaMA | Large Language Model Meta AI | Meta AI | Transformer |
| DeepSeek | 深度求索 | 幻方量化 | Transformer |
| Mamba | — | — | 大语言模型 |

### 4.3 任务领域（Task）示例

| 实例名 | 别名 | 典型应用模型 |
|--------|------|-------------|
| 命名实体识别 | NER | BERT, BiLSTM, CRF |
| 机器翻译 | MT | Transformer, T5, Seq2Seq |
| 情感分析 | Sentiment Analysis | BERT, TextCNN |
| 文本生成 | Text Generation | GPT, GPT-2, Mistral |
| 对话系统 | Dialogue System | ChatGPT, LLaMA, Qwen |
| 知识图谱构建 | KG Construction | NER + 关系抽取 |

### 4.4 数据集（Dataset）示例

| 实例名 | 评测任务 | 训练模型 |
|--------|---------|---------|
| SQuAD | 阅读理解、问答 | BERT, ALBERT |
| GLUE | 自然语言推理、情感分析 | BERT, RoBERTa, ALBERT |
| CommonCrawl | — | GPT-3, LLaMA |
| CoNLL-2003 | NER、词性标注 | ELMo |
| CNN/DailyMail | 文本摘要 | BART |

### 4.5 机构组织（Organization）示例

| 实例名 | 代表成果 |
|--------|---------|
| Google | Transformer, BERT, Word2Vec, T5, PaLM, TensorFlow |
| OpenAI | GPT 系列, ChatGPT, DALL-E, Whisper |
| Meta AI | RoBERTa, BART, LLaMA, PyTorch |
| HuggingFace | Transformers库, DistilBERT, Hugging Face Hub |
| 清华大学 | GLM/ChatGLM |
| 阿里巴巴 | Qwen/通义千问 |

### 4.6 研究者（Researcher）示例

| 实例名 | 任职机构 | 代表贡献 |
|--------|---------|---------|
| Ashish Vaswani | Google | Transformer 论文第一作者 |
| Jacob Devlin | Google | BERT 发明者 |
| Geoffrey Hinton | Google | 深度学习教父，图灵奖得主 |
| Yann LeCun | Meta AI | CNN 之父，图灵奖得主 |
| Tomas Mikolov | Google | Word2Vec 创造者 |

---

## 五、逻辑扩展规则（data_generator.py）

`data_generator.py` 在静态知识库基础上应用了 **5 类自动推理规则**：

| 规则 | 描述 | 效果 |
|------|------|------|
| **传递开发公司** | A 演进自 B，B 由 C 开发 → A RELATED_TO C | 补全公司关联 |
| **任务继承** | A 演进自 B，B 应用于 Task → A 也 APPLIED_TO Task | 任务覆盖传播 |
| **同公司互联** | 同一 Organization 开发的 Models 双向 RELATED_TO | 增加内部连通性 |
| **模型-任务交叉** | 每个 Model 随机关联 8 个 Tasks（确定性随机种子） | 密集化 |
| **概念邻居互联** | 每个 Concept 与相邻 4 个 Concept RELATED_TO | 概念网络稠密化 |

> [!TIP]
> 所有孤立节点会强制通过 `IS_PART_OF` 连接到 "自然语言处理" 或 "人工智能"，确保图谱**零孤岛**。

---

## 六、数据规模总结

| 指标 | 静态知识库 | 逻辑扩展后 |
|------|-----------|-----------|
| 实体数量 | ~270 | ~270（不变） |
| 关系数量 | ~420 | **2000+** |
| 关系类型 | 14 | 16（+IS_SUBCLASS_OF, IS_PART_OF） |
| 孤立节点 | 可能存在 | **0**（全部消除） |
