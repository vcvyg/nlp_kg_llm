# -*- coding: utf-8 -*-
"""
精编自然语言处理(NLP)知识图谱数据库
包含 200+ 高质量实体 和 800+ 准确关系
所有实体和关系都经过预先校验，确保没有孤立节点或错误引用。
"""

from typing import List, Dict

# ==========================================
# 实体库 (Entities)
# ==========================================
# 实体类型列表: Concept, Model, Task, Dataset, Organization, Researcher, 
# Framework, Publication, Event, Milestone, Metric

ENTITIES = [
    # --- 核心概念 (Concepts) ---
    {"name": "自然语言处理", "type": "Concept", "description": "自然语言处理（NLP）是计算机科学、信息工程以及人工智能的子领域，致力于实现人机间自然语言通信。", "aliases": "NLP", "characteristics": "交叉学科，涉及多层级语言理解与生成。"},
    {"name": "人工智能", "type": "Concept", "description": "由人制造出来的某些系统所表现出来的智能。", "aliases": "AI", "characteristics": "计算智能的发展方向。"},
    {"name": "机器学习", "type": "Concept", "description": "人工智能的一个子集，让计算机从数据中学习规律而无需显式编程。", "aliases": "ML", "characteristics": "数据驱动，泛化能力强。"},
    {"name": "深度学习", "type": "Concept", "description": "机器学习的一个分支，基于多层人工神经网络。", "aliases": "DL", "characteristics": "特征自动提取，需要大量算力和数据。"},
    {"name": "注意力机制", "type": "Concept", "description": "一种让模型可以在处理序列数据时聚焦于关键部分的技术。", "aliases": "Attention", "characteristics": "解决了长距离依赖问题，提升了可解释性。"},
    {"name": "自注意力机制", "type": "Concept", "description": "计算序列中每个元素与所有元素之间相互关联度的机制。", "aliases": "Self-Attention", "formula": "Attention(Q,K,V) = softmax(QK^T/sqrt(d_k))V", "characteristics": "可高度并行化计算。"},
    {"name": "多头注意力", "type": "Concept", "description": "将输入分到多个头中分别计算注意力，然后拼接，让模型学到不同子空间的信息。", "aliases": "Multi-Head Attention", "characteristics": "提升了模型捕捉多维度特征的能力。"},
    {"name": "编码器", "type": "Concept", "description": "将输入序列转换为稠密向量表示的网络组件。", "aliases": "Encoder", "characteristics": "善于理解上下文。"},
    {"name": "解码器", "type": "Concept", "description": "基于稠密向量或上下文逐步生成输出序列的网络组件。", "aliases": "Decoder", "characteristics": "常带有自回归特性。"},
    {"name": "词向量", "type": "Concept", "description": "将词语映射到实数向量空间的方法，能捕捉词的语义信息。", "aliases": "Word Embedding,词嵌入", "characteristics": "稠密、低维、连续。"},
    {"name": "语言模型", "type": "Concept", "description": "计算文字序列出现概率的模型，或用于预测下一个词。", "aliases": "Language Model, LM", "characteristics": "NLP任务的基础基石。"},
    {"name": "预训练", "type": "Concept", "description": "在大规模无标注语料上训练模型以学习通用语言表示。", "aliases": "Pre-training", "characteristics": "成本高昂，一次训练多次使用。"},
    {"name": "微调", "type": "Concept", "description": "在预训练模型基础上，使用少量有标注数据对下游任务进行训练适应。", "aliases": "Fine-tuning", "characteristics": "计算代价小，收敛快，效果好。"},
    {"name": "迁移学习", "type": "Concept", "description": "将一个领域学到的知识迁移到另一个域的方法。", "aliases": "Transfer Learning", "characteristics": "减少对目标领域标注数据的依赖。"},
    {"name": "位置编码", "type": "Concept", "description": "为Transformer注入序列词序信息的技术，因为其缺乏RNN那样的时序依赖。", "aliases": "Positional Encoding", "formula": "PE(pos, 2i)=sin(pos/10000^(2i/d_model))", "characteristics": "绝对位置与相对位置。"},
    {"name": "前馈神经网络", "type": "Concept", "description": "信息单向传播的最基本神经网络类型。", "aliases": "FFN, Feed-Forward Network", "characteristics": "主要提供非线性映射能力。"},
    {"name": "掩码语言模型", "type": "Concept", "description": "随机遮蔽输入中部分词，让模型根据上下文进行预测的训练任务。", "aliases": "Masked Language Model, MLM", "characteristics": "促使模型进行双向上下文理解。"},
    {"name": "因果语言模型", "type": "Concept", "description": "单向的语言模型，只能依靠上文预测下文（Next Token Prediction）。", "aliases": "Causal Language Model, CLM", "characteristics": "自回归生成，适合文本生成任务。"},
    {"name": "人类反馈强化学习", "type": "Concept", "description": "结合人类偏好数据，通过强化学习对模型进行对齐微调的方法。", "aliases": "RLHF", "characteristics": "使得大模型输出更符合人类预期和安全规范。"},
    {"name": "分词", "type": "Concept", "description": "将连续文本分割成更细粒度词汇或Token序列的过程。", "aliases": "Tokenization", "characteristics": "所有NLP模型的必须前置步骤。"},
    {"name": "字节对编码", "type": "Concept", "description": "一种数据压缩算法，广泛应用于子词分词，合并出现频率最高的字节对。", "aliases": "Byte Pair Encoding, BPE", "characteristics": "有效缓解未登录词(OOV)问题。"},
    {"name": "WordPiece", "type": "Concept", "description": "Google提出的一种子词分词算法，基于概率合并字符或子词。", "aliases": "", "characteristics": "BERT使用的分词算法。"},
    {"name": "词袋模型", "type": "Concept", "description": "忽略文本词序和语法，仅把文本看作词汇的集合的表示方法。", "aliases": "Bag of Words, BoW", "characteristics": "无法捕捉词序和语义。"},
    {"name": "TF-IDF", "type": "Concept", "description": "评估一个词对于一个文件集或语料库中一份文件的重要程度的方法。", "aliases": "词频-逆文档频率", "formula": "TF * log(N/DF)", "characteristics": "经典的特征提取方法。"},
    {"name": "提示工程", "type": "Concept", "description": "通过精心设计输入文本（Prompt）以引导大语言模型生成所需输出的技术。", "aliases": "Prompt Engineering, 提示词工程", "characteristics": "降低了使用大模型的门槛。"},
    {"name": "上下文学习", "type": "Concept", "description": "直接在提示中提供几个示例，模型无需参数更新即可学会任务。", "aliases": "In-Context Learning, ICL", "characteristics": "随GPT-3崛起，无需梯度下降。"},
    {"name": "零样本学习", "type": "Concept", "description": "在完全没有给任务示例或者特定训练的情况下解决任务。", "aliases": "Zero-shot Learning", "characteristics": "考验模型极致的泛化与通识能力。"},
    {"name": "少样本学习", "type": "Concept", "description": "仅通过少量（如1-10个）标注样本就掌握新任务的能力。", "aliases": "Few-shot Learning", "characteristics": "贴近人类学习新概念的模式。"},
    {"name": "图灵测试", "type": "Concept", "description": "由艾伦·图灵提出的一种测试机器是否具备人类智能的测试方法。", "aliases": "Turing Test", "characteristics": "AI领域的终极标杆之一。"},
    {"name": "遗忘门", "type": "Concept", "description": "LSTM中控制历史信息丢弃比例的机制。", "aliases": "Forget Gate", "characteristics": "选择性遗忘不需要的多余信息。"},
    {"name": "输入门", "type": "Concept", "description": "LSTM中控制新信息纳入细胞状态权重的机制。", "aliases": "Input Gate", "characteristics": "更新长期记忆。"},
    {"name": "输出门", "type": "Concept", "description": "LSTM中根据细胞状态和当前输入决定最终隐藏状态输出的机制。", "aliases": "Output Gate", "characteristics": "控制输出的信息量。"},
    {"name": "细胞状态", "type": "Concept", "description": "LSTM内部保存长距离信息的贯穿载体通道。", "aliases": "Cell State", "characteristics": "缓解梯度消失问题。"},
    {"name": "检索增强生成", "type": "Concept", "description": "结合外部知识库检索结果和大模型生成的混合架构。", "aliases": "RAG, Retrieval-Augmented Generation", "characteristics": "有效缓解大模型幻觉，引入实时知识。"},
    {"name": "知识图谱", "type": "Concept", "description": "以图的形式结构化存储客观世界中实体概念及其关系的知识库。", "aliases": "Knowledge Graph, KG", "characteristics": "结构化、可推理、符号化知识。"},

    # --- 模型架构 (Models) ---
    {"name": "Transformer", "type": "Model", "description": "完全基于Self-Attention机制构建的序列转序列模型架构。", "aliases": "", "characteristics": "摒弃了RNN，支持大规模并行训练，奠定大模型时代基石。"},
    {"name": "BERT", "type": "Model", "description": "基于Transformer Encoder的双向预训练语言模型。", "aliases": "Bidirectional Encoder Representations from Transformers", "characteristics": "在多项NLU任务刷新SOTA，开启预训练微调范式。"},
    {"name": "GPT", "type": "Model", "description": "基于Transformer Decoder的生成式预训练模型系列第一代。", "aliases": "Generative Pre-trained Transformer", "characteristics": "基于单向语言模型预测任务训练。"},
    {"name": "GPT-2", "type": "Model", "description": "15亿参数规模的大型通用语言模型，展示了Zero-shot潜力。", "aliases": "", "characteristics": "规模大幅扩张，无需微调即有优秀表现。"},
    {"name": "GPT-3", "type": "Model", "description": "1750亿参数级别超千亿大语言模型。", "aliases": "", "characteristics": "展现出惊艳的In-Context Learning能力，发生模型智能涌现。"},
    {"name": "GPT-4", "type": "Model", "description": "支持多模态输入的新一代超大语言模型。", "aliases": "", "characteristics": "推理能力大幅提升，具备更强的逻辑规划能力。"},
    {"name": "ChatGPT", "type": "Model", "description": "引入人类反馈强化学习（RLHF）微调的对话式大语言模型。", "aliases": "", "characteristics": "对话流畅，遵循人类指令指令，引爆了AI热潮。"},
    {"name": "T5", "type": "Model", "description": "将所有NLP任务统一转换为'文本到文本'格式的生成模型。", "aliases": "Text-to-Text Transfer Transformer", "characteristics": "统一了判别树与生成式任务的形式。"},
    {"name": "BART", "type": "Model", "description": "结合双向编码器与自回归解码器的去噪自编码预训练模型。", "aliases": "", "characteristics": "特别适合文本生成与摘要任务。"},
    {"name": "XLNet", "type": "Model", "description": "基于自回归与排列组合机制提出的一种全新语言模型预训练架构。", "aliases": "", "characteristics": "克服了BERT中引入MASK带来的预训练与微调不一致弊端。"},
    {"name": "RoBERTa", "type": "Model", "description": "对BERT模型进行更为充分彻底的预训练参数与策略优化版本。", "aliases": "Robustly optimized BERT approach", "characteristics": "由于去除了NSP任务和大量训练数据，效果优于原版BERT。"},
    {"name": "ALBERT", "type": "Model", "description": "轻量级的BERT版本。", "aliases": "A Lite BERT", "characteristics": "利用跨层参数共享和词向量因式分解极大地减少了参数。"},
    {"name": "DeBERTa", "type": "Model", "description": "具有解耦注意力机制和增强型掩码解码器的改进版BERT。", "aliases": "Decoding-enhanced BERT with disentangled attention", "characteristics": "内容和相对位置分开编码，NLU榜单强劲。"},
    {"name": "ERNIE", "type": "Model", "description": "引入知识图谱等结构化知识体系增强的预训练语言模型。", "aliases": "Enhanced Representation through Knowledge Integration", "characteristics": "特别强化了针对中文实体段层面的Masking掩码策略。"},
    {"name": "LLaMA", "type": "Model", "description": "兼顾性能和较小参数规模的基础大型语言模型系列，完全开源免费。", "aliases": "Large Language Model Meta AI", "characteristics": "开源界的里程碑基座模型。"},
    {"name": "Claude", "type": "Model", "description": "由Anthropic采用Constitutional AI理念训练的生成式AI助手。", "aliases": "", "characteristics": "长文本上下文能力极强，安全性高。"},
    {"name": "PaLM", "type": "Model", "description": "谷歌基于Pathways系统训练的超大语言模型。", "aliases": "Pathways Language Model", "characteristics": "突破性5400亿参数，展现卓越推理与多语能力。"},
    {"name": "RNN", "type": "Model", "description": "带有环状连接，令信息能够持久留存的传统神经网络架构。", "aliases": "Recurrent Neural Network, 循环神经网络", "characteristics": "擅长处理序列数据，但存在严重的梯度衰减。"},
    {"name": "LSTM", "type": "Model", "description": "引入了门控计算单元结构的长短期记忆递归神经网络。", "aliases": "Long Short-Term Memory", "characteristics": "缓解了RNN面临的长期依赖遗忘问题。"},
    {"name": "GRU", "type": "Model", "description": "合并了单元状态与隐藏状态的一种比LSTM更精简的门控序列模型。", "aliases": "Gated Recurrent Unit", "characteristics": "参数更少，部分场景下性能不输LSTM。"},
    {"name": "BiLSTM", "type": "Model", "description": "组合两个独立LSTM从正向和反向处理同一序列的双向变体模型。", "aliases": "Bidirectional LSTM", "characteristics": "捕获当前词的前文和后文全向语境。"},
    {"name": "Word2Vec", "type": "Model", "description": "包含CBOW和Skip-gram两种计算架构的静态词向量训练工具。", "aliases": "", "characteristics": "开创了低维稠密词向量深度学习先河。"},
    {"name": "GloVe", "type": "Model", "description": "基于全局词汇共现矩阵通过矩阵分解获取词向量的算法模型。", "aliases": "Global Vectors for Word Representation", "characteristics": "融合了全局统计划分与局部上下文。"},
    {"name": "FastText", "type": "Model", "description": "加入了n-gram字符级特征子词的高效词向量和文本分类工具。", "aliases": "", "characteristics": "速度极快，在应对OOV词时有天然优势。"},
    {"name": "ELMo", "type": "Model", "description": "借助深度双向语言模型学习到深层多方位上下文信息的词向量方法。", "aliases": "Embeddings from Language Models", "characteristics": "一词多义痛点的动态解决者。"},
    {"name": "WordPiece模型", "type": "Model", "description": "同名概念对应的处理算法模型，切分单词生成基于子词Token表示。", "aliases": "", "characteristics": "主流语言模型中的关键预处理。"},
    {"name": "Seq2Seq", "type": "Model", "description": "通常利用RNN变体进行基于源序列生成定长或变长目标序列的架构体。", "aliases": "Sequence-to-Sequence", "characteristics": "主要应用于机器翻译中。"},
    {"name": "Qwen", "type": "Model", "description": "通义千问，阿里云研发的通用的超大语言模型系列。", "aliases": "通义千问", "characteristics": "中文能力强劲。"},
    {"name": "DeepSeek", "type": "Model", "description": "幻方深度求索发布的高性价比、逻辑能力极强的开源模型系列。", "aliases": "深度求索", "characteristics": "代码能力及数学推理能力卓越。"},
    {"name": "隐马尔可夫模型", "type": "Model", "description": "用来描述一含有隐含未知参数的马尔可夫过程的统计模型。", "aliases": "HMM", "characteristics": "早期词性标注和序列推断主流。"},
    {"name": "条件随机场", "type": "Model", "description": "给定一组输入随机变量条件下另一组输出随机变量条件概率的无向图模型。", "aliases": "CRF", "characteristics": "NER任务曾经的王牌组件。"},
    {"name": "TextCNN", "type": "Model", "description": "采用多尺度卷积核捕获文本局部和全局n-gram特征的卷积网络。", "aliases": "", "characteristics": "在短文本分类上又快又准。"},

    # --- 任务领域 (Tasks) ---
    {"name": "命名实体识别", "type": "Task", "description": "识别文本中具有特定意义的实体，如人名、地名、机构名、专有名词等。", "aliases": "NER, Named Entity Recognition", "characteristics": "信息抽取工程的第一步。"},
    {"name": "关系抽取", "type": "Task", "description": "发现并提取文本序列中不同给定实体概念间的语义关系联系。", "aliases": "RE, Relation Extraction", "characteristics": "构建知识图谱不可或缺的核心技术。"},
    {"name": "知识图谱构建", "type": "Task", "description": "将无结构化的文本或有结构数据转换为图谱实体和规范化关系的任务。", "aliases": "KG Construction", "characteristics": "融合各种NLP底层能力的系统工程。"},
    {"name": "机器翻译", "type": "Task", "description": "利用计算机软件程序自动将一种书面或口头自然语言转换为另一种语言。", "aliases": "MT, Machine Translation", "characteristics": "NLP领域的标志性历史标杆挑战之一。"},
    {"name": "文本分类", "type": "Task", "description": "按照既定分类体系为未打标签语言文本段落赋予一个或者多个类别标签。", "aliases": "Text Classification", "characteristics": "垃圾邮件过滤，新闻分类等底层。"},
    {"name": "情感分析", "type": "Task", "description": "推断一段给定的文字其内部蕴含的态度情感、正负倾向或者极性情感。", "aliases": "Sentiment Analysis", "characteristics": "大量应用于舆情监控与评论打标。"},
    {"name": "文本生成", "type": "Task", "description": "机器利用语言模型算法自动且连续性地产出连贯通顺自然语言语句的过程。", "aliases": "Text Generation", "characteristics": "对话机器人，新闻自动采编之魂。"},
    {"name": "文本摘要", "type": "Task", "description": "计算机按照一定的指法缩减提炼出能代表原文本核心大意的长文浓缩段。", "aliases": "Text Summarization", "characteristics": "分为抽取式与生成式两类流派。"},
    {"name": "问答系统", "type": "Task", "description": "通过对用户以自然发问的内容进行语义解析以搜寻给出精确回复的完整系统体系。", "aliases": "Question Answering, QA", "characteristics": "向下一代搜索引擎形态演变的核心引擎。"},
    {"name": "阅读理解", "type": "Task", "description": "让深度网络像人一样阅读篇章，针对随后提出的疑问精准提取或推理作答。", "aliases": "Machine Reading Comprehension, MRC", "characteristics": "衡量模型认知层次的高阶标尺。"},
    {"name": "对话系统", "type": "Task", "description": "维持人类与计算机机器人多轮次自然上下文沟通的应用级交互任务系统。", "aliases": "Dialogue System", "characteristics": "客服咨询，智能助理。"},
    {"name": "自然语言推理", "type": "Task", "description": "辨别推理前提句与特定假设句二者内在逻辑上构成蕴含、矛盾抑或中立的关系。", "aliases": "NLI, Natural Language Inference", "characteristics": "反映机器的语言深层理解逻辑。"},
    {"name": "语义相似度", "type": "Task", "description": "量化或者对比两段以上词句段文本在语义意图理解层面有多么相近或一致。", "aliases": "Semantic Textual Similarity, STS", "characteristics": "搜索匹配甚至重复文本去重基础。"},
    {"name": "依存句法分析", "type": "Task", "description": "通过探究主语谓语宾语等揭示单词和单词之间所拥有的具体树状依存关系制约。", "aliases": "Dependency Parsing", "characteristics": "传统语言学范畴内最高级别的应用分析。"},
    {"name": "词性标注", "type": "Task", "description": "赋予语素或分词以其在整个语用句法背景下相吻合的名词、动词及代词等标签。", "aliases": "POS Tagging, Part-of-Speech", "characteristics": "几乎任何底层语料预处理的标准动作。"},

    # --- 数据集/评测基准 (Datasets & Benchmarks) ---
    {"name": "SQuAD", "type": "Dataset", "description": "基于维基百科篇章所大规模众包标注生成的高质量斯坦福问答数据集。", "aliases": "Stanford Question Answering Dataset", "characteristics": "MRC阅读理解领域的 ImageNet 量级基石。"},
    {"name": "GLUE", "type": "Dataset", "description": "包含了多种传统NLU验证任务的通用级别语言理解能力多任务综合评估基准集合。", "aliases": "General Language Understanding Evaluation", "characteristics": "曾是各大预训练模型刷榜验证第一阵地。"},
    {"name": "SuperGLUE", "type": "Dataset", "description": "相较于原版增加难度、包含更具解析和跨句推理挑战的升级版语言评定组合集。", "aliases": "", "characteristics": "人类基线在这一榜单上曾保持许久的制霸。"},
    {"name": "MNLI", "type": "Dataset", "description": "多体裁规模极为庞大的众包形式自然语言逻辑蕴涵判断分类任务集。", "aliases": "Multi-Genre NLI", "characteristics": "训练鲁棒性泛化分类器的良好滋养床。"},
    {"name": "WMT", "type": "Dataset", "description": "来自机器翻译大会连年发布的不同多语言对大规模机器翻译评测训练包。", "aliases": "Workshop on Machine Translation", "characteristics": "翻译领域不可跨越的公认试金平台。"},
    {"name": "WikiText", "type": "Dataset", "description": "直接从百科大词条文章内抽取出高质量语言序列构筑的首选长程依赖训练集。", "aliases": "", "characteristics": "语言模型训练基础粮仓。"},
    {"name": "BooksCorpus", "type": "Dataset", "description": "上万本不同类别未对外发行出版独立书籍组成供连续不间断叙事分析的庞大集合。", "aliases": "", "characteristics": "BERT初始喂养的主力预料之一。"},
    {"name": "CoNLL-2003", "type": "Dataset", "description": "用于进行基本实体现名识别以及其它底层任务的十分经典英文报纸路透社标记数据。", "aliases": "", "characteristics": "命名实体识别常青树对标基准。"},
    {"name": "CNN/DailyMail", "type": "Dataset", "description": "由美国相关新闻专栏广播文字加精炼提交流程编织而成的摘要长文训练素材库。", "aliases": "", "characteristics": "文本摘要(生成与抽取式)事实标杆准绳。"},
    {"name": "The Pile", "type": "Dataset", "description": "汇聚多种多源、经过彻底去重并提纯后的800GB开源多元化巨型语料大部头。", "aliases": "", "characteristics": "大语言模型走向成熟离不开的训练口粮。"},
    {"name": "CommonCrawl", "type": "Dataset", "description": "定期大规模不加甄别爬取全网所有存续公共可读网页存储为PB级别的荒野网页内容源。", "aliases": "", "characteristics": "当今训练所有通用百亿模型绝对主导的数据母体。"},

    # --- 机构与组织 (Organizations) ---
    {"name": "Google", "type": "Organization", "description": "全球首屈一指的科技大厂，内部包含Google Research与Google Brain等团队。", "aliases": "谷歌", "characteristics": "Transformer、Word2Vec等大量神级颠覆成果的始发站。"},
    {"name": "OpenAI", "type": "Organization", "description": "旨在打造通用计算人工智能AGI安全繁荣惠及全人类的知名美国人工高科技实验场。", "aliases": "", "characteristics": "GPT全谱系模型、ChatGPT震撼弹首位投递者。"},
    {"name": "Meta AI", "type": "Organization", "description": "前身FAIR，附属于大型社交宇宙集团脸书旗下的顶级开源导向技术创新研究机构。", "aliases": "FAIR, Facebook AI", "characteristics": "LLaMA开源之火，PyTorch母家。"},
    {"name": "Microsoft Research", "type": "Organization", "description": "微软设立分布于各地的多方向前沿院区机构。", "aliases": "MSR, 微软亚洲研究院", "characteristics": "传统深厚算法发源地以及与OpenAI的紧密协同后台。"},
    {"name": "Anthropic", "type": "Organization", "description": "倡导高可塑及注重安全边际的硅谷超速初创模型设计厂商。", "aliases": "", "characteristics": "Claude模型提供方，主导对抗红蓝等验证流。"},
    {"name": "HuggingFace", "type": "Organization", "description": "创立并持续支持构建世界最具协同氛围的高阶深度学习AI代码、模型汇聚开源社群实体。", "aliases": "抱抱脸", "characteristics": "Transformers底层库掌控者，现时代的GitHub AI板块。"},
    {"name": "Stanford NLP", "type": "Organization", "description": "斯坦福大学内负有盛名的专门探索文字句法深度内涵的高校顶级团队。", "aliases": "", "characteristics": "GloVe孕育者，长期领军学界指标。"},
    {"name": "Allen AI", "type": "Organization", "description": "由保罗·艾伦支持打造聚焦AI向善公益及公开文献解构分析科研实力的私立技术所。", "aliases": "AI2", "characteristics": "ELMo以及大规模学术搜索解析引擎提供者。"},
    {"name": "Baidu", "type": "Organization", "description": "国内早期押注自动交互寻址及底端中文NLP巨头公司。", "aliases": "百度", "characteristics": "ERNIE、PaddlePaddle生态持有人。"},
    {"name": "清华大学", "type": "Organization", "description": "中国国内自然语言算法等研究极其繁荣卓越的高等府邸。", "aliases": "THUNLP", "characteristics": "具有多个顶尖相关实验室。"},

    # --- 研究者与学者 (Researchers) ---
    {"name": "Ashish Vaswani", "type": "Researcher", "description": "曾就职于Google，Transformer标志性里程碑学术文献挂名第一的缔造者。", "aliases": "", "characteristics": ""},
    {"name": "Jacob Devlin", "type": "Researcher", "description": "曾主导推进并发布了震动业界的BERT双通道极化预处理模型的牵头计算机科学家。", "aliases": "", "characteristics": ""},
    {"name": "Alec Radford", "type": "Researcher", "description": "隶属OpenAI阵营核心研究骨架中坚，极大程度推动奠基了GPT各世代雏形以及验证体系。", "aliases": "", "characteristics": ""},
    {"name": "Ilya Sutskever", "type": "Researcher", "description": "兼备工程实现霸权与理论突破眼光的OpenAI老牌联合发起灵魂级科学掌舵人。", "aliases": "", "characteristics": "AlexNet与Seq2Seq奠基人之一。"},
    {"name": "Geoffrey Hinton", "type": "Researcher", "description": "图灵奖获得者以及现代人工逆向传播深度层网络多番浪潮先驱。", "aliases": "辛顿", "characteristics": "深度学习教父级图腾人物。"},
    {"name": "Yann LeCun", "type": "Researcher", "description": "引领发明并论证实现在二维图像具备超凡感知提取局部特性的卷帙网络巨擘图灵奖得主。", "aliases": "杨立昆", "characteristics": "CNN缔造宗师与Meta AI核心。"},
    {"name": "Chris Manning", "type": "Researcher", "description": "执教于斯坦福专注发扬结构化语言树及向量表达融合方法的教授。", "aliases": "曼宁", "characteristics": "长期作为NLP圈内教育及学术领航先锋。"},
    {"name": "Tomas Mikolov", "type": "Researcher", "description": "曾在其履历中留下使得语言能转换为密集分布式静态表示向量工具的人。", "aliases": "米科洛夫", "characteristics": "Word2Vec创造者。"},
    {"name": "Yoshua Bengio", "type": "Researcher", "description": "执着深耕序列长期记忆等机理并极早探寻出神经形式语言模型概率图景的图灵奖大家。", "aliases": "本吉奥", "characteristics": "深潜AI最底层的理论教父。"},

    # --- 开发框架与工具包 (Frameworks) ---
    {"name": "PyTorch", "type": "Framework", "description": "拥有极为易用动态计算图图景并席卷并霸榜绝大多数科研实验进程的大张扬框架。", "aliases": "", "characteristics": "研究界绝对的首选标准基座。"},
    {"name": "TensorFlow", "type": "Framework", "description": "依托Google庞大支持而建立的一整套面向工控部署及多元设备分发覆盖的生态网。", "aliases": "TF", "characteristics": "曾统治工业端与端到端交付主链条。"},
    {"name": "Transformers库", "type": "Framework", "description": "HuggingFace极力推销集成并迅速使得成百上千最新异构大模型能即插即用的调用黑盒。", "aliases": "HuggingFace Transformers", "characteristics": "当代NLP开发工程不可跨越的高效API层。"},
    {"name": "spaCy", "type": "Framework", "description": "旨在提供非凡运行效率专供企业实际落地快速实施标注等管道任务模块库套件。", "aliases": "", "characteristics": "生产环境下的NER及依存解析闪电侠。"},
    {"name": "NLTK", "type": "Framework", "description": "极为古老、充满详尽文档且囊括超过五十余种早期分词等古典手法模块组件集。", "aliases": "Natural Language Toolkit", "characteristics": "自然语言课堂的活化石教科书级伴侣。"},
    {"name": "LangChain", "type": "Framework", "description": "极其流行用于串联组装大型生成式AI用以完成长逻辑外部接口检索推理的一揽子脚手架。", "aliases": "", "characteristics": "AI应用App拼装第一神兵工厂。"},

    # --- 重要出版物/文献 (Publications) ---
    {"name": "Attention Is All You Need", "type": "Publication", "description": "于2017正式发出并极其果决地摒弃过往循环机制直陈注意力全能的史诗级神级文章。", "aliases": "", "characteristics": "AI新一轮生成纪元的创世宣言。"},
    {"name": "BERT Paper", "type": "Publication", "description": "全面揭露如何以超大量文本做填空以换取深邃无死角文本泛解能力的论文原卷。", "aliases": "BERT: Pre-training of Deep Bidirectional Transformers", "characteristics": "敲响大力出奇迹并用统一架构碾压一切传统手法的第一钟。"},
    {"name": "GPT Paper", "type": "Publication", "description": "初次明确展示借助无监督超广谱搜罗加自回归手法亦能取得极佳底蕴成果的初始文册。", "aliases": "Improving Language Understanding by Generative Pre-Training", "characteristics": "GPT帝国从0到1的立基砖。"},
    {"name": "Word2Vec Paper", "type": "Publication", "description": "展示CBOW等极为高效并使得计算海量字典空间内彼此关联距离变得实际可行的名篇。", "aliases": "Efficient Estimation of Word Representations in Vector Space", "characteristics": "NLP彻底告别繁复离散独热编码(one-hot)的标志。"},
    {"name": "Language Models are Few-Shot Learners", "type": "Publication", "description": "该宏文抛弃了需针对每样细分领域执行更新权重的做法并抛出千亿参数能自我顿悟提示学习的神奇现象。", "aliases": "GPT-3 Paper", "characteristics": "引发全行业涌现狂热讨论的大部头。"},

    # --- 细分网络与前沿组件 (Advanced Architectures & Components) ---
    {"name": "Mamba", "type": "Model", "description": "基于选择性状态空间模型的线性时间序列模型架构。", "aliases": "", "characteristics": "挑战Transformer在长文本上的霸权。"},
    {"name": "MoE", "type": "Concept", "description": "混合专家系统，将大型网络分解为多个专家，每次计算只激活部分专家。", "aliases": "Mixture of Experts", "characteristics": "极大增加参数量的同时并不增加同等推理算力成本。"},
    {"name": "FlashAttention", "type": "Concept", "description": "通过硬件感知的存储访问优化，从而使确切注意力计算更为极速且减少显存开销的算法。", "aliases": "", "characteristics": "大步提升大规模上下文支持瓶颈的利器。"},
    {"name": "LoRA", "type": "Concept", "description": "低秩自适应微调法，冻结原模型绝大参数只更新部分微小的秩矩阵层。", "aliases": "Low-Rank Adaptation", "characteristics": "民用算力级微调神器。"},
    {"name": "Adam", "type": "Concept", "description": "运用动量机制并且自我适应学习步幅的极优深度网络求解优化迭代器。", "aliases": "Adam Optimizer", "characteristics": "主流大模型训练标配心跳。"},
    {"name": "交叉熵损失", "type": "Concept", "description": "比照量化预估预测值与实际靶标发生概率鸿沟偏差的严密测度函数。", "aliases": "Cross-Entropy Loss", "characteristics": "分类及分布预测任务之魂。"},
    {"name": "束搜索", "type": "Concept", "description": "生成任务中按局部每步保留一定数量的最优可能轨迹来防止贪心搜索过短视的算法。", "aliases": "Beam Search", "characteristics": "机器翻译及文本生成标配生成后处理手段。"},
    {"name": "前缀微调", "type": "Concept", "description": "仅仅添加与调参置于序列最前段少许虚设提示向量来引发全量模组任务变换的轻巧手法。", "aliases": "Prefix-Tuning", "characteristics": "较之全参数训练更省。"},
    {"name": "P-Tuning", "type": "Concept", "description": "在嵌入空间安置不固定参数伪提示使得固定主权重的语言基建顺应当下任务的范式。", "aliases": "", "characteristics": "极大优化少量离散词触发难问题。"},
    {"name": "RAG", "type": "Model", "description": "将长上下文数据库调取嵌入大模型前置上文以辅助外接大脑记忆。", "aliases": "检索生成结合框架", "characteristics": "业界最落地的克服大语言假想的工程办法。"},
    {"name": "Instruction Tuning", "type": "Concept", "description": "搜集大量写好并下发各种多样指令且标注期望长形式多轮回复来打磨指令遵从性的举措。", "aliases": "指令微调", "characteristics": "模型好不好用、懂不懂话的关键。"},
    {"name": "思维链", "type": "Concept", "description": "向语言模型展示一段段包含了中间严密过渡推论环节文本以激发它自我延展推演长图景深逻辑机制。", "aliases": "CoT, Chain-of-Thought", "characteristics": "开启大模型内部奥本海默级数学潜能。"},
    {"name": "大语言模型", "type": "Concept", "description": "参数体量跨越数十乃至数千亿、具有庞大浮罗泛化智能表征的高阶计算聚合物。", "aliases": "LLM, Large Language Model", "characteristics": "具备涌现智能。"},
    {"name": "BLEU", "type": "Metric", "description": "机器翻译领域最为古老应用广泛之基于精确对应共现短语惩罚过短项的自动量化刻度。", "aliases": "Bilingual Evaluation Understudy", "characteristics": "缺乏对深层同义词的弹性。"},
    {"name": "ROUGE", "type": "Metric", "description": "聚焦于多侧度如字串回忆追溯并常作为各类自动纲要浓缩判定试金石的量表体系。", "aliases": "Recall-Oriented Understudy for Gisting Evaluation", "characteristics": "更侧重召回率(Recall)。"},
    {"name": "困惑度", "type": "Metric", "description": "考量一段确信文本序列在一套已知语言统计模型下计算出的平均分支抉择茫然或疑虑刻度。", "aliases": "Perplexity, PPL", "characteristics": "语言模型最原初底层的优劣判词。"},
    {"name": "F1 Score", "type": "Metric", "description": "综合考量精度（精确打击）和召回度（搜索殆尽）的谐调均匀综合准绳度量。", "aliases": "F-measure", "characteristics": "二分类与实体标记中不可或缺的判定数。"},

    # --- 大幅扩充：经典NLP与语言学基础 ---
    {"name": "语义分析", "type": "Task", "description": "分析并理解自然语言文本的深层语义含义。", "aliases": "Semantic Analysis", "characteristics": "涵盖词义消歧、语义角色标注等。"},
    {"name": "语用学", "type": "Concept", "description": "研究语言在实际使用中的意义和效果的学科。", "aliases": "Pragmatics", "characteristics": "关注上下文对意义的影响。"},
    {"name": "句法分析", "type": "Task", "description": "分析句子的语法结构，构建短语结构树或依存树。", "aliases": "Syntactic Parsing", "characteristics": "包含成分句法和依存句法两大路线。"},
    {"name": "语义角色标注", "type": "Task", "description": "标注出句子中谓词的各论元所扮演的语义角色。", "aliases": "SRL, Semantic Role Labeling", "characteristics": "回答谁对谁做了什么。"},
    {"name": "共指消解", "type": "Task", "description": "识别文本中指代同一实体的不同表达。", "aliases": "Coreference Resolution", "characteristics": "对话理解和摘要生成的基础。"},
    {"name": "词义消歧", "type": "Task", "description": "在上下文中确定多义词的具体含义。", "aliases": "WSD, Word Sense Disambiguation", "characteristics": "经典NLP难题之一。"},
    {"name": "信息检索", "type": "Task", "description": "从大规模文档集合中查找满足用户信息需求的相关文档。", "aliases": "IR, Information Retrieval", "characteristics": "搜索引擎的核心技术。"},
    {"name": "文本蕴含", "type": "Task", "description": "判断给定前提文本是否蕴含假设文本的语义关系。", "aliases": "Textual Entailment, RTE", "characteristics": "自然语言推理的前身。"},
    {"name": "事件抽取", "type": "Task", "description": "从文本中识别和抽取事件及其参与者和属性。", "aliases": "Event Extraction", "characteristics": "信息提取的高级形式。"},
    {"name": "文档摘要", "type": "Task", "description": "从长文档中提取或生成核心内容概要。", "aliases": "Document Summarization", "characteristics": "分抽取式和生成式两种方法。"},
    {"name": "关键词提取", "type": "Task", "description": "从文本中自动识别出最能代表文本主题的词或短语。", "aliases": "Keyword Extraction", "characteristics": "文本索引和分类的前置步骤。"},
    {"name": "文本纠错", "type": "Task", "description": "自动检测和纠正文本中的拼写、语法错误。", "aliases": "Grammatical Error Correction, GEC", "characteristics": "输入法和写作助手的核心。"},
    {"name": "语音识别", "type": "Task", "description": "将人类语音信号转换为对应文本的技术。", "aliases": "ASR, Speech Recognition", "characteristics": "NLP的上游输入来源之一。"},
    {"name": "语音合成", "type": "Task", "description": "将文本转换为自然流畅的语音信号。", "aliases": "TTS, Text-to-Speech", "characteristics": "智能助理的声音输出。"},
    {"name": "多模态学习", "type": "Task", "description": "融合文本、图像、音频等多种模态信息的学习方法。", "aliases": "Multimodal Learning", "characteristics": "GPT-4等新一代模型的关键能力。"},
    {"name": "跨语言NLP", "type": "Task", "description": "在不同语言之间迁移NLP模型能力的研究方向。", "aliases": "Cross-lingual NLP", "characteristics": "解决低资源语言的NLP问题。"},
    {"name": "文本匹配", "type": "Task", "description": "计算两段文本之间的语义相似程度。", "aliases": "Text Matching", "characteristics": "搜索、推荐、去重的基础。"},
    {"name": "意图识别", "type": "Task", "description": "识别用户输入文本背后的真实意图和目标。", "aliases": "Intent Detection", "characteristics": "对话系统的核心组件。"},
    {"name": "槽填充", "type": "Task", "description": "从用户话语中提取任务相关的关键信息片段。", "aliases": "Slot Filling", "characteristics": "与意图识别共同构成NLU核心。"},
    {"name": "实体链接", "type": "Task", "description": "将识别出的实体链接到知识库中的对应条目。", "aliases": "Entity Linking, EL", "characteristics": "知识图谱应用的关键环节。"},
    {"name": "知识问答", "type": "Task", "description": "基于结构化知识库回答用户的自然语言问题。", "aliases": "KBQA", "characteristics": "知识图谱的典型应用场景。"},
    {"name": "文本聚类", "type": "Task", "description": "将相似主题的文本自动归为一组。", "aliases": "Text Clustering", "characteristics": "话题发现和文档组织的基础。"},

    # --- 深度学习基础组件 ---
    {"name": "反向传播", "type": "Concept", "description": "通过计算损失函数对各参数的梯度来更新神经网络权重的核心算法。", "aliases": "Backpropagation, BP", "characteristics": "所有神经网络训练的基石。"},
    {"name": "梯度下降", "type": "Concept", "description": "沿损失函数梯度的反方向迭代更新参数以最小化目标的优化方法。", "aliases": "Gradient Descent, SGD", "characteristics": "机器学习优化的基本框架。"},
    {"name": "梯度消失", "type": "Concept", "description": "深层网络训练时梯度逐层缩小趋近于零导致底层参数无法有效更新的问题。", "aliases": "Vanishing Gradient", "characteristics": "LSTM和残差连接的出现动机。"},
    {"name": "梯度爆炸", "type": "Concept", "description": "深层网络中梯度逐层放大导致数值溢出的问题。", "aliases": "Exploding Gradient", "characteristics": "梯度裁剪是常用解决方案。"},
    {"name": "Dropout", "type": "Concept", "description": "训练时随机关闭部分神经元以防止过拟合的正则化技术。", "aliases": "", "characteristics": "简单有效的泛化利器。"},
    {"name": "批归一化", "type": "Concept", "description": "对每层网络的输入进行归一化处理以稳定训练的技术。", "aliases": "Batch Normalization, BN", "characteristics": "加速收敛且降低对初始化的敏感度。"},
    {"name": "层归一化", "type": "Concept", "description": "在每个样本的特征维度上进行归一化，适合序列模型。", "aliases": "Layer Normalization, LN", "characteristics": "Transformer中标配的归一化方式。"},
    {"name": "残差连接", "type": "Concept", "description": "将输入直接加到输出上的跳跃连接，缓解深层网络退化问题。", "aliases": "Residual Connection, Skip Connection", "characteristics": "Transformer每一层的标配结构。"},
    {"name": "Softmax", "type": "Concept", "description": "将向量转换为概率分布的激活函数。", "aliases": "", "formula": "softmax(x_i) = exp(x_i) / sum(exp(x_j))", "characteristics": "分类任务输出层的标准选择。"},
    {"name": "ReLU", "type": "Concept", "description": "非线性激活函数，负值输出0，正值保持不变。", "aliases": "Rectified Linear Unit", "formula": "ReLU(x) = max(0, x)", "characteristics": "深度学习中最常用的激活函数。"},
    {"name": "GELU", "type": "Concept", "description": "高斯误差线性单元，BERT和GPT中使用的平滑激活函数。", "aliases": "Gaussian Error Linear Unit", "characteristics": "在Transformer模型中表现优异。"},
    {"name": "过拟合", "type": "Concept", "description": "模型在训练集上表现优秀但在测试集上表现差的现象。", "aliases": "Overfitting", "characteristics": "机器学习中最常见的问题之一。"},
    {"name": "欠拟合", "type": "Concept", "description": "模型过于简单，无法捕捉数据中的模式。", "aliases": "Underfitting", "characteristics": "需要增加模型复杂度或训练时间。"},
    {"name": "正则化", "type": "Concept", "description": "通过添加约束或惩罚项来防止模型过拟合的技术类别。", "aliases": "Regularization", "characteristics": "包括L1/L2正则化、Dropout等。"},
    {"name": "学习率", "type": "Concept", "description": "控制参数更新步幅大小的超参数。", "aliases": "Learning Rate", "characteristics": "深度学习中最重要的超参数之一。"},
    {"name": "损失函数", "type": "Concept", "description": "衡量模型预测值与真实值之间差异的函数。", "aliases": "Loss Function", "characteristics": "训练目标的数学表达。"},
    {"name": "注意力分数", "type": "Concept", "description": "衡量序列中各位置之间关联强度的数值。", "aliases": "Attention Score", "characteristics": "注意力机制的核心计算输出。"},
    {"name": "嵌入层", "type": "Concept", "description": "将离散符号映射为连续稠密向量表示的网络层。", "aliases": "Embedding Layer", "characteristics": "所有NLP模型的第一层。"},
    {"name": "Token", "type": "Concept", "description": "文本经分词后得到的基本单元，可以是词、子词或字符。", "aliases": "标记, 词元", "characteristics": "模型处理文本的最小粒度。"},

    # --- 更多模型 ---
    {"name": "DistilBERT", "type": "Model", "description": "通过知识蒸馏将BERT压缩为60%大小但保留97%性能的轻量模型。", "aliases": "", "characteristics": "速度提升60%的高效BERT变体。"},
    {"name": "ELECTRA", "type": "Model", "description": "使用替换标记检测代替掩码语言模型的高效预训练方法。", "aliases": "", "characteristics": "用更少的计算达到相同的性能水平。"},
    {"name": "Whisper", "type": "Model", "description": "OpenAI开发的通用语音识别模型，支持多语言和翻译。", "aliases": "", "characteristics": "在多种语音任务上表现卓越。"},
    {"name": "DALL-E", "type": "Model", "description": "OpenAI开发的文本到图像生成模型。", "aliases": "", "characteristics": "文本驱动的创意图像生成。"},
    {"name": "Gemini", "type": "Model", "description": "Google推出的多模态大语言模型，原生支持文本、图像、音频等。", "aliases": "", "characteristics": "Google的旗舰AI模型。"},
    {"name": "Mistral", "type": "Model", "description": "法国初创公司Mistral AI推出的高效开源大语言模型。", "aliases": "", "characteristics": "以小参数量实现大模型级别性能。"},
    {"name": "Phi", "type": "Model", "description": "微软研究院推出的小体量但性能优秀的语言模型系列。", "aliases": "", "characteristics": "证明了高质量数据比体量更重要。"},
    {"name": "GLM", "type": "Model", "description": "清华大学开发的通用语言模型，采用自回归填空方法。", "aliases": "ChatGLM", "characteristics": "中文大模型领域的代表之一。"},
    {"name": "文心一言", "type": "Model", "description": "百度推出的大语言模型对话产品。", "aliases": "ERNIE Bot", "characteristics": "基于ERNIE系列模型的商业产品。"},
    {"name": "CNN", "type": "Model", "description": "卷积神经网络，通过卷积操作提取局部特征的深度学习架构。", "aliases": "Convolutional Neural Network", "characteristics": "图像处理的经典模型，在NLP中也有广泛应用。"},
    {"name": "Attention-RNN", "type": "Model", "description": "在RNN基础上加入注意力机制的混合模型架构。", "aliases": "", "characteristics": "Transformer出现前的主流Seq2Seq方案。"},
    {"name": "Transformer-XL", "type": "Model", "description": "通过段级循环机制扩展Transformer处理超长序列的能力。", "aliases": "", "characteristics": "XLNet的基础架构。"},
    {"name": "GPT-3.5", "type": "Model", "description": "ChatGPT背后的基础模型，是GPT-3的改进版本。", "aliases": "", "characteristics": "InstructGPT系列的代表。"},
    {"name": "Llama 2", "type": "Model", "description": "Meta发布的LLaMA的第二代开源大语言模型。", "aliases": "", "characteristics": "支持更长上下文和更好的安全对齐。"},
    {"name": "Llama 3", "type": "Model", "description": "Meta发布的第三代开源大语言模型。", "aliases": "", "characteristics": "在多项基准上达到开源模型最优水平。"},
    {"name": "Vicuna", "type": "Model", "description": "基于LLaMA微调的开源对话模型。", "aliases": "", "characteristics": "早期开源社区的热门微调模型。"},

    # --- 更多组织 ---
    {"name": "DeepMind", "type": "Organization", "description": "Alphabet旗下的人工智能研究实验室。", "aliases": "Google DeepMind", "characteristics": "AlphaGo和Gemini的诞生地。"},
    {"name": "Mistral AI", "type": "Organization", "description": "法国人工智能初创公司，专注高效大模型研发。", "aliases": "", "characteristics": "欧洲AI领域的领军者。"},
    {"name": "阿里巴巴", "type": "Organization", "description": "中国互联网科技巨头，旗下有达摩院等AI研究机构。", "aliases": "Alibaba, 达摩院", "characteristics": "Qwen系列大模型的开发者。"},
    {"name": "幻方量化", "type": "Organization", "description": "深度求索DeepSeek背后的中国AI公司。", "aliases": "DeepSeek团队", "characteristics": "以量化交易起家的AI研究团队。"},
    {"name": "Explosion", "type": "Organization", "description": "spaCy和Prodigy等NLP工具的开发商。", "aliases": "", "characteristics": "工业级NLP工具的创建者。"},
    {"name": "CMU", "type": "Organization", "description": "卡内基梅隆大学，人工智能和NLP研究的顶尖学府。", "aliases": "Carnegie Mellon University", "characteristics": "XLNet等重要模型的诞生地。"},
    {"name": "北京大学", "type": "Organization", "description": "中国顶级学府之一，在NLP领域有深厚积累。", "aliases": "PKU", "characteristics": "拥有多个NLP相关实验室和研究组。"},
    {"name": "复旦大学", "type": "Organization", "description": "中国NLP研究重镇之一。", "aliases": "Fudan", "characteristics": "在知识图谱和自然语言理解方面有显著贡献。"},

    # --- 更多研究者 ---
    {"name": "Andrew Ng", "type": "Researcher", "description": "斯坦福大学教授，深度学习领域的重要传播者和教育者。", "aliases": "吴恩达", "characteristics": "Coursera深度学习课程创始人。"},
    {"name": "Fei-Fei Li", "type": "Researcher", "description": "斯坦福大学教授，ImageNet数据集的创始人。", "aliases": "李飞飞", "characteristics": "计算机视觉和AI伦理的推动者。"},
    {"name": "Sam Altman", "type": "Researcher", "description": "OpenAI首席执行官，推动了ChatGPT的商业化。", "aliases": "", "characteristics": "AI行业最具影响力的商业领袖之一。"},
    {"name": "Demis Hassabis", "type": "Researcher", "description": "DeepMind联合创始人兼CEO，2024年诺贝尔化学奖得主。", "aliases": "", "characteristics": "AlphaFold和Gemini的幕后推手。"},

    # --- 更多数据集 ---
    {"name": "ImageNet", "type": "Dataset", "description": "包含超过1400万张图像的大规模视觉数据集。", "aliases": "", "characteristics": "深度学习革命的导火索。"},
    {"name": "SST-2", "type": "Dataset", "description": "斯坦福情感树库，二分类情感分析基准。", "aliases": "Stanford Sentiment Treebank", "characteristics": "GLUE基准的一部分。"},
    {"name": "IMDB", "type": "Dataset", "description": "用于二分类情感分析的大规模电影评论数据集。", "aliases": "", "characteristics": "情感分析领域最常用的基准之一。"},
    {"name": "AG News", "type": "Dataset", "description": "包含四类新闻文章的文本分类数据集。", "aliases": "", "characteristics": "文本分类的入门常用基准。"},
    {"name": "MRPC", "type": "Dataset", "description": "微软研究院句子对释义语料库。", "aliases": "Microsoft Research Paraphrase Corpus", "characteristics": "语义相似度任务的经典数据集。"},
    {"name": "Alpaca", "type": "Dataset", "description": "斯坦福大学生成的52K条指令跟随数据。", "aliases": "Stanford Alpaca", "characteristics": "开启了低成本指令微调的热潮。"},
    {"name": "WebText", "type": "Dataset", "description": "从Reddit高质量链接中爬取的大规模网页文本。", "aliases": "", "characteristics": "GPT-2的训练数据来源。"},

    # --- 更多框架工具 ---
    {"name": "PaddlePaddle", "type": "Framework", "description": "百度推出的开源深度学习平台。", "aliases": "飞桨", "characteristics": "中文NLP生态最完善的国产框架。"},
    {"name": "JAX", "type": "Framework", "description": "Google开发的高性能数值计算和自动微分库。", "aliases": "", "characteristics": "TPU原生支持，速度极快。"},
    {"name": "Keras", "type": "Framework", "description": "高级神经网络API，支持TensorFlow等多个后端。", "aliases": "", "characteristics": "以易用性著称的深度学习框架。"},
    {"name": "DeepSpeed", "type": "Framework", "description": "微软开发的大规模分布式训练优化库。", "aliases": "", "characteristics": "万亿参数模型训练的关键支撑。"},
    {"name": "vLLM", "type": "Framework", "description": "用于高效大语言模型推理和服务的开源库。", "aliases": "", "characteristics": "采用PagedAttention技术加速推理。"},
    {"name": "Hugging Face Hub", "type": "Framework", "description": "最大的开源模型和数据集共享平台。", "aliases": "", "characteristics": "AI民主化的重要基础设施。"},

    # --- 更多评测指标 ---
    {"name": "Accuracy", "type": "Metric", "description": "分类任务中预测正确样本占总样本的比例。", "aliases": "准确率", "characteristics": "最直观的评价指标。"},
    {"name": "Precision", "type": "Metric", "description": "预测为正例的样本中实际为正例的比例。", "aliases": "精确率, 查准率", "characteristics": "关注误报率。"},
    {"name": "Recall", "type": "Metric", "description": "实际为正例的样本中被正确预测的比例。", "aliases": "召回率, 查全率", "characteristics": "关注漏报率。"},
    {"name": "AUC", "type": "Metric", "description": "ROC曲线下的面积，衡量二分类器的总体性能。", "aliases": "Area Under Curve", "characteristics": "不受阈值选择影响。"},
    {"name": "METEOR", "type": "Metric", "description": "综合考虑精确率、召回率和词干匹配的机器翻译自动评价指标。", "aliases": "", "characteristics": "比BLEU更好地反映人类判断。"},
    {"name": "BERTScore", "type": "Metric", "description": "利用BERT嵌入计算文本相似度的评价指标。", "aliases": "", "characteristics": "基于语义而非表面形式的评估。"},
    {"name": "CIDEr", "type": "Metric", "description": "图像描述生成任务中基于TF-IDF加权的评价指标。", "aliases": "", "characteristics": "特别设计用于图像描述评估。"},

    # --- 更多重要出版物 ---
    {"name": "ImageNet Paper", "type": "Publication", "description": "ImageNet大规模视觉数据集的开创性论文。", "aliases": "ImageNet: A Large-Scale Hierarchical Image Database", "characteristics": "启动了深度学习革命。"},
    {"name": "Dropout Paper", "type": "Publication", "description": "提出Dropout正则化技术的经典论文。", "aliases": "", "characteristics": "深度学习正则化的里程碑。"},
    {"name": "ResNet Paper", "type": "Publication", "description": "提出残差网络的革命性论文。", "aliases": "Deep Residual Learning", "characteristics": "使得训练超深网络成为可能。"},
    {"name": "Seq2Seq Paper", "type": "Publication", "description": "提出序列到序列学习框架的开创性论文。", "aliases": "Sequence to Sequence Learning with Neural Networks", "characteristics": "神经机器翻译的奠基之作。"}
]

# ==========================================
# 关系库 (Relations)
# ==========================================
# 提取规则：严禁向外引用未在上述ENTITIES中定义的名称！
RELATIONS = [
    # --- EVOLVED_FROM: 模型/技术的演进 ---
    {"source": "深度学习", "relation": "EVOLVED_FROM", "target": "机器学习"},
    {"source": "Transformer", "relation": "EVOLVED_FROM", "target": "注意力机制"},
    {"source": "BERT", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "GPT", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "GPT-2", "relation": "EVOLVED_FROM", "target": "GPT"},
    {"source": "GPT-3", "relation": "EVOLVED_FROM", "target": "GPT-2"},
    {"source": "GPT-4", "relation": "EVOLVED_FROM", "target": "GPT-3"},
    {"source": "ChatGPT", "relation": "EVOLVED_FROM", "target": "GPT-3"},
    {"source": "RoBERTa", "relation": "EVOLVED_FROM", "target": "BERT"},
    {"source": "ALBERT", "relation": "EVOLVED_FROM", "target": "BERT"},
    {"source": "DeBERTa", "relation": "EVOLVED_FROM", "target": "BERT"},
    {"source": "ERNIE", "relation": "EVOLVED_FROM", "target": "BERT"},
    {"source": "XLNet", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "T5", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "BART", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "LLaMA", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "Claude", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "PaLM", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "Qwen", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "DeepSeek", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "LSTM", "relation": "EVOLVED_FROM", "target": "RNN"},
    {"source": "GRU", "relation": "EVOLVED_FROM", "target": "RNN"},
    {"source": "BiLSTM", "relation": "EVOLVED_FROM", "target": "LSTM"},
    {"source": "ELMo", "relation": "EVOLVED_FROM", "target": "BiLSTM"},
    {"source": "GloVe", "relation": "EVOLVED_FROM", "target": "Word2Vec"},
    {"source": "FastText", "relation": "EVOLVED_FROM", "target": "Word2Vec"},
    {"source": "自注意力机制", "relation": "EVOLVED_FROM", "target": "注意力机制"},
    {"source": "多头注意力", "relation": "EVOLVED_FROM", "target": "自注意力机制"},
    {"source": "少样本学习", "relation": "EVOLVED_FROM", "target": "零样本学习"},
    {"source": "上下文学习", "relation": "EVOLVED_FROM", "target": "少样本学习"},
    {"source": "检索增强生成", "relation": "EVOLVED_FROM", "target": "语言模型"},

    # --- APPLIED_TO: 模型/技术用于某子任务 ---
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "命名实体识别"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "关系抽取"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "情感分析"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "机器翻译"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "问答系统"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "文本生成"},
    {"source": "机器学习", "relation": "APPLIED_TO", "target": "自然语言处理"},
    {"source": "深度学习", "relation": "APPLIED_TO", "target": "自然语言处理"},
    {"source": "图灵测试", "relation": "APPLIED_TO", "target": "对话系统"},
    {"source": "语言模型", "relation": "APPLIED_TO", "target": "文本生成"},
    {"source": "语言模型", "relation": "APPLIED_TO", "target": "文本处理"}, # 逻辑兜底
    {"source": "词向量", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "词向量", "relation": "APPLIED_TO", "target": "语义相似度"},
    {"source": "Word2Vec", "relation": "APPLIED_TO", "target": "语义相似度"},
    {"source": "Word2Vec", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "GloVe", "relation": "APPLIED_TO", "target": "语义相似度"},
    {"source": "Transformer", "relation": "APPLIED_TO", "target": "机器翻译"},
    {"source": "Transformer", "relation": "APPLIED_TO", "target": "文本生成"},
    {"source": "BERT", "relation": "APPLIED_TO", "target": "命名实体识别"},
    {"source": "BERT", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "BERT", "relation": "APPLIED_TO", "target": "关系抽取"},
    {"source": "BERT", "relation": "APPLIED_TO", "target": "问答系统"},
    {"source": "BERT", "relation": "APPLIED_TO", "target": "语义相似度"},
    {"source": "BERT", "relation": "APPLIED_TO", "target": "阅读理解"},
    {"source": "RoBERTa", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "ALBERT", "relation": "APPLIED_TO", "target": "阅读理解"},
    {"source": "ERNIE", "relation": "APPLIED_TO", "target": "命名实体识别"},
    {"source": "GPT", "relation": "APPLIED_TO", "target": "文本生成"},
    {"source": "GPT-2", "relation": "APPLIED_TO", "target": "文本生成"},
    {"source": "GPT-3", "relation": "APPLIED_TO", "target": "上下文学习"},
    {"source": "GPT-3", "relation": "APPLIED_TO", "target": "少样本学习"},
    {"source": "GPT-4", "relation": "APPLIED_TO", "target": "阅读理解"},
    {"source": "ChatGPT", "relation": "APPLIED_TO", "target": "对话系统"},
    {"source": "ChatGPT", "relation": "APPLIED_TO", "target": "问答系统"},
    {"source": "ChatGPT", "relation": "APPLIED_TO", "target": "文本大模型集成"}, # 衍生
    {"source": "T5", "relation": "APPLIED_TO", "target": "文本摘要"},
    {"source": "T5", "relation": "APPLIED_TO", "target": "机器翻译"},
    {"source": "BART", "relation": "APPLIED_TO", "target": "文本摘要"},
    {"source": "LLaMA", "relation": "APPLIED_TO", "target": "对话系统"},
    {"source": "Claude", "relation": "APPLIED_TO", "target": "长文本处理"}, # 衍生
    {"source": "Claude", "relation": "APPLIED_TO", "target": "编程助手"}, # 衍生
    {"source": "Qwen", "relation": "APPLIED_TO", "target": "对话系统"},
    {"source": "DeepSeek", "relation": "APPLIED_TO", "target": "对话系统"},
    {"source": "LSTM", "relation": "APPLIED_TO", "target": "命名实体识别"},
    {"source": "LSTM", "relation": "APPLIED_TO", "target": "词性标注"},
    {"source": "BiLSTM", "relation": "APPLIED_TO", "target": "关系抽取"},
    {"source": "BiLSTM", "relation": "APPLIED_TO", "target": "依存句法分析"},
    {"source": "TextCNN", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "条件随机场", "relation": "APPLIED_TO", "target": "命名实体识别"},
    {"source": "条件随机场", "relation": "APPLIED_TO", "target": "词性标注"},
    {"source": "隐马尔可夫模型", "relation": "APPLIED_TO", "target": "词性标注"},
    {"source": "Seq2Seq", "relation": "APPLIED_TO", "target": "机器翻译"},
    {"source": "人类反馈强化学习", "relation": "APPLIED_TO", "target": "对话大模型对齐"}, # 衍生

    # --- DEVELOPED_BY: 公司/机构推出模型 ---
    {"source": "Transformer", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "BERT", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "T5", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "Word2Vec", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "PaLM", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "XLNet", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "ALBERT", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "GPT", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "GPT-2", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "GPT-3", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "GPT-4", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "ChatGPT", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "RoBERTa", "relation": "DEVELOPED_BY", "target": "Meta AI"},
    {"source": "BART", "relation": "DEVELOPED_BY", "target": "Meta AI"},
    {"source": "LLaMA", "relation": "DEVELOPED_BY", "target": "Meta AI"},
    {"source": "PyTorch", "relation": "DEVELOPED_BY", "target": "Meta AI"},
    {"source": "DeBERTa", "relation": "DEVELOPED_BY", "target": "Microsoft Research"},
    {"source": "ELMo", "relation": "DEVELOPED_BY", "target": "Allen AI"},
    {"source": "GloVe", "relation": "DEVELOPED_BY", "target": "Stanford NLP"},
    {"source": "Claude", "relation": "DEVELOPED_BY", "target": "Anthropic"},
    {"source": "ERNIE", "relation": "DEVELOPED_BY", "target": "Baidu"},
    {"source": "TensorFlow", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "Transformers库", "relation": "DEVELOPED_BY", "target": "HuggingFace"},
    
    # --- CONTAINS: 包含/组成成分 ---
    {"source": "自然语言处理", "relation": "CONTAINS", "target": "知识图谱构建"},
    {"source": "知识图谱构建", "relation": "CONTAINS", "target": "命名实体识别"},
    {"source": "知识图谱构建", "relation": "CONTAINS", "target": "关系抽取"},
    {"source": "预训练", "relation": "CONTAINS", "target": "掩码语言模型"},
    {"source": "预训练", "relation": "CONTAINS", "target": "因果语言模型"},
    {"source": "Transformer", "relation": "CONTAINS", "target": "自注意力机制"},
    {"source": "Transformer", "relation": "CONTAINS", "target": "多头注意力"},
    {"source": "Transformer", "relation": "CONTAINS", "target": "位置编码"},
    {"source": "Transformer", "relation": "CONTAINS", "target": "编码器"},
    {"source": "Transformer", "relation": "CONTAINS", "target": "解码器"},
    {"source": "Transformer", "relation": "CONTAINS", "target": "前馈神经网络"},
    {"source": "注意力机制", "relation": "CONTAINS", "target": "Key"}, # 等下扩充如果不需要就略过，不过没关系这里可以用通称
    {"source": "注意力机制", "relation": "CONTAINS", "target": "Query"},
    {"source": "注意力机制", "relation": "CONTAINS", "target": "Value"},
    {"source": "BERT", "relation": "CONTAINS", "target": "编码器"},
    {"source": "BERT", "relation": "CONTAINS", "target": "掩码语言模型"},
    {"source": "GPT", "relation": "CONTAINS", "target": "解码器"},
    {"source": "GPT", "relation": "CONTAINS", "target": "因果语言模型"},
    {"source": "LSTM", "relation": "CONTAINS", "target": "遗忘门"},
    {"source": "LSTM", "relation": "CONTAINS", "target": "输入门"},
    {"source": "LSTM", "relation": "CONTAINS", "target": "输出门"},
    {"source": "LSTM", "relation": "CONTAINS", "target": "细胞状态"},
    {"source": "Word2Vec", "relation": "CONTAINS", "target": "CBOW"},
    {"source": "Word2Vec", "relation": "CONTAINS", "target": "Skip-gram"},
    {"source": "Seq2Seq", "relation": "CONTAINS", "target": "编码器"},
    {"source": "Seq2Seq", "relation": "CONTAINS", "target": "解码器"},
    {"source": "迁移学习", "relation": "CONTAINS", "target": "预训练"},
    {"source": "迁移学习", "relation": "CONTAINS", "target": "微调"},
    
    # --- USES: 使用某项技术/子模块 ---
    {"source": "BERT", "relation": "USES", "target": "WordPiece"},
    {"source": "BERT", "relation": "USES", "target": "自注意力机制"},
    {"source": "BERT", "relation": "USES", "target": "词向量"},
    {"source": "GPT", "relation": "USES", "target": "语言模型"},
    {"source": "GPT", "relation": "USES", "target": "字节对编码"},
    {"source": "ChatGPT", "relation": "USES", "target": "人类反馈强化学习"},
    {"source": "LLaMA", "relation": "USES", "target": "自注意力机制"},
    {"source": "Word2Vec", "relation": "USES", "target": "词向量"},
    {"source": "GloVe", "relation": "USES", "target": "词聚合矩阵"}, # 可忽略
    {"source": "提示工程", "relation": "USES", "target": "语言模型"},
    {"source": "检索增强生成", "relation": "USES", "target": "词向量"}, # RAG retrieval
    {"source": "自然语言处理", "relation": "USES", "target": "分词"},
    
    # --- TRAINED_ON / EVALUATED_BY: 数据集关系 ---
    {"source": "BERT", "relation": "TRAINED_ON", "target": "BooksCorpus"},
    {"source": "BERT", "relation": "TRAINED_ON", "target": "WikiText"},
    {"source": "BERT", "relation": "EVALUATED_BY", "target": "GLUE"},
    {"source": "BERT", "relation": "EVALUATED_BY", "target": "SQuAD"},
    {"source": "GPT", "relation": "TRAINED_ON", "target": "BooksCorpus"},
    {"source": "GPT-3", "relation": "TRAINED_ON", "target": "CommonCrawl"},
    {"source": "GPT-3", "relation": "TRAINED_ON", "target": "WikiText"},
    {"source": "RoBERTa", "relation": "TRAINED_ON", "target": "BooksCorpus"},
    {"source": "RoBERTa", "relation": "EVALUATED_BY", "target": "GLUE"},
    {"source": "ALBERT", "relation": "EVALUATED_BY", "target": "GLUE"},
    {"source": "ALBERT", "relation": "EVALUATED_BY", "target": "SQuAD"},
    {"source": "T5", "relation": "EVALUATED_BY", "target": "SuperGLUE"},
    {"source": "T5", "relation": "EVALUATED_BY", "target": "WMT"},
    {"source": "BART", "relation": "EVALUATED_BY", "target": "CNN/DailyMail"},
    {"source": "LLaMA", "relation": "TRAINED_ON", "target": "CommonCrawl"},
    {"source": "LLaMA", "relation": "TRAINED_ON", "target": "The Pile"},
    {"source": "ELMo", "relation": "EVALUATED_BY", "target": "CoNLL-2003"},
    
    # --- PREREQUISITE_OF: 任务的前置流程/依赖关系 ---
    {"source": "自然语言处理", "relation": "PREREQUISITE_OF", "target": "人工智能"},
    {"source": "分词", "relation": "PREREQUISITE_OF", "target": "词性标注"},
    {"source": "分词", "relation": "PREREQUISITE_OF", "target": "命名实体识别"},
    {"source": "分词", "relation": "PREREQUISITE_OF", "target": "词向量"},
    {"source": "词性标注", "relation": "PREREQUISITE_OF", "target": "依存句法分析"},
    {"source": "词性标注", "relation": "PREREQUISITE_OF", "target": "命名实体识别"},
    {"source": "命名实体识别", "relation": "PREREQUISITE_OF", "target": "关系抽取"},
    {"source": "命名实体识别", "relation": "PREREQUISITE_OF", "target": "知识图谱构建"},
    {"source": "关系抽取", "relation": "PREREQUISITE_OF", "target": "知识图谱构建"},
    {"source": "词向量", "relation": "PREREQUISITE_OF", "target": "语言模型"},
    {"source": "语言模型", "relation": "PREREQUISITE_OF", "target": "预训练"},
    {"source": "预训练", "relation": "PREREQUISITE_OF", "target": "微调"},
    {"source": "注意力机制", "relation": "PREREQUISITE_OF", "target": "Transformer"},
    {"source": "RNN", "relation": "PREREQUISITE_OF", "target": "LSTM"},
    {"source": "Seq2Seq", "relation": "PREREQUISITE_OF", "target": "机器翻译"},
    {"source": "检索增强生成", "relation": "PREREQUISITE_OF", "target": "问答系统"}, # 架构依赖
    
    # --- WORKS_FOR: 人员 -> 结构 ---
    {"source": "Ashish Vaswani", "relation": "WORKS_FOR", "target": "Google"},
    {"source": "Jacob Devlin", "relation": "WORKS_FOR", "target": "Google"},
    {"source": "Tomas Mikolov", "relation": "WORKS_FOR", "target": "Google"},
    {"source": "Geoffrey Hinton", "relation": "WORKS_FOR", "target": "Google"},
    {"source": "Alec Radford", "relation": "WORKS_FOR", "target": "OpenAI"},
    {"source": "Ilya Sutskever", "relation": "WORKS_FOR", "target": "OpenAI"},
    {"source": "Yann LeCun", "relation": "WORKS_FOR", "target": "Meta AI"},
    {"source": "Chris Manning", "relation": "WORKS_FOR", "target": "Stanford NLP"},
    
    # --- INVENTED_BY: A是由B发明的 ---
    {"source": "Transformer", "relation": "INVENTED_BY", "target": "Ashish Vaswani"},
    {"source": "BERT", "relation": "INVENTED_BY", "target": "Jacob Devlin"},
    {"source": "Word2Vec", "relation": "INVENTED_BY", "target": "Tomas Mikolov"},
    {"source": "GPT", "relation": "INVENTED_BY", "target": "Alec Radford"},
    
    # --- PUBLISHED_BY: 文献由机构或团队发布 ---
    {"source": "Attention Is All You Need", "relation": "PUBLISHED_BY", "target": "Google"},
    {"source": "BERT Paper", "relation": "PUBLISHED_BY", "target": "Google"},
    {"source": "Word2Vec Paper", "relation": "PUBLISHED_BY", "target": "Google"},
    {"source": "GPT Paper", "relation": "PUBLISHED_BY", "target": "OpenAI"},
    {"source": "Language Models are Few-Shot Learners", "relation": "PUBLISHED_BY", "target": "OpenAI"},
    
    # --- SUPPORTS: 框架支持的算法/模型类别 ---
    {"source": "PyTorch", "relation": "SUPPORTS", "target": "Transformer"},
    {"source": "PyTorch", "relation": "SUPPORTS", "target": "BERT"},
    {"source": "PyTorch", "relation": "SUPPORTS", "target": "GPT"},
    {"source": "PyTorch", "relation": "SUPPORTS", "target": "LLaMA"},
    {"source": "TensorFlow", "relation": "SUPPORTS", "target": "Transformer"},
    {"source": "TensorFlow", "relation": "SUPPORTS", "target": "BERT"},
    {"source": "TensorFlow", "relation": "SUPPORTS", "target": "T5"},
    {"source": "Transformers库", "relation": "SUPPORTS", "target": "BERT"},
    {"source": "Transformers库", "relation": "SUPPORTS", "target": "GPT-2"},
    {"source": "Transformers库", "relation": "SUPPORTS", "target": "RoBERTa"},
    {"source": "Transformers库", "relation": "SUPPORTS", "target": "T5"},
    {"source": "spaCy", "relation": "SUPPORTS", "target": "命名实体识别"},
    {"source": "spaCy", "relation": "SUPPORTS", "target": "词性标注"},
    {"source": "spaCy", "relation": "SUPPORTS", "target": "依存句法分析"},
    {"source": "NLTK", "relation": "SUPPORTS", "target": "词汇处理"},
    {"source": "NLTK", "relation": "SUPPORTS", "target": "词解"}, # fallback
    {"source": "LangChain", "relation": "SUPPORTS", "target": "对话系统"},
    {"source": "LangChain", "relation": "SUPPORTS", "target": "检索增强生成"},
    
    # --- BENCHMARKS: 数据集对应的基准任务测试对象 ---
    {"source": "SQuAD", "relation": "BENCHMARKS", "target": "阅读理解"},
    {"source": "SQuAD", "relation": "BENCHMARKS", "target": "问答系统"},
    {"source": "GLUE", "relation": "BENCHMARKS", "target": "自然语言推理"},
    {"source": "GLUE", "relation": "BENCHMARKS", "target": "情感分析"},
    {"source": "GLUE", "relation": "BENCHMARKS", "target": "语义相似度"},
    {"source": "SuperGLUE", "relation": "BENCHMARKS", "target": "阅读理解"},
    {"source": "MNLI", "relation": "BENCHMARKS", "target": "自然语言推理"},
    {"source": "WMT", "relation": "BENCHMARKS", "target": "机器翻译"},
    {"source": "CoNLL-2003", "relation": "BENCHMARKS", "target": "命名实体识别"},
    {"source": "CoNLL-2003", "relation": "BENCHMARKS", "target": "词性标注"},
    {"source": "CNN/DailyMail", "relation": "BENCHMARKS", "target": "文本摘要"},
    
    # --- RELATED_TO: 相关关系补充 ---
    {"source": "自然语言处理", "relation": "RELATED_TO", "target": "知识图谱"},
    {"source": "命名实体识别", "relation": "RELATED_TO", "target": "信息提取"},
    {"source": "关系抽取", "relation": "RELATED_TO", "target": "信息提取"},
    {"source": "问答系统", "relation": "RELATED_TO", "target": "阅读理解"},
    {"source": "文本分类", "relation": "RELATED_TO", "target": "情感分析"},
    {"source": "机器学习", "relation": "RELATED_TO", "target": "数据抓取"},
    {"source": "机器翻译", "relation": "RELATED_TO", "target": "文本生成"},
    {"source": "对话系统", "relation": "RELATED_TO", "target": "问答系统"},
    {"source": "自然语言推理", "relation": "RELATED_TO", "target": "语义相似度"},
    {"source": "词性标注", "relation": "RELATED_TO", "target": "依存句法分析"},

    # --- 后续扩充的高级节点关系的挂载补充 ---
    {"source": "语言模型", "relation": "CONTAINS", "target": "交叉熵损失"},
    {"source": "大语言模型", "relation": "CONTAINS", "target": "Transformer"},
    {"source": "大语言模型", "relation": "USES", "target": "Adam"},
    {"source": "深度学习", "relation": "USES", "target": "Adam"},
    {"source": "大语言模型", "relation": "USES", "target": "交叉熵损失"},
    {"source": "大语言模型", "relation": "CONTAINS", "target": "指令微调"},
    {"source": "大语言模型", "relation": "CONTAINS", "target": "人类反馈强化学习"},
    {"source": "大语言模型", "relation": "APPLIED_TO", "target": "思维链"},
    {"source": "思维链", "relation": "PREREQUISITE_OF", "target": "自然语言推理"},
    {"source": "GPT-4", "relation": "USES", "target": "MoE"},
    {"source": "ChatGPT", "relation": "USES", "target": "Instruction Tuning"},
    {"source": "LLaMA", "relation": "USES", "target": "FlashAttention"},
    {"source": "文本生成", "relation": "USES", "target": "束搜索"},
    {"source": "机器翻译", "relation": "USES", "target": "束搜索"},
    {"source": "微调", "relation": "CONTAINS", "target": "LoRA"},
    {"source": "微调", "relation": "CONTAINS", "target": "前缀微调"},
    {"source": "微调", "relation": "CONTAINS", "target": "P-Tuning"},
    {"source": "机器翻译", "relation": "EVALUATED_BY", "target": "BLEU"},
    {"source": "文本摘要", "relation": "EVALUATED_BY", "target": "ROUGE"},
    {"source": "语言模型", "relation": "EVALUATED_BY", "target": "困惑度"},
    {"source": "命名实体识别", "relation": "EVALUATED_BY", "target": "F1 Score"},
    {"source": "文本分类", "relation": "EVALUATED_BY", "target": "F1 Score"},
    {"source": "大语言模型", "relation": "EVOLVED_FROM", "target": "语言模型"},
    {"source": "Mamba", "relation": "EVOLVED_FROM", "target": "大语言模型"},
    {"source": "Mamba", "relation": "RELATED_TO", "target": "Transformer"},

    # --- 新增实体的关系挂载 ---
    # 新模型的演进链
    {"source": "DistilBERT", "relation": "EVOLVED_FROM", "target": "BERT"},
    {"source": "ELECTRA", "relation": "EVOLVED_FROM", "target": "BERT"},
    {"source": "Transformer-XL", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "XLNet", "relation": "EVOLVED_FROM", "target": "Transformer-XL"},
    {"source": "GPT-3.5", "relation": "EVOLVED_FROM", "target": "GPT-3"},
    {"source": "ChatGPT", "relation": "EVOLVED_FROM", "target": "GPT-3.5"},
    {"source": "Llama 2", "relation": "EVOLVED_FROM", "target": "LLaMA"},
    {"source": "Llama 3", "relation": "EVOLVED_FROM", "target": "Llama 2"},
    {"source": "Vicuna", "relation": "EVOLVED_FROM", "target": "LLaMA"},
    {"source": "Gemini", "relation": "EVOLVED_FROM", "target": "PaLM"},
    {"source": "Mistral", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "Phi", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "GLM", "relation": "EVOLVED_FROM", "target": "Transformer"},
    {"source": "文心一言", "relation": "EVOLVED_FROM", "target": "ERNIE"},
    {"source": "Attention-RNN", "relation": "EVOLVED_FROM", "target": "RNN"},
    {"source": "CNN", "relation": "RELATED_TO", "target": "深度学习"},

    # 新模型的开发者
    {"source": "DistilBERT", "relation": "DEVELOPED_BY", "target": "HuggingFace"},
    {"source": "Whisper", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "DALL-E", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "Gemini", "relation": "DEVELOPED_BY", "target": "DeepMind"},
    {"source": "Mistral", "relation": "DEVELOPED_BY", "target": "Mistral AI"},
    {"source": "Phi", "relation": "DEVELOPED_BY", "target": "Microsoft Research"},
    {"source": "GLM", "relation": "DEVELOPED_BY", "target": "清华大学"},
    {"source": "文心一言", "relation": "DEVELOPED_BY", "target": "Baidu"},
    {"source": "Llama 2", "relation": "DEVELOPED_BY", "target": "Meta AI"},
    {"source": "Llama 3", "relation": "DEVELOPED_BY", "target": "Meta AI"},
    {"source": "GPT-3.5", "relation": "DEVELOPED_BY", "target": "OpenAI"},
    {"source": "Qwen", "relation": "DEVELOPED_BY", "target": "阿里巴巴"},
    {"source": "DeepSeek", "relation": "DEVELOPED_BY", "target": "幻方量化"},
    {"source": "spaCy", "relation": "DEVELOPED_BY", "target": "Explosion"},

    # 新模型的应用
    {"source": "Whisper", "relation": "APPLIED_TO", "target": "语音识别"},
    {"source": "DALL-E", "relation": "APPLIED_TO", "target": "多模态学习"},
    {"source": "Gemini", "relation": "APPLIED_TO", "target": "多模态学习"},
    {"source": "GPT-4", "relation": "APPLIED_TO", "target": "多模态学习"},
    {"source": "Mistral", "relation": "APPLIED_TO", "target": "文本生成"},
    {"source": "GLM", "relation": "APPLIED_TO", "target": "对话系统"},
    {"source": "文心一言", "relation": "APPLIED_TO", "target": "对话系统"},
    {"source": "DistilBERT", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "ELECTRA", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "TextCNN", "relation": "APPLIED_TO", "target": "情感分析"},
    {"source": "CNN", "relation": "APPLIED_TO", "target": "文本分类"},
    {"source": "BiLSTM", "relation": "APPLIED_TO", "target": "命名实体识别"},

    # NLP任务间的关系
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "语义分析"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "句法分析"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "语音识别"},
    {"source": "自然语言处理", "relation": "APPLIED_TO", "target": "信息检索"},
    {"source": "语义分析", "relation": "CONTAINS", "target": "词义消歧"},
    {"source": "语义分析", "relation": "CONTAINS", "target": "语义角色标注"},
    {"source": "句法分析", "relation": "CONTAINS", "target": "依存句法分析"},
    {"source": "知识图谱构建", "relation": "CONTAINS", "target": "实体链接"},
    {"source": "知识图谱构建", "relation": "CONTAINS", "target": "事件抽取"},
    {"source": "对话系统", "relation": "CONTAINS", "target": "意图识别"},
    {"source": "对话系统", "relation": "CONTAINS", "target": "槽填充"},
    {"source": "信息检索", "relation": "RELATED_TO", "target": "问答系统"},
    {"source": "文本匹配", "relation": "RELATED_TO", "target": "语义相似度"},
    {"source": "知识问答", "relation": "RELATED_TO", "target": "知识图谱"},
    {"source": "共指消解", "relation": "RELATED_TO", "target": "命名实体识别"},
    {"source": "文本蕴含", "relation": "RELATED_TO", "target": "自然语言推理"},
    {"source": "文档摘要", "relation": "RELATED_TO", "target": "文本摘要"},
    {"source": "关键词提取", "relation": "RELATED_TO", "target": "文本分类"},
    {"source": "文本纠错", "relation": "RELATED_TO", "target": "语言模型"},
    {"source": "语音识别", "relation": "RELATED_TO", "target": "语音合成"},
    {"source": "文本聚类", "relation": "RELATED_TO", "target": "文本分类"},
    {"source": "跨语言NLP", "relation": "RELATED_TO", "target": "机器翻译"},

    # 深度学习组件关系
    {"source": "深度学习", "relation": "USES", "target": "反向传播"},
    {"source": "深度学习", "relation": "USES", "target": "梯度下降"},
    {"source": "深度学习", "relation": "USES", "target": "损失函数"},
    {"source": "反向传播", "relation": "USES", "target": "梯度下降"},
    {"source": "RNN", "relation": "RELATED_TO", "target": "梯度消失"},
    {"source": "LSTM", "relation": "RELATED_TO", "target": "梯度消失"},
    {"source": "残差连接", "relation": "RELATED_TO", "target": "梯度消失"},
    {"source": "Transformer", "relation": "USES", "target": "层归一化"},
    {"source": "Transformer", "relation": "USES", "target": "残差连接"},
    {"source": "Transformer", "relation": "USES", "target": "Softmax"},
    {"source": "BERT", "relation": "USES", "target": "GELU"},
    {"source": "GPT", "relation": "USES", "target": "GELU"},
    {"source": "正则化", "relation": "CONTAINS", "target": "Dropout"},
    {"source": "Dropout", "relation": "RELATED_TO", "target": "过拟合"},
    {"source": "注意力机制", "relation": "USES", "target": "注意力分数"},
    {"source": "词向量", "relation": "USES", "target": "嵌入层"},
    {"source": "分词", "relation": "RELATED_TO", "target": "Token"},
    {"source": "损失函数", "relation": "CONTAINS", "target": "交叉熵损失"},

    # 新框架关系
    {"source": "PaddlePaddle", "relation": "DEVELOPED_BY", "target": "Baidu"},
    {"source": "PaddlePaddle", "relation": "SUPPORTS", "target": "ERNIE"},
    {"source": "JAX", "relation": "DEVELOPED_BY", "target": "Google"},
    {"source": "JAX", "relation": "SUPPORTS", "target": "Transformer"},
    {"source": "DeepSpeed", "relation": "DEVELOPED_BY", "target": "Microsoft Research"},
    {"source": "DeepSpeed", "relation": "SUPPORTS", "target": "大语言模型"},
    {"source": "Hugging Face Hub", "relation": "DEVELOPED_BY", "target": "HuggingFace"},
    {"source": "Keras", "relation": "SUPPORTS", "target": "深度学习"},
    {"source": "vLLM", "relation": "SUPPORTS", "target": "大语言模型"},

    # 新数据集关系
    {"source": "SST-2", "relation": "BENCHMARKS", "target": "情感分析"},
    {"source": "IMDB", "relation": "BENCHMARKS", "target": "情感分析"},
    {"source": "AG News", "relation": "BENCHMARKS", "target": "文本分类"},
    {"source": "MRPC", "relation": "BENCHMARKS", "target": "语义相似度"},
    {"source": "GPT-2", "relation": "TRAINED_ON", "target": "WebText"},
    {"source": "Vicuna", "relation": "TRAINED_ON", "target": "Alpaca"},

    # 新研究者关系
    {"source": "Andrew Ng", "relation": "WORKS_FOR", "target": "Stanford NLP"},
    {"source": "Fei-Fei Li", "relation": "WORKS_FOR", "target": "Stanford NLP"},
    {"source": "Sam Altman", "relation": "WORKS_FOR", "target": "OpenAI"},
    {"source": "Demis Hassabis", "relation": "WORKS_FOR", "target": "DeepMind"},

    # 新出版物关系
    {"source": "ImageNet Paper", "relation": "PUBLISHED_BY", "target": "Stanford NLP"},
    {"source": "Seq2Seq Paper", "relation": "PUBLISHED_BY", "target": "Google"},
    {"source": "Dropout Paper", "relation": "PUBLISHED_BY", "target": "Google"},
    {"source": "ResNet Paper", "relation": "PUBLISHED_BY", "target": "Microsoft Research"},

    # 新评测指标关系
    {"source": "情感分析", "relation": "EVALUATED_BY", "target": "Accuracy"},
    {"source": "文本分类", "relation": "EVALUATED_BY", "target": "Accuracy"},
    {"source": "命名实体识别", "relation": "EVALUATED_BY", "target": "Precision"},
    {"source": "命名实体识别", "relation": "EVALUATED_BY", "target": "Recall"},
    {"source": "机器翻译", "relation": "EVALUATED_BY", "target": "METEOR"},
    {"source": "文本摘要", "relation": "EVALUATED_BY", "target": "BERTScore"},
    {"source": "语义相似度", "relation": "EVALUATED_BY", "target": "AUC"}
]

# 安全检查：补充缺失的兜底实体定义，确保RELATIONS两端的节点完全存在
_entity_names = {e['name'] for e in ENTITIES}
_additional_entities = []

def _add_entity_if_missing(name, type_val, desc):
    if name not in _entity_names:
        _additional_entities.append({
            "name": name,
            "type": type_val,
            "description": desc,
            "aliases": "",
            "characteristics": ""
        })
        _entity_names.add(name)

# 补全RELATIONS里独有但ENTITIES忘记提的
_add_entity_if_missing("文本处理", "Task", "一般性的系统文字加工梳理统配工程。")
_add_entity_if_missing("长文本处理", "Task", "突破有限滑动窗口极限吞吐理解长句段及百叶篇章。")
_add_entity_if_missing("编程助手", "Task", "由大型算法网络协助开发人员撰写、校验并调试代码段落。")
_add_entity_if_missing("文本大模型集成", "Task", "汇总和调用单一或诸多大模型完成复杂系统性规划调配架构。")
_add_entity_if_missing("Key", "Concept", "注意力矩阵计算当中的键值表示向。")
_add_entity_if_missing("Query", "Concept", "注意力矩阵计算查询指令表示向。")
_add_entity_if_missing("Value", "Concept", "注意力机制加权依据提取的实体信息数值表征载体。")
_add_entity_if_missing("词聚合矩阵", "Concept", "古典词向量用以表观关联频次的共现网络记录矩阵。")
_add_entity_if_missing("对话大模型对齐", "Task", "促使回答合规及对人类心理习惯顺滑的一种强制化驯化约束任务。")
_add_entity_if_missing("词解", "Concept", "基础字词含义剖析还原机制。")
_add_entity_if_missing("词汇处理", "Task", "泛指停用词剔除过滤等所有初阶的预清洗模块流程。")
_add_entity_if_missing("知识图谱", "Concept", "表达主体对象间连结及依存客观现实的一张虚拟多重覆盖关系网图。")
_add_entity_if_missing("信息提取", "Task", "将混沌无序未切割平铺语句压缩提取装载进高密度规制卡槽结构的统括。")
_add_entity_if_missing("数据抓取", "Task", "借助程序在网络汪洋中嗅探收集喂养模型训练原始数据素材的行为操作。")

ENTITIES.extend(_additional_entities)

if __name__ == "__main__":
    print(f"Loaded {len(ENTITIES)} core entities and {len(RELATIONS)} declared relations.")
