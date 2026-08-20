"""
项目配置文件
"""
import os

# Neo4j数据库配置
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# ========== 大模型配置 ==========

# OpenAI API配置 (推荐，效果最好)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

# Anthropic Claude API配置
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-sonnet-20240229")

# DeepSeek API配置 (国内推荐，性价比高)
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 硅基流动 SiliconFlow API配置 (国内，多模型)
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")
SILICONFLOW_MODEL = os.getenv("SILICONFLOW_MODEL", "Pro/Qwen/Qwen2.5-7B-Instruct")

# 智谱GLM API配置 (国内可用)
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
ZHIPU_MODEL = os.getenv("ZHIPU_MODEL", "glm-4")

# Ollama本地模型配置 (免费，隐私安全)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2:7b")  # 推荐使用qwen2

# LLM提供者: auto, openai, anthropic, deepseek, siliconflow, zhipu, ollama
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")

# ========== 数据目录 ==========
DATA_DIR = os.path.dirname(__file__)

# ========== 全面细化的图谱实体结构规范 ==========
# 实体类型定义 (细化增补到了15类核心节点)
ENTITY_TYPES = {
    "Concept": "核心理论与概念",
    "Model": "模型/算法架构", 
    "Task": "下游任务/应用场景",
    "Publication": "学术论文/著作",
    "Researcher": "著名学者/先驱",
    "Organization": "高校/研究院所/科技公司",
    "Milestone": "发展里程碑/时代",
    "Dataset": "语料库/评测基准集",
    "Framework": "开发框架/工具包",
    "Event": "界内重大事件",
    "Metric": "评估指标",
    "Architecture": "底层网络组件/网络层",
    "Hardware": "算力设备/芯片",
    "Application": "落地级商用产品",
    "Algorithm": "经典基础算法"
}

# 关系类型定义 (细化增补到了近20种逻辑链路)
RELATION_TYPES = {
    "invented_by": "由...发明/设计",
    "works_for": "就职于/任职于",
    "published_by": "发布于/提出方",
    "evolved_from": "演进自/基于/改进自",
    "is_subclass_of": "属于...类型/分支",
    "applied_to": "被应用于解决",
    "contains": "在其内部包含体系",
    "prerequisite_of": "是...的前置依托知识",
    "related_to": "一般性相关关联",
    "published_in": "发表在...会议/期刊",
    "uses": "在实现中使用了",
    "trained_on": "在该语料上进行训练",
    "evaluated_by": "通过该指标测评",
    "competed_with": "与...属于竞品/对标",
    "integrated_into": "被集成打包至",
    "led_by": "由...项目领衔",
    "inspired_by": "受到了...技术的启发/灵感"
}

# ========== 图谱可视化配置 ==========
# 节点类型颜色映射（用于ECharts前端可视化，色彩经过搭配）
ENTITY_COLORS = {
    "Concept":      "#5470c6",  # 核心概念 - 宝蓝
    "Model":        "#91cc75",  # 模型 - 清绿
    "Task":         "#fac858",  # 任务 - 暖黄
    "Publication":  "#ee6666",  # 论文 - 珊瑚红
    "Researcher":   "#73c0de",  # 学者 - 天蓝
    "Organization": "#3ba272",  # 机构 - 深绿
    "Milestone":    "#fc8452",  # 里程碑 - 橘色
    "Dataset":      "#9a60b4",  # 数据集 - 紫色
    "Framework":    "#ea7ccc",  # 框架 - 粉红
    "Event":        "#e91e63",  # 事件 - 玫红
    "Metric":       "#ffc107",  # 指标 - 金黄
    "Architecture": "#00bcd4",  # 底层架构 - 青蓝
    "Hardware":     "#795548",  # 硬件 - 棕色
    "Application":  "#607d8b",  # 应用 - 石板灰
    "Algorithm":    "#4caf50",  # 算法 - 翠绿
}

# 图谱可视化交互默认参数
GRAPH_VIZ_CONFIG = {
    "default_node_limit": 250,      # 全局默认节点上限
    "default_subgraph_depth": 1,    # 默认子图跳数
    "default_subgraph_limit": 60,   # 默认子图节点上限
    "max_depth": 3,                 # 允许的最大跳数
    "min_symbol_size": 22,          # 节点最小尺寸
    "max_symbol_size": 60,          # 节点最大尺寸
}

# ========== NLP领域核心实体词典（扩容版，极度详尽） ==========
NLP_ENTITY_DICT = {
    # 核心理论与概念
    "concepts": [
        "自然语言处理", "NLP", "词法分析", "句法分析", "语义分析", "语用分析", "语篇分析",
        "词向量", "词嵌入", "Word Embedding", "分布式特征表示", "语言模型", "特征空间",
        "注意力机制", "Attention", "自注意力", "Self-Attention", "多头注意力", "Multi-Head Attention",
        "编码器", "解码器", "Encoder", "Decoder", "序列到序列", "Seq2Seq", "上下文向量", "Context Vector",
        "迁移学习", "预训练", "微调", "Fine-tuning", "Prompt", "提示学习", "Few-shot Learning", "Zero-shot Learning", "In-Context Learning",
        "知识图谱", "实体链接", "知识表示", "知识推理", "知识融合", "图嵌入", "信息检索",
        "词性标注", "POS Tagging", "依存句法", "成分句法", "句干提取", "词干提取", "Stemming", "Lemmatization",
        "Tokenization", "分词", "子词", "BPE", "WordPiece", "SentencePiece", "Byte-level BPE",
        "强化学习", "RLHF", "人类反馈强化学习", "PPO", "DPO", "对齐税", "Reward Modeling",
        "机器遗忘", "模型压缩", "知识蒸馏", "量化", "剪枝", "矩阵分解"
    ],
    # 日常与前沿模型/框架
    "models": [
        "Transformer", "BERT", "GPT", "GPT-2", "GPT-3", "GPT-3.5", "GPT-4", "GPT-4o", "ChatGPT",
        "RNN", "LSTM", "GRU", "BiLSTM", "CNN", "TextCNN", "DCNN", "FastText",
        "Word2Vec", "GloVe", "ELMo", "XLNet", "RoBERTa", "ALBERT", "SpanBERT",
        "T5", "BART", "mT5", "LLaMA", "LLaMA-2", "LLaMA-3", "PaLM", "PaLM 2", "Claude", "Claude 2", "Claude 3", 'Claude 3.5 Sonnet', "Gemini",
        "HMM", "隐马尔可夫模型", "CRF", "条件随机场", "SVM", "支持向量机", "朴素贝叶斯", "决策树",
        "ERNIE", "MacBERT", "DeBERTa", "Electra", "SimCSE", "CoSENT", "ChatGLM", "Qwen", "千问", "Baichuan", "百川大模型", "DeepSeek", "文心一言", "星火大模型", "Mistral", "Mixtral 8x7B"
    ],
    # 下游任务
    "tasks": [
        "命名实体识别", "NER", "关系抽取", "事件抽取", "实体消歧",
        "机器翻译", "神经机器翻译", "NMT", "文本摘要", "抽取式摘要", "生成式摘要", 
        "问答系统", "KBQA", "多轮对话系统", "阅读理解", "机器阅读理解", "MRC",
        "文本分类", "情感分析", "细粒度情感分析", "意图分类", "槽位填充", "文本匹配",
        "长文本生成", "因果语言建模", "掩码语言建模", "MLM", "NSP", "Next Sentence Prediction",
        "句子相似度", "文本蕴含", "自然语言推理", "NLI", "指代消解", "共指消解", "语义解析"
    ],
    # 评测基准与数据集
    "datasets": [
        "SQuAD", "GLUE", "SuperGLUE", "MNLI", "SST-2", "CoLA", "MRPC", "QNLI", "RTE", "WNLI",
        "WMT", "IWSLT", "CNN/DailyMail", "XSum", "RACE", "CoQA", "QuAC", "HotpotQA", "TriviaQA",
        "OntoNotes", "CoNLL-2003", "ACE 2005", "TAC-KBP", "MSRA NER", "人民日报语料库",
        "CLUE", "ChineseGLUE", "CLUENER", "LCQMC", "AFQMC", "CSL", "CMNLI", "C-Eval", "MMLU", "GSM8K",
        "WikiText", "PTB", "C4", "The Pile", "RedPajama", "BooksCorpus", "CommonCrawl"
    ],
    # 研究机构与企业
    "organizations": [
        "Google", "Google Brain", "Google DeepMind", "DeepMind", "Alphabet",
        "OpenAI", "Microsoft", "Microsoft Research Asia", "MSRA", "Meta AI", "FAIR",
        "百度", "阿里巴巴", "达摩院", "腾讯", "华为", "诺亚方舟实验室", "字节跳动", "智源人工智能研究院", "BAAI",
        "斯坦福大学", "Stanford NLP Group", "CMU", "卡内基梅隆大学", "MIT", "麻省理工学院", "Berkeley", "加州大学伯克利分校",
        "清华大学", "清华NLP组", "THUNLP", "北京大学", "中科院自动化所", "哈工大", "哈工大SCIR", "复旦大学", "复旦NLP组",
        "Allen AI", "AI2", "Anthropic", "Cohere", "Stability AI", "HuggingFace", "Mistral AI"
    ],
    # 著名学者
    "researchers": [
        "Yoshua Bengio", "Geoffrey Hinton", "Yann LeCun", 
        "Ashish Vaswani", "Ilya Sutskever", "Dario Amodei", "Sam Altman", "Andrej Karpathy", 
        "Chris Manning", "Dan Jurafsky", "Michael Jordan", "Tomas Mikolov", "Ian Goodfellow",
        "Jacob Devlin", "Alec Radford", "Jeff Dean", "Demis Hassabis",
        "李航", "刘知远", "孙茂松", "邱锡鹏", "车万翔", "刘群", "张钹", "黄民烈"
    ],
    # 开发框架与工具
    "frameworks": [
        "PyTorch", "TensorFlow", "JAX", "Keras", "PaddlePaddle", "飞桨", "MindSpore",
        "HuggingFace Transformers", "spaCy", "NLTK", "StanfordNLP", "Stanza",
        "AllenNLP", "fairseq", "OpenNMT", "Flair", "jieba", "HanLP", "Jiagu", "SnowNLP",
        "LangChain", "LlamaIndex", "vLLM", "DeepSpeed", "Megatron-LM", "TGI", "Ollama", "Gradio", "Streamlit"
    ],
    # 商业级通用AI应用
    "applications": [
        "ChatGPT", "Claude", "Gemini", "Copilot", "GitHub Copilot", "Kimi", "文心一言", "通义千问", 
        "豆包", "腾讯元宝", "元宝", "百川智能助手"
    ],
    # NLP关键评测指标
    "metrics": [
        "BLEU", "ROUGE", "METEOR", "F1 Score", "Precision", "Recall", "Accuracy", 
        "Perplexity", "PPL", "Exact Match", "EM", "Human Eval", "Pass@k"
    ]
}
