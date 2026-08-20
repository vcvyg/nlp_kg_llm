"""
知识图谱构建模块 - 将数据导入Neo4j图数据库
支持手工定义 + CSV导入 + 大模型智能抽取
"""
from neo4j import GraphDatabase
from typing import List, Dict, Optional
import csv
import logging
import os
import re
from config import ENTITY_TYPES, RELATION_TYPES, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
SAFE_GRAPH_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ALLOWED_ENTITY_TYPES = set(ENTITY_TYPES.keys())
ALLOWED_RELATION_TYPES = {name.upper() for name in RELATION_TYPES.keys()} | {
    "BASED_ON",
    "DEVELOPED_BY",
    "IS_PART_OF",
    "RELATED_TO",
}


def normalize_entity_type(value: str) -> str:
    entity_type = (value or "Concept").strip()
    if SAFE_GRAPH_IDENTIFIER.fullmatch(entity_type) and entity_type in ALLOWED_ENTITY_TYPES:
        return entity_type
    logger.warning("Invalid entity type %r, using Concept", value)
    return "Concept"


def normalize_relation_type(value: str) -> Optional[str]:
    relation_type = (value or "RELATED_TO").strip().upper().replace(" ", "_")
    if SAFE_GRAPH_IDENTIFIER.fullmatch(relation_type) and relation_type in ALLOWED_RELATION_TYPES:
        return relation_type
    logger.warning("Ignored invalid relation type: %r", value)
    return None

# 尝试导入LLM服务
try:
    from llm_service import get_llm_service, LLMService
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    logger.info("LLM service not available for KG building")


class KnowledgeGraphBuilder:
    """知识图谱构建器 - 支持多种数据源和大模型增强"""
    
    def __init__(self, uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD, use_llm=True):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        logger.info(f"Connected to Neo4j at {uri}")
        
        # 初始化LLM服务
        self.use_llm = use_llm and LLM_AVAILABLE
        self.llm_service: Optional[LLMService] = None
        if self.use_llm:
            try:
                self.llm_service = get_llm_service()
                if self.llm_service.is_available():
                    logger.info("LLM service enabled for intelligent KG building")
                else:
                    self.use_llm = False
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {e}")
                self.use_llm = False
    
    def close(self):
        """关闭连接"""
        self.driver.close()
    
    def clear_database(self):
        """清空数据库"""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
            logger.info("Database cleared")
    
    def create_constraints(self):
        """创建约束和索引"""
        with self.driver.session() as session:
            # 为不同类型实体创建唯一约束
            entity_types = sorted(ALLOWED_ENTITY_TYPES)
            
            for entity_type in entity_types:
                try:
                    session.run(f"""
                        CREATE CONSTRAINT IF NOT EXISTS FOR (n:{entity_type})
                        REQUIRE n.name IS UNIQUE
                    """)
                    logger.info(f"Created constraint for {entity_type}")
                except Exception as e:
                    logger.debug(f"Constraint for {entity_type} already exists or error: {e}")
    
    def load_entities_from_csv(self, csv_file: str):
        """从CSV加载实体"""
        entities = []
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                entities.append(row)
        
        logger.info(f"Loading {len(entities)} entities from {csv_file}...")
        
        with self.driver.session() as session:
            count = 0
            for entity in entities:
                name = entity.get('name', entity.get('id', ''))
                entity_type = normalize_entity_type(entity.get('type', 'Concept'))
                description = entity.get('description', '')
                formula = entity.get('formula', '')
                aliases = entity.get('aliases', '')
                characteristics = entity.get('characteristics', '')
                
                if name:
                    session.run(f"""
                        MERGE (n:{entity_type} {{name: $name}})
                        ON CREATE SET 
                            n.description = $description,
                            n.formula = $formula,
                            n.aliases = $aliases,
                            n.characteristics = $characteristics
                        ON MATCH SET 
                            n.description = CASE
                                WHEN n.source = 'manual' THEN n.description
                                WHEN $description <> '' AND (n.description IS NULL OR n.description = '' OR size($description) > size(n.description))
                                THEN $description ELSE n.description END,
                            n.formula = CASE WHEN $formula <> '' THEN $formula ELSE n.formula END,
                            n.aliases = CASE WHEN $aliases <> '' THEN $aliases ELSE n.aliases END,
                            n.characteristics = CASE WHEN $characteristics <> '' THEN $characteristics ELSE n.characteristics END
                    """, name=name, description=description, formula=formula, 
                         aliases=aliases, characteristics=characteristics)
                    count += 1
            
            logger.info(f"Loaded {count} entities")
    
    def load_relations_from_csv(self, csv_file: str):
        """从CSV加载关系"""
        relations = []
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                relations.append(row)
        
        logger.info(f"Loading {len(relations)} relations from {csv_file}...")
        
        with self.driver.session() as session:
            count = 0
            for rel in relations:
                source = rel.get('source', '')
                target = rel.get('target', '')
                relation_type = normalize_relation_type(rel.get('relation', 'RELATED_TO'))
                
                if source and target and relation_type:
                    # 动态创建关系
                    session.run(f"""
                        MATCH (a {{name: $source}})
                        MATCH (b {{name: $target}})
                        MERGE (a)-[r:{relation_type}]->(b)
                    """, source=source, target=target)
                    count += 1
            
            logger.info(f"Created {count} relationships")
    
    def create_manual_entities(self):
        """创建手工定义的核心实体 - 扩展版"""
        logger.info("Creating manual core entities...")
        
        core_entities = [
            # ===== 核心模型 =====
            {'name': 'Transformer', 'type': 'Model', 'description': '2017年Google提出的革命性注意力机制架构，完全基于自注意力机制，摒弃了RNN和CNN'},
            {'name': 'BERT', 'type': 'Model', 'description': '2018年Google提出的双向编码器预训练模型，基于Transformer的Encoder'},
            {'name': 'GPT', 'type': 'Model', 'description': '2018年OpenAI提出的生成式预训练模型，基于Transformer的Decoder'},
            {'name': 'GPT-2', 'type': 'Model', 'description': '2019年OpenAI发布的大规模语言模型，15亿参数'},
            {'name': 'GPT-3', 'type': 'Model', 'description': '2020年OpenAI发布的超大规模语言模型，1750亿参数'},
            {'name': 'GPT-4', 'type': 'Model', 'description': '2023年OpenAI发布的多模态大语言模型'},
            {'name': 'ChatGPT', 'type': 'Model', 'description': '基于GPT-3.5/4的对话式AI助手，使用RLHF训练'},
            {'name': 'LSTM', 'type': 'Model', 'description': '1997年提出的长短期记忆网络，解决了RNN的长期依赖问题'},
            {'name': 'RNN', 'type': 'Model', 'description': '循环神经网络，处理序列数据的基础模型'},
            {'name': 'GRU', 'type': 'Model', 'description': '门控循环单元，LSTM的简化版本'},
            {'name': 'BiLSTM', 'type': 'Model', 'description': '双向LSTM，同时考虑前向和后向上下文'},
            {'name': 'Word2Vec', 'type': 'Model', 'description': '2013年Google提出的词向量模型，包括CBOW和Skip-gram'},
            {'name': 'GloVe', 'type': 'Model', 'description': '2014年Stanford提出的全局词向量表示'},
            {'name': 'ELMo', 'type': 'Model', 'description': '2018年提出的基于双向LSTM的动态词向量模型'},
            {'name': 'XLNet', 'type': 'Model', 'description': '2019年Google提出的排列语言模型，结合BERT和GPT优点'},
            {'name': 'RoBERTa', 'type': 'Model', 'description': 'Facebook对BERT的优化版本，训练更充分'},
            {'name': 'ALBERT', 'type': 'Model', 'description': '轻量级BERT，使用参数共享'},
            {'name': 'T5', 'type': 'Model', 'description': 'Google提出的文本到文本迁移Transformer'},
            {'name': 'BART', 'type': 'Model', 'description': 'Facebook提出的去噪自编码器预训练模型'},
            {'name': 'LLaMA', 'type': 'Model', 'description': 'Meta开源的大语言模型系列'},
            {'name': 'Claude', 'type': 'Model', 'description': 'Anthropic开发的AI助手'},
            {'name': 'PaLM', 'type': 'Model', 'description': 'Google的Pathways语言模型'},
            {'name': 'ERNIE', 'type': 'Model', 'description': '百度提出的知识增强预训练模型'},
            {'name': 'DeBERTa', 'type': 'Model', 'description': '微软的解耦注意力BERT'},
            
            # ===== 核心概念 =====
            {'name': 'Attention Mechanism', 'type': 'Concept', 'description': '注意力机制，让模型关注输入的不同部分'},
            {'name': 'Self-Attention', 'type': 'Concept', 'description': '自注意力机制，计算序列内部的注意力权重'},
            {'name': 'Multi-Head Attention', 'type': 'Concept', 'description': '多头注意力，并行计算多组注意力'},
            {'name': 'Word Embedding', 'type': 'Concept', 'description': '词向量/词嵌入，将词映射到稠密向量空间'},
            {'name': 'Language Model', 'type': 'Concept', 'description': '语言模型，学习语言的概率分布'},
            {'name': 'Transfer Learning', 'type': 'Concept', 'description': '迁移学习，将预训练知识迁移到下游任务'},
            {'name': 'Pre-training', 'type': 'Concept', 'description': '预训练，在大规模语料上学习通用表示'},
            {'name': 'Fine-tuning', 'type': 'Concept', 'description': '微调，在下游任务上调整预训练模型'},
            {'name': 'Prompt', 'type': 'Concept', 'description': '提示，通过设计输入格式引导模型'},
            {'name': 'In-Context Learning', 'type': 'Concept', 'description': '上下文学习，通过示例学习任务'},
            {'name': 'Tokenization', 'type': 'Concept', 'description': '分词/标记化，将文本切分为token'},
            {'name': 'BPE', 'type': 'Concept', 'description': '字节对编码，子词切分算法'},
            {'name': 'WordPiece', 'type': 'Concept', 'description': 'Google的子词切分算法'},
            {'name': 'Encoder-Decoder', 'type': 'Concept', 'description': '编码器-解码器架构'},
            {'name': 'RLHF', 'type': 'Concept', 'description': '基于人类反馈的强化学习'},
            {'name': 'Knowledge Distillation', 'type': 'Concept', 'description': '知识蒸馏，模型压缩技术'},
            
            # ===== 下游任务 =====
            {'name': 'Named Entity Recognition', 'type': 'Task', 'description': '命名实体识别(NER)，识别文本中的实体'},
            {'name': 'Machine Translation', 'type': 'Task', 'description': '机器翻译，自动翻译不同语言'},
            {'name': 'Question Answering', 'type': 'Task', 'description': '问答系统，根据问题从文本中找答案'},
            {'name': 'Text Classification', 'type': 'Task', 'description': '文本分类，将文本分到预定义类别'},
            {'name': 'Sentiment Analysis', 'type': 'Task', 'description': '情感分析，判断文本的情感倾向'},
            {'name': 'Text Generation', 'type': 'Task', 'description': '文本生成，自动生成自然语言文本'},
            {'name': 'Text Summarization', 'type': 'Task', 'description': '文本摘要，生成文本的简短摘要'},
            {'name': 'Relation Extraction', 'type': 'Task', 'description': '关系抽取，提取实体间的关系'},
            {'name': 'Semantic Similarity', 'type': 'Task', 'description': '语义相似度，计算文本间的语义相似程度'},
            {'name': 'Reading Comprehension', 'type': 'Task', 'description': '阅读理解，理解文章并回答问题'},
            {'name': 'Dialogue System', 'type': 'Task', 'description': '对话系统，与用户进行自然对话'},
            {'name': 'POS Tagging', 'type': 'Task', 'description': '词性标注，标注词的语法类别'},
            {'name': 'Dependency Parsing', 'type': 'Task', 'description': '依存句法分析，分析词间语法关系'},
            
            # ===== 机构 =====
            {'name': 'Google', 'type': 'Organization', 'description': '谷歌公司，Transformer和BERT的发明者'},
            {'name': 'Google Brain', 'type': 'Organization', 'description': '谷歌大脑，深度学习研究团队'},
            {'name': 'Google DeepMind', 'type': 'Organization', 'description': '谷歌DeepMind，AlphaGo的创造者'},
            {'name': 'OpenAI', 'type': 'Organization', 'description': 'OpenAI研究机构，GPT系列的发明者'},
            {'name': 'Meta AI', 'type': 'Organization', 'description': 'Meta人工智能研究院'},
            {'name': 'Microsoft Research', 'type': 'Organization', 'description': '微软研究院'},
            {'name': 'Anthropic', 'type': 'Organization', 'description': 'Claude的开发公司'},
            {'name': 'Stanford NLP', 'type': 'Organization', 'description': '斯坦福NLP研究组'},
            {'name': 'Allen AI', 'type': 'Organization', 'description': '艾伦人工智能研究所'},
            {'name': 'HuggingFace', 'type': 'Organization', 'description': 'Transformers库的开发公司'},
            {'name': 'Baidu', 'type': 'Organization', 'description': '百度，ERNIE的发明者'},
            
            # ===== 数据集 =====
            {'name': 'SQuAD', 'type': 'Dataset', 'description': '斯坦福问答数据集，阅读理解基准'},
            {'name': 'GLUE', 'type': 'Dataset', 'description': '通用语言理解评估基准'},
            {'name': 'SuperGLUE', 'type': 'Dataset', 'description': 'GLUE的升级版，更难的NLU基准'},
            {'name': 'MNLI', 'type': 'Dataset', 'description': '多体裁自然语言推理数据集'},
            {'name': 'CoNLL', 'type': 'Dataset', 'description': 'NER和句法分析数据集'},
            {'name': 'WMT', 'type': 'Dataset', 'description': '机器翻译共享任务数据集'},
            {'name': 'ImageNet', 'type': 'Dataset', 'description': '大规模图像分类数据集'},
            {'name': 'COCO', 'type': 'Dataset', 'description': '图像理解数据集'},
            {'name': 'WikiText', 'type': 'Dataset', 'description': '维基百科语言模型数据集'},
            {'name': 'The Pile', 'type': 'Dataset', 'description': '大规模多样化文本数据集'},
            
            # ===== 框架 =====
            {'name': 'PyTorch', 'type': 'Framework', 'description': 'Facebook开发的深度学习框架'},
            {'name': 'TensorFlow', 'type': 'Framework', 'description': 'Google开发的深度学习框架'},
            {'name': 'Transformers', 'type': 'Framework', 'description': 'HuggingFace的预训练模型库'},
            {'name': 'spaCy', 'type': 'Framework', 'description': '工业级NLP处理库'},
            {'name': 'NLTK', 'type': 'Framework', 'description': '自然语言处理工具包'},
            {'name': 'LangChain', 'type': 'Framework', 'description': 'LLM应用开发框架'},
            
            # ===== 研究者 =====
            {'name': 'Ashish Vaswani', 'type': 'Researcher', 'description': 'Transformer论文第一作者'},
            {'name': 'Jacob Devlin', 'type': 'Researcher', 'description': 'BERT论文第一作者'},
            {'name': 'Alec Radford', 'type': 'Researcher', 'description': 'GPT系列主要作者'},
            {'name': 'Ilya Sutskever', 'type': 'Researcher', 'description': 'OpenAI首席科学家'},
            {'name': 'Geoffrey Hinton', 'type': 'Researcher', 'description': '深度学习先驱，图灵奖得主'},
            {'name': 'Yann LeCun', 'type': 'Researcher', 'description': 'CNN之父，图灵奖得主'},
            {'name': 'Yoshua Bengio', 'type': 'Researcher', 'description': '深度学习先驱，图灵奖得主'},
            {'name': 'Chris Manning', 'type': 'Researcher', 'description': '斯坦福NLP教授'},
            
            # ===== 重要论文/里程碑 =====
            {'name': 'Attention Is All You Need', 'type': 'Publication', 'description': '2017年Transformer原论文'},
            {'name': 'BERT Paper', 'type': 'Publication', 'description': '2018年BERT原论文'},
            {'name': 'GPT Paper', 'type': 'Publication', 'description': '2018年GPT原论文'},
            {'name': 'Word2Vec Paper', 'type': 'Publication', 'description': '2013年Word2Vec原论文'},
        ]
        
        with self.driver.session() as session:
            for entity in core_entities:
                entity_type = normalize_entity_type(entity['type'])
                session.run(f"""
                    MERGE (n:{entity_type} {{name: $name}})
                    SET n.description = $description, n.source = 'manual'
                """, name=entity['name'], description=entity['description'])
        
        logger.info(f"Created {len(core_entities)} core entities")
    
    def create_manual_relations(self):
        """创建手工定义的核心关系 - 扩展版"""
        logger.info("Creating manual core relations...")
        
        relations = [
            # ===== 演进关系 (EVOLVED_FROM) =====
            ('BERT', 'EVOLVED_FROM', 'Transformer'),
            ('GPT', 'EVOLVED_FROM', 'Transformer'),
            ('GPT-2', 'EVOLVED_FROM', 'GPT'),
            ('GPT-3', 'EVOLVED_FROM', 'GPT-2'),
            ('GPT-4', 'EVOLVED_FROM', 'GPT-3'),
            ('ChatGPT', 'EVOLVED_FROM', 'GPT-3'),
            ('LSTM', 'EVOLVED_FROM', 'RNN'),
            ('GRU', 'EVOLVED_FROM', 'RNN'),
            ('BiLSTM', 'EVOLVED_FROM', 'LSTM'),
            ('ELMo', 'EVOLVED_FROM', 'BiLSTM'),
            ('XLNet', 'EVOLVED_FROM', 'Transformer'),
            ('XLNet', 'EVOLVED_FROM', 'BERT'),
            ('RoBERTa', 'EVOLVED_FROM', 'BERT'),
            ('ALBERT', 'EVOLVED_FROM', 'BERT'),
            ('DeBERTa', 'EVOLVED_FROM', 'BERT'),
            ('T5', 'EVOLVED_FROM', 'Transformer'),
            ('BART', 'EVOLVED_FROM', 'Transformer'),
            ('LLaMA', 'EVOLVED_FROM', 'Transformer'),
            ('GloVe', 'EVOLVED_FROM', 'Word2Vec'),
            ('Self-Attention', 'EVOLVED_FROM', 'Attention Mechanism'),
            ('Multi-Head Attention', 'EVOLVED_FROM', 'Self-Attention'),
            
            # ===== 包含/使用关系 (CONTAINS/USES) =====
            ('Transformer', 'CONTAINS', 'Self-Attention'),
            ('Transformer', 'CONTAINS', 'Multi-Head Attention'),
            ('Transformer', 'CONTAINS', 'Encoder-Decoder'),
            ('BERT', 'USES', 'Word Embedding'),
            ('BERT', 'USES', 'WordPiece'),
            ('BERT', 'USES', 'Self-Attention'),
            ('GPT', 'USES', 'Language Model'),
            ('GPT', 'USES', 'BPE'),
            ('ChatGPT', 'USES', 'RLHF'),
            ('Word2Vec', 'USES', 'Word Embedding'),
            ('Transfer Learning', 'CONTAINS', 'Pre-training'),
            ('Transfer Learning', 'CONTAINS', 'Fine-tuning'),
            
            # ===== 应用关系 (APPLIED_TO) =====
            ('BERT', 'APPLIED_TO', 'Named Entity Recognition'),
            ('BERT', 'APPLIED_TO', 'Question Answering'),
            ('BERT', 'APPLIED_TO', 'Text Classification'),
            ('BERT', 'APPLIED_TO', 'Sentiment Analysis'),
            ('BERT', 'APPLIED_TO', 'Semantic Similarity'),
            ('GPT', 'APPLIED_TO', 'Text Generation'),
            ('GPT', 'APPLIED_TO', 'Text Classification'),
            ('GPT-3', 'APPLIED_TO', 'In-Context Learning'),
            ('ChatGPT', 'APPLIED_TO', 'Dialogue System'),
            ('Transformer', 'APPLIED_TO', 'Machine Translation'),
            ('LSTM', 'APPLIED_TO', 'Named Entity Recognition'),
            ('LSTM', 'APPLIED_TO', 'POS Tagging'),
            ('BiLSTM', 'APPLIED_TO', 'Named Entity Recognition'),
            ('BiLSTM', 'APPLIED_TO', 'Relation Extraction'),
            ('T5', 'APPLIED_TO', 'Text Summarization'),
            ('T5', 'APPLIED_TO', 'Machine Translation'),
            ('BART', 'APPLIED_TO', 'Text Summarization'),
            ('Word2Vec', 'APPLIED_TO', 'Word Embedding'),
            
            # ===== 开发关系 (DEVELOPED_BY) =====
            ('BERT', 'DEVELOPED_BY', 'Google'),
            ('GPT', 'DEVELOPED_BY', 'OpenAI'),
            ('GPT-2', 'DEVELOPED_BY', 'OpenAI'),
            ('GPT-3', 'DEVELOPED_BY', 'OpenAI'),
            ('GPT-4', 'DEVELOPED_BY', 'OpenAI'),
            ('ChatGPT', 'DEVELOPED_BY', 'OpenAI'),
            ('Transformer', 'DEVELOPED_BY', 'Google'),
            ('Word2Vec', 'DEVELOPED_BY', 'Google'),
            ('GloVe', 'DEVELOPED_BY', 'Stanford NLP'),
            ('XLNet', 'DEVELOPED_BY', 'Google'),
            ('RoBERTa', 'DEVELOPED_BY', 'Meta AI'),
            ('ALBERT', 'DEVELOPED_BY', 'Google'),
            ('T5', 'DEVELOPED_BY', 'Google'),
            ('BART', 'DEVELOPED_BY', 'Meta AI'),
            ('LLaMA', 'DEVELOPED_BY', 'Meta AI'),
            ('Claude', 'DEVELOPED_BY', 'Anthropic'),
            ('PaLM', 'DEVELOPED_BY', 'Google'),
            ('ERNIE', 'DEVELOPED_BY', 'Baidu'),
            ('DeBERTa', 'DEVELOPED_BY', 'Microsoft Research'),
            ('ELMo', 'DEVELOPED_BY', 'Allen AI'),
            ('PyTorch', 'DEVELOPED_BY', 'Meta AI'),
            ('TensorFlow', 'DEVELOPED_BY', 'Google'),
            ('Transformers', 'DEVELOPED_BY', 'HuggingFace'),
            ('spaCy', 'DEVELOPED_BY', 'Explosion'),
            
            # ===== 训练关系 (TRAINED_ON) =====
            ('BERT', 'TRAINED_ON', 'GLUE'),
            ('BERT', 'TRAINED_ON', 'SQuAD'),
            ('GPT', 'TRAINED_ON', 'WikiText'),
            ('GPT-3', 'TRAINED_ON', 'The Pile'),
            ('RoBERTa', 'TRAINED_ON', 'GLUE'),
            ('T5', 'TRAINED_ON', 'GLUE'),
            ('T5', 'TRAINED_ON', 'SuperGLUE'),
            
            # ===== 发表关系 (PUBLISHED_BY) =====
            ('Attention Is All You Need', 'PUBLISHED_BY', 'Google'),
            ('BERT Paper', 'PUBLISHED_BY', 'Google'),
            ('GPT Paper', 'PUBLISHED_BY', 'OpenAI'),
            ('Word2Vec Paper', 'PUBLISHED_BY', 'Google'),
            
            # ===== 任职关系 (WORKS_FOR) =====
            ('Ashish Vaswani', 'WORKS_FOR', 'Google'),
            ('Jacob Devlin', 'WORKS_FOR', 'Google'),
            ('Alec Radford', 'WORKS_FOR', 'OpenAI'),
            ('Ilya Sutskever', 'WORKS_FOR', 'OpenAI'),
            ('Yann LeCun', 'WORKS_FOR', 'Meta AI'),
            ('Chris Manning', 'WORKS_FOR', 'Stanford NLP'),
            
            # ===== 发明关系 (INVENTED_BY) =====
            ('Transformer', 'INVENTED_BY', 'Ashish Vaswani'),
            ('BERT', 'INVENTED_BY', 'Jacob Devlin'),
            ('GPT', 'INVENTED_BY', 'Alec Radford'),
            
            # ===== 前置知识关系 (PREREQUISITE_OF) =====
            ('Word Embedding', 'PREREQUISITE_OF', 'Language Model'),
            ('Language Model', 'PREREQUISITE_OF', 'Pre-training'),
            ('Pre-training', 'PREREQUISITE_OF', 'Fine-tuning'),
            ('Attention Mechanism', 'PREREQUISITE_OF', 'Transformer'),
            ('RNN', 'PREREQUISITE_OF', 'LSTM'),
            ('Tokenization', 'PREREQUISITE_OF', 'Word Embedding'),
            
            # ===== 相关关系 (RELATED_TO) =====
            ('Named Entity Recognition', 'RELATED_TO', 'Relation Extraction'),
            ('Question Answering', 'RELATED_TO', 'Reading Comprehension'),
            ('Text Classification', 'RELATED_TO', 'Sentiment Analysis'),
            ('Machine Translation', 'RELATED_TO', 'Text Generation'),
        ]
        
        with self.driver.session() as session:
            for source, rel_type, target in relations:
                rel_type = normalize_relation_type(rel_type)
                if not rel_type:
                    continue
                session.run(f"""
                    MATCH (a {{name: $source}})
                    MATCH (b {{name: $target}})
                    MERGE (a)-[r:{rel_type}]->(b)
                """, source=source, target=target)
        
        logger.info(f"Created {len(relations)} core relationships")
    
    def get_statistics(self) -> Dict:
        """获取图谱统计信息"""
        with self.driver.session() as session:
            # 节点数量
            node_count = session.run("MATCH (n) RETURN count(n) as count").single()['count']
            
            # 关系数量
            rel_count = session.run("MATCH ()-[r]->() RETURN count(r) as count").single()['count']
            
            # 各类型节点数量
            type_counts = {}
            result = session.run("""
                MATCH (n)
                RETURN labels(n)[0] as type, count(n) as count
                ORDER BY count DESC
            """)
            for record in result:
                type_counts[record['type']] = record['count']
            
            # 各类型关系数量
            rel_type_counts = {}
            result = session.run("""
                MATCH ()-[r]->()
                RETURN type(r) as rel_type, count(r) as count
                ORDER BY count DESC
            """)
            for record in result:
                rel_type_counts[record['rel_type']] = record['count']
        
        return {
            'nodes': node_count,
            'relationships': rel_count,
            'node_types': type_counts,
            'relationship_types': rel_type_counts
        }
    
    def print_statistics(self):
        """打印统计信息"""
        stats = self.get_statistics()
        
        print("\n" + "="*60)
        print("知识图谱统计信息")
        print("="*60)
        print(f"节点总数: {stats['nodes']}")
        print(f"关系总数: {stats['relationships']}")
        
        print("\n节点类型分布:")
        for node_type, count in stats['node_types'].items():
            print(f"  {node_type}: {count}")
        
        print("\n关系类型分布:")
        for rel_type, count in stats['relationship_types'].items():
            print(f"  {rel_type}: {count}")
        print("="*60 + "\n")
    
    def extract_from_text_llm(self, text: str) -> Dict:
        """使用大模型从文本中提取实体和关系"""
        if not self.use_llm or not self.llm_service:
            logger.warning("LLM not available for extraction")
            return {'entities': [], 'relations': []}
        
        try:
            result = self.llm_service.extract_entities_and_relations(text)
            logger.info(f"LLM extracted {len(result.get('entities', []))} entities, "
                       f"{len(result.get('relations', []))} relations")
            return result
        except Exception as e:
            logger.error(f"LLM extraction error: {e}")
            return {'entities': [], 'relations': []}
    
    def load_from_llm_extraction(self, text: str) -> int:
        """从文本中使用LLM提取知识并加载到图谱"""
        result = self.extract_from_text_llm(text)
        
        entities = result.get('entities', [])
        relations = result.get('relations', [])
        
        count = 0
        with self.driver.session() as session:
            # 创建实体
            for entity in entities:
                name = entity.get('name', '')
                entity_type = normalize_entity_type(entity.get('type', 'Concept'))
                description = entity.get('description', '')
                
                if name:
                    session.run(f"""
                        MERGE (n:{entity_type} {{name: $name}})
                        SET n.description = $description,
                            n.source = 'llm_extracted'
                    """, name=name, description=description)
                    count += 1
            
            # 创建关系
            for rel in relations:
                source = rel.get('source', '')
                target = rel.get('target', '')
                rel_type = normalize_relation_type(rel.get('relation', 'RELATED_TO'))
                
                if source and target and rel_type:
                    session.run(f"""
                        MATCH (a {{name: $source}})
                        MATCH (b {{name: $target}})
                        MERGE (a)-[r:{rel_type}]->(b)
                    """, source=source, target=target)
                    count += 1
        
        logger.info(f"Loaded {count} items from LLM extraction")
        return count
    
    def load_from_corpus_llm(self, corpus_dir: str) -> int:
        """使用LLM从语料库目录中提取知识"""
        if not os.path.exists(corpus_dir):
            logger.warning(f"Corpus directory not found: {corpus_dir}")
            return 0
        
        total_count = 0
        for filename in os.listdir(corpus_dir):
            filepath = os.path.join(corpus_dir, filename)
            if os.path.isfile(filepath) and filename.endswith(('.txt', '.md', '.pdf')):
                logger.info(f"Processing {filename}...")
                try:
                    if filename.endswith('.pdf'):
                        import PyPDF2
                        text = ""
                        with open(filepath, 'rb') as f:
                            pdf = PyPDF2.PdfReader(f)
                            for page in pdf.pages:
                                page_text = page.extract_text()
                                if page_text:
                                    text += page_text + "\n"
                    else:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            text = f.read()
                    
                    # 如果文本太长，分块处理
                    if len(text) > 3000:
                        chunks = [text[i:i+3000] for i in range(0, len(text), 2500)]
                        max_chunks = 40
                        if len(chunks) > max_chunks:
                            logger.info(f"Text too long ({len(chunks)} chunks). Limiting to first {max_chunks} chunks.")
                            chunks = chunks[:max_chunks]
                        for i, chunk in enumerate(chunks):
                            count = self.load_from_llm_extraction(chunk)
                            total_count += count
                            logger.info(f"  Chunk {i+1}/{len(chunks)}: {count} items")
                    else:
                        count = self.load_from_llm_extraction(text)
                        total_count += count
                
                except Exception as e:
                    logger.error(f"Error processing {filename}: {e}")
        
        logger.info(f"Total loaded from corpus: {total_count} items")
        return total_count


def main():
    """主函数"""
    
    builder = KnowledgeGraphBuilder()
    
    try:
        # 1. 清空数据库
        print("步骤 1: 清空数据库...")
        builder.clear_database()
        
        # 2. 创建约束
        print("步骤 2: 创建约束和索引...")
        builder.create_constraints()
        
        # 3. 创建核心实体和关系
        print("步骤 3: 创建核心实体...")
        builder.create_manual_entities()
        
        print("步骤 4: 创建核心关系...")
        builder.create_manual_relations()
        
        # 4. 加载爬虫数据（如果存在）
        if os.path.exists('data/wiki_entities.csv'):
            print("步骤 5: 加载维基百科实体...")
            builder.load_entities_from_csv('data/wiki_entities.csv')
            
            if os.path.exists('data/wiki_relations.csv'):
                print("步骤 6: 加载维基百科关系...")
                builder.load_relations_from_csv('data/wiki_relations.csv')
        
        # 5. 加载NLP提取数据（如果存在）
        if os.path.exists('data/nlp_entities.csv'):
            print("步骤 7: 加载NLP提取实体...")
            builder.load_entities_from_csv('data/nlp_entities.csv')
            
            if os.path.exists('data/nlp_relations.csv'):
                print("步骤 8: 加载NLP提取关系...")
                builder.load_relations_from_csv('data/nlp_relations.csv')
        
        # 6. 使用LLM从语料库提取（如果启用且语料库存在）
        if builder.use_llm and os.path.exists('corpus'):
            print("步骤 9: 使用大模型从语料库提取知识...")
            builder.load_from_corpus_llm('corpus')
        
        # 7. 显示统计信息
        print("\n" + "="*60)
        print("知识图谱构建完成！")
        print("="*60)
        builder.print_statistics()
    
    finally:
        builder.close()


if __name__ == "__main__":
    main()
