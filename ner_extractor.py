"""
命名实体识别和关系抽取模块 - 从非结构化文本中提取知识。

根据答辩意见，实体抽取默认采用NLP方法完成，不使用大模型直接生成实体。
深度学习NER方法对比见 deep_ner_method_comparison.py。
"""
import re
import spacy
import jieba
import jieba.posseg as pseg
from typing import List, Dict, Tuple, Set, Optional
import csv
import logging
from config import NLP_ENTITY_DICT

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 尝试导入LLM服务
try:
    from llm_service import get_llm_service, LLMService
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    logger.warning("LLM service not available, using traditional NLP methods only")


class NLPEntityExtractor:
    """NLP领域实体识别器 - 默认使用词典、规则、分词和句法等NLP方法"""
    
    def __init__(self, use_spacy=True, use_llm=False):
        """
        初始化实体识别器
        
        Args:
            use_spacy: 是否使用spaCy进行NLP处理
            use_llm: 兼容旧版本参数，默认关闭；实体抽取实验不使用大模型
        """
        self.entities = []
        self.relations = []
        self.entity_dict = self._build_entity_dict()
        
        # LLM服务
        self.use_llm = use_llm and LLM_AVAILABLE
        self.llm_service: Optional[LLMService] = None
        if self.use_llm:
            try:
                self.llm_service = get_llm_service()
                if self.llm_service.is_available():
                    logger.info("LLM service enabled for enhanced extraction")
                else:
                    logger.warning("LLM service not available, falling back to traditional methods")
                    self.use_llm = False
            except Exception as e:
                logger.warning(f"Failed to initialize LLM service: {e}")
                self.use_llm = False
        
        # 加载spaCy英文模型
        self.use_spacy = use_spacy
        if use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                logger.info("Loaded spaCy English model")
            except:
                logger.warning("spaCy model not found. Run: python -m spacy download en_core_web_sm")
                self.use_spacy = False
        
        # 加载自定义词典到jieba
        for category, words in NLP_ENTITY_DICT.items():
            for word in words:
                jieba.add_word(word)
    
    def _build_entity_dict(self) -> Set[str]:
        """构建实体词典"""
        entity_set = set()
        for category, words in NLP_ENTITY_DICT.items():
            entity_set.update([w.lower() for w in words])
        return entity_set
    
    def extract_from_text(self, text: str, lang='en') -> Tuple[List[Dict], List[Dict]]:
        """从文本中提取实体和关系 - 默认使用NLP方法，不依赖大模型"""
        all_entities = []
        all_relations = []
        
        # 兼容旧版本的大模型提取分支；本文实体抽取实验默认不会执行该分支
        if self.use_llm and self.llm_service:
            try:
                llm_result = self.llm_service.extract_entities_and_relations(text)
                llm_entities = llm_result.get('entities', [])
                llm_relations = llm_result.get('relations', [])
                
                # 标记来源
                for e in llm_entities:
                    e['extractor'] = 'llm'
                for r in llm_relations:
                    r['extractor'] = 'llm'
                
                all_entities.extend(llm_entities)
                all_relations.extend(llm_relations)
                logger.info(f"LLM extracted {len(llm_entities)} entities, {len(llm_relations)} relations")
            except Exception as e:
                logger.warning(f"LLM extraction failed: {e}, falling back to traditional methods")
        
        # 方法2: 使用传统NLP方法
        if lang == 'en':
            trad_entities, trad_relations = self._extract_english(text)
        else:
            trad_entities, trad_relations = self._extract_chinese(text)
        
        # 标记来源
        for e in trad_entities:
            e['extractor'] = 'traditional'
        for r in trad_relations:
            r['extractor'] = 'traditional'
        
        all_entities.extend(trad_entities)
        all_relations.extend(trad_relations)
        
        # 融合去重
        unique_entities = self._deduplicate_entities(all_entities)
        unique_relations = self._deduplicate_relations(all_relations)
        
        return unique_entities, unique_relations
    
    def extract_from_text_llm_only(self, text: str) -> Tuple[List[Dict], List[Dict]]:
        """旧版本兼容接口：仅使用大模型提取实体和关系；本文实验不使用。"""
        if not self.use_llm or not self.llm_service:
            logger.warning("LLM not available, returning empty results")
            return [], []
        
        try:
            result = self.llm_service.extract_entities_and_relations(text)
            entities = result.get('entities', [])
            relations = result.get('relations', [])
            return entities, relations
        except Exception as e:
            logger.error(f"LLM extraction error: {e}")
            return [], []
    
    def _extract_english(self, text: str) -> Tuple[List[Dict], List[Dict]]:
        """提取英文文本的实体和关系"""
        entities = []
        relations = []
        
        # 使用spaCy进行NER
        if self.use_spacy:
            doc = self.nlp(text)
            
            # 提取命名实体
            for ent in doc.ents:
                entity_type = self._map_spacy_type(ent.label_)
                entities.append({
                    'name': ent.text,
                    'type': entity_type,
                    'text': ent.text
                })
            
            # 提取基于依存句法的关系
            for token in doc:
                if token.pos_ == 'VERB':
                    # 查找主语和宾语
                    subject = None
                    obj = None
                    
                    for child in token.children:
                        if child.dep_ in ['nsubj', 'nsubjpass']:
                            subject = child.text
                        elif child.dep_ in ['dobj', 'pobj', 'attr']:
                            obj = child.text
                    
                    if subject and obj:
                        # 判断是否为领域实体
                        if self._is_domain_entity(subject) or self._is_domain_entity(obj):
                            relation_type = self._infer_relation_type(token.lemma_)
                            relations.append({
                                'source': subject,
                                'relation': relation_type,
                                'target': obj,
                                'verb': token.lemma_
                            })
        
        # 使用词典匹配
        dict_entities = self._extract_by_dictionary(text)
        entities.extend(dict_entities)
        
        # 使用模式匹配提取关系
        pattern_relations = self._extract_relations_by_patterns(text)
        relations.extend(pattern_relations)
        
        return entities, relations
    
    def _extract_chinese(self, text: str) -> Tuple[List[Dict], List[Dict]]:
        """提取中文文本的实体和关系"""
        entities = []
        relations = []
        
        # 使用jieba分词和词性标注
        words = pseg.cut(text)
        
        for word, flag in words:
            # 提取专有名词和机构名
            if flag in ['nr', 'nz', 'nt'] or word in self.entity_dict:
                entity_type = self._infer_chinese_type(word)
                entities.append({
                    'name': word,
                    'type': entity_type,
                    'text': word
                })
        
        # 使用模式匹配提取关系
        relations = self._extract_chinese_relations(text)
        
        return entities, relations
    
    def _extract_by_dictionary(self, text: str) -> List[Dict]:
        """使用词典匹配实体"""
        entities = []
        text_lower = text.lower()
        
        for category, words in NLP_ENTITY_DICT.items():
            type_name = self._map_category_to_type(category)
            for word in words:
                if word.lower() in text_lower:
                    entities.append({
                        'name': word,
                        'type': type_name,
                        'text': word
                    })
        
        return entities
    
    def _extract_relations_by_patterns(self, text: str) -> List[Dict]:
        """使用正则模式提取关系"""
        relations = []
        
        # 定义关系模式
        patterns = [
            # "X is based on Y"
            (r'(\w+(?:\s+\w+)*)\s+(?:is|was|are)\s+based\s+on\s+(\w+(?:\s+\w+)*)', 'evolved_from'),
            # "X developed by Y"
            (r'(\w+(?:\s+\w+)*)\s+(?:developed|created|invented)\s+by\s+(\w+(?:\s+\w+)*)', 'invented_by'),
            # "X uses Y"
            (r'(\w+(?:\s+\w+)*)\s+uses?\s+(\w+(?:\s+\w+)*)', 'uses'),
            # "X applies to Y"
            (r'(\w+(?:\s+\w+)*)\s+(?:applied|applies)\s+to\s+(\w+(?:\s+\w+)*)', 'applied_to'),
            # "X is a type of Y"
            (r'(\w+(?:\s+\w+)*)\s+is\s+a\s+(?:type|kind)\s+of\s+(\w+(?:\s+\w+)*)', 'is_subclass_of'),
            # "X trained on Y"
            (r'(\w+(?:\s+\w+)*)\s+(?:trained|fine-tuned)\s+on\s+(\w+(?:\s+\w+)*)', 'trained_on'),
        ]
        
        for pattern, relation_type in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                source = match.group(1).strip()
                target = match.group(2).strip()
                
                # 验证是否为领域实体
                if self._is_domain_entity(source) or self._is_domain_entity(target):
                    relations.append({
                        'source': source,
                        'relation': relation_type,
                        'target': target
                    })
        
        return relations
    
    def _extract_chinese_relations(self, text: str) -> List[Dict]:
        """提取中文关系"""
        relations = []
        
        patterns = [
            (r'(\S+)(?:是|属于)(\S+)(?:的一种|的类型)', 'is_subclass_of'),
            (r'(\S+)(?:由|被)(\S+)(?:开发|发明|提出|设计)', 'invented_by'),
            (r'(\S+)(?:应用于|用于)(\S+)', 'applied_to'),
            (r'(\S+)(?:基于|依赖于)(\S+)', 'evolved_from'),
            (r'(\S+)(?:使用|采用)(\S+)', 'uses'),
            (r'(\S+)(?:在|从)(\S+)(?:上训练|训练)', 'trained_on'),
        ]
        
        for pattern, relation_type in patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                source = match.group(1).strip()
                target = match.group(2).strip()
                relations.append({
                    'source': source,
                    'relation': relation_type,
                    'target': target
                })
        
        return relations
    
    def _is_domain_entity(self, text: str) -> bool:
        """判断是否为NLP领域实体"""
        text_lower = text.lower()
        return text_lower in self.entity_dict
    
    def _map_spacy_type(self, spacy_type: str) -> str:
        """映射spaCy实体类型到自定义类型"""
        mapping = {
            'PERSON': 'Researcher',
            'ORG': 'Organization',
            'PRODUCT': 'Model',
            'WORK_OF_ART': 'Publication',
            'EVENT': 'Event',
        }
        return mapping.get(spacy_type, 'Concept')
    
    def _map_category_to_type(self, category: str) -> str:
        """映射词典类别到实体类型"""
        mapping = {
            'concepts': 'Concept',
            'models': 'Model',
            'tasks': 'Task',
            'datasets': 'Dataset',
            'organizations': 'Organization',
            'researchers': 'Researcher',
            'frameworks': 'Framework'
        }
        return mapping.get(category, 'Concept')
    
    def _infer_chinese_type(self, word: str) -> str:
        """推断中文实体类型"""
        for category, words in NLP_ENTITY_DICT.items():
            if word in words:
                return self._map_category_to_type(category)
        return 'Concept'
    
    def _infer_relation_type(self, verb: str) -> str:
        """根据动词推断关系类型"""
        verb_mapping = {
            'develop': 'invented_by',
            'create': 'invented_by',
            'invent': 'invented_by',
            'propose': 'invented_by',
            'work': 'works_for',
            'publish': 'published_by',
            'evolve': 'evolved_from',
            'base': 'evolved_from',
            'apply': 'applied_to',
            'use': 'uses',
            'train': 'trained_on',
            'contain': 'contains',
        }
        return verb_mapping.get(verb, 'related_to')
    
    def process_corpus(self, corpus_files: List[str]) -> Tuple[List[Dict], List[Dict]]:
        """处理多个语料文件"""
        all_entities = []
        all_relations = []
        
        for file_path in corpus_files:
            logger.info(f"Processing {file_path}...")
            try:
                if file_path.endswith('.pdf'):
                    # 修改使用 pdfplumber 替代 PyPDF2，以支持复杂扫描和中文字体
                    import pdfplumber
                    text = ""
                    with pdfplumber.open(file_path) as pdf:
                        for page in pdf.pages:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + "\n"
                else:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                
                # 判断语言
                lang = 'zh' if any('\u4e00' <= char <= '\u9fff' for char in text[:100]) else 'en'
                
                # 如果文本太长，分块处理以防止大模型上下文限制溢出，通过滑动窗口避免知识截断
                chunk_size = 4000
                overlap = 200
                if len(text) > chunk_size:
                    chunks = []
                    start = 0
                    while start < len(text):
                        chunks.append(text[start:start+chunk_size])
                        start += chunk_size - overlap
                        
                    max_chunks = 200  # 提高上限以完整读取教材
                    if len(chunks) > max_chunks:
                        logger.info(f"Text too long ({len(chunks)} chunks). Limiting to first {max_chunks} chunks.")
                        chunks = chunks[:max_chunks]
                        
                    for i, chunk in enumerate(chunks):
                        logger.info(f"  Processing chunk {i+1}/{len(chunks)}...")
                        entities, relations = self.extract_from_text(chunk, lang)
                        all_entities.extend(entities)
                        all_relations.extend(relations)
                else:
                    entities, relations = self.extract_from_text(text, lang)
                    all_entities.extend(entities)
                    all_relations.extend(relations)
                
                logger.info(f"  Total found so far: {len(all_entities)} entities, {len(all_relations)} relations")
            
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
        
        # 去重
        unique_entities = self._deduplicate_entities(all_entities)
        unique_relations = self._deduplicate_relations(all_relations)
        
        return unique_entities, unique_relations
    
    def _deduplicate_entities(self, entities: List[Dict]) -> List[Dict]:
        """实体去重"""
        seen = set()
        unique = []
        
        for entity in entities:
            key = (entity['name'].lower(), entity['type'])
            if key not in seen:
                seen.add(key)
                unique.append(entity)
        
        return unique
    
    def _deduplicate_relations(self, relations: List[Dict]) -> List[Dict]:
        """关系去重"""
        seen = set()
        unique = []
        
        for relation in relations:
            key = (relation['source'].lower(), relation['relation'], relation['target'].lower())
            if key not in seen:
                seen.add(key)
                unique.append(relation)
        
        return unique
    
    def save_to_csv(self, entities: List[Dict], relations: List[Dict],
                    entities_file='data/nlp_entities.csv', relations_file='data/nlp_relations.csv'):
        """保存到CSV。修复了以前只保存name和type，丢弃description和扩展属性的BUG！"""
        import os
        os.makedirs('data', exist_ok=True)
        
        # 保存实体
        with open(entities_file, 'w', encoding='utf-8', newline='') as f:
            fieldnames = ['name', 'type', 'description', 'formula', 'aliases', 'characteristics']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for entity in entities:
                writer.writerow({
                    'name': entity.get('name', ''),
                    'type': entity.get('type', ''),
                    'description': entity.get('description', ''),
                    'formula': entity.get('formula', ''),
                    'aliases': entity.get('aliases', ''),
                    'characteristics': entity.get('characteristics', '')
                })
        
        # 保存关系
        with open(relations_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['source', 'relation', 'target'])
            writer.writeheader()
            for relation in relations:
                writer.writerow({
                    'source': relation['source'],
                    'relation': relation['relation'],
                    'target': relation['target']
                })
        
        logger.info(f"Saved {len(entities)} entities to {entities_file}")
        logger.info(f"Saved {len(relations)} relations to {relations_file}")


def main():
    """主函数 - 演示从示例文本提取"""
    extractor = NLPEntityExtractor()
    
    # 示例文本
    sample_text = """
    BERT (Bidirectional Encoder Representations from Transformers) is a language model 
    developed by Google. It is based on the Transformer architecture proposed in the paper 
    "Attention Is All You Need". BERT uses a masked language model approach and is trained 
    on large datasets. The model applies to various NLP tasks including named entity recognition,
    question answering, and text classification. BERT was fine-tuned on the SQuAD dataset 
    for reading comprehension.
    """
    
    logger.info("Extracting from sample text...")
    entities, relations = extractor.extract_from_text(sample_text, lang='en')
    
    print(f"\n提取的实体 ({len(entities)}):")
    for entity in entities[:10]:
        print(f"  - {entity['name']} ({entity['type']})")
    
    print(f"\n提取的关系 ({len(relations)}):")
    for relation in relations[:10]:
        print(f"  - {relation['source']} --[{relation['relation']}]--> {relation['target']}")
    
    # 保存结果
    extractor.save_to_csv(entities, relations)
    print("\n✓ 结果已保存到 data/ 目录")


if __name__ == "__main__":
    main()
