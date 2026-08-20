"""
网络爬虫模块 - 自动抓取维基百科和百度百科的NLP相关词条
"""
import requests
from bs4 import BeautifulSoup
import time
import json
import csv
import re
import os
from typing import Dict, List, Tuple
from tqdm import tqdm
import logging

try:
    from config import ENTITY_COLORS
except ImportError:
    ENTITY_COLORS = {}

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class WikipediaCrawler:
    """维基百科爬虫"""

    def __init__(self, max_retries: int = 2, request_interval: float = 0.5):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.base_url = "https://en.wikipedia.org/wiki/"
        self.entities = []
        self.relations = []
        self.max_retries = max_retries
        self.request_interval = request_interval

    def crawl_page(self, title: str) -> Dict:
        """爬取单个词条页面"""
        url = self.base_url + title.replace(" ", "_")

        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(url, timeout=10)
                response.raise_for_status()
                soup = BeautifulSoup(response.content, 'lxml')

                entity_type = self._infer_type(title)
                entity_data = {
                    'id': title.replace(" ", "_").lower(),
                    'name': title,
                    'type': entity_type,
                    'color': ENTITY_COLORS.get(entity_type, '#999'),   # 可视化直接可用
                    'description': self._extract_description(soup),
                    'infobox': self._extract_infobox(soup),
                }
                return entity_data
            except requests.exceptions.RequestException as e:
                if attempt < self.max_retries:
                    logger.warning(f"Retry {attempt+1}/{self.max_retries} for [{title}]: {e}")
                    time.sleep(1.0 * (attempt + 1))
                else:
                    logger.error(f"Error crawling {title}: {e}")
            except Exception as e:
                logger.error(f"Error crawling {title}: {e}")
                break
        return None
    
    def _extract_description(self, soup: BeautifulSoup) -> str:
        """提取简介"""
        try:
            # 提取第一段作为简介
            first_para = soup.find('div', {'class': 'mw-parser-output'}).find('p')
            if first_para:
                return first_para.get_text().strip()[:500]
        except:
            pass
        return ""
    
    def _extract_infobox(self, soup: BeautifulSoup) -> Dict:
        """提取信息框数据"""
        infobox = {}
        try:
            info_table = soup.find('table', {'class': 'infobox'})
            if info_table:
                rows = info_table.find_all('tr')
                for row in rows:
                    th = row.find('th')
                    td = row.find('td')
                    if th and td:
                        key = th.get_text().strip()
                        value = td.get_text().strip()
                        infobox[key] = value
        except Exception as e:
            logger.debug(f"Error extracting infobox: {e}")
        
        return infobox
    
    def _infer_type(self, title: str) -> str:
        """根据标题推断实体类型"""
        title_lower = title.lower()
        
        if any(keyword in title_lower for keyword in ['bert', 'gpt', 'transformer', 'lstm', 'rnn', 'model']):
            return "Model"
        elif any(keyword in title_lower for keyword in ['classification', 'translation', 'recognition', 'extraction', 'task']):
            return "Task"
        elif any(keyword in title_lower for keyword in ['university', 'lab', 'research', 'google', 'openai', 'microsoft']):
            return "Organization"
        elif any(keyword in title_lower for keyword in ['attention', 'embedding', 'tokenization', 'parsing']):
            return "Concept"
        else:
            return "Concept"
    
    def crawl_multiple(self, titles: List[str]) -> Tuple[List[Dict], List[Dict]]:
        """批量爬取多个词条"""
        logger.info(f"Starting to crawl {len(titles)} pages...")
        
        for title in tqdm(titles, desc="Crawling Wikipedia"):
            entity = self.crawl_page(title)
            if entity:
                self.entities.append(entity)
                
                # 从infobox中提取关系
                if entity['infobox']:
                    self._extract_relations_from_infobox(entity)
            
            time.sleep(self.request_interval)  # 防止请求过快
        
        logger.info(f"Crawled {len(self.entities)} entities and {len(self.relations)} relations")
        return self.entities, self.relations
    
    def _extract_relations_from_infobox(self, entity: Dict):
        """从infobox提取关系"""
        infobox = entity['infobox']
        entity_id = entity['id']
        
        # 定义关键字映射
        relation_mappings = {
            'Developer': 'developed_by',
            'Author': 'invented_by',
            'Designer': 'invented_by',
            'Institution': 'works_for',
            'Publisher': 'published_by',
            'Based on': 'evolved_from',
            'Influenced by': 'evolved_from',
            'Type': 'is_subclass_of',
            'Field': 'is_subclass_of',
        }
        
        for key, value in infobox.items():
            if key in relation_mappings:
                relation_type = relation_mappings[key]
                target = value.split(',')[0].strip()  # 取第一个值
                if target:
                    self.relations.append({
                        'source': entity_id,
                        'relation': relation_type,
                        'target': target.replace(" ", "_").lower()
                    })
    
    def save_to_csv(self, entities_file='data/wiki_entities.csv', relations_file='data/wiki_relations.csv'):
        """保存到CSV文件"""
        os.makedirs('data', exist_ok=True)

        # 保存实体（额外包含 color 字段，方便前端/图谱可视化直接消费）
        with open(entities_file, 'w', encoding='utf-8', newline='') as f:
            if self.entities:
                writer = csv.DictWriter(f, fieldnames=['id', 'name', 'type', 'color', 'description'])
                writer.writeheader()
                for entity in self.entities:
                    writer.writerow({
                        'id': entity['id'],
                        'name': entity['name'],
                        'type': entity['type'],
                        'color': entity.get('color') or ENTITY_COLORS.get(entity.get('type'), '#999'),
                        'description': entity['description']
                    })

        # 保存关系
        with open(relations_file, 'w', encoding='utf-8', newline='') as f:
            if self.relations:
                writer = csv.DictWriter(f, fieldnames=['source', 'relation', 'target'])
                writer.writeheader()
                writer.writerows(self.relations)

        logger.info(f"Saved {len(self.entities)} entities to {entities_file}")
        logger.info(f"Saved {len(self.relations)} relations to {relations_file}")


# NLP领域核心词条列表（扩充至100+，重点增加高连接度"桥梁节点"）
NLP_WIKIPEDIA_TITLES = [
    # ===== 核心概念（桥梁节点）=====
    "Natural language processing", "Computational linguistics", "Language model",
    "Word embedding", "Attention mechanism", "Transformer (machine learning model)",
    "Tokenization (lexical analysis)", "Part-of-speech tagging", "Named-entity recognition",
    "Syntactic parsing", "Semantic analysis", "Sentiment analysis",
    "Transfer learning", "Self-supervised learning", "Reinforcement learning from human feedback",
    "Prompt engineering", "Few-shot learning", "Zero-shot learning", "In-context learning",
    "Knowledge graph", "Knowledge representation", "Information retrieval",
    "Byte pair encoding", "Subword tokenization", "Positional encoding",
    "Layer normalization", "Dropout (neural networks)", "Residual connection",

    # ===== 经典与前沿模型（高连接度桥梁）=====
    "BERT (language model)", "GPT-2", "GPT-3", "GPT-4",
    "Transformer", "Recurrent neural network", "Long short-term memory",
    "Gated recurrent unit", "Seq2seq", "Encoder-decoder architecture",
    "Word2Vec", "GloVe (global vectors)", "ELMo", "XLNet", "RoBERTa",
    "T5 (language model)", "BART (language model)", "ALBERT (language model)",
    "DeBERTa", "ELECTRA", "SpanBERT", "LLaMA", "Mistral (language model)",
    "PaLM (language model)", "Gemini (language model)", "Claude (language model)",
    "ChatGPT", "Bidirectional encoder representations from transformers",
    "Convolutional neural network", "Feedforward neural network",
    "Multilayer perceptron", "Autoencoder", "Variational autoencoder",
    "Generative adversarial network",

    # ===== 下游任务 =====
    "Machine translation", "Question answering", "Text classification",
    "Information extraction", "Coreference resolution", "Relation extraction",
    "Text summarization", "Reading comprehension", "Natural language inference",
    "Dialogue system", "Dependency parsing", "Semantic role labeling",
    "Word sense disambiguation", "Text generation", "Abstractive summarization",
    "Extractive summarization", "Slot filling", "Intent detection",

    # ===== 数据集与基准（桥梁节点）=====
    "SQuAD", "GLUE benchmark", "SuperGLUE", "WikiText", "Penn Treebank",
    "Common Crawl", "BooksCorpus", "ImageNet", "MNIST database",
    "CoNLL shared task", "WMT (competition)", "MNLI",

    # ===== 机构（高连接度桥梁）=====
    "Google Brain", "Google DeepMind", "OpenAI", "DeepMind",
    "Meta AI Research", "Microsoft Research", "Allen Institute for AI",
    "Stanford NLP Group", "Carnegie Mellon University", "MIT Computer Science",
    "Hugging Face", "Anthropic", "Mistral AI", "Cohere",

    # ===== 著名学者（桥梁节点）=====
    "Yoshua Bengio", "Geoffrey Hinton", "Yann LeCun",
    "Ilya Sutskever", "Andrej Karpathy", "Chris Manning",
    "Tomas Mikolov", "Ian Goodfellow", "Ashish Vaswani",

    # ===== 框架与工具 =====
    "PyTorch", "TensorFlow", "JAX (software)", "Keras",
    "Transformers (library)", "spaCy", "NLTK",

    # ===== 里程碑与重要论文 =====
    "Attention Is All You Need", "AlphaGo", "AlphaFold",
    "Deep learning", "Neural network (machine learning)",
    "Backpropagation", "Stochastic gradient descent", "Adam (optimizer)",
    "Batch normalization",
]


def main():
    """主函数"""
    crawler = WikipediaCrawler()
    
    # 爬取词条
    entities, relations = crawler.crawl_multiple(NLP_WIKIPEDIA_TITLES)
    
    # 保存结果
    crawler.save_to_csv()
    
    print(f"\n✓ 爬取完成！")
    print(f"  - 实体数量: {len(entities)}")
    print(f"  - 关系数量: {len(relations)}")


if __name__ == "__main__":
    main()
