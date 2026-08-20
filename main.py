"""
主控程序 - 一键自动化执行整个知识图谱构建流程
新增 DeepRelationExtractor：遍历已有节点 description，调用 LLM 批量补充关系
"""
import os
import sys
import time
import logging
from typing import Optional, List, Dict
import io
import re

from config import RELATION_TYPES

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('kg_build.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
SAFE_GRAPH_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ALLOWED_RELATION_TYPES = {name.upper() for name in RELATION_TYPES.keys()} | {
    "BASED_ON",
    "DEVELOPED_BY",
    "IS_PART_OF",
    "RELATED_TO",
}


def normalize_relation_type(value: str) -> Optional[str]:
    relation_type = (value or "RELATED_TO").strip().upper().replace(" ", "_")
    if SAFE_GRAPH_IDENTIFIER.fullmatch(relation_type) and relation_type in ALLOWED_RELATION_TYPES:
        return relation_type
    logger.warning("Ignored invalid relation type: %r", value)
    return None


class DeepRelationExtractor:
    """
    核心突破模块：遍历图谱中已有节点的 description，
    调用 LLM 语义分析，将孤立节点连接成完整的网。
    目标：让 80%+ 的节点拥有至少 2 条关系。
    """

    def __init__(self, kg_builder, llm_service):
        self.builder = kg_builder
        self.llm = llm_service

    def _get_isolated_nodes(self) -> List[Dict]:
        """获取关系数少于 2 条的节点（孤立/半孤立节点）"""
        with self.builder.driver.session() as session:
            result = session.run("""
                MATCH (n)
                WHERE n.description IS NOT NULL AND n.description <> ''
                WITH n, size([(n)-[r]-() | r]) AS degree
                WHERE degree < 2
                RETURN n.name AS name, n.description AS description,
                       labels(n)[0] AS type, degree
                ORDER BY degree ASC
                LIMIT 400
            """)
            return [dict(r) for r in result]

    def _get_all_entity_names(self) -> List[str]:
        """获取图谱中所有实体名称，用于 LLM 提示"""
        with self.builder.driver.session() as session:
            # 必须按照节点的度数(关系数)降序，这样大模型作为参考的都是核心关键节点
            result = session.run("""
                MATCH (n)
                WITH n, size([(n)-[]-() | 1]) AS degree
                RETURN n.name AS name
                ORDER BY degree DESC
                LIMIT 300
            """)
            return [r['name'] for r in result if r['name']]

    def _extract_relations_from_description(
        self, node_name: str, description: str, all_entities: List[str]
    ) -> List[Dict]:
        """让 LLM 分析一段 description，输出与已知实体的关系"""
        entity_hint = ', '.join(all_entities[:150])
        prompt = f"""你是NLP知识图谱专家。请分析以下节点的描述，找出它与已知实体之间的关系。

节点名称: {node_name}
节点描述: {description}

已知图谱实体（部分）: {entity_hint}

请从描述中提取关系，只使用以下关系类型：
EVOLVED_FROM, DEVELOPED_BY, APPLIED_TO, CONTAINS, USES, TRAINED_ON, RELATED_TO, PREREQUISITE_OF, INVENTED_BY, WORKS_FOR

只返回 JSON 数组，格式：
[{{"source": "源实体", "relation": "关系类型", "target": "目标实体"}}]

要求：
1. source 或 target 必须是 "{node_name}"
2. target/source 必须是已知图谱实体中存在的
3. 最多返回 5 条最确定的关系
4. 只返回 JSON，不要其他内容"""

        try:
            response = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=500
            )
            response = response.strip()
            # 清理 markdown 代码块
            for prefix in ['```json', '```']:
                if response.startswith(prefix):
                    response = response[len(prefix):]
            if response.endswith('```'):
                response = response[:-3]
            import json
            return json.loads(response.strip())
        except Exception as e:
            logger.debug(f"LLM relation extraction failed for {node_name}: {e}")
            return []

    def _write_relations_to_kg(self, relations: List[Dict]) -> int:
        """将提取的关系写入 Neo4j"""
        count = 0
        with self.builder.driver.session() as session:
            for rel in relations:
                source = rel.get('source', '')
                target = rel.get('target', '')
                rel_type = normalize_relation_type(rel.get('relation', 'RELATED_TO'))
                if source and target and rel_type:
                    try:
                        session.run(f"""
                            MATCH (a {{name: $source}})
                            MATCH (b {{name: $target}})
                            MERGE (a)-[r:{rel_type}]->(b)
                        """, source=source, target=target)
                        count += 1
                    except Exception as e:
                        logger.debug(f"Failed to write relation {source}->{target}: {e}")
        return count

    def run(self) -> int:
        """执行全量语义关联，返回新增关系总数"""
        if not self.llm or not self.llm.is_available():
            logger.warning("LLM 不可用，跳过 DeepRelationExtractor")
            return 0

        logger.info("DeepRelationExtractor 开始扫描孤立节点...")
        isolated = self._get_isolated_nodes()
        all_entities = self._get_all_entity_names()

        logger.info(f"发现 {len(isolated)} 个孤立/半孤立节点，开始 LLM 语义补全...")
        total_new = 0

        for i, node in enumerate(isolated):
            name = node['name']
            desc = node['description']
            if not desc or len(desc) < 10:
                continue

            relations = self._extract_relations_from_description(name, desc, all_entities)
            added = self._write_relations_to_kg(relations)
            total_new += added

            if (i + 1) % 10 == 0:
                logger.info(f"  进度: {i+1}/{len(isolated)}，已新增 {total_new} 条关系")

            time.sleep(0.3)  # 避免 API 限速

        logger.info(f"DeepRelationExtractor 完成，共新增 {total_new} 条关系")
        return total_new


class AutoKGBuilder:
    """自动化知识图谱构建器"""

    def __init__(self):
        self.data_dir = 'data'
        self.corpus_dir = 'corpus'
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.corpus_dir, exist_ok=True)
    
    def step_banner(self, step_num: int, title: str):
        """打印步骤横幅"""
        print("\n" + "="*70)
        print(f"步骤 {step_num}: {title}")
        print("="*70 + "\n")
    
    def step_1_create_sample_corpus(self):
        """步骤1: 创建示例语料库"""
        self.step_banner(1, "创建示例NLP语料库")
        
        sample_texts = {
            'transformer_intro.txt': """
                Transformer is a deep learning model architecture introduced in the paper 
                "Attention Is All You Need" by Vaswani et al. in 2017. The model was 
                developed by researchers at Google Brain and Google Research. 
                
                The Transformer architecture is based entirely on attention mechanisms, 
                specifically the self-attention mechanism, dispensing with recurrence and 
                convolutions entirely. This makes it more parallelizable and requires 
                significantly less time to train.
                
                Transformer is widely applied to natural language processing tasks including 
                machine translation, text classification, and question answering. The model 
                uses multi-head attention and positional encoding mechanisms.
            """,
            
            'bert_intro.txt': """
                BERT (Bidirectional Encoder Representations from Transformers) is a 
                language representation model developed by Google in 2018. BERT is based on 
                the Transformer architecture and uses bidirectional training of Transformer.
                
                BERT was trained on BooksCorpus and English Wikipedia. The model evolved from 
                the Transformer encoder architecture. BERT applies to various downstream tasks 
                including named entity recognition, question answering, and text classification.
                
                BERT uses masked language modeling and next sentence prediction during 
                pre-training. It was fine-tuned on the SQuAD dataset for reading comprehension 
                and achieved state-of-the-art results on the GLUE benchmark.
            """,
            
            'gpt_intro.txt': """
                GPT (Generative Pre-trained Transformer) is a series of language models 
                developed by OpenAI. GPT is based on the Transformer decoder architecture 
                and uses autoregressive language modeling.
                
                The GPT series evolved from GPT-1 to GPT-2, GPT-3, and GPT-4. Each version 
                increases in model size and capabilities. GPT models are trained on large 
                text corpora and can be applied to text generation, translation, and 
                question answering tasks.
                
                GPT-3 contains 175 billion parameters and demonstrates strong few-shot 
                learning capabilities. ChatGPT, based on GPT-3.5, was released by OpenAI 
                in 2022 and became widely popular.
            """,
            
            'rnn_lstm.txt': """
                Recurrent Neural Networks (RNN) are a class of neural networks designed for 
                sequential data. Long Short-Term Memory (LSTM) is an advanced RNN architecture 
                that evolved from basic RNN to solve the vanishing gradient problem.
                
                LSTM was proposed by Hochreiter and Schmidhuber in 1997. The architecture 
                contains memory cells and gating mechanisms. LSTM has been widely applied to 
                machine translation, speech recognition, and text generation.
                
                Before the Transformer era, LSTM was the dominant architecture for sequence 
                modeling tasks. Seq2Seq models combine LSTM encoder and decoder for tasks 
                like machine translation.
            """,
            
            'nlp_tasks.txt': """
                Natural Language Processing encompasses various downstream tasks. Named Entity 
                Recognition (NER) identifies entities in text. Machine Translation translates 
                text between languages. Question Answering systems provide answers to natural 
                language questions.
                
                Text Classification categorizes documents into predefined categories. Sentiment 
                Analysis determines the emotional tone of text. Information Extraction extracts 
                structured information from unstructured text.
                
                Modern NLP models like BERT, GPT, and Transformer have significantly improved 
                performance on these tasks. These models are typically pre-trained on large 
                corpora and then fine-tuned on task-specific datasets.
            """
        }
        
        for filename, content in sample_texts.items():
            filepath = os.path.join(self.corpus_dir, filename)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content.strip())
            logger.info(f"Created {filepath}")
        
        print(f"✓ 已创建 {len(sample_texts)} 个示例语料文件")
    
    def step_2_crawl_wikipedia(self, skip=True):
        """步骤2: 爬取维基百科"""
        self.step_banner(2, "爬取维基百科NLP大词条集合")
        
        if skip:
            print("⊙ 已跳过维基百科爬取步骤。")
            return
        
        try:
            from crawler import WikipediaCrawler, NLP_WIKIPEDIA_TITLES
            
            crawler = WikipediaCrawler()
            # 完整爬取全部词条（不再限制为[:10]）
            sample_titles = NLP_WIKIPEDIA_TITLES
            entities, relations = crawler.crawl_multiple(sample_titles)
            crawler.save_to_csv()
            
            print(f"✓ 爬取完成: {len(entities)} 实体, {len(relations)} 关系")
        
        except Exception as e:
            logger.error(f"爬虫执行失败: {e}")
            print(f"✗ 爬虫执行失败，将继续后续步骤")
    
    def step_3_extract_from_corpus(self):
        """步骤3: 从高质量手工知识库中强健地派生出准确的关系，取代粗糙的 PDF 原文抽取。"""
        self.step_banner(3, "从高质量知识库生成基础核心实体及关联")
        
        try:
            from data_generator import generate_extended_data
            generate_extended_data()
            print(f"✓ 知识库数据处理完毕")
        except Exception as e:
            logger.error(f"知识库派生出错: {e}")
            print(f"✗ 知识库派生出错: {e}")
    
    def step_4_build_knowledge_graph(self):
        """步骤4: 构建知识图谱"""
        self.step_banner(4, "导入数据到Neo4j构建知识图谱")
        
        try:
            from kg_builder import KnowledgeGraphBuilder
            
            builder = KnowledgeGraphBuilder()
            
            # 清空并初始化
            builder.clear_database()
            builder.create_constraints()
            
            # 创建核心实体和关系
            builder.create_manual_entities()
            builder.create_manual_relations()
            
            # 加载爬虫数据
            wiki_entities = os.path.join(self.data_dir, 'wiki_entities.csv')
            wiki_relations = os.path.join(self.data_dir, 'wiki_relations.csv')
            
            if os.path.exists(wiki_entities):
                builder.load_entities_from_csv(wiki_entities)
                if os.path.exists(wiki_relations):
                    builder.load_relations_from_csv(wiki_relations)
            
            # 加载NLP提取数据
            nlp_entities_clean = os.path.join(self.data_dir, 'nlp_entities_clean.csv')
            nlp_relations_clean = os.path.join(self.data_dir, 'nlp_relations_clean.csv')
            nlp_entities = nlp_entities_clean if os.path.exists(nlp_entities_clean) else os.path.join(self.data_dir, 'nlp_entities.csv')
            nlp_relations = nlp_relations_clean if os.path.exists(nlp_relations_clean) else os.path.join(self.data_dir, 'nlp_relations.csv')
            
            if os.path.exists(nlp_entities):
                print(f"加载NLP实体文件: {nlp_entities}")
                builder.load_entities_from_csv(nlp_entities)
                if os.path.exists(nlp_relations):
                    print(f"加载NLP关系文件: {nlp_relations}")
                    builder.load_relations_from_csv(nlp_relations)
            
            # 显示统计
            builder.print_statistics()
            builder.close()
            
            print("✓ 知识图谱构建完成")
        
        except Exception as e:
            logger.error(f"知识图谱构建失败: {e}")
            print(f"✗ 知识图谱构建失败: {e}")
            print("  请确保Neo4j数据库已启动，并检查config.py中的连接配置")
    
    def step_6_start_qa_system(self):
        """步骤6: 启动问答系统"""
        self.step_banner(6, "启动智能问答系统")
        
        print("问答系统将在另一进程/服务中启动 (python qa_system.py)")
        print("目前您可以直接通过页面或者命令访问图谱推理。")

    def step_5_generate_extended_data(self):
        """步骤5已在步骤3合并处理。"""
        self.step_banner(5, "步骤已自动优化缩减")
        print("✓ 高质量关系已被拓展至目标数量。")

    def step_7_deep_relation_extract(self):
        """步骤7: 使用 LLM 对孤立节点进行语义关联补全"""
        self.step_banner(7, "大模型全量语义关联（DeepRelationExtractor）")

        try:
            from kg_builder import KnowledgeGraphBuilder
            from llm_service import get_llm_service

            llm = get_llm_service()
            if not llm.is_available():
                print("⊙ LLM 服务不可用，跳过语义关联补全")
                return

            builder = KnowledgeGraphBuilder()
            extractor = DeepRelationExtractor(builder, llm)
            new_relations = extractor.run()
            builder.print_statistics()
            builder.close()

            print(f"✓ 语义关联补全完成，新增 {new_relations} 条关系")

        except Exception as e:
            logger.error(f"DeepRelationExtractor 失败: {e}")
            print(f"⊙ 语义关联补全失败: {e}")
    
    def run_all(self, skip_crawl=True):
        """运行所有步骤"""
        print("\n" + "="*70)
        print(" "*15 + "NLP知识图谱自动化构建系统")
        print("="*70)
        
        start_time = time.time()
        
        try:
            # 步骤1: 创建语料
            self.step_1_create_sample_corpus()
            
            # 步骤2: 爬取维基百科（可选）
            self.step_2_crawl_wikipedia(skip=skip_crawl)
            
            # 步骤3: NLP提取
            self.step_3_extract_from_corpus()
            
            # 步骤4: 构建图谱
            self.step_4_build_knowledge_graph()
            
            # 步骤5: 生成扩展数据
            self.step_5_generate_extended_data()
            
            # 步骤6: 说明如何启动问答系统
            self.step_6_start_qa_system()
            
            # 步骤7: LLM 语义关联补全（孤立节点激活）
            self.step_7_deep_relation_extract()
            
        except KeyboardInterrupt:
            print("\n\n✗ 用户中断执行")
            sys.exit(1)
        
        except Exception as e:
            logger.error(f"执行失败: {e}", exc_info=True)
            print(f"\n✗ 执行失败: {e}")
            sys.exit(1)
        
        elapsed = time.time() - start_time
        
        print("\n" + "="*70)
        print(f" "*20 + "全部完成！")
        print("="*70)
        print(f"总耗时: {elapsed:.1f} 秒")
        print("\n后续步骤:")
        print("  1. 运行 'python qa_system.py' 启动问答API服务")
        print("  2. 在浏览器打开 'index.html' 使用可视化界面")
        print("  3. 在Neo4j Browser中查看图谱: http://localhost:7474")
        print("  4. 单独运行语义补全: python main.py --step 7")
        print("="*70 + "\n")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='NLP知识图谱自动化构建系统')
    parser.add_argument('--crawl', action='store_true', help='启用维基百科爬取（较慢）')
    parser.add_argument('--step', type=int, help='只运行指定步骤(1-7)')
    
    args = parser.parse_args()
    
    builder = AutoKGBuilder()
    
    if args.step:
        # 运行单个步骤
        steps = {
            1: builder.step_1_create_sample_corpus,
            2: lambda: builder.step_2_crawl_wikipedia(skip=False),
            3: builder.step_3_extract_from_corpus,
            4: builder.step_4_build_knowledge_graph,
            5: builder.step_5_generate_extended_data,
            6: builder.step_6_start_qa_system,
            7: builder.step_7_deep_relation_extract
        }
        
        if args.step in steps:
            steps[args.step]()
        else:
            print(f"错误: 步骤编号必须在 1-7 之间")
    else:
        # 运行全部步骤 (强制要求不跳过爬取)
        builder.run_all(skip_crawl=False)


if __name__ == "__main__":
    main()
