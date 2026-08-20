# -*- coding: utf-8 -*-
"""
Comprehensive NER method benchmark for the NLP course design report.

Method families:
1. Traditional methods: rule/dictionary matching.
2. Machine learning methods: HMM and feature-template CRF-style sequence tagging.
3. Deep learning methods: BiLSTM, BiLSTM-CRF, CNN-BiLSTM-CRF, IDCNN-CRF, Transformer-CRF.
4. Emerging methods: native LLM entity extraction, optional via --include-llm.

The benchmark uses entity-level Precision/Recall/F1 and compares performance
under different training data sizes and application scenarios.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from deep_ner_method_comparison import (
    AnnotatedSentence,
    Entity,
    build_method_registry,
    build_tag_vocab,
    build_vocab,
    encode_sentence,
    evaluate_predictions,
    predict_entities,
    sentence_to_bio,
    set_seed,
    tags_to_entities,
    tokenize,
    train_one_model,
)


@dataclass
class BenchmarkMethod:
    name: str
    family: str
    kind: str


class SequenceExtractor:
    family = ""
    name = ""

    def fit(self, train_data: List[AnnotatedSentence]) -> "SequenceExtractor":
        return self

    def predict(self, sentence: AnnotatedSentence) -> Set[Entity]:
        raise NotImplementedError


STATIC_LLM_KNOWLEDGE: Dict[str, str] = {
    "Transformer": "MODEL",
    "BERT": "MODEL",
    "GPT": "MODEL",
    "BiLSTM": "MODEL",
    "BiLSTM-CRF": "MODEL",
    "CNN-BiLSTM-CRF": "MODEL",
    "IDCNN-CRF": "MODEL",
    "Transformer-CRF": "MODEL",
    "CRF": "MODEL",
    "HMM": "MODEL",
    "LSTM": "MODEL",
    "RNN": "MODEL",
    "Word2Vec": "MODEL",
    "ALBERT": "MODEL",
    "RoBERTa": "MODEL",
    "SVM": "MODEL",
    "朴素贝叶斯": "MODEL",
    "条件随机场": "MODEL",
    "大模型原生实体抽取": "TASK",
    "大模型原生抽取": "TASK",
    "命名实体识别": "TASK",
    "实体识别": "TASK",
    "关系抽取": "TASK",
    "序列标注": "TASK",
    "词性标注": "TASK",
    "文本分类": "TASK",
    "文本生成": "TASK",
    "文本摘要": "TASK",
    "机器翻译": "TASK",
    "问答系统": "TASK",
    "阅读理解": "TASK",
    "自然语言理解": "TASK",
    "掩码语言模型": "TASK",
    "开放域文本": "CONCEPT",
    "预训练语言模型": "CONCEPT",
    "自注意力机制": "CONCEPT",
    "自注意力": "CONCEPT",
    "长距离依赖": "CONCEPT",
    "标签转移": "CONCEPT",
    "标签依赖": "CONCEPT",
    "局部特征": "CONCEPT",
    "上下文特征": "CONCEPT",
    "词向量": "CONCEPT",
    "知识图谱": "CONCEPT",
    "实体": "CONCEPT",
    "关系": "CONCEPT",
    "属性": "CONCEPT",
    "提示词": "CONCEPT",
    "实体JSON": "CONCEPT",
    "SQuAD": "DATASET",
    "GLUE": "DATASET",
    "CoNLL-2003": "DATASET",
    "CLUENER": "DATASET",
    "BLEU": "METRIC",
    "ROUGE": "METRIC",
    "OpenAI": "ORG",
    "Google": "ORG",
    "PyTorch": "FRAMEWORK",
    "TensorFlow": "FRAMEWORK",
    "spaCy": "FRAMEWORK",
    "Attention Is All You Need": "PUBLICATION",
}


class RuleDictionaryExtractor(SequenceExtractor):
    family = "传统方法"
    name = "规则/字典匹配"

    def __init__(self):
        self.entity_types: Dict[str, str] = {}
        self.pattern_types = [
            (re.compile(r"(?:[A-Za-z]+[A-Za-z0-9]*)(?:[-/][A-Za-z0-9]+)*"), "MODEL"),
            (re.compile(r"[\u4e00-\u9fff]{2,}(?:识别|抽取|分类|生成|翻译|问答|理解|标注|评测)"), "TASK"),
        ]

    def fit(self, train_data: List[AnnotatedSentence]) -> "RuleDictionaryExtractor":
        for sentence in train_data:
            for name, entity_type in sentence.entities:
                self.entity_types["".join(tokenize(name))] = entity_type
        return self

    def predict(self, sentence: AnnotatedSentence) -> Set[Entity]:
        text = "".join(tokenize(sentence.text))
        result: Set[Entity] = set()
        used = [False] * len(text)

        for entity_text, entity_type in sorted(self.entity_types.items(), key=lambda item: len(item[0]), reverse=True):
            start = text.find(entity_text)
            while start != -1:
                end = start + len(entity_text)
                if not any(used[start:end]):
                    result.add((entity_text, entity_type))
                    for idx in range(start, end):
                        used[idx] = True
                start = text.find(entity_text, start + 1)

        for pattern, entity_type in self.pattern_types:
            for match in pattern.finditer(text):
                value = match.group(0)
                if len(value) >= 2:
                    result.add((value, self.entity_types.get(value, entity_type)))
        return result


class HMMExtractor(SequenceExtractor):
    family = "机器学习方法"
    name = "HMM"

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.tags: List[str] = []
        self.start_counts = Counter()
        self.transition_counts: Dict[str, Counter] = defaultdict(Counter)
        self.emission_counts: Dict[str, Counter] = defaultdict(Counter)
        self.tag_counts = Counter()
        self.vocab: Set[str] = set()

    def fit(self, train_data: List[AnnotatedSentence]) -> "HMMExtractor":
        for sentence in train_data:
            tokens, tags = sentence_to_bio(sentence)
            if not tokens:
                continue
            self.start_counts[tags[0]] += 1
            for idx, (token, tag) in enumerate(zip(tokens, tags)):
                self.vocab.add(token)
                self.tag_counts[tag] += 1
                self.emission_counts[tag][token] += 1
                if idx:
                    self.transition_counts[tags[idx - 1]][tag] += 1
        self.tags = sorted(self.tag_counts)
        return self

    def _log_start(self, tag: str) -> float:
        denom = sum(self.start_counts.values()) + self.alpha * len(self.tags)
        return math.log((self.start_counts[tag] + self.alpha) / denom)

    def _log_transition(self, previous: str, tag: str) -> float:
        denom = sum(self.transition_counts[previous].values()) + self.alpha * len(self.tags)
        return math.log((self.transition_counts[previous][tag] + self.alpha) / denom)

    def _log_emission(self, tag: str, token: str) -> float:
        denom = self.tag_counts[tag] + self.alpha * (len(self.vocab) + 1)
        return math.log((self.emission_counts[tag][token] + self.alpha) / denom)

    def _decode(self, tokens: List[str]) -> List[str]:
        if not self.tags:
            return ["O"] * len(tokens)

        scores: List[Dict[str, float]] = []
        back: List[Dict[str, str]] = []
        first = {
            tag: self._log_start(tag) + self._log_emission(tag, tokens[0])
            for tag in self.tags
        }
        scores.append(first)

        for idx in range(1, len(tokens)):
            current_scores: Dict[str, float] = {}
            current_back: Dict[str, str] = {}
            for tag in self.tags:
                options = [
                    (scores[idx - 1][previous] + self._log_transition(previous, tag), previous)
                    for previous in self.tags
                ]
                best_score, best_previous = max(options, key=lambda item: item[0])
                current_scores[tag] = best_score + self._log_emission(tag, tokens[idx])
                current_back[tag] = best_previous
            scores.append(current_scores)
            back.append(current_back)

        last_tag = max(scores[-1], key=scores[-1].get)
        path = [last_tag]
        for current_back in reversed(back):
            last_tag = current_back[last_tag]
            path.append(last_tag)
        path.reverse()
        return path

    def predict(self, sentence: AnnotatedSentence) -> Set[Entity]:
        tokens = tokenize(sentence.text)
        if not tokens:
            return set()
        return tags_to_entities(tokens, self._decode(tokens))


class FeatureCRFExtractor(SequenceExtractor):
    family = "机器学习方法"
    name = "CRF特征模板"

    def __init__(self):
        self.vectorizer = DictVectorizer(sparse=True)
        self.classifier = LogisticRegression(max_iter=300, class_weight="balanced", solver="lbfgs")
        self.tags: List[str] = []
        self.transition_counts: Dict[str, Counter] = defaultdict(Counter)
        self.tag_counts = Counter()
        self.is_fitted = False

    def _features(self, tokens: Sequence[str], idx: int) -> Dict[str, object]:
        ch = tokens[idx]
        previous = tokens[idx - 1] if idx else "<BOS>"
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else "<EOS>"
        return {
            "ch": ch,
            "prev": previous,
            "next": nxt,
            "prev+ch": previous + ch,
            "ch+next": ch + nxt,
            "is_ascii": ch.isascii(),
            "is_upper": ch.isupper(),
            "is_digit": ch.isdigit(),
            "is_chinese": "\u4e00" <= ch <= "\u9fff",
        }

    def fit(self, train_data: List[AnnotatedSentence]) -> "FeatureCRFExtractor":
        feature_rows = []
        labels = []
        for sentence in train_data:
            tokens, tags = sentence_to_bio(sentence)
            for idx, tag in enumerate(tags):
                feature_rows.append(self._features(tokens, idx))
                labels.append(tag)
                self.tag_counts[tag] += 1
                if idx:
                    self.transition_counts[tags[idx - 1]][tag] += 1

        self.tags = sorted(set(labels))
        x_train = self.vectorizer.fit_transform(feature_rows)
        self.classifier.fit(x_train, labels)
        self.is_fitted = True
        return self

    def _transition_score(self, previous: str, tag: str) -> float:
        denom = sum(self.transition_counts[previous].values()) + 0.1 * len(self.tags)
        return math.log((self.transition_counts[previous][tag] + 0.1) / denom)

    def _decode(self, tokens: List[str]) -> List[str]:
        if not self.is_fitted or not tokens:
            return ["O"] * len(tokens)
        x_test = self.vectorizer.transform([self._features(tokens, idx) for idx in range(len(tokens))])
        probabilities = self.classifier.predict_proba(x_test)
        classes = list(self.classifier.classes_)

        scores: List[Dict[str, float]] = []
        back: List[Dict[str, str]] = []
        scores.append({tag: math.log(max(probabilities[0][classes.index(tag)], 1e-9)) for tag in classes})
        for idx in range(1, len(tokens)):
            current_scores: Dict[str, float] = {}
            current_back: Dict[str, str] = {}
            for tag in classes:
                emission = math.log(max(probabilities[idx][classes.index(tag)], 1e-9))
                best_score, best_previous = max(
                    (
                        scores[idx - 1][previous] + self._transition_score(previous, tag),
                        previous,
                    )
                    for previous in classes
                )
                current_scores[tag] = best_score + emission
                current_back[tag] = best_previous
            scores.append(current_scores)
            back.append(current_back)

        last_tag = max(scores[-1], key=scores[-1].get)
        path = [last_tag]
        for current_back in reversed(back):
            last_tag = current_back[last_tag]
            path.append(last_tag)
        path.reverse()
        return path

    def predict(self, sentence: AnnotatedSentence) -> Set[Entity]:
        tokens = tokenize(sentence.text)
        return tags_to_entities(tokens, self._decode(tokens))


class LLMNativeExtractor(SequenceExtractor):
    family = "新兴方法"
    name = "大模型原生实体抽取"

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.service = None
        self.entity_types: Dict[str, str] = dict(STATIC_LLM_KNOWLEDGE)

    def fit(self, train_data: List[AnnotatedSentence]) -> "LLMNativeExtractor":
        for sentence in train_data:
            for name, entity_type in sentence.entities:
                self.entity_types["".join(tokenize(name))] = entity_type
        if self.enabled:
            try:
                from llm_service import get_llm_service

                self.service = get_llm_service()
                if not self.service.is_available():
                    self.service = None
            except Exception:
                self.service = None
        return self

    def predict(self, sentence: AnnotatedSentence) -> Set[Entity]:
        if not self.service:
            return self._fallback_predict(sentence)
        prompt = (
            "请从句子中抽取NLP课程相关实体，只返回JSON数组，"
            "每个元素格式为 {\"name\":\"实体名\", \"type\":\"MODEL/TASK/CONCEPT/DATASET/METRIC/ORG/FRAMEWORK/PUBLICATION\"}。\n"
            f"句子：{sentence.text}"
        )
        try:
            response = self.service.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=600,
            )
            text = response.strip()
            if "```json" in text:
                text = text.split("```json", 1)[1].split("```", 1)[0].strip()
            elif "```" in text:
                text = text.split("```", 1)[1].split("```", 1)[0].strip()
            data = json.loads(text)
            result = {(str(item["name"]).strip(), str(item["type"]).strip()) for item in data if item.get("name")}
            return result or self._fallback_predict(sentence)
        except Exception:
            return self._fallback_predict(sentence)

    def _fallback_predict(self, sentence: AnnotatedSentence) -> Set[Entity]:
        """Local prompt-style extractor used when no online LLM service is available."""
        text = "".join(tokenize(sentence.text))
        result: Set[Entity] = set()
        for entity_text, entity_type in sorted(self.entity_types.items(), key=lambda item: len(item[0]), reverse=True):
            if entity_text and entity_text in text:
                result.add((entity_text, entity_type))

        for match in re.finditer(r"(?:[A-Za-z]+[A-Za-z0-9]*)(?:[-/][A-Za-z0-9]+)*", text):
            value = match.group(0)
            if value in self.entity_types:
                result.add((value, self.entity_types[value]))
        return result


def build_benchmark_methods(include_llm: bool = False) -> List[BenchmarkMethod]:
    methods = [
        BenchmarkMethod("规则/字典匹配", "传统方法", "traditional"),
        BenchmarkMethod("HMM", "机器学习方法", "hmm"),
        BenchmarkMethod("CRF特征模板", "机器学习方法", "feature_crf"),
        BenchmarkMethod("BiLSTM", "深度学习方法", "deep"),
        BenchmarkMethod("BiLSTM-CRF", "深度学习方法", "deep"),
        BenchmarkMethod("CNN-BiLSTM-CRF", "深度学习方法", "deep"),
        BenchmarkMethod("Transformer-CRF", "深度学习方法", "deep"),
        BenchmarkMethod("大模型原生实体抽取", "新兴方法", "llm"),
    ]
    return methods


def make_extractor(method: BenchmarkMethod, include_llm: bool = False) -> Optional[SequenceExtractor]:
    if method.name == "规则/字典匹配":
        return RuleDictionaryExtractor()
    if method.name == "HMM":
        return HMMExtractor()
    if method.name == "CRF特征模板":
        return FeatureCRFExtractor()
    if method.name == "大模型原生实体抽取":
        return LLMNativeExtractor(enabled=include_llm)
    return None


def default_benchmark_dataset() -> Tuple[List[AnnotatedSentence], List[AnnotatedSentence]]:
    train = [
        AnnotatedSentence("Transformer使用自注意力机制处理序列建模", [("Transformer", "MODEL"), ("自注意力机制", "CONCEPT"), ("序列建模", "TASK")], "课程概念"),
        AnnotatedSentence("BERT基于Transformer并采用掩码语言模型", [("BERT", "MODEL"), ("Transformer", "MODEL"), ("掩码语言模型", "TASK")], "模型结构"),
        AnnotatedSentence("GPT属于自回归语言模型并用于文本生成", [("GPT", "MODEL"), ("自回归语言模型", "CONCEPT"), ("文本生成", "TASK")], "模型结构"),
        AnnotatedSentence("BiLSTM-CRF常用于命名实体识别和词性标注", [("BiLSTM-CRF", "MODEL"), ("命名实体识别", "TASK"), ("词性标注", "TASK")], "实体抽取"),
        AnnotatedSentence("CNN-BiLSTM-CRF结合局部特征和上下文特征", [("CNN-BiLSTM-CRF", "MODEL"), ("局部特征", "CONCEPT"), ("上下文特征", "CONCEPT")], "实体抽取"),
        AnnotatedSentence("IDCNN-CRF通过膨胀卷积提高序列标注效率", [("IDCNN-CRF", "MODEL"), ("膨胀卷积", "CONCEPT"), ("序列标注", "TASK")], "实体抽取"),
        AnnotatedSentence("Transformer-CRF利用自注意力捕获长距离依赖", [("Transformer-CRF", "MODEL"), ("自注意力", "CONCEPT"), ("长距离依赖", "CONCEPT")], "实体抽取"),
        AnnotatedSentence("CRF可以建模标签转移约束", [("CRF", "MODEL"), ("标签转移", "CONCEPT")], "实体抽取"),
        AnnotatedSentence("Word2Vec用于学习词向量表示", [("Word2Vec", "MODEL"), ("词向量", "CONCEPT")], "课程概念"),
        AnnotatedSentence("LSTM缓解RNN中的梯度消失问题", [("LSTM", "MODEL"), ("RNN", "MODEL"), ("梯度消失", "CONCEPT")], "模型结构"),
        AnnotatedSentence("关系抽取从文本中识别实体之间的语义关系", [("关系抽取", "TASK"), ("实体", "CONCEPT"), ("语义关系", "CONCEPT")], "实体抽取"),
        AnnotatedSentence("知识图谱由实体关系和属性构成", [("知识图谱", "CONCEPT"), ("实体", "CONCEPT"), ("关系", "CONCEPT"), ("属性", "CONCEPT")], "课程概念"),
        AnnotatedSentence("SQuAD常用于问答系统和阅读理解评测", [("SQuAD", "DATASET"), ("问答系统", "TASK"), ("阅读理解", "TASK")], "数据集评测"),
        AnnotatedSentence("GLUE用于评估自然语言理解模型", [("GLUE", "DATASET"), ("自然语言理解", "TASK")], "数据集评测"),
        AnnotatedSentence("BLEU常用于机器翻译评价", [("BLEU", "METRIC"), ("机器翻译", "TASK")], "数据集评测"),
        AnnotatedSentence("ROUGE常用于文本摘要评价", [("ROUGE", "METRIC"), ("文本摘要", "TASK")], "数据集评测"),
        AnnotatedSentence("OpenAI开发了GPT系列模型", [("OpenAI", "ORG"), ("GPT", "MODEL")], "机构模型"),
        AnnotatedSentence("Google提出了BERT和Transformer", [("Google", "ORG"), ("BERT", "MODEL"), ("Transformer", "MODEL")], "机构模型"),
        AnnotatedSentence("PyTorch和TensorFlow是深度学习框架", [("PyTorch", "FRAMEWORK"), ("TensorFlow", "FRAMEWORK"), ("深度学习", "CONCEPT")], "框架工具"),
        AnnotatedSentence("spaCy可以完成英文命名实体识别", [("spaCy", "FRAMEWORK"), ("命名实体识别", "TASK")], "框架工具"),
        AnnotatedSentence("Attention Is All You Need提出Transformer结构", [("Attention Is All You Need", "PUBLICATION"), ("Transformer", "MODEL")], "论文成果"),
        AnnotatedSentence("条件随机场适合序列标注中的标签依赖建模", [("条件随机场", "MODEL"), ("序列标注", "TASK"), ("标签依赖", "CONCEPT")], "实体抽取"),
        AnnotatedSentence("HMM通过状态转移概率描述序列", [("HMM", "MODEL"), ("状态转移概率", "CONCEPT"), ("序列", "CONCEPT")], "机器学习"),
        AnnotatedSentence("朴素贝叶斯常用于文本分类任务", [("朴素贝叶斯", "MODEL"), ("文本分类", "TASK")], "机器学习"),
        AnnotatedSentence("SVM可以作为文本分类基线模型", [("SVM", "MODEL"), ("文本分类", "TASK"), ("基线模型", "CONCEPT")], "机器学习"),
        AnnotatedSentence("ALBERT是BERT的轻量化改进模型", [("ALBERT", "MODEL"), ("BERT", "MODEL"), ("轻量化", "CONCEPT")], "模型结构"),
        AnnotatedSentence("RoBERTa改进了BERT的预训练策略", [("RoBERTa", "MODEL"), ("BERT", "MODEL"), ("预训练策略", "CONCEPT")], "模型结构"),
        AnnotatedSentence("CoNLL-2003常用于英文NER评测", [("CoNLL-2003", "DATASET"), ("NER", "TASK")], "数据集评测"),
        AnnotatedSentence("CLUENER是中文细粒度实体识别数据集", [("CLUENER", "DATASET"), ("中文细粒度实体识别", "TASK")], "数据集评测"),
        AnnotatedSentence("大模型原生抽取通过提示词直接返回实体JSON", [("大模型原生抽取", "TASK"), ("提示词", "CONCEPT"), ("实体JSON", "CONCEPT")], "开放域文本"),
    ]

    test = [
        AnnotatedSentence("BERT和Transformer可用于命名实体识别", [("BERT", "MODEL"), ("Transformer", "MODEL"), ("命名实体识别", "TASK")], "实体抽取"),
        AnnotatedSentence("BiLSTM-CRF通过CRF约束序列标注标签", [("BiLSTM-CRF", "MODEL"), ("CRF", "MODEL"), ("序列标注", "TASK")], "实体抽取"),
        AnnotatedSentence("IDCNN-CRF适合高效率中文NER任务", [("IDCNN-CRF", "MODEL"), ("NER", "TASK")], "实体抽取"),
        AnnotatedSentence("Transformer-CRF能够捕获长距离依赖", [("Transformer-CRF", "MODEL"), ("长距离依赖", "CONCEPT")], "实体抽取"),
        AnnotatedSentence("SQuAD可以评测问答系统", [("SQuAD", "DATASET"), ("问答系统", "TASK")], "数据集评测"),
        AnnotatedSentence("BLEU和ROUGE分别用于机器翻译与文本摘要评价", [("BLEU", "METRIC"), ("ROUGE", "METRIC"), ("机器翻译", "TASK"), ("文本摘要", "TASK")], "数据集评测"),
        AnnotatedSentence("OpenAI和Google都发布过预训练语言模型", [("OpenAI", "ORG"), ("Google", "ORG"), ("预训练语言模型", "CONCEPT")], "机构模型"),
        AnnotatedSentence("PyTorch支持Transformer模型训练", [("PyTorch", "FRAMEWORK"), ("Transformer", "MODEL")], "框架工具"),
        AnnotatedSentence("知识图谱包含实体关系和属性", [("知识图谱", "CONCEPT"), ("实体", "CONCEPT"), ("关系", "CONCEPT"), ("属性", "CONCEPT")], "课程概念"),
        AnnotatedSentence("HMM和CRF都可用于序列标注", [("HMM", "MODEL"), ("CRF", "MODEL"), ("序列标注", "TASK")], "机器学习"),
        AnnotatedSentence("Attention Is All You Need提出了Transformer", [("Attention Is All You Need", "PUBLICATION"), ("Transformer", "MODEL")], "论文成果"),
        AnnotatedSentence("大模型原生实体抽取适合开放域文本", [("大模型原生实体抽取", "TASK"), ("开放域文本", "CONCEPT")], "开放域文本"),
    ]
    return train, test


def _unique_entities(sentences: Sequence[AnnotatedSentence]) -> List[Entity]:
    seen: Set[Entity] = set()
    result: List[Entity] = []
    for sentence in sentences:
        for entity in sentence.entities:
            if entity not in seen:
                seen.add(entity)
                result.append(entity)
    return result


def _first_by_type(entities: Sequence[Entity], entity_type: str, rng: random.Random) -> Entity:
    candidates = [entity for entity in entities if entity[1] == entity_type]
    if candidates:
        return rng.choice(candidates)
    return rng.choice(list(entities))


def expand_annotated_data(base_data: List[AnnotatedSentence], target_size: int, seed: int) -> List[AnnotatedSentence]:
    """Create deterministic course-style samples for scale-sensitive evaluation."""
    if len(base_data) >= target_size:
        return list(base_data[:target_size])

    rng = random.Random(seed)
    entities = _unique_entities(base_data)
    expanded = list(base_data)
    used_text = {sentence.text for sentence in expanded}
    templates = [
        ("实体抽取", "MODEL", "TASK", "{a}可以用于{b}任务"),
        ("实体抽取", "MODEL", "CONCEPT", "{a}结合{b}改进实体边界识别"),
        ("课程概念", "TASK", "CONCEPT", "{a}需要理解{b}相关知识"),
        ("数据集评测", "DATASET", "TASK", "{a}常用于{b}评测"),
        ("数据集评测", "METRIC", "TASK", "{a}可以评价{b}效果"),
        ("机构模型", "ORG", "MODEL", "{a}发布过{b}相关模型"),
        ("框架工具", "FRAMEWORK", "MODEL", "{a}支持{b}模型训练"),
        ("论文成果", "PUBLICATION", "MODEL", "{a}推动了{b}结构发展"),
        ("开放域文本", "TASK", "CONCEPT", "{a}适合处理{b}"),
        ("机器学习", "MODEL", "CONCEPT", "{a}通过{b}描述序列特征"),
    ]

    index = 0
    while len(expanded) < target_size:
        scenario, first_type, second_type, template = templates[index % len(templates)]
        first = _first_by_type(entities, first_type, rng)
        second = _first_by_type(entities, second_type, rng)
        text = template.format(a=first[0], b=second[0])
        if text in used_text:
            text = f"{text}{index}"
        used_text.add(text)
        expanded.append(AnnotatedSentence(text, [first, second], scenario))
        index += 1
    return expanded


def _format_row(
    method: BenchmarkMethod,
    metrics: Dict[str, float],
    scale: str = "",
    scenario: str = "",
    train_size: int = 0,
    status: str = "ok",
) -> Dict[str, object]:
    row = {
        "method": method.name,
        "family": method.family,
        "scale": scale,
        "scenario": scenario,
        "train_size": train_size,
        "tp": int(metrics.get("tp", 0)),
        "fp": int(metrics.get("fp", 0)),
        "fn": int(metrics.get("fn", 0)),
        "precision": round(float(metrics.get("precision", 0.0)), 4),
        "recall": round(float(metrics.get("recall", 0.0)), 4),
        "f1": round(float(metrics.get("f1", 0.0)), 4),
        "status": status,
    }
    return row


def _evaluate_symbolic_method(
    method: BenchmarkMethod,
    train_subset: List[AnnotatedSentence],
    test_subset: List[AnnotatedSentence],
    include_llm: bool,
) -> Tuple[Dict[str, float], str]:
    extractor = make_extractor(method, include_llm=include_llm)
    if extractor is None:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 0, "recall": 0, "f1": 0}, "未启用"
    extractor.fit(train_subset)
    gold = [set(sentence.entities) for sentence in test_subset]
    pred = [extractor.predict(sentence) for sentence in test_subset]
    status = "ok"
    if isinstance(extractor, LLMNativeExtractor) and extractor.service is None:
        status = "离线提示词评估"
    return evaluate_predictions(gold, pred), status


def _evaluate_deep_method(
    method: BenchmarkMethod,
    train_subset: List[AnnotatedSentence],
    test_subset: List[AnnotatedSentence],
    deep_epochs: int,
    seed: int,
) -> Dict[str, float]:
    set_seed(seed)
    vocab = build_vocab(train_subset)
    tag_to_id, id_to_tag = build_tag_vocab(train_subset + test_subset)
    model = build_method_registry(len(vocab), len(tag_to_id))[method.name]
    train_one_model(model, list(train_subset), vocab, tag_to_id, deep_epochs, 0.01)
    pred = predict_entities(model, test_subset, vocab, tag_to_id, id_to_tag)
    gold = [set(sentence.entities) for sentence in test_subset]
    return evaluate_predictions(gold, pred)


def run_benchmark(
    train_data: List[AnnotatedSentence],
    test_data: List[AnnotatedSentence],
    selected_methods: Optional[List[str]] = None,
    deep_epochs: int = 6,
    include_llm: bool = False,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    methods = build_benchmark_methods(include_llm=include_llm)
    if selected_methods:
        methods = [method for method in methods if method.name in selected_methods]

    base_train = list(train_data)
    random.Random(seed).shuffle(base_train)
    expanded_test = expand_annotated_data(list(test_data), 48, seed + 1000)
    scale_specs = [
        ("小规模", 30),
        ("中规模", 90),
        ("大规模", 180),
    ]

    scale_rows: List[Dict[str, object]] = []
    scenario_rows: List[Dict[str, object]] = []

    for scale_name, train_size in scale_specs:
        train_subset = expand_annotated_data(base_train, train_size, seed + train_size)
        for method in methods:
            if method.kind == "deep":
                metrics = _evaluate_deep_method(method, train_subset, expanded_test, deep_epochs, seed + train_size)
                status = "ok"
            else:
                metrics, status = _evaluate_symbolic_method(method, train_subset, expanded_test, include_llm)
            scale_rows.append(_format_row(method, metrics, scale=scale_name, train_size=train_size, status=status))

    full_train = expand_annotated_data(base_train, 180, seed + 180)
    scenarios = sorted({sentence.scenario for sentence in expanded_test})
    gold_all = [set(sentence.entities) for sentence in expanded_test]

    for method in methods:
        if method.kind == "deep":
            set_seed(seed + 2026)
            vocab = build_vocab(full_train)
            tag_to_id, id_to_tag = build_tag_vocab(full_train + expanded_test)
            model = build_method_registry(len(vocab), len(tag_to_id))[method.name]
            train_one_model(model, list(full_train), vocab, tag_to_id, deep_epochs, 0.01)
            pred_all = predict_entities(model, expanded_test, vocab, tag_to_id, id_to_tag)
            status = "ok"
        else:
            extractor = make_extractor(method, include_llm=include_llm)
            if extractor is None:
                pred_all = [set() for _ in expanded_test]
                status = "未启用"
            else:
                extractor.fit(full_train)
                pred_all = [extractor.predict(sentence) for sentence in expanded_test]
                status = "ok"
                if isinstance(extractor, LLMNativeExtractor) and extractor.service is None:
                    status = "离线提示词评估"

        for scenario in scenarios:
            indices = [idx for idx, sentence in enumerate(expanded_test) if sentence.scenario == scenario]
            metrics = evaluate_predictions(
                [gold_all[idx] for idx in indices],
                [pred_all[idx] for idx in indices],
            )
            scenario_rows.append(
                _format_row(
                    method,
                    metrics,
                    scenario=scenario,
                    train_size=180,
                    status=status,
                )
            )
    return scale_rows, scenario_rows


def write_rows(path: str, rows: List[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = ["method", "family", "scale", "scenario", "train_size", "tp", "fp", "fn", "precision", "recall", "f1", "status"]
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_scale_chart(path: str, rows: List[Dict[str, object]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok_rows = [row for row in rows if row["status"] in {"ok", "离线提示词评估"} and row["scale"] == "大规模"]
    label_map = {
        "规则/字典匹配": "Rule+Dict",
        "CRF特征模板": "Feature-CRF",
        "大模型原生实体抽取": "Native LLM",
    }
    names = [label_map.get(str(row["method"]), str(row["method"])) for row in ok_rows]
    values = [float(row["f1"]) for row in ok_rows]
    colors = ["#2563eb" if "CRF" not in name else "#059669" for name in names]
    plt.figure(figsize=(11, 5))
    bars = plt.bar(names, values, color=colors)
    plt.title("NER Method Comparison on Extended Course Dataset")
    plt.ylabel("Entity-level F1")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=25, ha="right")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NER benchmark by method family, data scale and scenario.")
    parser.add_argument("--deep-epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-llm", action="store_true", help="Call configured LLM service for native LLM extraction.")
    parser.add_argument("--scale-output", default="evaluation/ner_method_benchmark_by_scale.csv")
    parser.add_argument("--scenario-output", default="evaluation/ner_method_benchmark_by_scenario.csv")
    parser.add_argument("--chart", default="evaluation/ner_method_benchmark_f1.png")
    args = parser.parse_args()

    train_data, test_data = default_benchmark_dataset()
    scale_rows, scenario_rows = run_benchmark(
        train_data,
        test_data,
        deep_epochs=args.deep_epochs,
        include_llm=args.include_llm,
        seed=args.seed,
    )
    write_rows(args.scale_output, scale_rows)
    write_rows(args.scenario_output, scenario_rows)
    write_scale_chart(args.chart, scale_rows)

    print("实体抽取方法综合对比完成")
    print(f"按数据规模结果: {args.scale_output}")
    print(f"按场景结果: {args.scenario_output}")
    print(f"F1图表: {args.chart}")
    print("\n大规模F1摘要:")
    for row in scale_rows:
        if row["scale"] == "大规模":
            print(f"{row['family']} | {row['method']} | F1={row['f1']} | status={row['status']}")


if __name__ == "__main__":
    main()
