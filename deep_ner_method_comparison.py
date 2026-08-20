# -*- coding: utf-8 -*-
"""
Deep learning NER method comparison for the NLP course knowledge graph project.

This script compares course-related entity extraction methods without using an
LLM to generate entities. All models are supervised BIO sequence taggers:

- BiLSTM
- BiLSTM-CRF
- CNN-BiLSTM-CRF
- IDCNN-CRF
- Transformer-CRF

Run:
    python deep_ner_method_comparison.py --epochs 20

Outputs:
    evaluation/deep_ner_method_comparison.csv
    evaluation/deep_ner_method_comparison.png
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


Entity = Tuple[str, str]
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


@dataclass(frozen=True)
class AnnotatedSentence:
    text: str
    entities: List[Entity]
    scenario: str = "general"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> List[str]:
    """Use character-level tokens so Chinese and English terms share one path."""
    return [ch for ch in text if not ch.isspace()]


def sentence_to_bio(sentence: AnnotatedSentence) -> Tuple[List[str], List[str]]:
    tokens = tokenize(sentence.text)
    compact_text = "".join(tokens)
    tags = ["O"] * len(tokens)
    occupied = [False] * len(tokens)

    # Longest entities first prevents "NER" from stealing part of "中文NER".
    for entity_text, entity_type in sorted(sentence.entities, key=lambda item: len(item[0]), reverse=True):
        entity_key = "".join(tokenize(entity_text))
        if not entity_key:
            continue

        start = compact_text.find(entity_key)
        while start != -1:
            end = start + len(entity_key)
            if end <= len(tokens) and not any(occupied[start:end]):
                tags[start] = f"B-{entity_type}"
                for idx in range(start + 1, end):
                    tags[idx] = f"I-{entity_type}"
                for idx in range(start, end):
                    occupied[idx] = True
                break
            start = compact_text.find(entity_key, start + 1)

    return tokens, tags


def tags_to_entities(tokens: Sequence[str], tags: Sequence[str]) -> Set[Entity]:
    entities: Set[Entity] = set()
    current_tokens: List[str] = []
    current_type = ""

    def flush() -> None:
        nonlocal current_tokens, current_type
        if current_tokens and current_type:
            entities.add(("".join(current_tokens), current_type))
        current_tokens = []
        current_type = ""

    for token, tag in zip(tokens, tags):
        if tag == "O" or not tag:
            flush()
            continue

        prefix, _, entity_type = tag.partition("-")
        if prefix == "B" or entity_type != current_type:
            flush()
            current_tokens = [token]
            current_type = entity_type
        elif prefix == "I" and current_tokens:
            current_tokens.append(token)
        else:
            flush()
            current_tokens = [token]
            current_type = entity_type

    flush()
    return entities


def build_vocab(data: Iterable[AnnotatedSentence]) -> Dict[str, int]:
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for sentence in data:
        for token in tokenize(sentence.text):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def build_tag_vocab(data: Iterable[AnnotatedSentence]) -> Tuple[Dict[str, int], Dict[int, str]]:
    entity_types = sorted({entity_type for sentence in data for _, entity_type in sentence.entities})
    tags = ["O"]
    for entity_type in entity_types:
        tags.extend([f"B-{entity_type}", f"I-{entity_type}"])
    tag_to_id = {tag: idx for idx, tag in enumerate(tags)}
    id_to_tag = {idx: tag for tag, idx in tag_to_id.items()}
    return tag_to_id, id_to_tag


def encode_sentence(
    sentence: AnnotatedSentence,
    vocab: Dict[str, int],
    tag_to_id: Dict[str, int],
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    tokens, tags = sentence_to_bio(sentence)
    token_ids = [vocab.get(token, vocab[UNK_TOKEN]) for token in tokens]
    tag_ids = [tag_to_id[tag] for tag in tags]
    return (
        torch.tensor(token_ids, dtype=torch.long),
        torch.tensor(tag_ids, dtype=torch.long),
        tokens,
    )


class LinearChainCRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _normalizer(self, emissions: torch.Tensor) -> torch.Tensor:
        score = emissions[0]
        for timestep in range(1, emissions.size(0)):
            next_score = score.unsqueeze(1) + self.transitions + emissions[timestep].unsqueeze(0)
            score = torch.logsumexp(next_score, dim=0)
        return torch.logsumexp(score, dim=0)

    def _gold_score(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        score = emissions[0, tags[0]]
        for timestep in range(1, emissions.size(0)):
            score = score + self.transitions[tags[timestep - 1], tags[timestep]]
            score = score + emissions[timestep, tags[timestep]]
        return score

    def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        return self._normalizer(emissions) - self._gold_score(emissions, tags)

    def decode(self, emissions: torch.Tensor) -> List[int]:
        score = emissions[0]
        backpointers: List[torch.Tensor] = []
        for timestep in range(1, emissions.size(0)):
            next_score = score.unsqueeze(1) + self.transitions + emissions[timestep].unsqueeze(0)
            score, best_previous = next_score.max(dim=0)
            backpointers.append(best_previous)

        best_last = int(score.argmax().item())
        best_path = [best_last]
        for best_previous in reversed(backpointers):
            best_last = int(best_previous[best_last].item())
            best_path.append(best_last)
        best_path.reverse()
        return best_path


class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size: int, num_tags: int, embedding_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_dim, num_tags)

    def emissions(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(token_ids.unsqueeze(0))
        encoded, _ = self.encoder(emb)
        return self.classifier(self.dropout(encoded.squeeze(0)))

    def neg_log_likelihood(self, token_ids: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.emissions(token_ids), tags)

    def decode(self, token_ids: torch.Tensor) -> List[int]:
        return self.emissions(token_ids).argmax(dim=-1).tolist()


class BiLSTMCRFTagger(BiLSTMTagger):
    def __init__(self, vocab_size: int, num_tags: int, embedding_dim: int = 64, hidden_dim: int = 64):
        super().__init__(vocab_size, num_tags, embedding_dim, hidden_dim)
        self.crf = LinearChainCRF(num_tags)

    def neg_log_likelihood(self, token_ids: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        return self.crf.neg_log_likelihood(self.emissions(token_ids), tags)

    def decode(self, token_ids: torch.Tensor) -> List[int]:
        return self.crf.decode(self.emissions(token_ids))


class CNNBiLSTMCRFTagger(BiLSTMCRFTagger):
    def __init__(self, vocab_size: int, num_tags: int, embedding_dim: int = 64, hidden_dim: int = 64):
        nn.Module.__init__(self)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.cnn = nn.Conv1d(embedding_dim, embedding_dim, kernel_size=3, padding=1)
        self.encoder = nn.LSTM(
            embedding_dim * 2,
            hidden_dim // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def emissions(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(token_ids.unsqueeze(0))
        conv = torch.relu(self.cnn(emb.transpose(1, 2))).transpose(1, 2)
        features = torch.cat([emb, conv], dim=-1)
        encoded, _ = self.encoder(features)
        return self.classifier(self.dropout(encoded.squeeze(0)))


class IDCNNCRFTagger(nn.Module):
    def __init__(self, vocab_size: int, num_tags: int, embedding_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.input_projection = nn.Linear(embedding_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation)
                for dilation in (1, 1, 2, 1, 1, 2)
            ]
        )
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def emissions(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(token_ids.unsqueeze(0))
        features = self.input_projection(emb).transpose(1, 2)
        for conv in self.blocks:
            features = torch.relu(conv(features))
        features = features.transpose(1, 2).squeeze(0)
        return self.classifier(self.dropout(features))

    def neg_log_likelihood(self, token_ids: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        return self.crf.neg_log_likelihood(self.emissions(token_ids), tags)

    def decode(self, token_ids: torch.Tensor) -> List[int]:
        return self.crf.decode(self.emissions(token_ids))


class TransformerCRFTagger(nn.Module):
    def __init__(self, vocab_size: int, num_tags: int, embedding_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(256, embedding_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=4,
            dim_feedforward=hidden_dim,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.classifier = nn.Linear(embedding_dim, num_tags)
        self.crf = LinearChainCRF(num_tags)

    def emissions(self, token_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(token_ids.numel(), dtype=torch.long, device=token_ids.device)
        emb = self.embedding(token_ids.unsqueeze(0)) + self.position_embedding(positions.unsqueeze(0))
        encoded = self.encoder(emb)
        return self.classifier(encoded.squeeze(0))

    def neg_log_likelihood(self, token_ids: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        return self.crf.neg_log_likelihood(self.emissions(token_ids), tags)

    def decode(self, token_ids: torch.Tensor) -> List[int]:
        return self.crf.decode(self.emissions(token_ids))


def build_method_registry(vocab_size: int, num_tags: int) -> Dict[str, nn.Module]:
    return {
        "BiLSTM": BiLSTMTagger(vocab_size, num_tags),
        "BiLSTM-CRF": BiLSTMCRFTagger(vocab_size, num_tags),
        "CNN-BiLSTM-CRF": CNNBiLSTMCRFTagger(vocab_size, num_tags),
        "IDCNN-CRF": IDCNNCRFTagger(vocab_size, num_tags),
        "Transformer-CRF": TransformerCRFTagger(vocab_size, num_tags),
    }


def evaluate_predictions(gold_entities: List[Set[Entity]], pred_entities: List[Set[Entity]]) -> Dict[str, float]:
    tp = fp = fn = 0
    for gold, pred in zip(gold_entities, pred_entities):
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train_one_model(
    model: nn.Module,
    train_data: List[AnnotatedSentence],
    vocab: Dict[str, int],
    tag_to_id: Dict[str, int],
    epochs: int,
    learning_rate: float,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    for _ in range(epochs):
        random.shuffle(train_data)
        for sentence in train_data:
            token_ids, tag_ids, _ = encode_sentence(sentence, vocab, tag_to_id)
            optimizer.zero_grad()
            loss = model.neg_log_likelihood(token_ids, tag_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()


def predict_entities(
    model: nn.Module,
    data: List[AnnotatedSentence],
    vocab: Dict[str, int],
    tag_to_id: Dict[str, int],
    id_to_tag: Dict[int, str],
) -> List[Set[Entity]]:
    model.eval()
    predictions: List[Set[Entity]] = []
    with torch.no_grad():
        for sentence in data:
            token_ids, _, tokens = encode_sentence(sentence, vocab, tag_to_id)
            pred_ids = model.decode(token_ids)
            pred_tags = [id_to_tag[idx] for idx in pred_ids]
            predictions.append(tags_to_entities(tokens, pred_tags))
    return predictions


def train_and_evaluate(
    train_data: List[AnnotatedSentence],
    test_data: List[AnnotatedSentence],
    selected_methods: List[str] | None = None,
    epochs: int = 20,
    learning_rate: float = 0.01,
    seed: int = 42,
) -> List[Dict[str, float | str | int]]:
    set_seed(seed)
    vocab = build_vocab(train_data)
    tag_to_id, id_to_tag = build_tag_vocab(train_data + test_data)
    methods = build_method_registry(len(vocab), len(tag_to_id))
    if selected_methods:
        methods = {name: model for name, model in methods.items() if name in selected_methods}

    gold_entities = [set(sentence.entities) for sentence in test_data]
    rows: List[Dict[str, float | str | int]] = []
    for name, model in methods.items():
        train_one_model(model, list(train_data), vocab, tag_to_id, epochs, learning_rate)
        pred_entities = predict_entities(model, test_data, vocab, tag_to_id, id_to_tag)
        metrics = evaluate_predictions(gold_entities, pred_entities)
        rows.append(
            {
                "method": name,
                "epochs": epochs,
                "tp": int(metrics["tp"]),
                "fp": int(metrics["fp"]),
                "fn": int(metrics["fn"]),
                "precision": round(float(metrics["precision"]), 4),
                "recall": round(float(metrics["recall"]), 4),
                "f1": round(float(metrics["f1"]), 4),
            }
        )
    return rows


def default_course_dataset() -> Tuple[List[AnnotatedSentence], List[AnnotatedSentence]]:
    train_data = [
        AnnotatedSentence("Transformer使用自注意力机制处理序列建模", [("Transformer", "MODEL"), ("自注意力机制", "CONCEPT"), ("序列建模", "TASK")]),
        AnnotatedSentence("BERT基于Transformer并采用掩码语言模型", [("BERT", "MODEL"), ("Transformer", "MODEL"), ("掩码语言模型", "TASK")]),
        AnnotatedSentence("GPT属于自回归语言模型并用于文本生成", [("GPT", "MODEL"), ("自回归语言模型", "CONCEPT"), ("文本生成", "TASK")]),
        AnnotatedSentence("BiLSTM-CRF常用于命名实体识别和词性标注", [("BiLSTM-CRF", "MODEL"), ("命名实体识别", "TASK"), ("词性标注", "TASK")]),
        AnnotatedSentence("CNN-BiLSTM-CRF结合局部特征和上下文特征", [("CNN-BiLSTM-CRF", "MODEL"), ("局部特征", "CONCEPT"), ("上下文特征", "CONCEPT")]),
        AnnotatedSentence("IDCNN-CRF通过膨胀卷积提高序列标注效率", [("IDCNN-CRF", "MODEL"), ("膨胀卷积", "CONCEPT"), ("序列标注", "TASK")]),
        AnnotatedSentence("Transformer-CRF利用自注意力捕获长距离依赖", [("Transformer-CRF", "MODEL"), ("自注意力", "CONCEPT"), ("长距离依赖", "CONCEPT")]),
        AnnotatedSentence("CRF可以建模标签转移约束", [("CRF", "MODEL"), ("标签转移", "CONCEPT")]),
        AnnotatedSentence("Word2Vec用于学习词向量表示", [("Word2Vec", "MODEL"), ("词向量", "CONCEPT")]),
        AnnotatedSentence("LSTM缓解RNN中的梯度消失问题", [("LSTM", "MODEL"), ("RNN", "MODEL"), ("梯度消失", "CONCEPT")]),
        AnnotatedSentence("关系抽取从文本中识别实体之间的语义关系", [("关系抽取", "TASK"), ("实体", "CONCEPT"), ("语义关系", "CONCEPT")]),
        AnnotatedSentence("知识图谱由实体关系和属性构成", [("知识图谱", "CONCEPT"), ("实体", "CONCEPT"), ("关系", "CONCEPT"), ("属性", "CONCEPT")]),
        AnnotatedSentence("SQuAD常用于问答系统和阅读理解评测", [("SQuAD", "DATASET"), ("问答系统", "TASK"), ("阅读理解", "TASK")]),
        AnnotatedSentence("GLUE用于评估自然语言理解模型", [("GLUE", "DATASET"), ("自然语言理解", "TASK")]),
    ]
    test_data = [
        AnnotatedSentence("BERT和Transformer可用于命名实体识别", [("BERT", "MODEL"), ("Transformer", "MODEL"), ("命名实体识别", "TASK")]),
        AnnotatedSentence("BiLSTM-CRF通过CRF约束序列标注标签", [("BiLSTM-CRF", "MODEL"), ("CRF", "MODEL"), ("序列标注", "TASK")]),
        AnnotatedSentence("IDCNN-CRF适合高效率中文NER任务", [("IDCNN-CRF", "MODEL"), ("NER", "TASK")]),
        AnnotatedSentence("Transformer-CRF能够捕获长距离依赖", [("Transformer-CRF", "MODEL"), ("长距离依赖", "CONCEPT")]),
        AnnotatedSentence("SQuAD可以评测问答系统", [("SQuAD", "DATASET"), ("问答系统", "TASK")]),
    ]
    return train_data, test_data


def write_csv(rows: List[Dict[str, float | str | int]], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["method", "epochs", "tp", "fp", "fn", "precision", "recall", "f1"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_chart(rows: List[Dict[str, float | str | int]], output_path: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    names = [str(row["method"]) for row in rows]
    f1_values = [float(row["f1"]) for row in rows]
    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(names, f1_values, color=["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"])
    plt.ylim(0, 1.05)
    plt.ylabel("Entity-level F1")
    plt.title("Deep Learning NER Method Comparison")
    plt.xticks(rotation=18, ha="right")
    for bar, value in zip(bars, f1_values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare deep learning NER methods for NLP course entities.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="evaluation/deep_ner_method_comparison.csv")
    parser.add_argument("--chart", default="evaluation/deep_ner_method_comparison.png")
    args = parser.parse_args()

    train_data, test_data = default_course_dataset()
    rows = train_and_evaluate(train_data, test_data, epochs=args.epochs, learning_rate=args.lr, seed=args.seed)
    write_csv(rows, args.output)
    write_chart(rows, args.chart)

    print("深度学习NER方法对比结果（实体级指标）")
    print("method, precision, recall, f1, tp, fp, fn")
    for row in rows:
        print(
            f"{row['method']}, {row['precision']}, {row['recall']}, {row['f1']}, "
            f"{row['tp']}, {row['fp']}, {row['fn']}"
        )
    print(f"\nCSV已保存: {args.output}")
    print(f"图表已保存: {args.chart}")


if __name__ == "__main__":
    main()
