import unittest

import torch

from deep_ner_method_comparison import (
    AnnotatedSentence,
    build_method_registry,
    build_tag_vocab,
    build_vocab,
    evaluate_predictions,
    tags_to_entities,
    train_and_evaluate,
)


class DeepNERMethodComparisonTest(unittest.TestCase):
    def setUp(self):
        self.train_data = [
            AnnotatedSentence("BERT用于命名实体识别任务", [("BERT", "MODEL"), ("命名实体识别", "TASK")]),
            AnnotatedSentence("Transformer包含自注意力机制", [("Transformer", "MODEL"), ("自注意力", "CONCEPT")]),
            AnnotatedSentence("BiLSTM-CRF适合序列标注", [("BiLSTM-CRF", "MODEL"), ("序列标注", "TASK")]),
            AnnotatedSentence("IDCNN-CRF可用于中文NER", [("IDCNN-CRF", "MODEL"), ("NER", "TASK")]),
        ]
        self.test_data = [
            AnnotatedSentence("BERT基于Transformer并用于命名实体识别", [
                ("BERT", "MODEL"),
                ("Transformer", "MODEL"),
                ("命名实体识别", "TASK"),
            ])
        ]

    def test_course_related_deep_methods_are_registered(self):
        vocab = build_vocab(self.train_data + self.test_data)
        tag_to_id, _ = build_tag_vocab(self.train_data + self.test_data)
        methods = build_method_registry(len(vocab), len(tag_to_id))

        self.assertEqual(
            set(methods),
            {
                "BiLSTM",
                "BiLSTM-CRF",
                "CNN-BiLSTM-CRF",
                "IDCNN-CRF",
                "Transformer-CRF",
            },
        )
        for model in methods.values():
            self.assertIsInstance(model, torch.nn.Module)

    def test_bio_tags_restore_course_entities(self):
        tokens = list("BERT用于命名实体识别")
        tags = [
            "B-MODEL", "I-MODEL", "I-MODEL", "I-MODEL",
            "O", "O",
            "B-TASK", "I-TASK", "I-TASK", "I-TASK", "I-TASK", "I-TASK",
        ]

        entities = tags_to_entities(tokens, tags)

        self.assertEqual(entities, {("BERT", "MODEL"), ("命名实体识别", "TASK")})

    def test_comparison_returns_precision_recall_f1(self):
        rows = train_and_evaluate(
            self.train_data,
            self.test_data,
            selected_methods=["BiLSTM", "BiLSTM-CRF"],
            epochs=1,
            seed=7,
        )

        self.assertEqual({row["method"] for row in rows}, {"BiLSTM", "BiLSTM-CRF"})
        for row in rows:
            self.assertIn("precision", row)
            self.assertIn("recall", row)
            self.assertIn("f1", row)
            self.assertGreaterEqual(row["f1"], 0.0)
            self.assertLessEqual(row["f1"], 1.0)

    def test_metric_function_counts_entity_level_hits(self):
        gold = [{("BERT", "MODEL"), ("命名实体识别", "TASK")}]
        pred = [{("BERT", "MODEL"), ("Transformer", "MODEL")}]

        metrics = evaluate_predictions(gold, pred)

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
