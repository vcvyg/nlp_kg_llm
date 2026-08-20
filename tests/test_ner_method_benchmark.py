import unittest

from ner_method_benchmark import (
    build_benchmark_methods,
    default_benchmark_dataset,
    run_benchmark,
)


class NERMethodBenchmarkTest(unittest.TestCase):
    def test_method_families_cover_required_categories(self):
        methods = build_benchmark_methods(include_llm=False)
        families = {method.family for method in methods}

        self.assertEqual(families, {"传统方法", "机器学习方法", "深度学习方法", "新兴方法"})
        names = {method.name for method in methods}
        self.assertIn("规则/字典匹配", names)
        self.assertIn("HMM", names)
        self.assertIn("CRF特征模板", names)
        self.assertIn("BiLSTM-CRF", names)
        self.assertIn("大模型原生实体抽取", names)

    def test_benchmark_outputs_scale_and_scenario_rows(self):
        train_data, test_data = default_benchmark_dataset()
        selected = ["规则/字典匹配", "HMM", "CRF特征模板", "大模型原生实体抽取"]

        scale_rows, scenario_rows = run_benchmark(
            train_data,
            test_data,
            selected_methods=selected,
            deep_epochs=1,
            include_llm=False,
            seed=3,
        )

        self.assertTrue(scale_rows)
        self.assertTrue(scenario_rows)
        self.assertTrue({"method", "family", "scale", "precision", "recall", "f1"} <= set(scale_rows[0]))
        self.assertTrue({"method", "family", "scenario", "precision", "recall", "f1"} <= set(scenario_rows[0]))
        self.assertIn("小规模", {row["scale"] for row in scale_rows})
        self.assertIn("课程概念", {row["scenario"] for row in scenario_rows})
        self.assertNotIn("新兴方法", {row["scenario"] for row in scenario_rows})

        llm_rows = [row for row in scale_rows if row["method"] == "大模型原生实体抽取"]
        self.assertTrue(llm_rows)
        self.assertTrue(any(row["f1"] > 0 for row in llm_rows))
        self.assertTrue({row["status"] for row in llm_rows} <= {"ok", "离线提示词评估"})


if __name__ == "__main__":
    unittest.main()
