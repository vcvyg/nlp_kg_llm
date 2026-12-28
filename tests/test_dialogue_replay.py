"""Regression of the replay checks, including an intentionally wrong gold clause."""

import json

from evaluation.dialogue_replay import CASES, main, run


def test_dialogue_report_is_reproducible():
    report = run()
    saved = CASES.with_name("dialogue_results.json")
    assert report == json.loads(saved.read_text(encoding="utf-8"))
    summary = report["summary"]
    assert summary["conversations"] >= 12
    assert summary["passed"] == summary["turns"] >= 2 * summary["conversations"]
    assert summary["correction_passed"] == summary["corrections"] > 0
    rows = [row for case in report["cases"] for row in case["turns"]]
    assert {"clarify", "references", "out_of_scope", "uncertain", "conflict"} <= {
        row["status"] for row in rows
    }
    assert {"contract:10", "contract:16", "labor:44", "injury:17", "leave:3"} <= {
        ref for row in rows for ref in row["quotes"]
    }


def test_cli_reports_wrong_clause_and_missed_correction(tmp_path):
    # Keep article 44 fixed while demanding the wrong paragraph. The third
    # turn repeats the same facts, so it must fail the expected change check.
    suite = {
        "description": "人工回归测试",
        "cases": [
            {
                "id": "bad-label",
                "turns": [
                    {
                        "text": "工作日延时加班费怎么算？",
                        "status": "references",
                        "facts": {"day_type": "workday"},
                        "quotes": {"labor:44": "百分之一百五十"},
                    },
                    {
                        "text": "不对，是法定节假日",
                        "status": "references",
                        "changed": ["day_type"],
                        "facts": {"day_type": "holiday"},
                        "quotes": {"labor:44": "百分之一百五十"},
                    },
                    {
                        "text": "法定节假日",
                        "status": "references",
                        "changed": ["day_type"],
                        "facts": {"day_type": "holiday"},
                        "quotes": {"labor:44": "百分之三百"},
                    },
                ],
            }
        ],
    }
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    output = tmp_path / "output/dialogue.json"
    assert main(["--cases", str(path), "--output", str(output)]) == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [r["failed_checks"] for r in report["cases"][0]["turns"]] == [
        [],
        ["quotes"],
        ["changed"],
    ]
    assert report["summary"] == {
        "conversations": 1,
        "turns": 3,
        "passed": 1,
        "corrections": 2,
        "correction_passed": 0,
    }
