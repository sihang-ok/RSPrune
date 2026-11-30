"""MME-RealWorld-RS reports exactly three tasks and their equal-weight mean."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest

from rsprune.evaluation.metrics import evaluate, save_markdown, score_prediction


TASKS = ("position", "color", "count")


def row(index, task, hit, *, benchmark="mme_realworld_rs", status=None):
    return {
        "index": index,
        "benchmark": benchmark,
        "category": task,
        "taskL3": task,
        "l2_category": task,
        "gt": "A",
        "model_answer": "A" if hit else "B",
        "correct": hit,
        "status": status or ("correct" if hit else "incorrect"),
        "task_group": "Perception",
        "domain": "Remote Sensing",
        "benchmark_metadata": {
            "task": "Perception",
            "subtask": "Remote Sensing",
            "category": task,
            "subset": "remote_sensing_position_color_count",
        },
    }


def unbalanced_rows():
    return [
        row(0, "position", True),
        row(1, "position", True),
        row(2, "position", True),
        row(3, "color", False),
        row(4, "count", True),
        row(5, "count", False),
    ]


class MmeRsReportTests(unittest.TestCase):

    def test_primary_is_three_task_macro_even_when_category_sizes_differ(self):
        report = evaluate(unbalanced_rows())
        self.assertEqual(report["benchmark"], "mme_realworld_rs")
        self.assertEqual(report["task_order"], list(TASKS))
        self.assertEqual(report["primary_metric"], "mme_rs_three_task_macro_accuracy")
        self.assertEqual(report["macro_task_count"], 3)
        self.assertTrue(report["primary_complete"])
        self.assertEqual(report["primary_acc"], 0.5)
        self.assertEqual(report["macro_acc"], 0.5)
        self.assertAlmostEqual(report["micro_acc"], 4 / 6)

    def test_error_cases_remain_in_their_task_denominator(self):
        rows = [row(0, "position", True), row(1, "color", True), row(2, "count", True)]
        rows.append(row(3, "count", True, status="error"))
        report = evaluate(rows)
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["taskL3"]["count"]["acc"], 0.5)
        self.assertAlmostEqual(report["primary_acc"], 5 / 6)

    def test_missing_categories_do_not_appear_as_a_complete_average(self):
        report = evaluate([row(0, "position", True)])
        self.assertFalse(report["primary_complete"])
        self.assertIsNone(report["primary_acc"])
        self.assertEqual(report["task_order"], list(TASKS))
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "result.md"
            save_markdown(target, report)
            text = target.read_text()
            self.assertIn("<th>count</th><th>Avg.</th>", text)
            self.assertIn("<td>—</td>", text)
            self.assertIn("until all three tasks have samples", text)

    def test_run_markdown_has_only_requested_accuracy_columns_in_fixed_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "result.md"
            save_markdown(target, evaluate(unbalanced_rows()))
            text = target.read_text()
            headers = re.findall(r"<th>(.*?)</th>", text)
            self.assertEqual(
                headers,
                ["Method", *TASKS, "Avg.", "Cases", "Errors"],
            )
            self.assertIn("<tbody>\n<tr><td>", text)
            self.assertIn("<td>50.00</td>", text)
            self.assertIn("position accuracy + color accuracy + count accuracy", text)
            for other in ("<th>Overall</th>", "<th>Macro</th>", "## Domains", "## Task groups"):
                self.assertNotIn(other, text)


    def test_foreign_rs_tasks_are_rejected_and_native_answer_protocol_is_unchanged(self):
        with self.assertRaisesRegex(ValueError, "Unknown MME-RealWorld-RS task"):
            evaluate([row(0, "OCR", True)])
        options = [{"label": "A", "text": "red"}, {"label": "E", "text": "cannot determine"}]
        answer, hit, details = score_prediction(
            "E", "The best answer is E", options, "Q", "position", benchmark="mme_realworld_rs"
        )
        self.assertEqual(answer, "E")
        self.assertTrue(hit)
        self.assertEqual(details["answer_protocol"], "single_choice_label")

    def test_empty_option_text_cannot_turn_an_empty_prediction_into_a_valid_answer(self):
        options = [
            {"label": "A", "text": "red"},
            {"label": "B", "text": "green"},
            {"label": "C", "text": " "},
        ]
        for prediction in ("", " ", None, "."):
            with self.subTest(prediction=prediction):
                answer, hit, details = score_prediction(
                    "C", prediction, options, "Q", "count", benchmark="mme_realworld_rs"
                )
                self.assertEqual(answer, "")
                self.assertFalse(hit)
                self.assertFalse(details["answer_parse_valid"])
        for prediction in ("C", "The answer is C"):
            with self.subTest(prediction=prediction):
                answer, hit, details = score_prediction(
                    "C", prediction, options, "Q", "count", benchmark="mme_realworld_rs"
                )
                self.assertEqual(answer, "C")
                self.assertTrue(hit)
                self.assertTrue(details["answer_parse_valid"])


if __name__ == "__main__":
    unittest.main()
