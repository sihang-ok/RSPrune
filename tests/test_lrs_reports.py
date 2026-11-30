"""LRS OA/AA and source reports preserve the published open-answer protocol."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsprune.evaluation.lrs import LRS_TASKS
from rsprune.evaluation.metrics import evaluate, save_markdown


def row(index, source, task, hit, **changes):
    result = dict(
        id=f"{source}_{index}",
        index=index,
        benchmark="lrs",
        category=task,
        taskL3=task,
        gt="yes",
        model_answer="yes" if hit else "no",
        correct=hit,
        status="correct" if hit else "incorrect",
        benchmark_metadata={"source_dataset": source},
    )
    result.update(changes)
    return result


def sample_rows():
    return [
        row(0, "FAIR", "reasoning", True),
        row(1, "FAIR", "reasoning", True),
        row(2, "FAIR", "count", False),
        row(3, "STAR", "count", True),
        row(4, "GLH-Bridge", "object color", False),
    ]


class LRSReportsTests(unittest.TestCase):
    def test_overall_oa_and_category_aa_have_distinct_denominators(self):
        report = evaluate(sample_rows())
        self.assertEqual(report["task_order"], list(LRS_TASKS))
        self.assertEqual(report["primary_metric"], "lrs_open_ended_overall_accuracy")
        self.assertEqual(report["oa"], 3 / 5)
        self.assertEqual(report["primary_acc"], 3 / 5)
        self.assertEqual(report["aa"], 0.5)
        self.assertEqual(report["macro_task_count"], 3)
        self.assertIn("descriptive", report["metric_note"])

    def test_each_source_has_its_own_category_oa_and_aa(self):
        sources = evaluate(sample_rows())["source_datasets"]
        self.assertEqual(set(sources), {"FAIR", "STAR", "GLH-Bridge"})
        self.assertEqual(sources["FAIR"]["oa"], 2 / 3)
        self.assertEqual(sources["FAIR"]["aa"], 0.5)
        self.assertEqual(sources["STAR"]["oa"], 1.0)
        self.assertEqual(sources["STAR"]["aa"], 1.0)
        self.assertEqual(sources["FAIR"]["taskL3"]["reasoning"]["total"], 2)
        without_metadata = dict(sample_rows()[0], benchmark_metadata={})
        self.assertIn("FAIR", evaluate([without_metadata])["source_datasets"])

    def test_errors_count_as_incorrect_and_remain_in_source_denominators(self):
        rows = [row(0, "FAIR", "count", True), row(1, "FAIR", "count", True, status="error")]
        report = evaluate(rows)
        self.assertEqual(report["oa"], 0.5)
        self.assertEqual(report["source_datasets"]["FAIR"]["errors"], 1)
        self.assertEqual(report["source_datasets"]["FAIR"]["oa"], 0.5)

    def test_unscored_rows_use_lrs_wordnet_instead_of_the_generic_text_matcher(self):
        item = row(0, "FAIR", "object category", False, gt="car", model_answer="automobile")
        del item["correct"]
        with patch("rsprune.evaluation.lrs_scoring._wordnet_match", return_value=True):
            report = evaluate([item])
        self.assertEqual(report["oa"], 1.0)
        self.assertEqual(report["source_datasets"]["FAIR"]["oa"], 1.0)

    def test_markdown_shows_fixed_eight_categories_oa_aa_and_source_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "report.md"
            save_markdown(target, evaluate(sample_rows()))
            text = target.read_text()
            for task in LRS_TASKS:
                self.assertIn(f"<th>{task}</th>", text)
            self.assertIn("<th>OA</th><th>AA</th>", text)
            self.assertIn("## Source datasets", text)
            self.assertIn("WordNet path similarity > 0.8", text)
            self.assertIn("<tbody>\n<tr><td>", text)
            self.assertNotIn("<th>Macro</th>", text)
            self.assertNotIn("<th>Overall</th>", text)


    def test_unknown_categories_and_mixed_benchmarks_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown LRS-VQA task"):
            evaluate([row(0, "FAIR", "made-up-task", True)])
        with self.assertRaisesRegex(ValueError, "mixed benchmarks"):
            evaluate([row(0, "FAIR", "count", True), dict(sample_rows()[0], benchmark="xlrs")])


if __name__ == "__main__":
    unittest.main()
