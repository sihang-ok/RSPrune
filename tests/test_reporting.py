"""Macro averages cannot silently become pooled or cross-protocol averages."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from rsprune.evaluation.metrics import evaluate, save_markdown
from rsprune.reporting import accuracy_columns, combine_benchmarks, summarize_run


class ReportingTests(unittest.TestCase):
    def test_xlrs_report_averages_thirteen_tasks_and_preserves_column_order(self):
        perception = ('OC', 'RC', 'OLUC', 'RLUC', 'OCC', 'OCL', 'OMS', 'OSR')
        reasoning = ('AD', 'ECR', 'RP', 'RCCD', 'CCR')
        tasks = perception + reasoning
        rows = [dict(index=index, benchmark='xlrs', taskL3=task, correct=task in perception)
                for index, task in enumerate(tasks)]
        rows.extend(dict(index=13 + index, benchmark='xlrs', taskL3='OC', correct=True)
                    for index in range(3))
        summary = evaluate(rows)
        self.assertTrue(summary['primary_complete'])
        self.assertEqual(summary['perception_acc'], 1)
        self.assertEqual(summary['reasoning_acc'], 0)
        self.assertAlmostEqual(summary['primary_acc'], 8 / 13)
        self.assertNotAlmostEqual(summary['primary_acc'], summary['micro_acc'])
        self.assertAlmostEqual(accuracy_columns(summary)['Avg'], 800 / 13)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/'xlrs.md'
            save_markdown(target, summary)
            text = target.read_text()
            positions = [text.index(f'<th>{task}</th>') for task in tasks]
            self.assertEqual(positions, sorted(positions))
            self.assertIn('<th colspan=8>Perception</th><th colspan=5>Reasoning</th>', text)
            self.assertIn('<td>61.5</td>', text)

    def test_source_oa_and_aa_are_distinct_and_require_an_explicit_choice(self):
        summary = dict(benchmark='lrs', source_datasets={
            'FAIR': dict(total=100, oa=.9, aa=.3),
            'GLH-Bridge': dict(total=10, oa=.6, aa=.4),
            'STAR': dict(total=1, oa=.3, aa=.5)})
        self.assertIsNone(accuracy_columns(summary)['Avg'])
        self.assertAlmostEqual(accuracy_columns(summary, 'oa')['Avg'], 60)
        self.assertAlmostEqual(accuracy_columns(summary, 'aa')['Avg'], 40)
        del summary['source_datasets']['STAR']
        self.assertIsNone(accuracy_columns(summary, 'oa')['Avg'])

    def test_incomplete_category_sets_do_not_get_a_benchmark_average(self):
        self.assertIsNone(accuracy_columns(dict(benchmark='xlrs', macro_task_count=12, macro_acc=.8))['Avg'])
        self.assertEqual(accuracy_columns(dict(benchmark='xlrs', macro_task_count=13, macro_acc=.8))['Avg'], 80)
        partial = evaluate([dict(index=0, benchmark='xlrs', taskL3='OC', correct=True)])
        self.assertFalse(partial['primary_complete'])
        self.assertIsNone(partial['primary_acc'])

    def test_three_dataset_mean_is_unweighted_and_rejects_mixed_settings(self):
        reports = [dict(benchmark=name, complete=True, Avg=score, protocol={'layer': 17, 'prune_percent': 80})
            for name, score in [('xlrs', 60), ('lrs', 30), ('mme_realworld_rs', 45)]]
        self.assertEqual(combine_benchmarks(reports)['three_dataset_avg'], 45)
        changed = deepcopy(reports); changed[1]['protocol']['prune_percent'] = 50
        with self.assertRaisesRegex(ValueError, 'prune_percent'):
            combine_benchmarks(changed)
        reports[0]['complete'] = False
        self.assertIsNone(combine_benchmarks(reports)['three_dataset_avg'])

    def test_partial_runs_stay_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config.json').write_text(json.dumps(dict(case_count=2, layer=17, prune_percent=80)))
            row = dict(index=0, benchmark='mme_realworld_rs', category='position', taskL3='position',
                correct=True, status='correct')
            (root/'results.jsonl').write_text(json.dumps(row)+'\n')
            report = summarize_run(root)
            self.assertFalse(report['complete'])
            self.assertIsNone(report['Avg'])
            (root/'results.jsonl').write_text((json.dumps(row)+'\n')*2)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                summarize_run(root)

    def test_limit_is_a_diagnostic_subset_even_with_all_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config.json').write_text(json.dumps(dict(case_count=3, limit=3)))
            rows = [dict(index=index, benchmark='mme_realworld_rs', taskL3=task,
                         correct=True)
                    for index, task in enumerate(('position', 'color', 'count'))]
            (root/'results.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            report = summarize_run(root)
            self.assertTrue(report['requested_cases_complete'])
            self.assertTrue(report['diagnostic_subset'])
            self.assertFalse(report['complete'])
            self.assertIsNone(report['Avg'])


if __name__ == '__main__':
    unittest.main()
