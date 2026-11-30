"""Explicit benchmark averages from complete, matching evaluator outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


PROTOCOL_KEYS = (
    'model', 'method', 'layer', 'prune_percent', 'dtype',
    'max_image_pixels', 'max_new_tokens',
    'semantic_temperature', 'coverage_weight', 'local_radius',
    'vision_runtime',
)
SOURCES = ('FAIR', 'GLH-Bridge', 'STAR')


def accuracy_columns(summary, lrs_metric=None):
    if lrs_metric not in (None, 'oa', 'aa'):
        raise ValueError('lrs_metric must be oa, aa, or None')
    benchmark = summary['benchmark']
    if benchmark == 'lrs':
        groups = summary.get('source_datasets', {})
        result = {}
        for metric in ('oa', 'aa'):
            values = [groups.get(source, {}).get(metric) for source in SOURCES]
            valid = all(value is not None and groups[source].get('total', 0)
                        for source, value in zip(SOURCES, values))
            result[f'source_{metric}_avg'] = mean(values) * 100 if valid else None
        result['Avg'] = result[f'source_{lrs_metric}_avg'] if lrs_metric else None
        result['lrs_source_metric'] = lrs_metric
        return result
    expected = 13 if benchmark == 'xlrs' else 3 if benchmark == 'mme_realworld_rs' else None
    complete = expected is not None and summary.get('macro_task_count') == expected
    return {'Avg': summary['macro_acc'] * 100 if complete else None}


def summarize_run(directory, *, lrs_metric=None):
    from .evaluation.metrics import evaluate

    directory = Path(directory)
    config = json.loads((directory/'config.json').read_text())
    rows = [json.loads(line) for line in (directory/'results.jsonl').read_text().splitlines()
            if line.strip()]
    indices = [row['index'] for row in rows]
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate case indices: repair the checkpoint before reporting')
    summary = evaluate(rows)
    if not rows:
        summary['benchmark'] = config.get('benchmark', config.get('dataset', 'xlrs'))
    case_complete = len(rows) == config['case_count'] and summary['errors'] == 0
    limited = config.get('limit') is not None
    complete = case_complete and not limited
    scores = accuracy_columns(summary, lrs_metric=lrs_metric)
    if not complete:
        scores = {key: None if key == 'Avg' or key.endswith('_avg') else value
                  for key, value in scores.items()}
    result = dict(benchmark=summary['benchmark'], complete=complete,
        requested_cases_complete=case_complete, diagnostic_subset=limited,
        cases=len(rows), expected_cases=config['case_count'], errors=summary['errors'], **scores,
        protocol={key: config.get(key) for key in PROTOCOL_KEYS})
    return result


def combine_benchmarks(reports):
    if not reports:
        raise ValueError('No reports supplied')
    first = reports[0]['protocol']
    for report in reports[1:]:
        changed = [key for key in PROTOCOL_KEYS if report['protocol'].get(key) != first.get(key)]
        if changed:
            raise ValueError('Cannot combine different experiment settings: ' + ', '.join(changed))
    names = [row['benchmark'] for row in reports]
    if len(set(names)) != len(names):
        raise ValueError('Supply at most one run per benchmark')
    full = set(names) == {'xlrs', 'lrs', 'mme_realworld_rs'}
    valid = full and all(row['complete'] and row.get('Avg') is not None for row in reports)
    return dict(benchmarks=reports, three_dataset_avg=mean(row['Avg'] for row in reports) if valid else None,
        note='Accuracy averages equally weight categories or source subsets.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+', help='Individual evaluator run directories')
    parser.add_argument('--lrs-metric', choices=('oa', 'aa'),
        help='Choose per-source OA or AA explicitly before reporting a single LRS or three-dataset Avg.')
    parser.add_argument('--output', type=Path, required=True, help='Output prefix for JSON and CSV')
    args = parser.parse_args(argv)
    reports = [summarize_run(path, lrs_metric=args.lrs_metric) for path in args.runs]
    result = combine_benchmarks(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    fields = ['benchmark', 'complete', 'requested_cases_complete', 'diagnostic_subset',
              'cases', 'expected_cases', 'errors', 'Avg',
              'source_oa_avg', 'source_aa_avg', 'lrs_source_metric']
    with args.output.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(reports)
    print(json.dumps({'output': str(args.output), 'three_dataset_avg': result['three_dataset_avg']}))


if __name__ == '__main__':
    main()
