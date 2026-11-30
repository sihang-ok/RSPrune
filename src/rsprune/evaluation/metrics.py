"""Answer normalization, accuracy, and compact evaluation summaries."""

from __future__ import annotations

import json
import re
import warnings
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any, Iterable, Mapping

from .options import Option, evaluate_oluc, extract_prediction_set, normalise_options
from .tasks import ALL_TASKS, PERCEPTION_TASKS, REASONING_TASKS
from .mme_rs import MME_RS_TASKS as _MME_RS_TASKS
from .lrs import LRS_TASKS as _LRS_TASKS
from .lrs_scoring import ANSWER_PROTOCOL as _LRS_ANSWER_PROTOCOL


_SINGLE_CHOICE_PATTERN = re.compile(r"(?<![A-Z0-9])\(?([A-H])\)?(?![A-Z0-9])", re.IGNORECASE)


def _extract_single_choice(prediction: Any, options: Any) -> str:
    """Follow RS-OPSD's single-choice rule: use the first standalone label."""

    text = str(prediction if prediction is not None else "").strip()
    parsed_options = normalise_options(options)
    allowed = {option.label for option in parsed_options}
    normalized = re.sub(r"\s+", " ", text.casefold().strip(" \t\r\n.,;:!?\"'"))
    for option in parsed_options:
        if normalized == re.sub(r"\s+", " ", option.text.casefold().strip(" \t\r\n.,;:!?\"'")):
            return option.label
    if allowed:


        candidates = [text]
        lowered = text.casefold()
        for marker in ("the answer is", "answer:", "final answer:"):
            position = lowered.rfind(marker)
            if position >= 0:
                candidates.insert(0, text[position + len(marker) :])
        for candidate in candidates:
            match = _SINGLE_CHOICE_PATTERN.search(candidate.upper())
            if match and match.group(1).upper() in allowed:
                return match.group(1).upper()
    return ""


def _labels(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        value = " ".join(str(item) for item in value)
    text = str(value if value is not None else "").upper()
    found = re.findall(r"(?<![A-Z0-9])([A-H])(?![A-Z0-9])", text)
    if found:
        return list(dict.fromkeys(found))
    fallback = re.sub(r"\s+", " ", text).strip()
    return [fallback] if fallback else []


def normalize_prediction(prediction: Any, options: Any = None, *, multiple: bool = False) -> str:
    """Convert a model response to canonical option letters."""
    if multiple:
        return " ".join(extract_prediction_set(prediction, options))
    single = _extract_single_choice(prediction, options)
    if single:
        return single
    if options:
        return ""
    return str(prediction if prediction is not None else "").strip()


def correct(gt: Any, pred: Any) -> bool:


    def text(value: Any) -> str:
        if isinstance(value, (list, tuple, set)):
            value = " ".join(str(item) for item in value)
        return re.sub(r"\s+", " ", str(value if value is not None else "")).strip()

    gt_text, pred_text = text(gt), text(pred)
    if not gt_text or not pred_text:
        return False
    choice_shape = re.compile(
        r"^\s*\(?[A-H]\)?(?:\s*(?:[,/;&]|\band\b|\s)\s*\(?[A-H]\)?)*\s*[.:]?\s*$",
        re.IGNORECASE,
    )
    if choice_shape.fullmatch(gt_text) and choice_shape.fullmatch(pred_text):
        gt_labels, pred_labels = _labels(gt_text), _labels(pred_text)
        return bool(gt_labels) and set(gt_labels) == set(pred_labels)
    normalise = lambda value: re.sub(r"\s+", " ", value.casefold().strip(" \t\r\n.,;:!?\"'"))
    return normalise(gt_text) == normalise(pred_text)


def score_prediction(
    gt: Any,
    prediction: Any,
    options: Any,
    question: Any,
    task_l3: Any,
    *,
    benchmark: str = "xlrs",
) -> tuple[str, bool, dict[str, Any]]:
    """Return the canonical answer, exact-match result, and diagnostics."""
    if benchmark not in {"xlrs", "mme_realworld_rs", "lrs"}:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if benchmark == "lrs":
        from .lrs_scoring import score_lrs_prediction

        return score_lrs_prediction(gt, prediction)
    if benchmark != "xlrs":
        choices = [Option(str(item["label"]).upper(), str(item["text"])) for item in options]
        canonical_gt = str(gt).strip().upper()
        if canonical_gt not in {item.label for item in choices}:
            raise ValueError("Native MCQ ground truth must match an available option label")
        text = str(prediction or "").strip()
        allowed = {item.label for item in choices}
        explicit = list(
            re.finditer(
                r"(?:(?:the\s+)?(?:(?:best|correct|final)\s+)?answer(?:\s+is|\s*[:：])|"
                r"(?:最佳)?答案(?:是|为)?\s*[:：]?)\s*[\[(]?([A-H])(?![A-Za-z0-9])",
                text,
                re.IGNORECASE,
            )
        )
        canonical = next((m[1].upper() for m in reversed(explicit) if m[1].upper() in allowed), "")
        if not canonical and text:
            normal = lambda value: re.sub(r"\s+", " ", value.strip(" \t\r\n.,;:!?\"'").casefold())
            matches = {
                item.label
                for item in choices
                if normal(item.text) and normal(item.text) == normal(text)
            }
            if len(matches) == 1:
                canonical = matches.pop()
        if not canonical:
            leading = re.match(r"^\s*[\[(]?([A-H])[\])]?(?:[.:：]\s*|\s+|$)", text, re.IGNORECASE)
            if leading and leading[1].upper() in allowed:
                canonical = leading[1].upper()
        is_correct = bool(canonical) and canonical == canonical_gt
        return (
            canonical,
            is_correct,
            {
                "status": "correct" if is_correct else "incorrect",
                "answer_parse_valid": bool(canonical),
                "answer_protocol": "single_choice_label",
            },
        )
    is_oluc = str(task_l3 or "").upper() == "OLUC" or isinstance(gt, (list, tuple, set))
    if is_oluc:
        evaluation = evaluate_oluc(gt, prediction, options, question)
        return (
            " ".join(evaluation.pred),
            evaluation.correct,
            {
                "status": evaluation.status,
                "oluc_gt": evaluation.gt,
                "oluc_pred": evaluation.pred,
                "oluc_precision": evaluation.precision,
                "oluc_recall": evaluation.recall,
                "oluc_f1": evaluation.f1,
                "oluc_jaccard": evaluation.jaccard,
            },
        )
    parsed_options = normalise_options(options)
    canonical = normalize_prediction(prediction, options)
    canonical_gt = normalize_prediction(gt, options)
    is_correct = (
        canonical.upper() == canonical_gt.upper() if parsed_options else correct(gt, canonical)
    )
    return canonical, is_correct, {"status": "correct" if is_correct else "incorrect"}


def _row_correct(row: Mapping[str, Any]) -> bool:
    if row.get("status") == "error":
        return False
    if "correct" in row:
        return bool(row["correct"])
    if row.get("benchmark") == "lrs":
        from .lrs_scoring import score_lrs_prediction

        return score_lrs_prediction(row.get("gt"), row.get("model_answer"))[1]
    return correct(row.get("gt"), row.get("model_answer"))


def _group_stats(groups: Mapping[str, list[Mapping[str, Any]]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, items in sorted(groups.items()):
        hits = sum(_row_correct(item) for item in items)
        result[name] = {
            "correct": hits,
            "total": len(items),
            "acc": hits / len(items) if items else 0.0,
        }
    return result


def evaluate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    benchmarks = {str(row.get("benchmark") or "xlrs").strip().lower() for row in rows}
    if len(benchmarks) > 1:
        raise ValueError("Cannot evaluate mixed benchmarks in one report")
    benchmark = next(iter(benchmarks), "xlrs")
    if benchmark not in {"xlrs", "mme_realworld_rs", "lrs"}:
        raise ValueError(f"Unknown benchmark in evaluation rows: {benchmark}")
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_source_dataset: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        task_name = str(row.get("taskL3", row.get("category", "UNKNOWN"))).strip() or "UNKNOWN"
        if benchmark == "mme_realworld_rs":
            task_name = task_name.lower()
            if task_name not in _MME_RS_TASKS:
                raise ValueError(f"Unknown MME-RealWorld-RS task: {task_name}")
        if benchmark == "lrs":
            if task_name not in _LRS_TASKS:
                raise ValueError(f"Unknown LRS-VQA task: {task_name}")
            metadata = row.get("benchmark_metadata") or {}
            identifier = row.get("id", row.get("question_id", "UNKNOWN"))
            source = str(metadata.get("source_dataset") or str(identifier).split("_")[0])
            by_source_dataset[source].append(row)
        by_task[task_name].append(row)
    hits = sum(_row_correct(row) for row in rows)
    valid_rows = [row for row in rows if row.get("status") != "error"]
    task_stats = _group_stats(by_task)


    def mean_task_accuracy(tasks: Iterable[str]) -> tuple[float, int]:
        values = [
            float(task_stats[name]["acc"])
            for name in tasks
            if name in task_stats and task_stats[name].get("total", 0)
        ]
        return (sum(values) / len(values) if values else 0.0), len(values)

    if benchmark == "xlrs":
        macro_acc, macro_task_count = mean_task_accuracy(ALL_TASKS)
        perception_acc, perception_task_count = mean_task_accuracy(PERCEPTION_TASKS)
        reasoning_acc, reasoning_task_count = mean_task_accuracy(REASONING_TASKS)
    elif benchmark == "mme_realworld_rs":
        macro_acc, macro_task_count = mean_task_accuracy(_MME_RS_TASKS)
    else:
        native_stats = task_stats
        macro_task_count = len(native_stats)
        macro_acc = (
            sum(float(value["acc"]) for value in native_stats.values()) / macro_task_count
            if macro_task_count
            else 0.0
        )
    micro_acc = hits / len(rows) if rows else 0.0
    expected_tasks = {"xlrs": len(ALL_TASKS), "mme_realworld_rs": len(_MME_RS_TASKS)}
    primary_complete = benchmark not in expected_tasks or macro_task_count == expected_tasks[benchmark]
    primary_metric = {
        "xlrs": "xlrs_task_macro_accuracy",
        "mme_realworld_rs": "mme_rs_three_task_macro_accuracy",
        "lrs": "lrs_open_ended_overall_accuracy",
    }[benchmark]
    primary_acc = macro_acc if benchmark in {"xlrs", "mme_realworld_rs"} else micro_acc
    if not primary_complete:
        primary_acc = None
    task_order = {
        "xlrs": list(ALL_TASKS),
        "mme_realworld_rs": list(_MME_RS_TASKS),
        "lrs": list(_LRS_TASKS),
    }[benchmark]
    source_stats = _group_stats(by_source_dataset)
    for source, source_rows in by_source_dataset.items():
        grouped = defaultdict(list)
        for row in source_rows:
            grouped[str(row.get("taskL3", row.get("category", "UNKNOWN")))].append(row)
        categories = _group_stats(grouped)
        aa = sum(value["acc"] for value in categories.values()) / len(categories)
        source_stats[source].update(
            oa=source_stats[source]["acc"],
            aa=aa,
            micro_acc=source_stats[source]["acc"],
            macro_acc=aa,
            macro_task_count=len(categories),
            taskL3=categories,
            errors=sum(row.get("status") == "error" or "error" in row for row in source_rows),
        )
    return {
        "benchmark": benchmark,
        "primary_metric": primary_metric,
        "primary_acc": primary_acc,
        "primary_complete": primary_complete,
        "task_order": task_order,
        "total": len(rows),
        "correct": hits,
        "errors": sum(row.get("status") == "error" or "error" in row for row in rows),

        "acc": hits / len(rows) if rows else 0.0,
        "micro_acc": micro_acc,

        "macro_acc": macro_acc,
        "macro_task_count": macro_task_count,
        **(
            {
                "perception_acc": perception_acc,
                "perception_task_count": perception_task_count,
                "reasoning_acc": reasoning_acc,
                "reasoning_task_count": reasoning_task_count,
            }
            if benchmark == "xlrs"
            else {}
        ),
        "valid_total": len(valid_rows),
        "coverage": len(valid_rows) / len(rows) if rows else 0.0,
        "error_rate": (len(rows) - len(valid_rows)) / len(rows) if rows else 0.0,
        "taskL3": task_stats,
        "categories": task_stats,
        "source_datasets": source_stats,
        **(
            {
                "oa": micro_acc,
                "aa": macro_acc,
                "answer_protocol": _LRS_ANSWER_PROTOCOL,
                "metric_note": "Pooled OA/AA are descriptive; official LRS reports OA/AA separately for each source dataset.",
            }
            if benchmark == "lrs"
            else {}
        ),
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load checkpoint rows, preserving successes before a torn final write."""

    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"resume file does not exist: {source}")
    latest: dict[int, dict[str, Any]] = {}
    with source.open("rb") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:


                if not line.endswith(b"\n"):
                    warnings.warn(
                        f"Ignoring incomplete final checkpoint line at {source}:{line_number}; "
                        "the missing case will be retried.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                raise ValueError(f"invalid JSON at {source}:{line_number}") from exc
            if not isinstance(row, Mapping) or row.get("index") is None:
                raise ValueError(f"resume row at {source}:{line_number} has no numeric index")
            try:
                index = int(row["index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"resume row at {source}:{line_number} has invalid index") from exc
            latest[index] = dict(row)
    return [latest[index] for index in sorted(latest)]


def save_markdown(
    path: str | Path, summary: Mapping[str, Any], *, config: Mapping[str, Any] | None = None
) -> None:
    """Write the benchmark's native categories and explicit averaging policy."""
    config = config or {}
    stats = summary.get("taskL3", {})
    perception = list(PERCEPTION_TASKS)
    reasoning = list(REASONING_TASKS)

    def cell(task: str) -> str:
        value = stats.get(task)
        return "--" if not value or not value.get("total") else f"{float(value['acc']) * 100:.1f}"

    def header_cells(tasks: list[str]) -> str:
        return "".join(f"<th>{task}</th>" for task in tasks)

    def value_cells(tasks: list[str]) -> str:
        return "".join(f"<td>{cell(task)}</td>" for task in tasks)

    method = config.get("method_label") or "Reported"
    if not config.get("method_label") and config.get("visual_pruning"):
        keep_percent = float(config.get("visual_keep_ratio", 1.0)) * 100.0
        removed_percent = 100.0 - keep_percent
        method = f"Retained top {keep_percent:.0f}% (removed {removed_percent:.0f}%)"
    note = (
        f"pruning={bool(config.get('visual_pruning', False))}; "
        f"errors={summary.get('errors', 0)}"
    )
    benchmark = str(summary.get("benchmark") or config.get("benchmark") or "xlrs")
    if benchmark not in {"xlrs", "mme_realworld_rs", "lrs"}:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if benchmark != "xlrs":
        _save_native_markdown(path, summary, config, method, note, benchmark)
        return
    html = f"""<table>
<thead>
<tr><th>Method</th><th colspan={len(perception)}>Perception</th><th colspan={len(reasoning)}>Reasoning</th><th>Avg.</th><th>Notes</th></tr>
<tr><th>sub-task</th>{header_cells(perception)}{header_cells(reasoning)}<th></th><th></th></tr>
</thead>
<tbody>
<tr><td>{method}</td>{value_cells(perception)}{value_cells(reasoning)}<td>{float(summary.get('macro_acc', summary.get('acc', 0.0))) * 100:.1f}</td><td>{note}; Avg.=macro</td></tr>
</tbody>
</table>

| 指标 | 数值 |
|---|---:|
| cases | {summary.get('total', 0)} |
| correct | {summary.get('correct', 0)} |
| micro accuracy (sample-weighted) | {float(summary.get('micro_acc', summary.get('acc', 0.0))) * 100:.2f}% |
| macro accuracy (13 L3 tasks) | {float(summary.get('macro_acc', summary.get('acc', 0.0))) * 100:.2f}% |
| perception macro accuracy | {float(summary.get('perception_acc', 0.0)) * 100:.2f}% |
| reasoning macro accuracy | {float(summary.get('reasoning_acc', 0.0)) * 100:.2f}% |
| errors | {summary.get('errors', 0)} |
"""
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("# XLRS-Bench Evaluation\n\n" + html, encoding="utf-8")


def _save_native_markdown(path, summary, config, method, note, benchmark):
    names = {
        "mme_realworld_rs": "MME-RealWorld-RS",
        "lrs": "LRS-VQA",
    }
    stats = summary.get("taskL3", {})
    rs = benchmark == "mme_realworld_rs"
    lrs = benchmark == "lrs"
    tasks = list(_MME_RS_TASKS) if rs else list(_LRS_TASKS)
    primary = summary.get("primary_acc", summary.get("micro_acc", summary.get("acc", 0)))
    macro = float(summary.get("macro_acc", 0))
    columns = [
        "Method",
        *tasks,
        *(["Avg."] if rs else ["OA", "AA"]),
        "Cases",
        "Errors",
    ]
    values = [method]
    values.extend(
        f"{float(stats[task]['acc']) * 100:.2f}" if stats.get(task, {}).get("total") else "--"
        for task in tasks
    )
    if rs:
        values.append(f"{float(primary) * 100:.2f}" if primary is not None else "—")
    else:
        values.extend([f"{float(primary) * 100:.2f}", f"{macro * 100:.2f}"])
    values.extend(
        [
            summary.get("total", 0),
            summary.get("errors", 0),
        ]
    )
    text = (
        f"# {names.get(benchmark, benchmark)} Evaluation\n\n<table>\n<thead>\n<tr>"
        + "".join(f"<th>{escape(str(column))}</th>" for column in columns)
        + "</tr>\n</thead>\n<tbody>\n<tr>"
        + "".join(f"<td>{escape(str(value))}</td>" for value in values)
        + "</tr>\n</tbody>\n</table>\n\n"
        + (
            "Avg. = (position accuracy + color accuracy + count accuracy) / 3. "
            "Avg. is shown as — until all three tasks have samples.\n\n"
            if rs
            else (
                "OA = sample-weighted accuracy; AA = mean over observed question categories. "
                "The pooled table is descriptive; official LRS-VQA reports OA/AA separately "
                "for FAIR, GLH-Bridge and STAR below. Answers use lowercase exact match or "
                "WordNet path similarity > 0.8.\n\n"
            )
        )
        + f"{escape(note)}\n\n"
        + f"Variant: {escape(str(config.get('benchmark_variant', summary.get('benchmark_variant', 'default'))))}; "
        f"language: {escape(str(config.get('benchmark_language', summary.get('benchmark_language', 'en'))))}.\n\n"
        + f"Metric: {escape(str(summary.get('primary_metric', 'overall_accuracy')))}.\n"
    )
    if lrs:
        text += "\n## Source datasets\n\n<table>\n<thead><tr>"
        source_columns = ["Source", *tasks, "OA", "AA", "Cases", "Errors"]
        text += "".join(f"<th>{escape(column)}</th>" for column in source_columns)
        text += "</tr></thead>\n<tbody>\n"
        for source, group in sorted((summary.get("source_datasets") or {}).items()):
            source_tasks = group.get("taskL3", {})
            values = [source]
            values.extend(
                (
                    f"{float(source_tasks[task]['acc']) * 100:.2f}"
                    if source_tasks.get(task, {}).get("total")
                    else "—"
                )
                for task in tasks
            )
            values.extend(
                [
                    f"{float(group['oa']) * 100:.2f}",
                    f"{float(group['aa']) * 100:.2f}",
                    group["total"],
                    group["errors"],
                ]
            )
            text += (
                "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>\n"
            )
        text += "</tbody></table>\n"
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


__all__ = [
    "correct",
    "evaluate",
    "load_jsonl",
    "normalize_prediction",
    "save_markdown",
    "score_prediction",
]
