"""Benchmark-aware VQA loading with lazy local and HuggingFace images."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .images import benchmark_image_limit, prepare_views
from .image_protocol import is_rccd_case
from .tasks import normalise_task
from .options import normalise_options, parse_inline_options
from .benchmarks import canonical_benchmark, detect_benchmark

_HF_CACHE: dict[tuple[str, str], Any] = {}
_OPTION_LINE_RE = re.compile(r"(?m)^\s*([A-Ha-h])\s*[.)。：:-]\s*(.+?)\s*$")


def _is_multiple_choice(case: "Case") -> bool:
    """Return the answer protocol for a normalized case.

    RL/OPD datasets use several field names for this bit of metadata.  Keep
    the decision in one place so data loading, prompting and scoring cannot
    silently disagree about whether a response is a set of labels.
    """

    raw = case.raw if isinstance(case.raw, Mapping) else {}
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {}
    for value in (
        raw.get("is_multi_choice"),
        raw.get("is_multiple_choice"),
        raw.get("multiple_choice"),
        raw.get("multi_choice"),
        raw.get("question_type"),
        raw.get("answer_type"),
        metadata.get("is_multi_choice"),
        metadata.get("is_multiple_choice"),
        metadata.get("multiple_choice"),
        metadata.get("question_type"),
    ):
        if isinstance(value, bool) and value:
            return True
        if str(value or "").strip().casefold() in {
            "multi",
            "multiple",
            "multiple_choice",
            "multi_choice",
            "multiple-choice",
        }:
            return True
    if isinstance(case.gt, (list, tuple, set)) or str(case.category or "").upper() == "OLUC":
        return True


    return bool(
        re.fullmatch(
            r"\s*\(?[A-Ha-h]\)?(?:\s*(?:[,/;&]|and|\s)\s*\(?[A-Ha-h]\)?)+\s*",
            str(case.gt or ""),
            re.IGNORECASE,
        )
    )


@dataclass
class Case:
    id: Any
    gt: Any
    question: str
    options: list[dict[str, str]] = field(default_factory=list)
    image: Any = None
    category: str = "UNKNOWN"
    l2_category: str = ""
    image_id: Any = None
    raw: dict[str, Any] = field(default_factory=dict)
    index: int = 0
    benchmark: str = "xlrs"
    language: str = "en"
    benchmark_metadata: dict[str, Any] = field(default_factory=dict)

    def eval_prompt(self) -> str:


        question = self.question.strip()
        if not self.options:
            return question
        choices = "\n".join(f"{item['label']}. {item['text']}" for item in self.options)
        if is_rccd_case(self):
            counts = self.benchmark_metadata.get('source_view_counts', [])
            if len(counts) > 1:
                if all(count == 1 for count in counts):
                    labels = ', '.join(f'Image {i+1}' for i in range(len(counts)))
                    question = f'The source images are supplied in dataset order: {labels}.\n{question}'
                else:
                    groups, start = [], 1
                    for number, count in enumerate(counts, 1):
                        groups.append(f'Image {number}: uploaded views {start}–{start+count-1}')
                        start += count
                    question = 'The uploaded views are grouped in dataset source order: ' + '; '.join(groups) + '.\n' + question
        if self.benchmark == "mme_realworld_rs":
            from .mme_rs import build_mme_prompt

            return build_mme_prompt(question, self.options, self.language)
        multiple = _is_multiple_choice(self)
        if multiple:
            instruction = (
                "This is a multiple-choice question with more than one correct answer. "
                "Respond with all correct letters only.\nThe answer is:"
            )
        else:
            instruction = (
                "Select the answer for the multiple-choice question based on the image. "
                "Respond with only the letter corresponding to the correct answer.\nThe answer is:"
            )
        return f"{question}\nThe choices are listed below:\n{choices}\n{instruction}"

    def record(self, answer: str, **extra: Any) -> dict[str, Any]:
        result = {
            "id": self.id,
            "index": self.index,
            "image_id": self.image_id,
            "gt": self.gt,
            "model_answer": answer,
            "question": self.question,
            "options": self.options,
            "category": self.category,
            "taskL3": self.category,
            "l2_category": self.l2_category,
            "benchmark": self.benchmark,
            "language": self.language,
            "benchmark_metadata": dict(self.benchmark_metadata),
        }
        result.update(extra)
        return result


def _read(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, Mapping):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(dict(value))
        return rows
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, Mapping):
            for key in (
                "data",
                "items",
                "records",
                "questions",
                "annotations",
                "train",
                "test",
                "validation",
            ):
                if isinstance(value.get(key), list):
                    value = value[key]
                    break
        if not isinstance(value, list):
            raise ValueError(f"Expected a list of records in {path}")
        return [dict(item) for item in value if isinstance(item, Mapping)]
    if suffix in {".parquet", ".feather"}:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "Install pandas and pyarrow to read parquet or feather data"
            ) from exc
        return pd.read_parquet(path).to_dict(orient="records")
    raise ValueError(f"Unsupported data file: {path}")


def _pick(row: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    normalised = {
        re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_"): value for key, value in row.items()
    }
    for key in keys:
        value = normalised.get(re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_"))
        if value is not None:
            return value
    return default


def _conversation_value(value: Any, roles: set[str], reverse: bool = False) -> Any:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return None
    for item in reversed(value) if reverse else value:
        if (
            isinstance(item, Mapping)
            and str(item.get("from", item.get("role", ""))).lower() in roles
        ):
            content = item.get("value", item.get("content"))
            if isinstance(content, str):
                return content
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
                text_parts = []
                for part in content:
                    if isinstance(part, Mapping):
                        text = part.get("text", part.get("value", ""))
                        if text:
                            text_parts.append(str(text))
                    elif isinstance(part, str):
                        text_parts.append(part)
                if text_parts:
                    return "".join(text_parts)
            if content is not None:
                return str(content)
    return None


def _conversation_images(value: Any) -> list[Any]:
    """Collect images embedded in RS-OPSD/verl ``messages`` or ``prompt``."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    images: list[Any] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        content = item.get("content", item.get("value"))
        parts = (
            content
            if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray))
            else [content]
        )
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            candidate = None
            for key in ("image", "image_url", "image_path", "image_file", "path", "file", "bytes"):
                if part.get(key) is not None:
                    candidate = part[key]
                    if isinstance(candidate, Mapping):
                        candidate = candidate.get(
                            "url", candidate.get("path", candidate.get("bytes", candidate))
                        )
                    break
            if candidate is not None:
                images.append(candidate)
    return images


def _clean_prompt_text(value: Any) -> str | None:
    """Extract text from RS-OPSD-style prompt/message fields."""

    if value is None:
        return None
    if isinstance(value, str):
        text = value
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        text = _conversation_value(value, {"user", "human", "question"}, reverse=True)
        if text is None:
            text = _conversation_value(value, {"assistant", "answer"}, reverse=False)
        if text is None:
            return None
    elif isinstance(value, Mapping):
        content = value.get("text", value.get("value", value.get("content")))
        return _clean_prompt_text(content)
    else:
        text = str(value)


    text = re.sub(r"<\s*(?:image|video)\s*>", "", text, flags=re.IGNORECASE)
    return text.strip()


def _options(value: Any) -> list[dict[str, str]]:
    parsed = normalise_options(value)
    return [{"label": option.label, "text": option.text} for option in parsed]


def _options_from_prompt(value: Any) -> tuple[str, list[dict[str, str]]]:
    """Extract ``A. ...`` option lines from RS-OPSD prompt text."""

    text = _clean_prompt_text(value) or ""
    matches = list(_OPTION_LINE_RE.finditer(text))
    if len(matches) < 2:
        return text, []
    options = [
        {"label": match.group(1).upper(), "text": match.group(2).strip()} for match in matches
    ]


    return text[: matches[0].start()].strip(), options


def _normalise(row: Mapping[str, Any], index: int) -> Case:
    benchmark = canonical_benchmark(row.get("benchmark", "xlrs"))
    conversations = row.get("conversations", row.get("messages"))
    image = _pick(
        row,
        "image",
        "images",
        "image_path",
        "image_file",
        "img",
        "filename",
        "file_name",
        "student_image",
        "teacher_image",
    )
    extra_info = row.get("extra_info") if isinstance(row.get("extra_info"), Mapping) else {}
    reward_model = row.get("reward_model") if isinstance(row.get("reward_model"), Mapping) else {}
    if image is None:
        image = _pick(extra_info, "student_image_path", "full_image_path", "image", "images")
    if image is None:
        embedded_images = _conversation_images(conversations)
        image = (
            embedded_images
            if len(embedded_images) > 1
            else (embedded_images[0] if embedded_images else None)
        )
    question = _pick(row, "question", "query", "instruction", "text", "human", "user")
    prompt_value = _pick(row, "prompt")
    if image is None:
        embedded_images = _conversation_images(prompt_value)
        image = (
            embedded_images
            if len(embedded_images) > 1
            else (embedded_images[0] if embedded_images else None)
        )
    if question is None:
        question = _pick(extra_info, "question", "query", "prompt")
    gt = _pick(
        row,
        "gt",
        "ground_truth",
        "gt_answer",
        "label",
        "target",
        "answer",
        "response",
        "assistant",
        "gpt",
    )
    if gt is None:
        gt = _pick(extra_info, "answer", "ground_truth", "gt", "label")
    if gt is None:
        gt = _pick(reward_model, "ground_truth", "answer", "label")
    if gt is None:
        gt = _pick(extra_info, "response", "target", "solution")
    question = (
        question
        if question is not None
        else _conversation_value(conversations, {"human", "user", "question"})
    )
    question = question if question is not None else _clean_prompt_text(prompt_value)
    gt = (
        gt
        if gt is not None
        else _conversation_value(conversations, {"assistant", "answer", "gpt"}, reverse=True)
    )
    if isinstance(image, Mapping) and not any(
        key in image for key in ("__hf__", "__mme_tsv__", "__mme_json__")
    ):
        image = image.get("path", image.get("file", image.get("filename", image.get("bytes"))))
    if isinstance(image, Sequence) and not isinstance(image, (str, bytes, bytearray)):
        image = list(image) or None
    category_value = _pick(
        row,
        "l3_task",
        "l3_category",
        "l3",
        "task",
        "task_type",
        "category",
        "type",
        default="unknown",
    )
    if str(category_value).casefold() in {"", "unknown", "none"}:
        category_value = _pick(
            extra_info,
            "l3_task",
            "l3_category",
            "l3",
            "task",
            "task_type",
            "category",
            "type",
            default=category_value,
        )
    if str(category_value).casefold() in {"", "unknown", "none"}:
        category_value = _pick(
            reward_model,
            "l3_task",
            "l3_category",
            "l3",
            "task",
            "task_type",
            "category",
            "type",
            default=category_value,
        )
    prompt_question, prompt_options = _options_from_prompt(prompt_value)
    option_value = _pick(row, "options", "choices", "multi_choice_options", "multi-choice options")
    if option_value is None:
        option_value = _pick(extra_info, "options", "choices", "multi_choice_options")
    if option_value is None:
        option_value = _pick(reward_model, "options", "choices", "multi_choice_options")
    if benchmark != "xlrs" and isinstance(option_value, (list, tuple)):


        parsed_options = [
            {"label": str(item["label"]), "text": str(item["text"])} for item in option_value
        ]
    else:
        parsed_options = _options(option_value)
    if not parsed_options:
        parsed_options = prompt_options
    if question is None or (
        prompt_value is not None
        and _clean_prompt_text(question) == _clean_prompt_text(prompt_value)
    ):
        question = prompt_question or question
    case = Case(
        id=_pick(row, "id", "sample_id", "question_id", "index", default=index),
        image_id=_pick(row, "image_id", "img_id", default=None),
        gt=gt,
        question=(
            ""
            if question is None
            else str(question) if benchmark == "lrs" else (_clean_prompt_text(question) or "")
        ),
        options=parsed_options,
        image=image,
        category=(
            normalise_task(category_value) if benchmark == "xlrs" else str(category_value).strip()
        ),
        l2_category=str(
            _pick(
                row,
                "l2_category",
                "l2-category",
                "subcategory",
                default=_pick(extra_info, "l2_category", "l2-category", "subcategory", default=""),
            )
            or ""
        ).strip(),
        raw=dict(row),
        index=index,
        benchmark=benchmark,
        language="en" if benchmark == "xlrs" else str(row.get("language") or "en"),
        benchmark_metadata=dict(row.get("benchmark_metadata") or {}),
    )
    if benchmark != "lrs" and not case.options:
        inline = parse_inline_options(case.question)
        case.question = inline.question
        case.options = [{"label": option.label, "text": option.text} for option in inline.options]
    if not case.question.strip() or case.gt is None or case.image is None:
        raise ValueError(f"case {index} must contain image, question and ground truth")
    return case


def _load_hf_dataset(path: Path, split: str) -> Any:
    try:
        from datasets import (
            Dataset,
            DatasetDict,
            Image as HFImage,
            concatenate_datasets,
            load_dataset,
            load_from_disk,
        )
    except ImportError as exc:
        raise RuntimeError("Install datasets to read HuggingFace Arrow data") from exc
    try:
        dataset = load_from_disk(str(path))
    except (FileNotFoundError, ValueError, OSError):
        shards = sorted((path / split).glob("*.arrow"))
        if shards:
            dataset = concatenate_datasets([Dataset.from_file(str(shard)) for shard in shards])
        else:
            dataset = load_dataset(str(path), split=split)
    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise KeyError(
                f"split={split!r} is unavailable; available splits: {', '.join(dataset.keys())}"
            )
        dataset = dataset[split]
    if "image" in getattr(dataset, "column_names", ()):
        try:
            dataset = dataset.cast_column("image", HFImage(decode=False))
        except (AttributeError, TypeError, ValueError):


            pass
    return dataset


def _load_hf_cases(path: Path, split: str, limit: int | None) -> list[Case]:


    dataset = _load_hf_dataset(path, split)
    if "image" not in dataset.column_names:
        raise ValueError("HuggingFace dataset must contain an embedded 'image' column")
    count = min(len(dataset), int(limit)) if limit is not None else len(dataset)
    metadata = dataset.select(range(count)).remove_columns("image")
    return [
        _normalise(
            {
                **dict(metadata[index]),
                "image": {"__hf__": str(path.resolve()), "split": split, "index": index},
            },
            index,
        )
        for index in range(count)
    ]


def load_cases(
    path: str, limit: int | None = None, split: str = "train", *, dataset: str = "auto"
) -> list[Case]:
    """Read JSON/JSONL/Parquet or an offline HuggingFace Arrow directory."""
    file = Path(path).expanduser()
    benchmark = detect_benchmark(file, dataset)
    if benchmark == "lrs":
        from .lrs import iter_lrs_rows

        rows = iter_lrs_rows(file, split=split, limit=limit)
        return [_normalise(row, index) for index, row in enumerate(rows)]
    if benchmark == "mme_realworld_rs":
        from .mme_rs import iter_mme_rs_rows

        rows = iter_mme_rs_rows(file, split=split, limit=limit)
        return [_normalise(row, index) for index, row in enumerate(rows)]
    if file.is_dir():
        names = [
            f"{split.strip().lower()}.jsonl",
            f"{split.strip().lower()}.json",
            "questions.jsonl",
            "questions.json",
            "annotations.json",
            "data.jsonl",
            "data.json",
        ]
        candidates = [file / name for name in names if (file / name).is_file()]
        if not candidates:
            return _load_hf_cases(file, split, limit)
        file = candidates[0]
    if not file.is_file():
        raise FileNotFoundError(f"data file does not exist: {file}")
    cases = [_normalise(row, index) for index, row in enumerate(_read(file))]
    return cases[: int(limit)] if limit is not None else cases


def _resolve_hf_images(reference: Mapping[str, Any]) -> Any:
    key = (str(reference["__hf__"]), str(reference.get("split", "train")))
    dataset = _HF_CACHE.get(key)
    if dataset is None:
        dataset = _load_hf_dataset(Path(key[0]), key[1])
        _HF_CACHE[key] = dataset
    index = int(reference["index"])


    table = getattr(dataset, "_data", None)
    try:
        column = table.column("image") if table is not None else None
        if column is not None:
            return column[index].as_py()
    except (AttributeError, IndexError, TypeError, ValueError):
        pass
    return dataset[index]["image"]


def load_image(
    case: Case,
    root: str | None = None,
    *,
    max_source_pixels: int | None = None,
) -> list[Any]:
    """Resolve bounded image views in the benchmark's source order."""
    import PIL.Image

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PIL.Image.DecompressionBombWarning)
        value = (
            _resolve_hf_images(case.image)
            if isinstance(case.image, Mapping) and "__hf__" in case.image
            else case.image
        )
        if isinstance(value, Mapping) and any(
            key in value for key in ("__mme_tsv__", "__mme_json__")
        ):
            from .mme_rs import load_mme_image

            value = load_mme_image(value, root=root)
    sources = list(value) if isinstance(value, (list, tuple)) else [value]
    if not sources:
        raise ValueError("Image source sequence is empty")
    if case.benchmark == "lrs" and root is not None:
        identifiers = case.image_id if isinstance(case.image_id, list) else [case.image_id]
        if len(identifiers) == len(sources):
            sources = [
                str(Path(root).expanduser() / identifier)
                if isinstance(source, (str, Path)) and isinstance(identifier, str)
                and not Path(identifier).is_absolute()
                else source
                for source, identifier in zip(sources, identifiers)
            ]
    cap = max(1, int(max_source_pixels) // len(sources)) if max_source_pixels is not None else None
    with benchmark_image_limit():
        views = prepare_views(
            sources, root=root,
            **({"max_source_pixels": cap} if cap is not None else {}),
        )
    case.benchmark_metadata.update(
        input_layout="ordered_source_images",
        source_image_count=len(sources),
        source_view_counts=[1] * len(sources),
        source_order=list(range(1, len(sources) + 1)),
        pixel_budget_scope="per_case_divided_equally_across_source_images",
        source_pixel_budget=cap,
        prepared_view_sizes=[list(view.size) for view in views],
    )
    return views


def case_dict(case: Case) -> dict[str, Any]:
    payload = asdict(case)
    payload["raw"] = {}
    return payload


__all__ = ["Case", "case_dict", "load_cases", "load_image"]
