"""Stream the published LRS-VQA short-answer annotations without decoding images."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any


LRS_TASKS = (
    "reasoning",
    "object shape",
    "rural or urban",
    "object category",
    "object status",
    "count",
    "object color",
    "object background",
)
ANNOTATION_NAME = "LRS_VQA_merged.jsonl"


def _annotation(path: Path) -> tuple[Path, Path]:
    path = path.expanduser().resolve()
    if path.is_dir():
        candidates = [path / ANNOTATION_NAME, path / "LRS_VQA" / ANNOTATION_NAME]
        if path.name == "LRS_VQA":
            candidates.append(path.parent / ANNOTATION_NAME)
        for candidate in candidates:
            if candidate.is_file():
                path = candidate
                break
        else:
            raise FileNotFoundError(f"LRS-VQA directory has no {ANNOTATION_NAME}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"LRS-VQA annotations do not exist: {path}")
    if path.suffix.casefold() not in {".jsonl", ".ndjson"}:
        raise ValueError(f"LRS-VQA annotations must be a JSONL file: {path}")
    root = path.parent.parent if path.parent.name == "LRS_VQA" else path.parent
    return path, root


def _required_text(source: Mapping[str, Any], key: str, sample: str) -> str:
    value = source.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"LRS-VQA sample {sample!r} needs a nonempty {key}")
    return value


def _metadata(source: Mapping[str, Any], sample: str) -> dict[str, Any]:
    size = source.get("image_size")
    if (
        not isinstance(size, Sequence)
        or isinstance(size, (str, bytes, bytearray))
        or len(size) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in size
        )
    ):
        raise ValueError(f"LRS-VQA sample {sample!r} needs two positive image_size dimensions")
    metadata = {"image_size": list(size)}
    for key, length in (("hbox", 4), ("rbox", 8)):
        value = source.get(key)
        if value is not None and (
            not isinstance(value, Sequence)
            or isinstance(value, (str, bytes, bytearray))
            or len(value) != length
            or any(
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not math.isfinite(number)
                for number in value
            )
        ):
            raise ValueError(f"LRS-VQA sample {sample!r} has invalid {key} metadata")
        metadata[key] = list(value) if value is not None else None
    for key in ("abs_size", "size_bin"):
        value = source.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"LRS-VQA sample {sample!r} has invalid {key} metadata")
        metadata[key] = value
    return metadata


def iter_lrs_rows(
    path: Path, split: str = "train", limit: int | None = None
) -> Iterator[dict[str, Any]]:
    """Yield the unsplit release's original short-answer questions and image paths.

    Hugging Face names the entire published annotation file ``train``. It is
    also available as ``all`` here; neither name creates a train/test partition.
    Object boxes and size labels are retained only as metadata, never used to
    crop an image or augment the question supplied to the model.
    """
    if str(split).strip().casefold() not in {"train", "all"}:
        raise ValueError("LRS-VQA is an unsplit release; use split='train' or 'all'")
    if limit is not None and limit <= 0:
        raise ValueError("LRS-VQA sample limit must be positive")
    annotation, root = _annotation(Path(path))
    seen, count = set(), 0
    with annotation.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                source = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid LRS-VQA JSON at {annotation}:{number}") from error
            if not isinstance(source, Mapping):
                raise ValueError(f"LRS-VQA annotation {annotation}:{number} must be an object")
            sample = _required_text(source, "question_id", f"line {number}")
            if sample in seen:
                raise ValueError(f"Duplicate LRS-VQA question_id: {sample!r}")
            seen.add(sample)
            question = _required_text(source, "text", sample)
            answer = _required_text(source, "ground_truth", sample)
            category = _required_text(source, "category", sample)
            if category not in LRS_TASKS:
                raise ValueError(f"LRS-VQA sample {sample!r} has unknown category {category!r}")
            image_id = _required_text(source, "image", sample)
            image = Path(image_id).expanduser()
            image = image if image.is_absolute() else root / image
            yield {
                "id": sample,
                "image_id": image_id,
                "image": str(image.resolve()),
                "question": question,
                "gt": answer,
                "options": [],
                "category": category,
                "l2_category": "",
                "benchmark": "lrs",
                "language": "en",
                "benchmark_metadata": {
                    "dataset_name": "LRS-VQA",
                    "source_root": str(root),
                    "source_annotation": str(annotation),
                    "source_dataset": sample.split("_", 1)[0],
                    "release_split": "unsplit",
                    **_metadata(source, sample),
                },
            }
            count += 1
            if limit is not None and count >= limit:
                return
    if count == 0:
        raise ValueError(f"LRS-VQA annotations contain no questions: {annotation}")


__all__ = ["LRS_TASKS", "ANNOTATION_NAME", "iter_lrs_rows"]
