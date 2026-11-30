"""Lazy MME-RealWorld remote-sensing readers and the official A--E prompt.

The bundled TSV and JSON shards contain large base64 images. Cases retain
only byte references; decoding happens for the particular inference sample.
"""

from __future__ import annotations

import ast
import base64
import csv
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterator, Mapping, Sequence


_CHUNK = 4 * 1024 * 1024
_TSV_INDEX: dict[str, dict[str, dict[str, Any]]] = {}
_JSON_INDEX: dict[str, dict[str, dict[str, Any]]] = {}
_OPTION = re.compile(r"^\s*(?:\(([A-Ea-e])\)|([A-Ea-e])[.):：\-])\s*(.*?)\s*$", re.DOTALL)
MME_RS_TASKS = ("position", "color", "count")


def _natural(path: Path):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def _language(path: Path) -> str:
    return "zh" if re.search(r"(?:[_-]cn|[_-]zh)(?:[/_.-]|$)", str(path).lower()) else "en"


def resolve_mme_sources(path: Path, split: str = "train") -> tuple[list[Path], str]:
    """Resolve the local default Lite TSV, explicit file, full EN or CN shards."""
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() not in {".tsv", ".json", ".jsonl"}:
            raise ValueError(f"Unsupported MME data source: {path}")
        variant = "lite" if "lite" in path.name.lower() else "full"
        return [path], variant + ("-cn" if _language(path) == "zh" else "")
    if not path.is_dir():
        raise FileNotFoundError(path)
    requested = str(split).casefold().replace("_", "-")
    chinese = requested in {"cn", "zh", "full-cn", "full-zh"} or _language(path) == "zh"
    full = requested in {"full", "en", "full-en"} or chinese
    if not full:
        for name in ("mme_realworld_lite.tsv", "MME-RealWorld-Lite.tsv"):
            if (path / name).is_file():
                return [path / name], "lite"
    directory = path
    candidate = path / ("MME-RealWorld-CN" if chinese else "MME-RealWorld")
    if candidate.is_dir():
        directory = candidate
    shards = sorted(directory.glob("*base64*.json"), key=_natural)
    if shards:
        return shards, "full-cn" if chinese else "full"
    for name in (
        "MME_RealWorld_CN.json" if chinese else "MME_RealWorld.json",
        "MME-RealWorld-CN.tsv" if chinese else "MME-RealWorld.tsv",
    ):
        if (directory / name).is_file():
            return [directory / name], "full-cn" if chinese else "full"
    raise FileNotFoundError(f"No MME-RealWorld TSV or annotation shards found in {path}")


class _BinaryLines:
    def __init__(self, handle):
        self.handle = handle

    def __iter__(self):
        return self

    def __next__(self):
        line = self.handle.readline()
        if not line:
            raise StopIteration
        return line.decode("utf-8")


def _tsv_records(path: Path):
    csv.field_size_limit(sys.maxsize)
    with path.open("rb") as handle:
        reader = csv.reader(_BinaryLines(handle), delimiter="\t")
        header = next(reader)
        if header:
            header[0] = header[0].lstrip("\ufeff")
        if "image" not in header:
            raise ValueError(f"MME TSV is missing the image column: {path}")
        image_column = header.index("image")
        index_column = header.index("index") if "index" in header else None
        while True:
            offset = handle.tell()
            try:
                values = next(reader)
            except StopIteration:
                return
            if not values:
                continue
            if len(values) != len(header):
                raise ValueError(f"MME TSV column count mismatch at byte {offset}: {path}")
            yield dict(zip(header, values)), {
                "__mme_tsv__": {
                    "path": str(path),
                    "offset": offset,
                    "image_column": image_column,
                    "index_column": index_column,
                }
            }


def _json_records(path: Path):
    """Stream a top-level JSON array with exact UTF-8 object byte ranges."""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8", newline="") as handle:
        buffer, position, byte_base = "", 0, 0
        started = eof = False
        while True:
            while position < len(buffer) and (
                buffer[position].isspace() or buffer[position] in {",", "\ufeff"}
            ):
                position += 1
            if position == len(buffer):
                byte_base += len(buffer.encode("utf-8"))
                buffer, position = handle.read(_CHUNK), 0
                if not buffer:
                    if started:
                        raise ValueError(f"MME JSON array is incomplete: {path}")
                    raise ValueError(f"MME JSON source is empty: {path}")
                continue
            if not started:
                if buffer[position] != "[":
                    raise ValueError(f"MME JSON source must contain a top-level array: {path}")
                started = True
                position += 1
                continue
            if buffer[position] == "]":
                return
            start = position
            try:
                row, end = decoder.raw_decode(buffer, start)
            except json.JSONDecodeError as error:
                if eof:
                    raise ValueError(f"Invalid MME JSON object in {path}") from error
                byte_base += len(buffer[:start].encode("utf-8"))
                buffer = buffer[start:]
                position = 0
                more = handle.read(_CHUNK)
                if not more:
                    eof = True
                buffer += more
                continue
            if not isinstance(row, Mapping):
                raise ValueError(f"MME JSON entries must be objects: {path}")
            yield dict(row), {
                "__mme_json__": {
                    "path": str(path),
                    "offset": byte_base + len(buffer[:start].encode("utf-8")),
                    "length": len(buffer[start:end].encode("utf-8")),
                }
            }
            position = end
            if position >= _CHUNK:
                byte_base += len(buffer[:position].encode("utf-8"))
                buffer, position = buffer[position:], 0


def _jsonl_records(path: Path):
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                return
            if not line.strip():
                continue
            row = json.loads(line.decode("utf-8"))
            if not isinstance(row, Mapping):
                raise ValueError(f"MME JSONL entries must be objects: {path}")
            yield dict(row), {
                "__mme_json__": {"path": str(path), "offset": offset, "length": len(line)}
            }


def _records(path: Path):
    if path.suffix.lower() == ".tsv":
        return _tsv_records(path)
    if path.suffix.lower() == ".jsonl":
        return _jsonl_records(path)
    return _json_records(path)


def _choices(row: Mapping[str, Any]) -> list[dict[str, str]]:
    value = row.get("multi-choice options", row.get("Answer choices", row.get("options")))
    if value is None:
        value = {letter: row[letter] for letter in "ABCDE" if row.get(letter) is not None}
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            value = [line for line in value.splitlines() if _OPTION.match(line)]
    if isinstance(value, Mapping):
        value = [{"label": key, "text": text} for key, text in value.items()]
    result = []
    for number, item in enumerate(value or []):
        if isinstance(item, Mapping):
            label = str(item.get("label", chr(65 + number))).upper()
            text = str(item.get("text", item.get("value", ""))).strip()
        else:
            text = str(item).strip()
            match = _OPTION.match(text)
            label = (match[1] or match[2]).upper() if match else chr(65 + number)
            text = match[3] if match else text
        if len(label) != 1 or label not in "ABCDE":
            raise ValueError(f"Invalid MME answer choice: {item!r}")
        result.append({"label": label, "text": text})


    if not result:
        raise ValueError("MME records need A--E answer choices")
    return result


def _categories(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    category = str(row.get("category", ""))
    if row.get("Task") is not None:
        task = str(row["Task"])
        domain = str(row.get("Subtask", ""))
        leaf = str(row.get("Category", ""))
        category = f"{task}/{domain}"
    else:
        task, separator, domain = category.partition("/")
        if not separator:
            raise ValueError(f"MME category must contain Task/domain: {category!r}")
        leaf = str(row.get("l2-category", row.get("l2_category", "")))
    task = {"perception": "Perception", "reasoning": "Reasoning"}.get(task.casefold(), task)
    return category, task, domain, leaf


def _is_mme_rs_row(row: Mapping[str, Any]) -> bool:
    _, _, domain, leaf = _categories(row)
    domain = re.sub(r"[\s_-]+", "", domain).casefold()
    return domain in {"remotesensing", "遥感"} and leaf.strip().casefold() in MME_RS_TASKS


def _normalise(
    row: Mapping[str, Any],
    reference: dict[str, Any],
    variant: str,
) -> dict[str, Any]:
    index = row.get("index", row.get("Question_id", row.get("id")))
    if index is None:
        raise ValueError("MME record has no index or Question_id")
    if isinstance(index, str) and index.isdigit():
        index = int(index)
    category, task, domain, leaf = _categories(row)
    image = row.get("image", row.get("Image"))
    if image is None:
        raise ValueError(f"MME image is missing for index {index}")

    source = next(iter(reference.values()))["path"]
    language = _language(Path(source))
    options = _choices(row)
    labels = [item["label"] for item in options]
    duplicate_labels = sorted({label for label in labels if labels.count(label) > 1})
    blank_labels = sorted({item["label"] for item in options if not item["text"]})
    answer = str(row.get("answer", row.get("Ground truth", ""))).strip().upper()
    if answer not in {item["label"] for item in options}:
        raise ValueError(f"Invalid MME ground truth for index {index}: {answer!r}")
    question = str(row.get("question", row.get("Text", ""))).strip()
    if not question:
        raise ValueError(f"MME question is empty for index {index}")
    return {
        "id": index,
        "image_id": row.get("image_id", index),
        "image": reference,
        "question": question,
        "options": options,
        "gt": answer,
        "category": leaf.strip().casefold(),
        "l2_category": leaf,
        "benchmark": "mme_realworld_rs",
        "language": language,
        "task_group": task,
        "domain": domain,
        "benchmark_metadata": {
            "task": task,
            "subtask": domain,
            "category": leaf.strip().casefold(),
            "subset": "remote_sensing_position_color_count",
            "original_category": category,
            "original_l2_category": leaf,
            "language": language,
            "variant": variant,
            "original_index": index,
            **({"duplicate_option_labels": duplicate_labels} if duplicate_labels else {}),
            **({"blank_option_labels": blank_labels} if blank_labels else {}),
        },
    }


def iter_mme_rs_rows(
    path: Path, split: str = "train", limit: int | None = None
) -> Iterator[dict[str, Any]]:
    """Yield the three remote-sensing tasks with lazy source-image references."""
    if limit is not None and limit <= 0:
        raise ValueError("MME-RS sample limit must be positive")
    sources, variant = resolve_mme_sources(path, split)
    count = 0
    for source in sources:
        for raw, reference in _records(source):
            if not _is_mme_rs_row(raw):
                continue
            yield _normalise(raw, reference, variant)
            count += 1
            if limit is not None and count >= limit:
                return


def _read_reference(reference: Mapping[str, Any]) -> Any:
    if "__mme_tsv__" in reference:
        info = reference["__mme_tsv__"]
        with Path(info["path"]).open("rb") as handle:
            handle.seek(int(info["offset"]))
            csv.field_size_limit(sys.maxsize)
            values = next(csv.reader(_BinaryLines(handle), delimiter="\t"))
        return values[int(info["image_column"])]
    if "__mme_json__" in reference:
        info = reference["__mme_json__"]
        with Path(info["path"]).open("rb") as handle:
            handle.seek(int(info["offset"]))
            row = json.loads(handle.read(int(info["length"])).decode("utf-8"))
        return row.get("image", row.get("Image"))
    raise ValueError("Not an MME image byte reference")


def load_mme_image(reference: Mapping[str, Any], root: str | Path | None = None) -> Any:
    """Resolve one base64 image to bytes without eager PIL/RGB conversion."""
    info = next(iter(reference.values()))
    path = Path(info["path"])
    value = _read_reference(reference)
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    seen = set()
    while isinstance(value, str) and value.strip().isdigit() and len(value.strip()) < 64:
        identifier = value.strip()
        if identifier in seen:
            raise ValueError(f"Cyclic MME image reference {identifier} in {path}")
        seen.add(identifier)
        candidates = [path]
        directories = [
            path.parent,
            path.parent / ("MME-RealWorld-CN" if _language(path) == "zh" else "MME-RealWorld"),
        ]
        for directory in directories:
            candidates.extend(
                source
                for source in sorted(directory.glob("*base64*.json"), key=_natural)
                if source not in candidates
            )
        target = None
        for source in candidates:
            cache = _TSV_INDEX if source.suffix.lower() == ".tsv" else _JSON_INDEX
            if str(source) not in cache:
                cache[str(source)] = {
                    str(row.get("index", row.get("Question_id", row.get("id")))): ref
                    for row, ref in _records(source)
                }
            target = cache[str(source)].get(identifier)
            if target is not None:
                break
        if target is None:
            raise ValueError(f"Missing MME image reference {identifier} in {path}")
        path = Path(next(iter(target.values()))["path"])
        value = _read_reference(target)
        if isinstance(value, int) and not isinstance(value, bool):
            value = str(value)

    def resolve(image):
        if isinstance(image, str):
            text = image.strip()
            data_uri = text.startswith("data:image/")
            if data_uri:
                text = text.partition(",")[2]
            if (
                data_uri
                or len(text) > 256
                or text.startswith(("/9j/", "iVBOR", "R0lGOD", "UklGR", "Qk", "SUkq", "TU0A"))
            ):
                return base64.b64decode(text, validate=True)
            candidate = Path(text)
            return str(
                candidate if candidate.is_absolute() else Path(root or path.parent) / candidate
            )
        raise ValueError(f"Unsupported MME image value in {path}")

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [resolve(image) for image in value]
    return resolve(value)


def build_mme_prompt(
    question: str, options: Sequence[Mapping[str, str]], language: str = "en"
) -> str:
    choices = "\n".join(f"({item['label']}) {item['text']}" for item in options)
    if language in {"zh", "cn"}:
        return (
            f"{question.strip()}\n选项如下所示:\n{choices}\n"
            "根据图像选择上述多项选择题的最佳答案。只需回答正确选项的字母（A, B, C, D 或 E）。\n"
            "最佳答案为："
        )
    return (
        f"{question.strip()}\nThe choices are listed below:\n{choices}\n"
        "Select the best answer to the above multiple-choice question based on the image. "
        "Respond with only the letter (A, B, C, D, or E) of the correct option.\n"
        "The best answer is:"
    )


__all__ = [
    "MME_RS_TASKS",
    "iter_mme_rs_rows",
    "resolve_mme_sources",
    "load_mme_image",
    "build_mme_prompt",
]
