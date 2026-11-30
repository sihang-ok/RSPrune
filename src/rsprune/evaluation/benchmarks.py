"""Identify the three supported local benchmark releases."""
from pathlib import Path

BENCHMARKS = ("xlrs", "mme_realworld_rs", "lrs")


def canonical_benchmark(value):
    key = str(value or "xlrs").strip().casefold().replace("-", "_")
    aliases = {"mmerealworld_rs": "mme_realworld_rs", "mme_rs": "mme_realworld_rs",
               "lrs_vqa": "lrs", "lrsvqa": "lrs"}
    key = aliases.get(key, key)
    if key not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {value!r}; expected {BENCHMARKS}")
    return key


def detect_benchmark(path, requested="auto"):
    if requested != "auto":
        return canonical_benchmark(requested)
    path = Path(path).expanduser()
    names = {part.casefold().replace("-", "_") for part in path.parts[-4:]}
    if names & {"lrs", "lrs_vqa"} or path.name.casefold() == "lrs_vqa_merged.jsonl":
        return "lrs"
    if names & {"mme_realworld_rs", "mmerealworld_rs", "mme_rs", "mme_realworld", "mme_realworld_cn"} or path.name.startswith("MME_RealWorld"):
        return "mme_realworld_rs"
    if path.is_dir():
        if (path / "LRS_VQA_merged.jsonl").is_file():
            return "lrs"
        if (path / "mme_realworld_lite.tsv").is_file():
            return "mme_realworld_rs"
    if path.suffix.casefold() == ".tsv" and path.is_file():
        with path.open(encoding="utf-8-sig") as handle:
            header = set(handle.readline().rstrip("\r\n").split("\t"))
        if {"image", "question", "multi-choice options", "answer"} <= header:
            return "mme_realworld_rs"
    return "xlrs"
