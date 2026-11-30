"""Portable evaluation interface for RSPrune and its unpruned backbone."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re


DATASETS = ("xlrs", "lrs", "mme-rs")


def _model_configuration(model, *, offline=False, layer=None):
    if not isinstance(model, (str, Path)) or not str(model).strip():
        raise ValueError("model must be a checkpoint directory or Hugging Face model ID")
    path = Path(model).expanduser()
    if path.is_dir():
        config_file = path / "config.json"
        if not config_file.is_file():
            raise ValueError(f"Checkpoint directory has no config.json: {path}")
        config = json.loads(config_file.read_text(encoding="utf-8"))
        name, offline = str(path.resolve()), True
    else:
        if path.exists() or path.is_absolute() or str(model).startswith(("./", "../", "~")):
            raise FileNotFoundError(f"Checkpoint directory was not found: {path}")
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            str(model), local_files_only=offline, trust_remote_code=False
        ).to_dict()
        name = str(model)
    if config.get("model_type") != "qwen3_vl":
        raise ValueError("Only dense Qwen3-VL checkpoints with model_type='qwen3_vl' are supported")
    vision = config.get("vision_config")
    depth = vision.get("depth") if isinstance(vision, dict) else None
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError("The Qwen3-VL checkpoint must specify a positive vision_config.depth")
    if layer is not None and not 1 <= layer < depth:
        raise ValueError(f"Score layer {layer} requires a following visual block; depth={depth}")
    return name, offline, depth


def _parser():
    from .api import RSPruneConfig

    defaults = RSPruneConfig()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data", required=True, help="Local benchmark directory or annotations")
    parser.add_argument("--model", required=True, help="Local Qwen3-VL checkpoint or Hugging Face model ID")
    parser.add_argument("--dataset", choices=DATASETS, default="xlrs")
    parser.add_argument("--method", choices=("rsprune", "base"), default="rsprune")
    parser.add_argument("--output-dir", default="outputs/rsprune")
    parser.add_argument("--split", help="Defaults to train/all/full for XLRS/LRS/MME-RS")
    parser.add_argument("--image-root", help="Image directory when separate from the annotations")
    parser.add_argument("--layer", type=int, default=defaults.layer, help="Scoring block; gather follows block L+1")
    parser.add_argument("--prune-percent", type=float, help="Percentage removed: 80 for RSPrune, 0 for base")
    parser.add_argument("--max-image-pixels", type=int, default=defaults.max_image_pixels,
                        help="Source-image area budget per case")
    parser.add_argument("--max-new-tokens", type=int, default=defaults.max_new_tokens)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32", "auto"), default=defaults.dtype)
    parser.add_argument("--gpus", help="Comma-separated visible CUDA IDs; defaults to GPU 0 when available")
    parser.add_argument("--coverage-weight", type=float, default=defaults.coverage_weight, help="SEC coverage coefficient lambda")
    parser.add_argument("--semantic-temperature", type=float, default=defaults.semantic_temperature)
    parser.add_argument("--local-radius", type=int, default=defaults.local_radius)
    parser.add_argument("--vision-runtime", choices=("native", "cached"), default=defaults.vision_runtime,
                        help="Reuse native visual position geometry when cached")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--limit", type=int, help="Optional smoke-test case count")
    parser.add_argument("--offline", action="store_true", help="Read already-downloaded checkpoints only")
    parser.add_argument("--resume", action="store_true", help="Reuse compatible successful predictions")
    return parser


def get_args(argv=None):
    from .api import RSPruneConfig

    parser = _parser()
    public = parser.parse_args(argv)
    percent = public.prune_percent
    if percent is None:
        percent = 0.0 if public.method == "base" else RSPruneConfig().prune_percent
    if not math.isfinite(percent) or not 0 <= percent < 100:
        parser.error("--prune-percent must be finite and in [0,100)")
    if public.method == "base" and percent != 0:
        parser.error("--method base requires --prune-percent 0 or an omitted pruning budget")
    if public.layer < 1:
        parser.error("--layer must be at least 1 and have a following visual block")
    if min(public.max_image_pixels, public.max_new_tokens) <= 0 or (
        public.limit is not None and public.limit <= 0
    ):
        parser.error("Image, generated-token and case counts must be positive")
    if min(public.local_radius, public.seed) < 0:
        parser.error("Radius and seed must be nonnegative")
    if not math.isfinite(public.coverage_weight) or public.coverage_weight < 0:
        parser.error("--coverage-weight must be finite and nonnegative")
    if not math.isfinite(public.semantic_temperature) or public.semantic_temperature <= 0:
        parser.error("--semantic-temperature must be finite and positive")
    if public.method == "rsprune" and public.local_radius > 2:
        parser.error("SEC supports local radius 0, 1 or 2")
    if public.gpus is not None:
        ids = [part.strip() for part in public.gpus.split(",")]
        if not ids or any(not re.fullmatch(r"[0-9]+", part) for part in ids):
            parser.error("--gpus requires distinct, nonnegative visible CUDA IDs")
        ids = [str(int(part)) for part in ids]
        if len(set(ids)) != len(ids):
            parser.error("--gpus requires distinct, nonnegative visible CUDA IDs")
        public.gpus = ",".join(ids)

    public.prune_percent = percent
    return _runtime_options(vars(public))


def _runtime_options(options):
    """Apply the shared inference settings used by the CLI and Python API."""
    values = dict(options)
    dataset = values.get("dataset", "xlrs")
    values["dataset"] = "mme_realworld_rs" if dataset == "mme-rs" else dataset
    values["split"] = values.get("split") or {
        "xlrs": "train", "lrs": "all", "mme_realworld_rs": "full"
    }[values["dataset"]]
    values.update(
        query_chunk_size=256,
        group_chunk_size=32,
        source_chunk_size=256,
        max_attention_mb=512.0,
        cancellation_recovery="deferred" if values["method"] == "base" else "inline",
    )
    return argparse.Namespace(**values)


def main(argv=None):
    args = get_args(argv)
    from .evaluation.runner import run
    summary = run(args)
    if summary["errors"]:
        raise RuntimeError(f"{summary['errors']} failed cases were saved; rerun with --resume to retry")
    return summary


def entrypoint():
    main()
    return 0
