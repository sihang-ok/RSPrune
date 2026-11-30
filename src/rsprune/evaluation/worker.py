"""Persistent per-device inference and benchmark prediction records."""
from __future__ import annotations

import gc
import random
import traceback
from typing import Any

from .data import Case, load_image
from .metrics import score_prediction

def _dtype(requested, device):
    if requested != "auto":
        return requested
    import torch

    return (
        ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
        if device.startswith("cuda")
        else "fp32"
    )


def build_runner(device, cfg):
    from rsprune.models.base import BaseQwenVL
    from rsprune.models.qwen3 import RSPruneRunner

    if cfg["method"] == "rsprune":
        from rsprune.pruning.sec import _require_cuda

        _require_cuda(device)
    common = dict(
        name=cfg["model"],
        device=device,
        dtype=_dtype(cfg["dtype"], device),
        max_new_tokens=cfg["max_new_tokens"],
        max_image_pixels=cfg["max_image_pixels"],
        local_files_only=cfg["offline"],
        vision_runtime=cfg.get("vision_runtime", "native"),
    )
    if cfg["method"] == "base":
        return BaseQwenVL(**common)
    return RSPruneRunner(
        **common,
        visual_keep_ratio=1 - cfg["prune_percent"] / 100,
        layer=cfg["layer"],
        rsprune_coverage_weight=cfg["coverage_weight"],
        rsprune_temperature=cfg["semantic_temperature"],
        rsprune_query_chunk=cfg["query_chunk_size"],
        rsprune_group_chunk=cfg["group_chunk_size"],
        rsprune_key_chunk=cfg["source_chunk_size"],
        rsprune_local_radius=cfg["local_radius"],
        rsprune_max_attention_mb=cfg["max_attention_mb"],
        rsprune_cancellation_recovery=cfg["cancellation_recovery"],
    )


def _load(case, cfg):
    return load_image(
        case, cfg["image_root"], max_source_pixels=cfg["max_image_pixels"]
    )


def make_record(output, case, cfg, model, device):
    base = cfg["method"] == "base"
    grid = getattr(output, "image_grid_thw", None) or getattr(model, "last_image_grid_thw", None)
    if grid is None:
        raise RuntimeError("native processor grid was not captured")
    unit = int(model.config.vision_config.spatial_merge_size) ** 2
    raw_counts = [int(t) * int(h) * int(w) for t, h, w in grid]
    original = sum(raw_counts) // unit
    selections = [] if base else output.selected_indices
    keep = [n // unit for n in raw_counts] if base else [len(ids) for ids in selections]
    if sum(keep) != int(output.image_tokens):
        raise RuntimeError("retained group count differs from native LLM visual slots")
    answer, correct, details = score_prediction(
        case.gt, output.answer, case.options, case.question, case.category,
        benchmark=case.benchmark,
    )
    record = case.record(
        answer=answer, status=details["status"], correct=correct,
        raw_model_answer=output.answer,
        method=cfg["method"],
        vision_runtime=cfg.get("vision_runtime", "native"),
        device=device,
        dtype=_dtype(cfg["dtype"], device), input_tokens=output.input_tokens,
        output_tokens=output.output_tokens, original_image_tokens=original,
        retained_tokens=sum(keep), image_tokens=output.image_tokens,
        retention_ratio=sum(keep) / original, image_grid_thw=grid,
        per_view_group_counts=[n // unit for n in raw_counts],
        **{key: value for key, value in details.items() if key != "status"},
    )
    geometry_cache = getattr(model, "_vision_runtime_cache", None)
    if geometry_cache is not None:
        record["vision_runtime_cache"] = geometry_cache.snapshot()
    if not base:
        record.update(
            selected_indices=selections,
            vision_merge_unit=unit, vision_layer_token_counts=output.vision_layer_token_counts,
            selection_layer=cfg["layer"],
        )
        debug = getattr(output, "rsprune_debug", [])
        keys = (
            "algorithm_id", "greedy_executed", "coverage_graph_computed", "N", "K",
            "query_group_count", "query_group_budget", "source_query_count",
            "query_chunk_count", "cancellation_recomputed_group_ids",
            "stable_recomputed_group_ids", "statistics_implementation",
            "cancellation_recovery", "query_chunk_effective",
            "max_attention_chunk_shape", "inline_recovered_tuple_count",
        )
        debug = [{key: view[key] for key in keys if key in view} for view in debug]
        record["pruning_diagnostics"] = debug
    return record


def worker(device: str, rows: list[dict[str, Any]], cfg: dict[str, Any], output_queue):
    try:
        import numpy as np
        import torch

        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        if device.startswith("cuda"):
            torch.cuda.set_device(device)
            torch.cuda.manual_seed_all(cfg["seed"])
        if cfg.get("benchmark") == "lrs":
            from .lrs_scoring import prepare_lrs_scoring

            prepare_lrs_scoring(cfg.get("lrs_scoring_data_root", cfg["data"]))
        print(f"[{device}] loading {cfg['method']}: {cfg['model']}", flush=True)
        model = build_runner(device, cfg)
        for position, raw_case in enumerate(rows):
            case = Case(**raw_case)
            images = output = None
            try:
                images = _load(case, cfg)
                kwargs = {} if cfg["method"] == "base" else {"scoring_text": case.question}
                output = model.answer(images, case.eval_prompt(), **kwargs)
                record = make_record(output, case, cfg, model, device)
            except Exception as error:
                record = case.record(
                    answer="", status="error", correct=False,
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(), device=device,
                )
            output_queue.put(("row", record))
            images = output = None
            if (position + 1) % 64 == 0:
                gc.collect()
    except Exception as error:
        output_queue.put(("worker_error", f"{type(error).__name__}: {error}\n{traceback.format_exc()}"))
    finally:
        output_queue.put(("done", device))
