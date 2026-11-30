"""Worker orchestration, resumable checkpoints and native benchmark reports."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import tempfile
from datetime import datetime

from .metrics import evaluate, load_jsonl, save_markdown
from .image_protocol import resume_image_protocol_matches


RESUME_KEYS = (
    "data", "model", "image_root", "method", "layer", "prune_percent",
    "dtype", "split", "limit", "max_image_pixels", "max_new_tokens",
    "semantic_temperature", "coverage_weight", "local_radius", "query_chunk_size",
    "group_chunk_size", "source_chunk_size", "max_attention_mb",
    "seed", "cancellation_recovery", "benchmark", "benchmark_variant",
    "benchmark_language", "answer_protocol", "wordnet_version", "vision_runtime",
)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _validate_resume_config(source, args):
    cfg = dict(vars(args) if not isinstance(args, dict) else args)
    if "benchmark" not in cfg:
        from .benchmarks import detect_benchmark

        cfg["benchmark"] = detect_benchmark(cfg["data"], cfg.get("dataset", "auto"))
    path = Path(source).with_name("config.json")
    previous = json.loads(path.read_text(encoding="utf-8"))
    mismatches = [key for key in RESUME_KEYS if previous.get(key) != cfg.get(key)]
    if mismatches:
        raise ValueError("Resume configuration differs: " + ", ".join(mismatches))


def _select_resume_cases(cases, source, *, max_source_pixels):
    if source is None:
        return cases, []
    previous = load_jsonl(source)
    current = {int(case.index): case for case in cases}
    successful = {
        int(row["index"]): row
        for row in previous
        if row.get("status") != "error" and int(row["index"]) in current
        and resume_image_protocol_matches(
            current[int(row['index'])], row, max_source_pixels=max_source_pixels
        )
    }
    return (
        [case for case in cases if int(case.index) not in successful],
        [successful[index] for index in sorted(successful)],
    )


def _seed_checkpoint(output, rows):
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".checkpoint_", dir=destination.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_row(row, cfg):
    if row.get("status") == "error":
        return False
    if cfg["method"] == "base":
        if row["retained_tokens"] != row["original_image_tokens"]:
            raise ValueError("base did not retain all visual groups")
        return True
    counts = row["per_view_group_counts"]
    selected = row["selected_indices"]
    if len(selected) != len(counts):
        raise ValueError("selection/view count mismatch")
    for ids, count in zip(selected, counts):
        expected = max(1, round(count * (1 - cfg["prune_percent"] / 100)))
        if len(ids) != expected or ids != sorted(set(ids)) or min(ids) < 0 or max(ids) >= count:
            raise ValueError(
                "selection violated the exact per-view group budget or original ID order"
            )
    trace = row["vision_layer_token_counts"]
    unit = row["vision_merge_unit"]
    full = row["original_image_tokens"] * unit
    compact = row["retained_tokens"] * unit
    boundary = cfg["layer"] + 1
    if len(trace) != cfg["vision_depth"] or trace != [full] * boundary + [compact] * (
        len(trace) - boundary
    ):
        raise ValueError("visual blocks did not use the expected full/compact token lengths")
    return True


def _devices(cfg):
    import torch

    if not torch.cuda.is_available():
        if cfg["gpus"] is not None:
            raise RuntimeError("CUDA GPUs were requested but CUDA is unavailable")
        devices = ["cpu"]
    else:
        ids = str(cfg["gpus"] or "0").split(",")
        if (
            not ids
            or len(ids) != len(set(ids))
            or any(not i.strip().isdigit() or int(i) >= torch.cuda.device_count() for i in ids)
        ):
            raise ValueError("invalid --gpus list")
        devices = [f"cuda:{int(i)}" for i in ids]
    if cfg["method"] == "rsprune":
        from ..pruning.sec import _require_cuda

        for device in devices:
            _require_cuda(device)
    return devices


def _run_workers(cases, cfg, devices, log, *, initial_rows=()):
    from tqdm import tqdm

    processed_count = len(initial_rows)
    correct_count = sum(
        bool(row.get("correct")) and row.get("status") != "error" for row in initial_rows
    )
    error_count = sum(row.get("status") == "error" or "error" in row for row in initial_rows)
    progress_options = dict(
        total=processed_count + len(cases), initial=processed_count, desc="Testing", unit="case"
    )
    if not cases:
        with tqdm(**progress_options) as progress:
            progress.set_postfix(
                micro_acc=f"{correct_count / processed_count if processed_count else 0:.4f}",
                errors=error_count,
            )
        return []
    from .data import case_dict
    from .worker import worker

    context = mp.get_context("spawn")
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=worker,
            args=(device, [case_dict(case) for case in cases[index::len(devices)]],
                  cfg, result_queue),
        )
        for index, device in enumerate(devices) if cases[index::len(devices)]
    ]
    completed = 0
    indices = set()
    failures = []
    compact_rows = []
    with Path(cfg["output"]).open("a", encoding="utf-8") as handle, tqdm(
        **progress_options
    ) as progress:
        for process in processes:
            process.start()
        try:
            while completed < len(processes):
                try:
                    kind, value = result_queue.get(timeout=1)
                except queue.Empty:
                    if all(not process.is_alive() for process in processes):
                        try:
                            kind, value = result_queue.get(timeout=2)
                        except queue.Empty:
                            break
                    else:
                        continue
                if kind == "row":
                    try:
                        _validate_row(value, cfg)
                    except Exception as error:
                        value.update(status="error", correct=False, error=str(error))
                    handle.write(json.dumps(value, ensure_ascii=False) + "\n")
                    handle.flush()
                    indices.add(int(value["index"]))
                    compact = dict(value)
                    compact.pop("pruning_diagnostics", None)
                    compact.pop("selected_indices", None)
                    compact_rows.append(compact)
                    processed_count += 1
                    correct_count += int(bool(value.get("correct")) and value.get("status") != "error")
                    error_count += int(value.get("status") == "error" or "error" in value)
                    progress.update(1)
                    progress.set_postfix(micro_acc=f"{correct_count / processed_count:.4f}", errors=error_count)
                    if value.get("status") == "error":
                        log(f"case {value['index']} failed: {value.get('error')}")
                elif kind == "worker_error":
                    failures.append(value)
                elif kind == "done":
                    completed += 1
        finally:
            for process in processes:
                if completed < len(processes) and process.is_alive():
                    process.terminate()
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)
            result_queue.close()
            result_queue.join_thread()
    exits = [process.exitcode for process in processes if process.exitcode != 0]
    if failures or exits or indices != {int(case.index) for case in cases}:
        raise RuntimeError(
            f"worker run incomplete; exit codes={exits}; details={failures}. Saved results can be resumed."
        )
    return compact_rows


def _resume_source(cfg):
    if not cfg["resume"]:
        return None
    paths = list(Path(cfg["output_dir"]).glob("*/results.jsonl"))
    return max(paths, key=lambda p: (p.stat().st_mtime_ns, p.parent.name)) if paths else None


def run(args):
    from .data import load_cases

    cfg = dict(vars(args))
    devices = _devices(cfg)
    cfg["data"] = str(Path(cfg["data"]).expanduser().resolve())
    model = Path(cfg["model"]).expanduser()
    if model.is_dir():
        cfg["model"], cfg["offline"] = str(model.resolve()), True
    data = Path(cfg["data"])
    cfg["image_root"] = str(
        Path(cfg["image_root"] or (data if data.is_dir() else data.parent)).expanduser().resolve()
    )
    cfg["output_dir"] = str(Path(cfg["output_dir"]).expanduser().resolve())
    if "vision_depth" not in cfg:
        from ..cli import _model_configuration

        cfg["model"], cfg["offline"], cfg["vision_depth"] = _model_configuration(
            cfg["model"], offline=cfg["offline"],
            layer=cfg["layer"] if cfg["method"] == "rsprune" else None,
        )
    cases = load_cases(cfg["data"], cfg["limit"], cfg["split"], dataset=cfg["dataset"])
    if not cases:
        raise ValueError("no evaluation cases were found")
    benchmarks = {case.benchmark for case in cases}
    if len(benchmarks) != 1:
        raise ValueError("An evaluation run must use one benchmark protocol")
    cfg.update(
        benchmark=cases[0].benchmark,
        benchmark_variant=(
            cases[0].benchmark_metadata.get("variant", "default")
            if cases[0].benchmark != "xlrs"
            else "default"
        ),
        benchmark_language=cases[0].language if cases[0].benchmark != "xlrs" else "en",
    )
    if (
        cfg["benchmark"] != "xlrs"
        and not args.image_root
        and cases[0].benchmark_metadata.get("source_root")
    ):
        cfg["image_root"] = str(Path(cases[0].benchmark_metadata["source_root"]).resolve())
    if cfg["benchmark"] == "lrs":
        from .lrs_scoring import prepare_lrs_scoring

        cfg["lrs_scoring_data_root"] = cases[0].benchmark_metadata["source_root"]
        cfg.update(prepare_lrs_scoring(cfg["lrs_scoring_data_root"]))
    source = _resume_source(cfg)
    if source:
        _validate_resume_config(source, cfg)
    pending, reused = _select_resume_cases(
        cases, source, max_source_pixels=cfg['max_image_pixels']
    )
    root = Path(cfg["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%m%d_%H%M%S")
    run_dir = root / stamp
    counter = 0
    while run_dir.exists():
        counter += 1
        run_dir = root / f"{stamp}_{counter:03d}"
    run_dir.mkdir()
    cfg.update(output=str(run_dir / "results.jsonl"), case_count=len(cases))
    _write_json(run_dir / "config.json", {**cfg, "devices": devices})
    with (run_dir / "test.log").open("w", encoding="utf-8") as log_file:

        def log(message):
            print(message, flush=True)
            log_file.write(datetime.now().isoformat(timespec="seconds") + " " + message + "\n")
            log_file.flush()

        log(
            f"benchmark={cfg['benchmark']} variant={cfg['benchmark_variant']} "
            f"method={cfg['method']} cases={len(cases)} devices={devices}"
        )
        log(f"reused={len(reused)} pending={len(pending)}")
        _seed_checkpoint(cfg["output"], reused)
        generated = _run_workers(pending, cfg, devices, log, initial_rows=reused)
        rows = sorted(
            {int(row["index"]): row for row in reused + generated}.values(),
            key=lambda row: int(row["index"]),
        )
        summary = evaluate(rows)
        summary.update(
            benchmark_variant=cfg["benchmark_variant"],
            benchmark_language=cfg["benchmark_language"],
        )
        if cfg["benchmark"] == "lrs":
            summary.update(
                answer_protocol=cfg["answer_protocol"], wordnet_version=cfg["wordnet_version"]
            )
        if summary["total"] != len(cases):
            raise RuntimeError("case count mismatch; no complete summary will be published")
        valid = [row for row in rows if row.get("status") != "error"]
        summary["avg_retention_ratio"] = (
            sum(row["retention_ratio"] for row in valid) / len(valid) if valid else None
        )
        _write_json(run_dir / "summary.json", summary)
        label = (
            "Qwen3-VL base" if cfg["method"] == "base"
            else f"RSPrune; L={cfg['layer']}; removed={cfg['prune_percent']:g}%"
        )
        display = dict(
            cfg, method_label=label, visual_pruning=cfg["method"] != "base",
            visual_keep_ratio=1 - cfg["prune_percent"] / 100,
        )
        save_markdown(run_dir / "results.md", summary, config=display)
        metric = (
            "macro accuracy"
            if cfg["benchmark"] in {"xlrs", "mme_realworld_rs"}
            else "overall accuracy"
        )
        accuracy = summary.get("primary_acc", summary["macro_acc"])
        accuracy_text = f"{accuracy:.4f}" if accuracy is not None else "— (missing task categories)"
        log(f"{metric}={accuracy_text}; errors={summary['errors']}")
        log(f"saved: {run_dir}")
        return summary
