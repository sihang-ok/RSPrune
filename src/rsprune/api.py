"""Persistent single-model inference with separate question and prompt inputs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any


@dataclass(frozen=True)
class RSPruneConfig:
    layer: int = 17
    prune_percent: float = 80.0
    max_image_pixels: int = 2048**2
    max_new_tokens: int = 32
    dtype: str = "bf16"
    vision_runtime: str = "native"
    coverage_weight: float = 1.0
    semantic_temperature: float = 1.0
    local_radius: int = 1
    seed: int = 0
    offline: bool = False

    def __post_init__(self):
        for name, minimum in (("layer", 1), ("max_image_pixels", 1),
                              ("max_new_tokens", 1), ("local_radius", 0), ("seed", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(self.prune_percent) or not 0 <= self.prune_percent < 100:
            raise ValueError("prune_percent must be finite and in [0,100)")
        if not math.isfinite(self.coverage_weight) or self.coverage_weight < 0:
            raise ValueError("coverage_weight must be finite and nonnegative")
        if not math.isfinite(self.semantic_temperature) or self.semantic_temperature <= 0:
            raise ValueError("semantic_temperature must be finite and positive")
        if self.dtype not in {"bf16", "fp16", "fp32", "auto"}:
            raise ValueError("dtype must be bf16, fp16, fp32 or auto")
        if self.vision_runtime not in {"native", "cached"}:
            raise ValueError("vision_runtime must be native or cached")
        if self.local_radius > 2:
            raise ValueError("SEC supports local radius 0, 1 or 2")


@dataclass(frozen=True)
class RSPruneOutput:
    answer: str
    selected_indices: list[list[int]]
    retained_tokens: int
    original_image_tokens: int
    image_grid_thw: list[list[int]]
    input_tokens: int | None = None
    output_tokens: int | None = None


def _build_runner(device, runtime):
    from .evaluation.worker import build_runner

    return build_runner(device, runtime)


class RSPrune:
    """Load one frozen Qwen3-VL model and reuse it across answer calls."""

    def __init__(self, model: str | Path, *, config: RSPruneConfig | None = None,
                 device: str = "cuda:0"):
        from .cli import _model_configuration, _runtime_options

        if not str(model).strip():
            raise ValueError("model must be a checkpoint directory or model ID")
        if device == "cuda":
            device = "cuda:0"
        if not re.fullmatch(r"cuda:\d+", device):
            raise ValueError("RSPrune requires a visible CUDA device such as cuda:0")
        self.config = config if config is not None else RSPruneConfig()
        if not isinstance(self.config, RSPruneConfig):
            raise TypeError("config must be an RSPruneConfig")
        from .pruning.sec import _require_cuda

        _require_cuda(device)
        cfg = self.config
        model_name, offline, depth = _model_configuration(
            model, offline=cfg.offline, layer=cfg.layer
        )
        runtime = vars(_runtime_options(dict(
            asdict(cfg), model=model_name, method="rsprune", offline=offline
        )))
        runtime["vision_depth"] = depth
        self._runner = _build_runner(device, runtime)

    def answer(self, image: Any, question: str, prompt: str | None = None) -> RSPruneOutput:
        """Score the raw question; an optional prompt may include answer options."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a nonempty string")
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError("prompt must be a nonempty string when supplied")
        value = self._runner.answer(image, question if prompt is None else prompt,
                                    scoring_text=question)
        selected = [list(map(int, ids)) for ids in value.selected_indices]
        grids = [list(map(int, grid)) for grid in value.image_grid_thw]
        return RSPruneOutput(answer=value.answer, selected_indices=selected,
            retained_tokens=int(value.retained_tokens), original_image_tokens=int(value.original_image_tokens),
            image_grid_thw=grids, input_tokens=getattr(value, "input_tokens", None),
            output_tokens=getattr(value, "output_tokens", None))
