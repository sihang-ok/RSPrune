"""Native Qwen3-VL inference with RSPrune visual token selection."""

from __future__ import annotations
import math
from typing import Any

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None
from .base import _get
from .pruned import PrunedQwenVL


def _require_runtime():
    if torch is None or F is None:
        raise RuntimeError("PyTorch is required for Qwen3-VL rsprune pruning")


def _validate_gather_order(keep_raw, expected):
    """Strict order implies uniqueness; retain original error diagnostics."""
    if keep_raw.numel() != expected:
        raise RuntimeError('complete-group expansion is not unique or has an incorrect length')
    if keep_raw.numel() > 1 and not bool(torch.all(keep_raw[1:] > keep_raw[:-1])):


        if torch.unique(keep_raw).numel() != keep_raw.numel():
            raise RuntimeError('complete-group expansion is not unique or has an incorrect length')
        raise RuntimeError('gather indices must preserve original native packing order')


def decode_native_qkv(attn: Any, projected: Any, position_embeddings: Any):
    """Decode the already-computed native Qwen3-VL vision projection."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision

    heads = int(attn.num_heads)
    head_dim = int(attn.head_dim)
    kv_groups = int(getattr(attn, "num_key_value_groups", 1))
    if kv_groups != 1:
        raise RuntimeError(
            "native Qwen3-VL vision adapter requires its MHA qkv layout; GQA must have an explicit adapter"
        )
    if projected.ndim != 2 or int(projected.shape[1]) != 3 * heads * head_dim:
        raise RuntimeError(f"unexpected native vision qkv shape {tuple(projected.shape)}")
    q, k, v = (
        projected.reshape(projected.shape[0], 3, heads, head_dim).permute(1, 0, 2, 3).unbind(0)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    return (q, k, v)


class RSPruneRunner(PrunedQwenVL):
    """Native RSPrune visual token pruning."""

    def __init__(
        self,
        *args: Any,
        layer: int = 17,
        rsprune_coverage_weight: float = 1.0,
        rsprune_temperature: float = 1.0,
        rsprune_query_chunk: int = 256,
        rsprune_group_chunk: int = 32,
        rsprune_key_chunk: int = 1024,
        rsprune_local_radius: int = 1,
        rsprune_max_attention_mb: float = 512.0,
        rsprune_cancellation_recovery: str = "deferred",
        **kwargs: Any,
    ) -> None:
        _require_runtime()
        from rsprune.pruning.sec import _require_cuda

        device = kwargs.get("device", args[1] if len(args) > 1 else "cuda:0")
        _require_cuda(device)
        if int(layer) <= 0:
            raise ValueError("layer must be positive")
        if not math.isfinite(float(rsprune_coverage_weight)) or float(rsprune_coverage_weight) < 0:
            raise ValueError("rsprune_coverage_weight must be finite and nonnegative")
        if (
            not math.isfinite(float(rsprune_temperature))
            or float(rsprune_temperature) <= 0
        ):
            raise ValueError("rsprune_temperature must be finite and positive")
        for name, value in (
            ("query", rsprune_query_chunk),
            ("group", rsprune_group_chunk),
            ("key", rsprune_key_chunk),
        ):
            if int(value) <= 0:
                raise ValueError(f"rsprune {name} chunk must be positive")
        if int(rsprune_local_radius) < 0:
            raise ValueError("rsprune_local_radius must be nonnegative")
        if rsprune_cancellation_recovery not in {"deferred", "inline"}:
            raise ValueError("cancellation recovery must be deferred or inline")
        if int(rsprune_local_radius) > 2:
            raise ValueError("SEC supports local radius 0, 1 or 2")
        if not math.isfinite(rsprune_max_attention_mb) or rsprune_max_attention_mb <= 0:
            raise ValueError("optimized attention memory budget must be finite and positive")
        PrunedQwenVL.__init__(self, *args, layer=layer, **kwargs)
        self.decision_block_index = self.layer - 1
        self.readout_block_index = self.layer
        depth = int(self.config.vision_config.depth)
        if depth != len(self.vit.blocks):
            raise RuntimeError("native vision depth does not match its blocks")
        if self.readout_block_index >= depth:
            raise ValueError(f"score layer {self.layer} requires a following visual block; depth={depth}")
        self.rsprune_coverage_weight = float(rsprune_coverage_weight)
        self.rsprune_temperature = float(rsprune_temperature)
        self.rsprune_query_chunk = int(rsprune_query_chunk)
        self.rsprune_group_chunk = int(rsprune_group_chunk)
        self.rsprune_key_chunk = int(rsprune_key_chunk)
        self.rsprune_local_radius = int(rsprune_local_radius)
        self.rsprune_max_attention_mb = float(rsprune_max_attention_mb)
        self.rsprune_cancellation_recovery = rsprune_cancellation_recovery
        self._last_compression_metadata = {}
        self._last_rsprune_debug = []

    def _encode_selected_visual(self, pixel_values, image_grid_thw, text_tokens):
        _require_runtime()
        vit = self.vit
        if torch.is_grad_enabled():
            raise RuntimeError(
                "rsprune inference requires torch.no_grad() or torch.inference_mode()"
            )
        if bool(vit.training):
            raise RuntimeError("rsprune inference requires model.eval()")
        merge_size = int(
            getattr(vit, "spatial_merge_size", 0)
            or _get(_get(self.config, "vision_config"), "spatial_merge_size", 1)
        )
        if merge_size <= 0:
            raise RuntimeError("invalid native spatial_merge_size")
        merge_unit = merge_size**2
        geometry_cache = getattr(self, "_vision_runtime_cache", None)
        metadata_grid = geometry_cache.metadata_grid(image_grid_thw) if geometry_cache is not None else image_grid_thw
        rows = metadata_grid.detach().reshape(-1, 3).cpu().tolist()
        if not rows or any(
            (int(t) != 1 or int(h) % merge_size or int(w) % merge_size for t, h, w in rows)
        ):
            raise RuntimeError(
                "rsprune adapter requires still-image T=1 grids divisible by spatial_merge_size"
            )
        grids = [(int(h) // merge_size, int(w) // merge_size) for _, h, w in rows]
        counts = [h * w for h, w in grids]
        raw_counts = [n * merge_unit for n in counts]
        budgets = [self._keep_count(n) for n in counts]
        self._last_native_final_features = []
        self._last_native_deepstack = []
        self._last_selections = []
        self._last_cached_visual = None
        self._last_vision_layer_token_counts = []
        hidden = vit.patch_embed(pixel_values)
        cu_device = geometry_cache.metadata_device(hidden.device) if geometry_cache is not None else hidden.device
        if int(hidden.shape[0]) != sum(raw_counts):
            raise RuntimeError("native patch sequence does not match image_grid_thw")
        hidden = hidden + vit.fast_pos_embed_interpolate(metadata_grid)
        rotary = vit.rot_pos_emb(metadata_grid).reshape(hidden.shape[0], -1)
        emb = torch.cat((rotary, rotary), dim=-1)
        positions = (emb.cos(), emb.sin())
        cu = F.pad(
            torch.tensor(raw_counts, dtype=torch.int32, device=cu_device).cumsum(
                0, dtype=torch.int32
            ),
            (1, 0),
            value=0,
        )
        deep_indexes = tuple((int(i) for i in vit.deepstack_visual_indexes))
        deepstack = []
        score_hidden = None
        score_projected = None
        selections = None
        debug = []
        compact_counts = None
        keep_raw = None
        capture_count = 0
        full_budget = all((k == n for k, n in zip(budgets, counts)))
        for index, block in enumerate(vit.blocks):
            self._last_vision_layer_token_counts.append(int(hidden.shape[0]))
            if index == self.readout_block_index:
                captured = []

                def after_projection(_module, _inputs, output):
                    nonlocal capture_count
                    if len(captured):
                        raise RuntimeError("native next block repeated its QKV projection")
                    captured.append(output)
                    capture_count += 1

                handles = (
                    []
                    if full_budget
                    else [
                        block.attn.qkv.register_forward_hook(after_projection),
                    ]
                )
                try:
                    hidden = block(hidden, cu_seqlens=cu, position_embeddings=positions)
                finally:
                    for handle in handles:
                        handle.remove()
                if index in deep_indexes:
                    deepstack.append(vit.deepstack_merger_list[deep_indexes.index(index)](hidden))
                if score_hidden is None or score_projected is None:
                    raise RuntimeError("next block was reached without complete score-layer state")
                q = k = v = None
                if full_budget:
                    q_views = k_views = v_views = [None] * len(counts)
                else:
                    if len(captured) != 1:
                        raise RuntimeError(
                            "native next-block QKV capture did not execute exactly once"
                        )
                    q, k, v = decode_native_qkv(block.attn, captured.pop(), positions)
                    q_views, k_views, v_views = (
                        list(value.split(raw_counts, dim=0)) for value in (q, k, v)
                    )
                from rsprune.pruning.sec import select_visual_tokens

                selections, debug = select_visual_tokens(
                    list(score_projected.split(counts, dim=0)),
                    text_tokens,
                    q_views,
                    k_views,
                    v_views,
                    list(score_hidden.split(raw_counts, dim=0)),
                    budgets,
                    raw_counts,
                    merge_unit,
                    grids,
                    scale=float(block.attn.scaling),
                    query_chunk_size=self.rsprune_query_chunk,
                    group_chunk_size=self.rsprune_group_chunk,
                    source_chunk_size=self.rsprune_key_chunk,
                    semantic_temperature=self.rsprune_temperature,
                    coverage_weight=self.rsprune_coverage_weight,
                    local_radius=self.rsprune_local_radius,
                    max_attention_mb=self.rsprune_max_attention_mb,
                    cancellation_recovery=self.rsprune_cancellation_recovery,
                )
                for row in debug:
                    row["score_layer"] = self.layer
                    row["rsprune_layer"] = self.layer + 1
                q_views = k_views = v_views = None
                score_hidden = score_projected = None


                q = k = v = None
                compact_counts = [int(sel.indices.numel()) for sel in selections]
                keep_raw = self._raw_indices(selections, raw_counts, merge_unit, hidden.device)
                _validate_gather_order(keep_raw, sum(compact_counts) * merge_unit)
                hidden = hidden.index_select(0, keep_raw)
                deepstack = [
                    torch.cat(
                        [
                            view.index_select(0, sel.indices)
                            for view, sel in zip(feature.split(counts, dim=0), selections)
                        ]
                    )
                    for feature in deepstack
                ]
                positions = tuple((value.index_select(0, keep_raw) for value in positions))
                compact_raw = [n * merge_unit for n in compact_counts]
                cu = F.pad(
                    torch.tensor(compact_raw, dtype=torch.int32, device=cu_device).cumsum(
                        0, dtype=torch.int32
                    ),
                    (1, 0),
                    value=0,
                )
                continue
            hidden = block(hidden, cu_seqlens=cu, position_embeddings=positions)
            if index in deep_indexes:
                deepstack.append(vit.deepstack_merger_list[deep_indexes.index(index)](hidden))
            if index == self.decision_block_index:
                score_hidden = hidden
                score_projected = self._project_layer(hidden)
        if selections is None or compact_counts is None or keep_raw is None:
            raise RuntimeError("RSPrune selection did not execute")
        final = vit.merger(hidden)
        if final.shape[0] != sum(compact_counts):
            raise RuntimeError("native merger does not match selected group budget")
        self._last_native_final_features = list(final.split(compact_counts, dim=0))
        self._last_native_deepstack = [
            list(feature.split(compact_counts, dim=0)) for feature in deepstack
        ]
        self._last_selections = list(selections)
        self._last_rsprune_debug = debug
        raw_keep_cpu = keep_raw.detach().cpu().tolist()


        keep_cpu, start, offset = [], 0, 0
        for retained, raw_count in zip(compact_counts, raw_counts):
            end = start + retained * merge_unit
            keep_cpu.append([(idx-offset)//merge_unit for idx in raw_keep_cpu[start:end:merge_unit]])
            start, offset = end, offset + raw_count
        self._last_compression_metadata = {
            "algorithm_id": "rsprune",
            "decision_block_index": self.decision_block_index,
            "score_layer": self.layer,
            "rsprune_layer": self.layer + 1,
            "actual_prune_after_layer": self.layer + 1,
            "readout_block_index": self.readout_block_index,
            "raw_patch_count": sum(raw_counts),
            "merged_group_count": sum(counts),
            "retained_group_count": sum(compact_counts),
            "actual_llm_visual_tokens": sum(compact_counts),
            "keep_idx": keep_cpu,
            "image_grid_thw": rows,
            "layer_token_counts": list(self._last_vision_layer_token_counts),
            "raw_keep_idx": raw_keep_cpu,
            "rsprune": debug,
            "qkv_capture_count": capture_count,
            "qkv_projection_replay_count": 0,
            "actual_gather_count": 1,
        }
        return {}


    def answer(self, *args: Any, **kwargs: Any):
        output = super().answer(*args, **kwargs)
        for key, value in self._last_compression_metadata.items():
            setattr(output, key, value)
        output.rsprune_debug = list(self._last_rsprune_debug)
        if self._last_compression_metadata.get("algorithm_id") != "rsprune":
            raise RuntimeError(
                "RSPrune selection did not execute"
            )
        return output


__all__ = [
    "RSPruneRunner",
    "decode_native_qkv",
]
