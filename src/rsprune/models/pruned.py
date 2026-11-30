"""Complete-group prompt compaction and native Qwen3-VL feature replay."""

from __future__ import annotations
import unicodedata
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:
    torch = None
from .base import ModelOutput, QwenVL, _get, _inference_mode


@dataclass
class PrunedModelOutput(ModelOutput):
    """Inference output with retained token indices and image geometry."""

    retained_tokens: int = 0
    retention_ratio: float = 0.0
    selected_indices: list[list[int]] = field(default_factory=list)
    selection_layer: int | None = None
    vision_layer_token_counts: list[int] = field(default_factory=list)
    vision_merge_unit: int = 0


@contextmanager
def _temporary_method(module: Any, name: str, replacement: Any):
    """Temporarily replace a model method and restore its exact state."""
    had_value = name in getattr(module, "__dict__", {})
    old_value = getattr(module, "__dict__", {}).get(name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        if had_value:
            setattr(module, name, old_value)
        else:
            try:
                delattr(module, name)
            except AttributeError:
                pass


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for training-free visual pruning")


def _normalize_model_answer(text: str) -> str:
    """Strip Qwen thinking and answer wrappers before scoring."""
    answer = str(text or "").strip()
    think_end = answer.rfind("</think>")
    if think_end != -1:
        answer = answer[think_end + len("</think>") :].strip()
    start = answer.rfind("<answer>")
    end = answer.find("</answer>", start + len("<answer>")) if start != -1 else -1
    if start != -1 and end > start:
        return answer[start + len("<answer>") : end].strip()
    lowered = answer.casefold()
    for marker in ("the answer is:", "answer:"):
        marker_start = lowered.rfind(marker)
        if marker_start != -1:
            return answer[marker_start + len(marker) :].strip()
    return answer


def _is_punctuation_only(decoded: str) -> bool:
    stripped = "".join((char for char in str(decoded) if not char.isspace()))
    stripped = stripped.lstrip("▁Ġ")
    if stripped.startswith("##"):
        stripped = stripped[2:]
    if not stripped:
        return True
    if stripped.startswith("<|") or (stripped.startswith("<") and stripped.endswith(">")):
        return True
    return all((unicodedata.category(char).startswith("P") for char in stripped))


def _decode_token(tokenizer: Any, token_id: int) -> str:
    if tokenizer is None:
        return str(token_id)
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        raise RuntimeError("tokenizer must expose decode() for text-token filtering")
    try:
        return str(
            decode([int(token_id)], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        )
    except TypeError:
        return str(decode([int(token_id)], skip_special_tokens=False))


def valid_text_token_mask(
    input_ids: torch.Tensor,
    tokenizer: Any = None,
    attention_mask: torch.Tensor | None = None,
    *,
    pad_token_id: int | None = None,
    special_token_ids: Sequence[int] = (),
    extra_special_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Return a mask excluding padding, special tokens, and pure punctuation."""
    _require_torch()
    if input_ids.ndim not in (1, 2):
        raise ValueError("input_ids must have shape [sequence] or [batch, sequence]")
    ids = input_ids if input_ids.ndim == 2 else input_ids.unsqueeze(0)
    if attention_mask is None:
        active = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
    else:
        mask = attention_mask if attention_mask.ndim == 2 else attention_mask.unsqueeze(0)
        if mask.shape != ids.shape:
            raise ValueError("attention_mask and input_ids must have matching shapes")
        active = mask.to(dtype=torch.bool)
    special = {int(value) for value in special_token_ids}
    special.update((int(value) for value in extra_special_token_ids))
    if pad_token_id is not None:
        special.add(int(pad_token_id))
    if tokenizer is not None:
        special.update((int(value) for value in getattr(tokenizer, "all_special_ids", ()) or ()))
    result = torch.zeros(ids.shape, dtype=torch.bool, device=ids.device)
    for row in range(ids.shape[0]):
        for col in range(ids.shape[1]):
            token_id = int(ids[row, col].item())
            if not bool(active[row, col]) or token_id in special:
                continue
            decoded = _decode_token(tokenizer, token_id)
            if not _is_punctuation_only(decoded):
                result[row, col] = True
    return result[0] if input_ids.ndim == 1 else result


class PrunedQwenVL(QwenVL):
    """Multimodal plumbing for one early, complete-group pruning decision."""

    SYSTEM_INSTRUCTION = QwenVL.SYSTEM_INSTRUCTION

    def __init__(
        self, name="Qwen/Qwen3-VL-8B-Instruct", device="cuda:0", dtype="auto",
        max_new_tokens=32, trust_remote_code=True, local_files_only=False,
        visual_keep_ratio=0.2, layer=17, max_image_pixels=4194304,
        enable_thinking=False, vision_runtime="native",
    ):
        _require_torch()
        if not 0 < float(visual_keep_ratio) <= 1:
            raise ValueError("visual_keep_ratio must be in (0,1]")
        if int(layer) < 1:
            raise ValueError("layer must be positive")
        super().__init__(
            name=name, device=device, dtype=dtype, max_new_tokens=max_new_tokens,
            trust_remote_code=trust_remote_code, local_files_only=local_files_only,
            max_image_pixels=max_image_pixels, enable_thinking=enable_thinking,
            vision_runtime=vision_runtime,
        )
        self.layer = int(layer)
        self.visual_keep_ratio = float(visual_keep_ratio)
        self.visual_pruning = True
        self._last_selected_indices = []
        self._last_compact_rope_deltas = None
        self._last_native_deepstack = []
        self._last_native_final_features = []
        self._last_selections = []
        self._last_vision_layer_token_counts = []
        self._last_cached_visual = None
        for parameter in self.projection.parameters():
            parameter.requires_grad_(False)

    def _inputs(self, image: Any, prompt: str) -> Mapping[str, Any]:
        inputs = super()._inputs(image, prompt)
        for key in ("input_ids", "pixel_values", "image_grid_thw"):
            if not torch.is_tensor(inputs.get(key)):
                raise RuntimeError(f"native processor must return tensor {key}")
        if inputs["input_ids"].ndim != 2 or inputs["input_ids"].shape[0] != 1:
            raise ValueError("RSPrune accepts one question per inference call")
        grid = inputs["image_grid_thw"]
        if grid.ndim != 2 or grid.shape[1] != 3 or not grid.shape[0]:
            raise ValueError("image_grid_thw must contain one (T,H,W) row per image")
        return inputs


    def _project_layer(self, state: torch.Tensor) -> torch.Tensor:
        projected = self.projection(state)
        if not torch.is_tensor(projected):
            raise RuntimeError("native visual merger must return a tensor")
        return projected

    def _text_tokens(self, scoring_text: str) -> torch.Tensor:
        if not isinstance(scoring_text, str) or not scoring_text.strip():
            raise ValueError("RSPrune requires the raw question as scoring_text")
        tokenizer = self.processor.tokenizer
        encoded = tokenizer(scoring_text, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        mask = valid_text_token_mask(
            input_ids[0], tokenizer,
            attention_mask[0] if attention_mask is not None else None,
            pad_token_id=tokenizer.pad_token_id,
            extra_special_token_ids=(self.config.image_token_id, self.config.video_token_id),
        )
        ids = input_ids[0][mask]
        if not ids.numel():
            raise RuntimeError("no valid question tokens remain after filtering")
        return self.model.get_input_embeddings()(ids.unsqueeze(0)).squeeze(0)

    @staticmethod
    def _grid_counts(image_grid_thw: torch.Tensor, merge_size: int) -> list[int]:
        values = image_grid_thw.detach().reshape(-1, 3)
        counts = (values.prod(dim=-1) // max(1, int(merge_size)) ** 2).tolist()
        counts = [int(value) for value in counts]
        if any((value <= 0 for value in counts)):
            raise RuntimeError(f"invalid image_grid_thw for visual pruning: {image_grid_thw}")
        return counts

    def _keep_count(self, total: int) -> int:
        return max(1, round(int(total) * self.visual_keep_ratio))

    @staticmethod
    def _replace_groups(
        row: torch.Tensor,
        counts: Sequence[int],
        replacements: Sequence[torch.Tensor],
        image_token_id: int,
        *,
        reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source = reference if reference is not None else row
        positions = torch.where(source == int(image_token_id))[0]
        if int(positions.numel()) != sum((int(value) for value in counts)):
            raise RuntimeError(
                f"image placeholder count does not match projected visual tokens: placeholders={positions.numel()}, features={sum(counts)}"
            )
        chunks: list[torch.Tensor] = []
        cursor = 0
        last = 0
        for count, replacement in zip(counts, replacements):
            count = int(count)
            start = int(positions[cursor].item())
            end = int(positions[cursor + count - 1].item()) + 1
            chunks.extend((row[last:start], replacement))
            last = end
            cursor += count
        chunks.append(row[last:])
        return torch.cat(chunks, dim=0)

    @staticmethod
    def _compact_grid(
        image_grid_thw: torch.Tensor, keep_counts: Sequence[int], merge_size: int
    ) -> torch.Tensor:
        rows = [(1, int(merge_size), max(1, int(count)) * int(merge_size)) for count in keep_counts]
        return torch.tensor(rows, device=image_grid_thw.device, dtype=image_grid_thw.dtype)

    def _original_position_ids(self, inputs: Mapping[str, Any]) -> torch.Tensor:
        self.model.model.rope_deltas = None
        if inputs.get("position_ids") is not None:
            return inputs["position_ids"]
        positions, _ = self.model.model.get_rope_index(
            input_ids=inputs["input_ids"], image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs.get("attention_mask"),
        )
        return positions


    @staticmethod
    def _compact_positions(
        position_ids: torch.Tensor,
        input_ids: torch.Tensor,
        counts: Sequence[int],
        selected: Sequence[torch.Tensor],
        image_token_id: int,
    ) -> torch.Tensor:
        if position_ids.ndim != 3 or position_ids.shape[0] != 3 or position_ids.shape[1] != input_ids.shape[0]:
            raise RuntimeError(
                "position_ids must have shape [modal_dims, batch, sequence] to preserve original visual coordinates"
            )
        rows: list[torch.Tensor] = []
        for row in range(input_ids.shape[0]):
            source = input_ids[row]
            positions = torch.where(source == int(image_token_id))[0]
            chunks: list[torch.Tensor] = []
            cursor = 0
            last = 0
            for count, indices in zip(counts, selected):
                count = int(count)
                start = int(positions[cursor].item())
                end = int(positions[cursor + count - 1].item()) + 1
                chunks.append(position_ids[:, row, last:start])
                chunks.append(position_ids[:, row, positions[cursor : cursor + count][indices]])
                cursor += count
                last = end
            chunks.append(position_ids[:, row, last:])
            rows.append(torch.cat(chunks, dim=-1))
        return torch.stack(rows, dim=1)

    @staticmethod
    def _rope_delta(position_ids: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Derive Qwen's compact-sequence mRoPE delta from position IDs."""
        if position_ids.ndim != 3:
            raise RuntimeError(
                f"compact position_ids must be rank 3, got {tuple(position_ids.shape)}"
            )
        if position_ids.shape[:2] != (3, input_ids.shape[0]):
            raise RuntimeError("native Qwen3 position_ids must have shape [3,batch,sequence]")
        maximum = position_ids.amax(dim=(0, 2))
        return (maximum + 1 - int(input_ids.shape[1])).to(input_ids.dtype).view(-1, 1)

    def _vision_forward(self, inputs, *, text_tokens):
        pixels, grid = (inputs.get("pixel_values"), inputs.get("image_grid_thw"))
        if not torch.is_tensor(pixels) or not torch.is_tensor(grid):
            raise RuntimeError("pixel_values and image_grid_thw must be tensors")
        visual_dtype = getattr(self.vit, "dtype", None)
        if visual_dtype is not None and torch.is_floating_point(pixels):
            pixels = pixels.to(dtype=visual_dtype)
        return self._encode_selected_visual(pixels, grid, text_tokens)

    def _pruned_inputs(self, inputs, *, scoring_text):
        for key in ("input_ids", "image_grid_thw"):
            if not torch.is_tensor(inputs.get(key)):
                raise RuntimeError(f"visual pruning requires tensor {key}")
        image_grid = inputs["image_grid_thw"]
        merge_size = int(
            _get(_get(self.config, "vision_config", None), "spatial_merge_size", 1) or 1
        )
        counts = self._grid_counts(image_grid, merge_size)
        text_tokens = self._text_tokens(scoring_text)
        self._vision_forward(inputs, text_tokens=text_tokens)
        selections = list(self._last_selections)
        selected_features = list(self._last_native_final_features)
        keep_counts = [int(selection.indices.numel()) for selection in selections]
        if len(selected_features) != len(counts) or len(selections) != len(counts):
            raise RuntimeError("the visual pass must return one compact stream per view")
        expected_dim = int(selected_features[0].shape[-1]) if selected_features else 0
        if expected_dim <= 0 or any(
            (
                int(piece.shape[0]) != keep or int(piece.shape[-1]) != expected_dim
                for piece, keep in zip(selected_features, keep_counts)
            )
        ):
            raise RuntimeError("final visual features do not match the selected groups")
        del text_tokens
        config_image_id = int(_get(self.config, "image_token_id", 151655))
        selected_replacements = [
            inputs["input_ids"].new_full((keep,), config_image_id) for keep in keep_counts
        ]
        compact_ids = torch.stack(
            [
                self._replace_groups(
                    inputs["input_ids"][row], counts, selected_replacements, config_image_id
                )
                for row in range(inputs["input_ids"].shape[0])
            ]
        )
        compact_attention = None
        if inputs.get("attention_mask") is not None:
            compact_attention = torch.stack(
                [
                    self._replace_groups(
                        inputs["attention_mask"][row],
                        counts,
                        [inputs["attention_mask"].new_ones((keep,)) for keep in keep_counts],
                        config_image_id,
                        reference=inputs["input_ids"][row],
                    )
                    for row in range(inputs["attention_mask"].shape[0])
                ]
            )
        compact_grid = self._compact_grid(image_grid, keep_counts, merge_size)
        model_inputs = dict(inputs)
        model_inputs["input_ids"] = compact_ids
        model_inputs["image_grid_thw"] = compact_grid
        model_inputs.pop("inputs_embeds", None)
        if compact_attention is not None:
            model_inputs["attention_mask"] = compact_attention
        original_positions = self._original_position_ids(inputs)
        compact_positions = self._compact_positions(
            original_positions,
            inputs["input_ids"],
            counts,
            [selection.indices for selection in selections],
            config_image_id,
        )
        model_inputs["position_ids"] = compact_positions
        self._last_compact_rope_deltas = self._rope_delta(compact_positions, compact_ids)
        if "mm_token_type_ids" in inputs:
            model_inputs["mm_token_type_ids"] = torch.stack(
                [
                    self._replace_groups(
                        inputs["mm_token_type_ids"][row],
                        counts,
                        [inputs["mm_token_type_ids"].new_full((keep,), 1) for keep in keep_counts],
                        config_image_id,
                        reference=inputs["input_ids"][row],
                    )
                    for row in range(inputs["mm_token_type_ids"].shape[0])
                ]
            )
        model_inputs.pop("pixel_values", None)
        model_inputs.pop("pixel_values_videos", None)
        if "pixel_values" in inputs:
            model_inputs["pixel_values"] = inputs["pixel_values"]
        self._last_selected_indices = [
            selection.indices.detach().cpu().tolist() for selection in selections
        ]
        self._last_cached_visual = (
            tuple(selected_features),
            [torch.cat(branch, dim=0) for branch in self._last_native_deepstack],
        )
        return (model_inputs, sum(keep_counts), sum(counts))

    @_inference_mode()
    def answer(self, image: Any, prompt: str, *, scoring_text: str) -> PrunedModelOutput:
        inputs = self._inputs(image, prompt)
        model_inputs, image_tokens, original_image_tokens = self._pruned_inputs(
            inputs, scoring_text=scoring_text
        )
        input_tokens = int(model_inputs["input_ids"].shape[-1])
        cached_visual = self._last_cached_visual
        if cached_visual is None:
            raise RuntimeError("selected visual features are unavailable for generation")
        owner = self.model.model

        def cached_features(*_args: Any, **_kwargs: Any):
            return cached_visual

        def compact_rope_index(*_args: Any, **_kwargs: Any):
            return model_inputs["position_ids"], self._last_compact_rope_deltas

        allowed = {"input_ids", "attention_mask", "position_ids", "pixel_values",
                   "image_grid_thw", "mm_token_type_ids"}
        model_inputs = {key: value for key, value in model_inputs.items() if key in allowed}
        try:
            with ExitStack() as stack:
                stack.enter_context(_temporary_method(owner, "get_image_features", cached_features))
                stack.enter_context(_temporary_method(owner, "get_rope_index", compact_rope_index))
                generated = self.model.generate(
                    **model_inputs, max_new_tokens=self.max_new_tokens, min_new_tokens=1,
                    do_sample=False, use_cache=True, return_dict_in_generate=False,
                    output_scores=False, output_attentions=False, output_hidden_states=False,
                )
        finally:
            self._last_cached_visual = None
            self._last_native_final_features = []
            self._last_native_deepstack = []
            self._last_selections = []
        if generated.ndim == 1:
            generated = generated.unsqueeze(0)
        prompt_ids = model_inputs["input_ids"]
        prompt_length = int(prompt_ids.shape[-1])
        if generated.ndim != 2 or generated.shape[-1] < prompt_length or not torch.equal(
            generated[:, :prompt_length], prompt_ids.to(generated.device)
        ):
            raise RuntimeError("native generation must retain its input-token prefix")
        new_ids = generated[:, prompt_length:]
        text = self.processor.batch_decode(
            new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        text = _normalize_model_answer(text)
        if not text:
            raise RuntimeError("the model returned no decodable answer tokens")
        return PrunedModelOutput(
            answer=text, input_tokens=input_tokens, output_tokens=int(new_ids.shape[-1]),
            image_tokens=image_tokens, original_image_tokens=original_image_tokens,
            retained_tokens=image_tokens,
            retention_ratio=image_tokens / original_image_tokens,
            selected_indices=self._last_selected_indices,
            selection_layer=self.layer,
            vision_layer_token_counts=list(self._last_vision_layer_token_counts),
            vision_merge_unit=self.vit.spatial_merge_size ** 2,
        )

    @staticmethod
    def _raw_indices(
        selections: Sequence[Any], raw_counts: Sequence[int], merge_unit: int, device: Any
    ) -> torch.Tensor:
        global_parts: list[torch.Tensor] = []
        offset = 0
        for selection, raw_count in zip(selections, raw_counts):
            groups = selection.indices.to(device=device, dtype=torch.long)
            offsets = torch.arange(merge_unit, device=device, dtype=torch.long)
            local = (groups.unsqueeze(-1) * merge_unit + offsets).reshape(-1)
            global_parts.append(local + offset)
            offset += int(raw_count)
        return torch.cat(global_parts, dim=0)


__all__ = ["PrunedQwenVL", "PrunedModelOutput", "valid_text_token_mask"]
