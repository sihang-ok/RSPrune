"""Native Qwen3-VL input preparation and unpruned inference."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping

try:
    import torch
except ImportError:
    torch = None


@dataclass
class ModelOutput:
    answer: str
    input_tokens: int
    output_tokens: int
    image_tokens: int
    original_image_tokens: int = 0


def _dtype(name: str) -> torch.dtype | str:
    if torch is None:
        raise RuntimeError("PyTorch is required for Qwen inference: pip install torch")
    value = str(name or "auto").lower()
    aliases = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "auto": "auto",
    }
    if value not in aliases:
        raise ValueError(f"unsupported dtype {name!r}; expected one of auto, fp16, bf16, or fp32")
    return aliases[value]


def _get(mapping: Any, key: str, default: Any = 0) -> Any:
    if mapping is None:
        return default
    if isinstance(mapping, Mapping):
        return mapping.get(key, default)
    return getattr(mapping, key, default)


def _inference_mode():
    if torch is None:

        def decorator(function):
            return function

        return decorator
    return torch.inference_mode()


class QwenVL:
    """Qwen3-VL runner exposing ViT -> projection -> LLM -> answer stages."""

    SYSTEM_INSTRUCTION = "You are a careful visual question answering assistant. Inspect the provided image and answer the user's question. Follow the requested answer format and do not include analysis or extra explanation."

    def __init__(
        self,
        name: str = "Qwen/Qwen3-VL-8B-Instruct",
        device: str = "cuda:0",
        dtype: str = "auto",
        max_new_tokens: int = 32,
        trust_remote_code: bool = True,
        local_files_only: bool = False,
        max_image_pixels: int = 4194304,
        enable_thinking: bool = False,
        vision_runtime: str = "native",
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for Qwen inference: pip install torch")
        try:
            from transformers import AutoProcessor
        except ImportError as exc:
            raise RuntimeError("transformers is required: pip install transformers") from exc
        self.device = torch.device(device)
        self.max_new_tokens = int(max_new_tokens)
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self.max_image_pixels = int(max_image_pixels)
        if self.max_image_pixels <= 0:
            raise ValueError("max_image_pixels must be positive")
        self.enable_thinking = bool(enable_thinking)
        if vision_runtime not in {"native", "cached"}:
            raise ValueError("vision_runtime must be native or cached")
        self.vision_runtime = vision_runtime
        self._vision_runtime_cache = None
        self.visual_pruning = False
        dtype_value = _dtype(dtype)
        if dtype_value == "auto":
            if self.device.type == "cuda":
                try:
                    bf16_ok = bool(torch.cuda.is_bf16_supported())
                except (AttributeError, RuntimeError):
                    bf16_ok = False
                dtype_value = torch.bfloat16 if bf16_ok else torch.float16
            else:
                dtype_value = torch.float32
        try:
            from transformers import Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError("This Transformers version does not support Qwen3-VL") from exc
        model_cls = Qwen3VLForConditionalGeneration
        kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": True,
            "local_files_only": local_files_only,
        }
        kwargs["dtype"] = dtype_value
        self.model = model_cls.from_pretrained(name, **kwargs)
        self.model.to(self.device)
        self.model.eval()
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is not None:
            for field_name in ("temperature", "top_p", "top_k"):
                if hasattr(generation_config, field_name):
                    setattr(generation_config, field_name, None)
        self.processor = AutoProcessor.from_pretrained(
            name, trust_remote_code=trust_remote_code, local_files_only=local_files_only
        )
        self.vit = self.model.model.visual
        self.projection = self.vit.merger
        self.llm = self.model.model.language_model
        if vision_runtime == "cached":
            from .vision_runtime import install_vision_runtime
            install_vision_runtime(self)

    @property
    def config(self) -> Any:
        return self.model.config


    def _inputs(self, image: Any, prompt: str) -> Mapping[str, Any]:
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        content = [{"type": "image", "image": item} for item in images]
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.SYSTEM_INSTRUCTION}]},
            {"role": "user", "content": content},
        ]
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        per_image_pixels = max(65536, self.max_image_pixels // len(images))
        inputs = self.processor(
            text=[rendered], images=images, padding=True, return_tensors="pt",
            size={"longest_edge": per_image_pixels,
                  "shortest_edge": min(per_image_pixels, 65536)},
            max_pixels=per_image_pixels, do_sample_frames=False,
        )
        return {key: value.to(self.device) if torch.is_tensor(value) else value
                for key, value in inputs.items() if key != "token_type_ids"}


    def _pruned_inputs(self, inputs: Mapping[str, Any]) -> tuple[dict[str, Any], int, int]:
        """Return the uncompressed image-token count for the native baseline."""
        image_tokens = self._image_tokens(inputs, self.config)
        return (dict(inputs), image_tokens, image_tokens)

    @staticmethod
    def _image_tokens(inputs: Mapping[str, Any], config: Any) -> int:
        grid = inputs.get("image_grid_thw")
        if grid is None:
            return 0
        values = grid.detach().reshape(-1).tolist()
        merge = int(_get(_get(config, "vision_config", None), "spatial_merge_size", 1) or 1)
        if len(values) < 3:
            return 0
        return int(
            sum(
                (
                    values[index] * values[index + 1] * values[index + 2]
                    for index in range(0, len(values), 3)
                )
            )
            // (merge * merge)
        )

    @_inference_mode()
    def answer(self, image: Any, prompt: str) -> ModelOutput:
        """Run ViT/projection/LLM and decode the answer for one case."""
        inputs = self._inputs(image, prompt)
        model_inputs, image_tokens, original_image_tokens = self._pruned_inputs(inputs)
        input_tokens = (
            int(model_inputs["input_ids"].shape[-1]) if "input_ids" in model_inputs else 0
        )
        generate_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "min_new_tokens": 1,
            "do_sample": False,
            "use_cache": True,
            "return_dict_in_generate": False,
            "output_scores": False,
            "output_attentions": False,
            "output_hidden_states": False,
        }
        generated = self.model.generate(**model_inputs, **generate_kwargs)
        if hasattr(generated, "sequences"):
            generated = generated.sequences
        if torch is not None and torch.is_tensor(generated) and (generated.ndim == 1):
            generated = generated.unsqueeze(0)
        prompt_length = int(model_inputs["input_ids"].shape[-1])
        has_prompt_prefix = (
            torch is not None
            and torch.is_tensor(generated)
            and (generated.ndim == 2)
            and (int(generated.shape[-1]) >= prompt_length)
            and torch.equal(
                generated[:, :prompt_length],
                model_inputs["input_ids"].to(device=generated.device, dtype=generated.dtype),
            )
        )
        new_ids = generated[:, prompt_length:] if has_prompt_prefix else generated
        text = self.processor.batch_decode(
            new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        if torch is not None and isinstance(new_ids, torch.Tensor):
            output_tokens = int(new_ids.shape[-1])
        else:
            output_tokens = int(new_ids[0].numel()) if new_ids else 0
        if not text:
            raise RuntimeError(
                f"the model returned no decodable answer tokens; continuation_tokens={output_tokens}"
            )
        return ModelOutput(
            answer=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            image_tokens=image_tokens,
            original_image_tokens=original_image_tokens,
        )


class BaseQwenVL(QwenVL):
    """Native inference with the processor image grid exposed."""

    def _inputs(self, image: Any, prompt: str) -> Mapping[str, Any]:
        inputs = super()._inputs(image, prompt)
        grid = inputs.get("image_grid_thw")
        if grid is None:
            raise ValueError("Native baseline processor produced no image_grid_thw")
        self.last_image_grid_thw = grid.detach().reshape(-1, 3).cpu().tolist()
        return inputs


__all__ = ["ModelOutput", "QwenVL", "BaseQwenVL"]
