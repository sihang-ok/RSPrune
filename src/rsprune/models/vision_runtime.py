"""Exact, bounded reuse of image-independent native Qwen3-VL geometry.

Only learned position interpolation and rotary lookup results are cached.
Image features, Q/K/V, text scores, masks and predictions are never cached.
The original native methods compute each cache entry. Native SDPA/eager
attention consumes sequence lengths as host metadata; FA2 keeps CUDA lengths.
"""
from __future__ import annotations

from collections import OrderedDict
import threading
import weakref

import torch


class VisionRuntimeCache:
    def __init__(self, vision, *, max_bytes=256 * 1024**2):
        if int(max_bytes) < 1:
            raise ValueError("vision geometry cache budget must be positive")
        for name in ("fast_pos_embed_interpolate", "rot_pos_emb"):
            if not callable(getattr(vision, name, None)):
                raise ValueError(f"native vision model lacks {name}; cached runtime is unsupported")
        for name in ("pos_embed", "rotary_pos_emb", "spatial_merge_size", "num_grid_per_side"):
            if not hasattr(vision, name):
                raise ValueError(f"native vision model lacks geometry field {name}")
        self.vision = weakref.ref(vision)
        self.max_bytes = int(max_bytes)
        self.enabled = True
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0
        self.state = None
        self.lock = threading.RLock()
        self.originals = {name: getattr(vision, name) for name in ("fast_pos_embed_interpolate", "rot_pos_emb")}
        self.previous = {name: (name in vision.__dict__, vision.__dict__.get(name)) for name in self.originals}
        self.handle = None

    def active(self):
        vision = self.vision()
        return (self.enabled and vision is not None and not vision.training
                and not torch.is_grad_enabled() and not torch.jit.is_tracing()
                and not torch.jit.is_scripting() and not torch.compiler.is_compiling())

    def host_metadata(self):
        vision = self.vision()
        return self.active() and getattr(vision.config, "_attn_implementation", None) in {"eager", "sdpa"}

    def metadata_grid(self, grid):
        return grid.detach().cpu() if self.host_metadata() else grid

    def metadata_device(self, fallback):
        return torch.device("cpu") if self.host_metadata() else fallback

    @staticmethod
    def tensor_state(value):
        try:
            version = value._version
        except RuntimeError:


            return None
        return (id(value), str(value.device), value.dtype, tuple(value.shape), value.data_ptr(), version)

    def weight_state(self):
        vision = self.vision()
        pos = self.tensor_state(vision.pos_embed.weight)
        inv = self.tensor_state(vision.rotary_pos_emb.inv_freq)
        if pos is None or inv is None:
            return None
        device = vision.pos_embed.weight.device.type
        autocast = torch.is_autocast_enabled(device)
        return (pos, inv, vision.spatial_merge_size, vision.config.spatial_merge_size,
                vision.num_grid_per_side, torch.get_default_dtype(), str(torch.get_default_device()), autocast,
                torch.get_autocast_dtype(device) if autocast else None)

    def get(self, name, grid):
        original = self.originals[name]
        if not self.active():
            return original(grid)
        with self.lock:
            state = self.weight_state()
            if state is None:
                return original(grid)
            if state != self.state:
                self.clear()
                self.state = state
            host = grid.detach().cpu()
            shape = tuple(tuple(int(v) for v in row) for row in host.tolist())
            key = (name, shape)
            entry = self.entries.pop(key, None)
            if entry is not None:
                value, size, event, stream_id = entry
                if value.is_cuda:
                    current = torch.cuda.current_stream(value.device)
                    if current.cuda_stream != stream_id:
                        current.wait_event(event)
                    value.record_stream(current)
                self.entries[key] = entry
                self.hits += 1
                return value
            self.misses += 1


            value = original(host)
            size = value.untyped_storage().nbytes()
            if size > self.max_bytes:
                return value
            while self.entries and self.bytes + size > self.max_bytes:
                _, (_, previous_size, _, _) = self.entries.popitem(last=False)
                self.bytes -= previous_size
                self.evictions += 1
            event = stream_id = None
            if value.is_cuda:
                stream = torch.cuda.current_stream(value.device)
                event = torch.cuda.Event()
                event.record(stream)
                stream_id = stream.cuda_stream
            self.entries[key] = (value, size, event, stream_id)
            self.bytes += size
            return value

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.bytes = 0

    def snapshot(self):
        with self.lock:
            return dict(enabled=self.enabled, hits=self.hits, misses=self.misses,
                        entries=len(self.entries), bytes=self.bytes,
                        budget_bytes=self.max_bytes, evictions=self.evictions,
                        contents="native position interpolation and rotary lookup only")

    def install(self):
        vision = self.vision()
        if getattr(vision, "_rsprune_geometry_cache", None) is not None:
            raise RuntimeError("vision runtime cache is already installed")
        def position(grid_thw):
            return self.get("fast_pos_embed_interpolate", grid_thw)
        def rotary(grid_thw):
            return self.get("rot_pos_emb", grid_thw)
        def metadata(_module, args, kwargs):
            if not self.host_metadata():
                return args, kwargs
            if "grid_thw" in kwargs:
                kwargs = dict(kwargs)
                kwargs["grid_thw"] = self.metadata_grid(kwargs["grid_thw"])
            elif len(args) > 1:
                args = (args[0], self.metadata_grid(args[1]), *args[2:])
            return args, kwargs
        vision.fast_pos_embed_interpolate = position
        vision.rot_pos_emb = rotary
        self.handle = vision.register_forward_pre_hook(metadata, with_kwargs=True)
        vision._rsprune_geometry_cache = self
        return self

    def close(self):
        self.enabled = False
        vision = self.vision()
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        if vision is not None and getattr(vision, "_rsprune_geometry_cache", None) is self:
            for name, (existed, value) in self.previous.items():
                if existed:
                    setattr(vision, name, value)
                else:
                    delattr(vision, name)
            delattr(vision, "_rsprune_geometry_cache")
        self.clear()


def install_vision_runtime(runner):
    vision = getattr(runner, "vit", None)
    if vision is None:
        vision = getattr(getattr(runner.model, "model", None), "visual", None)
    if vision is None:
        raise RuntimeError("native Qwen3 vision model was not found for cached runtime")
    runner._vision_runtime_cache = VisionRuntimeCache(vision).install()
    return runner._vision_runtime_cache
