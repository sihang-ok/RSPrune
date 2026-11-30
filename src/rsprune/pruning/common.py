"""Shared token-selection contracts, relevance scores and tensor serialization."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SelectionResult:
    """Original merged-group IDs retained for one image view."""

    indices: torch.Tensor


def _stable_topk(values: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the native text Top-K tie behavior and return IDs in spatial order."""
    if int(k) <= 0:
        return torch.empty(0, dtype=torch.long, device=values.device)
    return torch.topk(values, k=int(k), largest=True, sorted=False).indices.sort().values


def _text_cosine(projected: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
    """Compare visual groups with the mean native input text embedding."""
    text_vector = F.normalize(text_tokens.float().mean(dim=0), dim=0)
    return F.cosine_similarity(projected.float(), text_vector.unsqueeze(0), dim=-1)


def serialize_tensor_fields(record):
    """Convert top-level tensors to the original Python lists/scalars.

    Pack by device/dtype; aliases share one transfer but keep independent
    Python list values. Return CPU tensor views for validation.
    No floating arithmetic, dtype conversion or cross-case cache is used.
    """
    groups = defaultdict(dict)
    fields = []
    for key, value in record.items():
        if torch.is_tensor(value):
            fields.append((key, value))
            groups[(value.device, value.dtype)].setdefault(id(value), value)
    copies = {}
    for unique in groups.values():
        values = list(unique.values())
        flat = [value.detach().reshape(-1) for value in values]
        packed = (torch.cat(flat) if len(flat) > 1 else flat[0]).cpu()
        offset = 0
        for value in values:
            copies[id(value)] = packed[offset:offset+value.numel()].reshape(value.shape)
            offset += value.numel()
    cpu = {}
    for key, value in fields:
        cpu[key] = copies[id(value)]
        record[key] = cpu[key].tolist()
    return cpu
