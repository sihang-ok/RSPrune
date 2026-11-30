"""Shared native-attention validation, masks, and stable source readouts."""

from __future__ import annotations

import torch


def _finite(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f'{name} contains NaN/Inf')

def _mask_slice(
    allowed: torch.Tensor | None,
    query_ids: torch.Tensor,
    key_ids: torch.Tensor,
    heads: int,
) -> torch.Tensor | None:
    if allowed is None:
        return None
    if allowed.ndim == 1:
        return allowed.index_select(0, key_ids)[None, None, :]
    if allowed.ndim == 2:
        return allowed.index_select(0, query_ids).index_select(1, key_ids)[None]
    mask = allowed.index_select(1, query_ids).index_select(2, key_ids)
    if int(mask.shape[0]) == 1:
        return mask
    return mask

def _validate_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_groups: torch.Tensor,
    query_weights: torch.Tensor,
    merge_unit: int,
    allowed_mask: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if any((x.ndim != 3 for x in (q, k, v))):
        raise ValueError('native Q/K/V must each have shape [raw_tokens,heads,head_dim]')
    raw, heads, dim = map(int, q.shape)
    unit = int(merge_unit)
    if unit < 1 or raw < 1 or raw % unit:
        raise ValueError('raw Q count must be a positive multiple of merge_unit')
    if k.shape != v.shape or int(k.shape[0]) != raw or int(k.shape[2]) != dim:
        raise ValueError('K/V shape or raw token/head dimension does not match Q')
    if int(k.shape[1]) < 1 or heads % int(k.shape[1]):
        raise ValueError('Q heads must be an integer multiple of KV heads (GQA/MQA)')
    if any((x.device != q.device for x in (k, v, query_groups, query_weights))):
        raise ValueError('Q/K/V, query IDs and weights must share a device')
    if query_groups.ndim != 1 or query_groups.dtype != torch.long or (not query_groups.numel()):
        raise ValueError('query_groups must be a nonempty int64 vector')
    groups = raw // unit
    if bool(((query_groups < 0) | (query_groups >= groups)).any()):
        raise ValueError('query_groups contains invalid original group IDs')
    if query_groups.unique().numel() != query_groups.numel():
        raise ValueError('query_groups contains repeated group IDs')
    if query_weights.shape != (groups,):
        raise ValueError('query_weights must be the full group-length pi vector')
    _finite('Q', q)
    _finite('K', k)
    _finite('V', v)
    _finite('pi', query_weights)
    if bool((query_weights < 0).any()):
        raise ValueError('query weights must be nonnegative')
    outside = torch.ones(groups, dtype=torch.bool, device=q.device)
    outside.index_fill_(0, query_groups, False)
    if bool((query_weights.masked_select(outside) != 0).any()):
        raise ValueError('query weights outside query_groups must be zero')
    if not torch.isclose(query_weights.sum(), query_weights.new_tensor(1.0), atol=2e-06, rtol=2e-06):
        raise ValueError('query weights must sum to one')
    if allowed_mask is not None:
        if allowed_mask.dtype != torch.bool:
            raise TypeError('allowed_mask must be bool: True means an allowed source; floating masks are rejected')
        if allowed_mask.device != q.device:
            raise ValueError('allowed_mask must be on the Q device')
        shape = tuple(allowed_mask.shape)
        if not (shape == (raw,) or shape == (raw, raw) or shape == (1, raw, raw) or (shape == (heads, raw, raw))):
            raise ValueError(f'unsupported bool allowed_mask shape {shape}')
        raw_queries = (query_groups[:, None] * unit + torch.arange(unit, device=q.device)).flatten()
        if allowed_mask.ndim == 1:
            allowed_rows = allowed_mask.any().reshape(1)
        elif allowed_mask.ndim == 2:
            allowed_rows = allowed_mask.index_select(0, raw_queries).any(-1)
        else:
            allowed_rows = allowed_mask.index_select(1, raw_queries).any(-1)
        if not bool(allowed_rows.all()):
            raise ValueError('attention has a fully masked Query')
    return (raw, heads, dim, groups)

def _readout_statistics(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_ids: torch.Tensor,
    *,
    scale: float,
    source_chunk_size: int,
    allowed_mask: torch.Tensor | None,
    excluded_raw: torch.Tensor | None=None,
    validate_output: bool=False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable global-source log normalizer and readout, with online softmax.

    Inputs use [H,C,D]/[H,T,D].  Source chunks share the *same* accumulated
    normalizer.  At most [H,C,source_chunk] attention logits are retained.
    """
    heads, count, dim = query.shape
    normalizer_max = torch.full((heads, count), -float('inf'), device=query.device)
    normalizer_sum = torch.zeros_like(normalizer_max)
    numerator = torch.zeros((heads, count, dim), dtype=torch.float32, device=query.device)
    raw = int(key.shape[1])
    for start in range(0, raw, int(source_chunk_size)):
        end = min(raw, start + int(source_chunk_size))
        ids = torch.arange(start, end, device=query.device)
        logits = torch.bmm(query, key[:, start:end].transpose(1, 2)) * float(scale)
        allowed = _mask_slice(allowed_mask, query_ids, ids, heads)
        if allowed is not None:
            logits.masked_fill_(~allowed, -float('inf'))
        if excluded_raw is not None:
            logits.masked_fill_(torch.isin(ids, excluded_raw)[None, None], -float('inf'))
        next_max = torch.maximum(normalizer_max, logits.amax(dim=-1))
        safe_max = torch.where(torch.isfinite(next_max), next_max, torch.zeros_like(next_max))
        old_weight = torch.exp(normalizer_max - safe_max)
        probability_numerator = torch.exp(logits - safe_max[..., None])
        normalizer_sum = normalizer_sum * old_weight + probability_numerator.sum(-1)
        numerator = numerator * old_weight[..., None] + torch.bmm(probability_numerator, value[:, start:end])
        normalizer_max = next_max
    if validate_output and (bool((normalizer_sum <= 0).any()) or not bool(torch.isfinite(normalizer_sum).all())):
        raise ValueError('attention has a fully masked Query or deletion removes every legal source')
    output = numerator / normalizer_sum[..., None]
    log_normalizer = normalizer_max + normalizer_sum.log()
    return (log_normalizer, output)
