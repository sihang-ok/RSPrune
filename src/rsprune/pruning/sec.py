"""RSPrune token selection and CUDA Spatial Evidence Coverage."""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .attention import _finite
from .common import SelectionResult, _stable_topk, _text_cosine, serialize_tensor_fields
from .statistics import group_deletion_statistics_optimized

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def _require_cuda(device) -> torch.device:
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('RSPrune requires a CUDA device')
    if not torch.cuda.is_available():
        raise RuntimeError('RSPrune requires CUDA-enabled PyTorch and an available GPU')
    if triton is None:
        raise RuntimeError('RSPrune CUDA selection requires Triton')
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f'CUDA device {device.index} is not visible')
    return device


if triton is not None:
    @triton.jit
    def _r1_term(
        Residual, Affinity, Table, Valid, rows, coverage, N: tl.constexpr, slot: tl.constexpr
    ):
        source = tl.load(Table + rows * 9 + slot, rows < N, 0).to(tl.int32)
        valid = tl.load(Valid + rows * 9 + slot, rows < N, 0)
        similarity = tl.load(Affinity + rows * 9 + slot, rows < N, 0.0)
        weight = tl.load(Residual + source)
        current = tl.gather(coverage, source, axis=0)
        return tl.where(valid, weight * tl.maximum(similarity - current, 0.0), 0.0)

    @triton.jit
    def _r1_flow(Residual, Affinity, Table, Valid, rows, coverage, N: tl.constexpr):
        left = (
            _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 0)
            + _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 8)
        ) + _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 4)
        left = left + (
            _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 2)
            + _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 6)
        )
        right = (
            _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 1)
            + _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 5)
        ) + (
            _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 3)
            + _r1_term(Residual, Affinity, Table, Valid, rows, coverage, N, 7)
        )
        return left + right

    @triton.jit
    def _persistent_greedy(
        Text,
        Residual,
        Affinity,
        Table,
        Valid,
        Chosen,
        Gains,
        N: tl.constexpr,
        D: tl.constexpr,
        K,
        B: tl.constexpr,
    ):
        ids = tl.arange(0, B)
        text = tl.load(Text + ids, ids < N, 0.0)
        coverage = tl.full((B,), 0.0, tl.float32)
        selected = ids >= N
        for step in range(K):
            if D == 9:
                flow = _r1_flow(Residual, Affinity, Table, Valid, ids, coverage, N)
            else:
                flow = tl.full((B,), 0.0, tl.float32)
                for slot in tl.static_range(D):
                    source = tl.load(Table + ids * D + slot, ids < N, 0).to(tl.int32)
                    valid = tl.load(Valid + ids * D + slot, ids < N, 0)
                    similarity = tl.load(Affinity + ids * D + slot, ids < N, 0.0)
                    weight = tl.load(Residual + source)
                    current = tl.gather(coverage, source, axis=0)
                    delta = tl.maximum(similarity - current, 0.0)
                    flow = flow + tl.where(valid, weight * delta, 0.0)
            gain = tl.where(selected, -float("inf"), text + flow)
            highest = tl.max(gain, axis=0)
            best = tl.min(tl.where(gain == highest, ids, 2147483647), axis=0)
            tl.store(Chosen + step, best.to(tl.int64))
            tl.store(Gains + step, highest)
            selected = selected | (ids == best)
            for slot in tl.static_range(D):
                source = tl.load(Table + best * D + slot).to(tl.int32)
                valid = tl.load(Valid + best * D + slot)
                similarity = tl.load(Affinity + best * D + slot)
                coverage = tl.where(
                    valid & (ids == source), tl.maximum(coverage, similarity), coverage
                )

    @triton.jit
    def _persistent_local_greedy(
        Text,
        Residual,
        Affinity,
        Table,
        Valid,
        Cache,
        Chosen,
        Gains,
        N: tl.constexpr,
        D: tl.constexpr,
        K,
        B: tl.constexpr,
        H: tl.constexpr,
        W: tl.constexpr,
        R: tl.constexpr,
        A: tl.constexpr,
    ):
        ids = tl.arange(0, B)
        text = tl.load(Text + ids, ids < N, 0.0)
        coverage = tl.full((B,), 0.0, tl.float32)
        selected = ids >= N
        if D == 9:
            flow = _r1_flow(Residual, Affinity, Table, Valid, ids, coverage, N)
        else:
            flow = tl.full((B,), 0.0, tl.float32)
            for slot in tl.static_range(D):
                initial_source = tl.load(Table + ids * D + slot, ids < N, 0).to(tl.int32)
                initial_permitted = tl.load(Valid + ids * D + slot, ids < N, 0)
                initial_affinity = tl.load(Affinity + ids * D + slot, ids < N, 0.0)
                initial_weight = tl.load(Residual + initial_source)
                flow += tl.where(
                    initial_permitted, initial_weight * tl.maximum(initial_affinity, 0.0), 0.0
                )
        tl.store(Cache + ids, tl.where(selected, -float("inf"), text + flow), ids < N)
        tl.debug_barrier()
        offsets = tl.arange(0, A)
        side: tl.constexpr = 4 * R + 1
        for step in range(K):
            gain = tl.load(Cache + ids, ids < N, -float("inf"), volatile=True)
            highest = tl.max(gain, axis=0)
            best = tl.min(tl.where(gain == highest, ids, 2147483647), axis=0)
            tl.store(Chosen + step, best.to(tl.int64))
            tl.store(Gains + step, highest)
            selected = selected | (ids == best)
            if step + 1 < K:
                for slot in tl.static_range(D):
                    source = tl.load(Table + best * D + slot).to(tl.int32)
                    permitted = tl.load(Valid + best * D + slot)
                    affinity = tl.load(Affinity + best * D + slot)
                    coverage = tl.where(
                        permitted & (ids == source), tl.maximum(coverage, affinity), coverage
                    )
                ys = best // W + offsets // side - 2 * R
                xs = best % W + offsets % side - 2 * R
                permitted = (offsets < side * side) & (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
                affected = tl.where(permitted, ys * W + xs, 0)
                if D == 9:
                    flow_local = _r1_flow(Residual, Affinity, Table, Valid, affected, coverage, N)
                else:
                    flow_local = tl.full((A,), 0.0, tl.float32)
                    for slot in tl.static_range(D):
                        source = tl.load(Table + affected * D + slot).to(tl.int32)
                        valid_edge = tl.load(Valid + affected * D + slot)
                        affinity = tl.load(Affinity + affected * D + slot)
                        weight = tl.load(Residual + source)
                        current = tl.gather(coverage, source, axis=0)
                        flow_local += tl.where(
                            valid_edge, weight * tl.maximum(affinity - current, 0.0), 0.0
                        )
                direct = tl.load(Text + affected)
                taken = tl.gather(selected.to(tl.int32), affected, axis=0) != 0
                updated = tl.where(taken, -float("inf"), direct + flow_local)
                tl.store(Cache + affected, updated, permitted)
                tl.debug_barrier()

    @triton.jit
    def _term(Residual, Affinity, Table, Valid, Coverage, rows, N: tl.constexpr, slot: tl.constexpr):
        source = tl.load(Table + rows * 9 + slot, rows < N, 0).to(tl.int32)
        legal = tl.load(Valid + rows * 9 + slot, rows < N, 0)
        similarity = tl.load(Affinity + rows * 9 + slot, rows < N, 0.)
        weight = tl.load(Residual + source)
        current = tl.load(Coverage + source, volatile=True)
        return tl.where(legal, weight * tl.maximum(similarity - current, 0.), 0.)

    @triton.jit
    def _flow(Residual, Affinity, Table, Valid, Coverage, rows, N: tl.constexpr):
        left = ((_term(Residual, Affinity, Table, Valid, Coverage, rows, N, 0)
                 + _term(Residual, Affinity, Table, Valid, Coverage, rows, N, 8))
                + _term(Residual, Affinity, Table, Valid, Coverage, rows, N, 4))
        left += (_term(Residual, Affinity, Table, Valid, Coverage, rows, N, 2)
                 + _term(Residual, Affinity, Table, Valid, Coverage, rows, N, 6))
        right = ((_term(Residual, Affinity, Table, Valid, Coverage, rows, N, 1)
                  + _term(Residual, Affinity, Table, Valid, Coverage, rows, N, 5))
                 + (_term(Residual, Affinity, Table, Valid, Coverage, rows, N, 3)
                    + _term(Residual, Affinity, Table, Valid, Coverage, rows, N, 7)))
        return left + right

    @triton.jit
    def _initialize(Text, Residual, Affinity, Table, Valid, Coverage, Cache,
                    TileGain, TileID, N: tl.constexpr, TILE: tl.constexpr):
        tile = tl.program_id(0)
        rows = tile * TILE + tl.arange(0, TILE)
        flow = _flow(Residual, Affinity, Table, Valid, Coverage, rows, N)
        gain = tl.load(Text + rows, rows < N, 0.) + flow
        gain = tl.where(rows < N, gain, -float('inf'))
        tl.store(Cache + rows, gain, rows < N)
        highest = tl.max(gain, 0)
        best = tl.min(tl.where((rows < N) & (gain == highest), rows, 2147483647), 0)
        tl.store(TileGain + tile, highest)
        tl.store(TileID + tile, best)

    @triton.jit
    def _select(Text, Residual, Affinity, Table, Valid, Coverage, Cache,
                TileGain, TileID, Chosen, Gains, N: tl.constexpr, H: tl.constexpr,
                W: tl.constexpr, NT: tl.constexpr, BT: tl.constexpr,
                TILE: tl.constexpr, K):
        tiles = tl.arange(0, BT)
        local = tl.arange(0, 32)
        columns = tl.arange(0, TILE)
        for step in range(K):
            tile_gain = tl.load(TileGain + tiles, tiles < NT, -float('inf'), volatile=True)
            tile_id = tl.load(TileID + tiles, tiles < NT, 2147483647, volatile=True)
            highest = tl.max(tile_gain, 0)
            best = tl.min(tl.where(tile_gain == highest, tile_id, 2147483647), 0)
            tl.store(Chosen + step, best.to(tl.int64))
            tl.store(Gains + step, highest)
            if step + 1 < K:
                tl.store(Cache + best, -float('inf'))


                for slot in tl.static_range(9):
                    source = tl.load(Table + best * 9 + slot).to(tl.int32)
                    permitted = tl.load(Valid + best * 9 + slot)
                    similarity = tl.load(Affinity + best * 9 + slot)
                    previous = tl.load(Coverage + source, volatile=True)
                    tl.store(Coverage + source, tl.maximum(previous, similarity), permitted)
                tl.debug_barrier()
                ys = best // W + local // 5 - 2
                xs = best % W + local % 5 - 2
                legal = (local < 25) & (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
                affected = tl.where(legal, ys * W + xs, 0)
                old_gain = tl.load(Cache + affected, volatile=True)
                flow = _flow(Residual, Affinity, Table, Valid, Coverage, affected, N)
                direct = tl.load(Text + affected)
                gain = tl.where(old_gain == -float('inf'), -float('inf'), direct + flow)
                tl.store(Cache + affected, gain, legal)
                tl.debug_barrier()


                affected_tile = affected // TILE
                duplicate = ((affected_tile[:, None] == affected_tile[None, :])
                    & (local[None, :] < local[:, None]) & legal[None, :])
                unique = legal & (tl.sum(duplicate.to(tl.int32), 1) == 0)
                rows = affected_tile[:, None] * TILE + columns[None, :]
                mask = unique[:, None] & (rows < N)
                values = tl.load(Cache + rows, mask, -float('inf'), volatile=True)
                maximum = tl.max(values, 1)
                winner = tl.min(tl.where(mask & (values == maximum[:, None]), rows, 2147483647), 1)
                tl.store(TileGain + affected_tile, maximum, unique)
                tl.store(TileID + affected_tile, winner, unique)
                tl.debug_barrier()


@lru_cache(maxsize=64)
def _neighbor_graph(
    height: int,
    width: int,
    radius: int,
    device_string: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device(device_string)
    count = int(height) * int(width)
    ids = torch.arange(count, device=device)
    ys, xs = (ids.div(int(width), rounding_mode='floor'), ids.remainder(int(width)))
    offsets = torch.cartesian_prod(
        torch.arange(-radius, radius + 1, device=device),
        torch.arange(-radius, radius + 1, device=device),
    )
    y = ys[:, None] + offsets[:, 0]
    x = xs[:, None] + offsets[:, 1]
    valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
    return ((y * width + x).clamp(0, count - 1), valid)


def sparse_local_affinity(
    z: torch.Tensor,
    height: int,
    width: int,
    radius: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Candidate-row/source-column sparse ordinary nonnegative cosine."""
    if z.ndim != 2 or height * width != int(z.shape[0]) or radius < 0:
        raise ValueError('features/grid/local_radius do not describe one regular group view')
    z = F.normalize(z.float(), dim=-1)
    table, valid = _neighbor_graph(height, width, radius, str(z.device))
    affinity = torch.empty(table.shape, dtype=torch.float32, device=z.device)
    for offset in range(int(table.shape[1])):
        affinity[:, offset] = (z * z.index_select(0, table[:, offset])).sum(-1).clamp_min(0)
    affinity.masked_fill_(~valid, 0.0)
    ids = torch.arange(int(z.shape[0]), device=z.device)
    affinity.masked_fill_(valid & (table == ids[:, None]), 1.0)
    return (affinity, table, valid)


@torch.no_grad()
def _sec_cuda(
    text_mass, residual_mass, keep, affinity, table, valid, *, grid_shape=None, local_radius=1
):
    """Select K groups in FP32 and return sorted IDs with sequential gains."""
    _require_cuda(text_mass.device)
    if text_mass.ndim != 1 or residual_mass.shape != text_mass.shape:
        raise ValueError("text/residual masses must be equal-length vectors")
    n = text_mass.numel()
    if not 0 < int(keep) <= n:
        raise ValueError("keep must lie in [1,N]")
    if (
        table.ndim != 2
        or table.shape[0] != n
        or affinity.shape != table.shape
        or valid.shape != table.shape
    ):
        raise ValueError("affinity/table/valid must share [N,degree] shape")
    if (
        text_mass.dtype != torch.float32
        or residual_mass.dtype != torch.float32
        or affinity.dtype != torch.float32
    ):
        raise TypeError("CUDA SEC masses and affinities must be FP32")
    if table.dtype != torch.long or valid.dtype != torch.bool:
        raise TypeError("table must be int64 and valid must be bool")
    if any(x.device != text_mass.device for x in (residual_mass, affinity, table, valid)):
        raise ValueError("all inputs must share the same CUDA device")
    if table.shape[1] > 25 or table.shape[1] < 1:
        raise ValueError("CUDA SEC supports 1 to 25 neighbor slots")
    if n > 16384:
        if grid_shape is None or int(local_radius) != 1 or table.shape[1] != 9:
            raise ValueError("Above 16384 groups CUDA SEC requires an explicit regular R=1 grid")
        return _sec_tiled(
            text_mass, residual_mass, keep, affinity, table, valid, grid_shape=grid_shape)
    tensors = [x.contiguous() for x in (text_mass, residual_mass, affinity, table, valid)]
    chosen = torch.empty(int(keep), device=text_mass.device, dtype=torch.long)
    gains = torch.empty(int(keep), device=text_mass.device, dtype=torch.float32)
    if grid_shape is None:
        _persistent_greedy[(1,)](
            *tensors,
            chosen,
            gains,
            n,
            table.shape[1],
            int(keep),
            triton.next_power_of_2(n),
            num_warps=8,
            enable_fp_fusion=False,
        )
    else:
        height, width = map(int, grid_shape)
        radius = int(local_radius)
        if (
            min(height, width) < 1
            or height * width != n
            or radius < 0
            or table.shape[1] != (2 * radius + 1) ** 2
        ):
            raise ValueError(
                "grid_shape/radius must describe the provided square-neighborhood graph"
            )
        cache = torch.empty_like(text_mass)
        _persistent_local_greedy[(1,)](
            *tensors,
            cache,
            chosen,
            gains,
            n,
            table.shape[1],
            int(keep),
            triton.next_power_of_2(n),
            height,
            width,
            radius,
            triton.next_power_of_2((4 * radius + 1) ** 2),
            num_warps=8,
            enable_fp_fusion=False,
        )
    return chosen.sort().values, gains


@torch.no_grad()
def _sec_tiled(text, residual, keep, affinity, table, valid, *, grid_shape):
    """R=1 regular grid; exact K rounds, independent state on every call."""
    height, width = map(int, grid_shape)
    n = text.numel()
    if min(height, width) < 1 or height * width != n:
        raise ValueError('Tiled SEC requires a regular grid matching the group count')
    text, residual, affinity, table, valid = [t.contiguous() for t in (text, residual, affinity, table, valid)]
    tile = 128
    nt = triton.cdiv(n, tile)
    coverage = torch.zeros_like(text)
    cache = torch.empty_like(text)
    tile_gain = torch.empty(nt, dtype=torch.float32, device=text.device)
    tile_id = torch.empty(nt, dtype=torch.int32, device=text.device)
    chosen = torch.empty(int(keep), dtype=torch.long, device=text.device)
    gains = torch.empty(int(keep), dtype=torch.float32, device=text.device)
    _initialize[(nt,)](text, residual, affinity, table, valid, coverage, cache, tile_gain, tile_id,
        n, tile, num_warps=4, enable_fp_fusion=False)
    _select[(1,)](text, residual, affinity, table, valid, coverage, cache, tile_gain, tile_id,
        chosen, gains, n, height, width, nt, triton.next_power_of_2(nt), tile, int(keep),
        num_warps=4, enable_fp_fusion=False)
    return chosen.sort().values, gains


def _finite_group_inputs(projected, hidden):
    if projected.device != hidden.device:
        _finite('projected group features', projected)
        _finite('native group hidden', hidden)
        return
    status = torch.stack((torch.isfinite(projected).all(), torch.isfinite(hidden).all())).cpu().tolist()
    for passed, name in zip(status, ('projected group features', 'native group hidden')):
        if not passed:
            raise ValueError(f'{name} contains NaN/Inf')


@torch.no_grad()
def select_visual_tokens(
    projected_views: Sequence[torch.Tensor],
    text_tokens: torch.Tensor,
    q_views: Sequence[torch.Tensor | None],
    k_views: Sequence[torch.Tensor | None],
    v_views: Sequence[torch.Tensor | None],
    hidden_views: Sequence[torch.Tensor],
    keep_counts: Sequence[int],
    raw_counts: Sequence[int],
    merge_unit: int,
    grid_shapes: Sequence[tuple[int, int]],
    *,
    scale: float,
    query_chunk_size: int = 256,
    group_chunk_size: int = 32,
    source_chunk_size: int = 256,
    semantic_temperature: float = 1.0,
    coverage_weight: float = 1.0,
    local_radius: int = 1,
    allowed_masks: Sequence[torch.Tensor | None] | None = None,
    max_attention_mb: float = 512.0,
    cancellation_recovery: str = 'inline',
) -> tuple[list[SelectionResult], list[dict[str, Any]]]:
    count = len(projected_views)
    if not count or any(len(values) != count for values in (
        q_views, k_views, v_views, hidden_views, keep_counts, raw_counts, grid_shapes
    )):
        raise ValueError('all per-view collections must have equal nonzero lengths')
    if allowed_masks is not None and len(allowed_masks) != count:
        raise ValueError('allowed_masks must contain one mask per image view')
    if not math.isfinite(semantic_temperature) or semantic_temperature <= 0:
        raise ValueError('semantic_temperature must be positive and finite')
    if not math.isfinite(coverage_weight) or coverage_weight < 0:
        raise ValueError('coverage_weight must be nonnegative and finite')
    if local_radius < 0 or min(query_chunk_size, group_chunk_size, source_chunk_size) < 1:
        raise ValueError('invalid radius/chunk sizes')
    if local_radius > 2:
        raise ValueError('CUDA SEC supports local radius 0, 1 or 2')
    if cancellation_recovery not in {'deferred', 'inline'}:
        raise ValueError('cancellation recovery must be deferred or inline')
    if not math.isfinite(max_attention_mb) or max_attention_mb <= 0:
        raise ValueError('attention memory budget must be finite and positive')

    results, records = [], []
    for view in range(count):
        projected, hidden = projected_views[view], hidden_views[view]
        groups = int(projected.shape[0])
        keep, raw, unit = int(keep_counts[view]), int(raw_counts[view]), int(merge_unit)
        height, width = map(int, grid_shapes[view])
        if (projected.ndim != 2 or hidden.ndim != 2 or groups < 1
                or height * width != groups or not 0 < keep <= groups or unit < 1
                or raw != groups * unit or hidden.shape[0] != raw):
            raise ValueError('invalid group features, native grid, complete packing or budget')
        _finite_group_inputs(projected, hidden)
        scores = _text_cosine(projected, text_tokens).float()
        _finite('text scores', scores)
        p = torch.softmax(scores / semantic_temperature, 0)
        query = _stable_topk(scores, keep)
        pi = torch.zeros_like(p).index_copy_(
            0, query, torch.softmax(scores.index_select(0, query) / semantic_temperature, 0)
        )
        radius = int(local_radius)
        if keep == groups:
            selected = torch.arange(groups, device=projected.device)
            deletion = support = omega = torch.empty(0, device=projected.device)
            gains = torch.empty_like(deletion)
            extra = dict(
                statistics_computed=False,
                statistics_skipped=True,
                statistics_skipped_reason='full budget; D/support not measured',
                source_query_count=0,
                q_shape=None,
                k_shape=None,
                v_shape=None,
            )
        else:
            _require_cuda(projected.device)
            q, k, v = q_views[view], k_views[view], v_views[view]
            if q is None or k is None or v is None:
                raise ValueError('nontrivial budgets require the actual native next-block Q/K/V')
            deletion, support, extra = group_deletion_statistics_optimized(
                q, k, v, query, pi, unit,
                scale=scale,
                query_chunk_size=query_chunk_size,
                group_chunk_size=group_chunk_size,
                source_chunk_size=source_chunk_size,
                max_attention_mb=max_attention_mb,
                allowed_mask=None if allowed_masks is None else allowed_masks[view],
                cancellation_recovery=cancellation_recovery,
            )
            extra.update(statistics_computed=True, statistics_skipped=False)
            omega = deletion.clone().index_fill_(0, query, 0.0)
            z = hidden.reshape(groups, unit * hidden.shape[-1]).float()
            affinity, table, valid = sparse_local_affinity(z, height, width, radius)
            selected, gains = _sec_cuda(
                p, omega * coverage_weight, keep, affinity, table, valid,
                grid_shape=(height, width),
                local_radius=radius,
            )
            extra['local_edge_slots'] = int(table.numel())

        if selected.numel() != keep:
            raise RuntimeError('RSPrune must return exactly K unique original IDs')
        record = dict(
            algorithm_id='rsprune',
            method='rsprune',
            greedy_executed=keep < groups,
            coverage_graph_computed=keep < groups,
            view_index=view,
            N=groups,
            K=keep,
            raw_count=raw,
            retention_ratio=keep / groups,
            grid=[height, width],
            merge_unit=unit,
            semantic_temperature=semantic_temperature,
            coverage_weight=coverage_weight,
            local_radius=radius,
            text_scores=scores,
            text_mass=p,
            pi=pi,
            text_topk=query,
            query_group_index=query,
            query_group_count=query.numel(),
            deletion_scores=deletion,
            deletion_scores_normalized=deletion / deletion.sum().clamp_min(torch.finfo(torch.float32).tiny),
            support=support,
            omega=omega,
            residual_support=omega,
            final_group_index=selected,
            greedy_gains=gains,
            replacement_group_count=(~torch.isin(query, selected)).sum(),
            text_topk_overlap=torch.isin(selected, query).float().mean(),
            shared_attention_scan=keep < groups,
            **extra,
        )
        record['max_attention_mb'] = max_attention_mb
        cpu_fields = serialize_tensor_fields(record)
        if cpu_fields['final_group_index'].unique().numel() != keep:
            raise RuntimeError('RSPrune must return exactly K unique original IDs')
        results.append(SelectionResult(indices=selected))
        records.append(record)
    return results, records


__all__ = ['select_visual_tokens']
