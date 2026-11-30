"""Source-image layout checks for resumable benchmark inference."""
from __future__ import annotations

from collections.abc import Mapping


def is_rccd_case(case):
    return (getattr(case, 'benchmark', None) == 'xlrs'
            and str(getattr(case, 'category', '')).upper() == 'RCCD')


def resume_image_protocol_matches(case, row, *, max_source_pixels):
    if getattr(case, 'benchmark', None) != 'xlrs':
        return True
    metadata = row.get('benchmark_metadata')
    if not isinstance(metadata, Mapping) or metadata.get('input_layout') != 'ordered_source_images':
        return False
    count = metadata.get('source_image_count')
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return False
    if (metadata.get('source_view_counts') != [1] * count
            or metadata.get('source_order') != list(range(1, count + 1))
            or metadata.get('pixel_budget_scope') != 'per_case_divided_equally_across_source_images'
            or metadata.get('source_pixel_budget') != max(1, int(max_source_pixels) // count)):
        return False
    sizes = metadata.get('prepared_view_sizes')
    if not isinstance(sizes, list) or len(sizes) != count:
        return False
    budget = metadata['source_pixel_budget']
    for size in sizes:
        if (not isinstance(size, list) or len(size) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) or value < 1
                       for value in size)
                or size[0] * size[1] > budget):
            return False
    grids = row.get('image_grid_thw')
    return isinstance(grids, list) and len(grids) == count
