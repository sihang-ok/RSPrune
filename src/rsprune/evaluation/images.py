"""Deterministic source-image preparation for the benchmark protocols."""
from __future__ import annotations

import io
import math
import warnings
from contextlib import contextmanager
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

_MAX_SOURCE_PIXELS = 50_000_000


@contextmanager
def benchmark_image_limit():
    """Permit the local benchmarks' <=300MP sources before bounded resizing.

    Pillow checks dimensions at open time, before our source-pixel cap can
    resize. Keep a finite header limit and restore the process setting after
    preparing this case. Inference workers decode images sequentially.
    """
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = 500_000_000
    try:
        yield
    finally:
        Image.MAX_IMAGE_PIXELS = previous


def _normalise_open_image(
    image: Image.Image, max_source_pixels: int = _MAX_SOURCE_PIXELS
) -> Image.Image:
    pixels = image.width * image.height
    max_source_pixels = max(1, int(max_source_pixels))
    if pixels > max_source_pixels:
        scale = math.sqrt(max_source_pixels / pixels)
        target = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        try:
            image.draft("RGB", target)
        except (AttributeError, ValueError):
            pass
        image = image.resize(target, Image.Resampling.LANCZOS)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def _as_rgb(
    value: Any,
    max_source_pixels: int = _MAX_SOURCE_PIXELS,
    *,
    root: str | None = None,
) -> Image.Image:
    if isinstance(value, Image.Image):
        return _normalise_open_image(value, max_source_pixels)
    if isinstance(value, (bytes, bytearray)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(value)) as image:
                return _normalise_open_image(image, max_source_pixels)
    if isinstance(value, Mapping):
        for key in ("bytes", "path", "file", "filename"):
            nested = value.get(key)
            if nested is not None:
                return _as_rgb(nested, max_source_pixels, root=root)
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if root is not None and not path.is_absolute():
            path = Path(root).expanduser() / path
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                return _normalise_open_image(image, max_source_pixels)
    raise TypeError(f"unsupported image value: {type(value).__name__}")


def prepare_views(
    value: Any,
    *,
    root: str | None = None,
    max_source_pixels: int = _MAX_SOURCE_PIXELS,
) -> list[Image.Image]:
    """Preserve every source in order, applying the supplied cap to each image."""
    if isinstance(value, Mapping) and "__hf__" in value:
        raise TypeError("HF image references must be resolved before prepare_views")

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        sources = list(value)
    else:
        sources = [value]
    if not sources:
        raise ValueError("image source sequence is empty")
    return [_as_rgb(source, max_source_pixels, root=root) for source in sources]


__all__ = ["prepare_views"]
