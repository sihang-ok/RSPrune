"""Removal-sensitivity-guided visual token pruning."""

__all__ = ["RSPrune", "RSPruneConfig", "RSPruneOutput"]


def __getattr__(name):
    if name in {"RSPrune", "RSPruneConfig", "RSPruneOutput"}:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
