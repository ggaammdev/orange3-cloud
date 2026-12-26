"""The job kinds of this package: :func:`register_operations`, which the job
system calls when it starts."""

from __future__ import annotations

import importlib

__all__ = ["OPERATION_MODULES", "register_operations"]

#: The modules of this package whose ``@operation`` functions are job kinds
#: (the other modules hold parts that these share).
OPERATION_MODULES = (
    "correlations",
    "dbscan",
    "derive",
    "distance_files",
    "distance_items",
    "distance_transform",
    "distances",
    "evaluate",
    "exports",
    "hclust",
    "heat_map",
    "kmeans",
    "learn",
    "louvain",
    "manifold",
    "mds",
    "model_files",
    "neighbors",
    "outliers",
    "overlaps",
    "pca",
    "permute",
    "plot_scores",
    "predict",
    "project",
    "rank",
    "som",
    "table_files",
    "tsne",
    "validate",
)


def register_operations() -> None:
    """Register the job kinds of :data:`OPERATION_MODULES`: importing a module
    registers its ``@operation`` functions."""
    for name in OPERATION_MODULES:
        importlib.import_module(f"{__package__}.{name}")
