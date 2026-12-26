"""Trains a self-organizing map of a table's rows (the ``som`` job of Cloud Self-Organizing Map),
and counts the values of a column in its cells (``som_colors``).

The rows are prepared as Orange's Self-Organizing Map does: its numeric features, scaled to values
from 0 to 1, of the rows that have all of them.

**Two algorithms.** Orange's own class trains the map while that takes less than a minute
(:data:`ORANGE_WORK`), so its result is Orange's. It looks at one row after the other, 200 times at
all rows, which would take hours for a million rows. Larger tables get the batch algorithm
(:mod:`.batch_som`), which uses all cores. So do sparse ones, because Orange's functions for them
(``update_sparse`` and ``get_winners_sparse`` of Orange 3.41) compare every row with the values of
the first one.

The map stays on the machine: in which cell each row is, see
:class:`~orangecontrib.cloud.protocol.self_organizing_map.TrainedMap`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind, SOMColorsParams, SOMParams
from orangecontrib.cloud.protocol.recipes.map_cells import MapRows
from orangecontrib.cloud.protocol.self_organizing_map import CellColors, MapGrid, TrainedMap
from orangecontrib.cloud.server.ops.batch_som import (
    PASSES,
    BatchMap,
    ScaledRows,
    copied_bytes,
    training_bytes,
)
from orangecontrib.cloud.server.ops.parallel import JobProgress, Report
from orangecontrib.cloud.server.ops.prepared_rows import check_free, refuse
from orangecontrib.cloud.server.worker import JobContext, operation

__all__ = ["som", "som_colors"]

#: Orange's algorithm looks at all rows this many times, as in its widget.
ORANGE_PASSES = 200
#: The most work for Orange's algorithm: rows times cells times columns. The time for each row
#: and cell grows with the columns, from what 5 of them take (measured). This much took 22 to 31
#: seconds, whatever the number of columns.
ORANGE_WORK, ORANGE_COLUMNS = 1e8, 5
#: Its start from principal components decomposes a matrix of all columns, without a way to stop.
MOST_PCA_COLUMNS = 1000

# The first two are the messages of Orange's widget.
NO_COLUMNS = "Data contains no numeric columns."
TOO_FEW_ROWS = "SOM needs at least two data rows without missing values."
TOO_LARGE = (
    "A map with {cells:,} cells for {rows:,} rows with {columns:,} numeric columns needs about "
    "{needed:.1f} GB of memory, and the machine has {free:.1f} GB free. Use a machine with more "
    "memory (Cloud settings…), a smaller map or fewer columns."
)
TOO_LONG = (
    "Training a map with {cells:,} cells would take {{time}} for {rows:,} rows with {columns:,} "
    "numeric columns on this machine. Use a larger machine, a smaller map, or fewer columns or "
    "rows (Cloud Data Sampler)."
)
NO_RANGES = (
    "The times in '{}' are too close to each other or too far apart to be divided into ranges. "
    "Choose another column for the color."
)


def _params(ctx: JobContext, model: type[BaseModel]) -> Any:
    try:
        return model.model_validate(ctx.params)
    except ValidationError as exc:
        raise refuse(str(exc)) from exc


def _as_orange(
    rows: ScaledRows, grid: MapGrid, params: SOMParams, report: Report
) -> tuple[np.ndarray, np.ndarray]:
    """The cell of each row and its distance, from Orange's own class."""
    from Orange.projection.som import SOM

    def callback(done: float) -> bool:
        report(round(done * ORANGE_PASSES), ORANGE_PASSES)
        return True

    # Orange's widget gives no seed to "Initialize with PCA", which with a single column also
    # begins with random numbers.
    trained = SOM(*grid, pca_init=params.initialization == "pca", random_seed=params.seed)
    values = rows.part(slice(None))
    trained.fit(values, ORANGE_PASSES, callback=callback)
    winners, errors = trained.winners(values)
    x, y = np.asarray(winners, dtype=int).T
    return grid.number(x, y), np.asarray(errors)


def _grid(params: SOMParams, n_rows: int) -> MapGrid:
    """The cells of the map for so many rows."""
    if params.size_x is None:
        return MapGrid.for_rows(n_rows, params.hexagonal)
    return MapGrid(params.size_x, params.size_y, params.hexagonal)


@operation(JobKind.SOM)
def som(ctx: JobContext) -> dict[str, Any]:
    """Train a map for ``inputs["data"]``, with :class:`SOMParams`. The result is the object
    ``map``, a :class:`TrainedMap`, and the values ``rows`` (in the map), ``missing`` (the rows
    that aren't), ``size_x``, ``size_y``, ``counts`` (the rows in each cell), ``batch`` (whether
    the batch algorithm trained it) and ``expected_seconds``. Or only ``rows`` and the last one,
    if it would take more than ``most_seconds``."""
    table, params = ctx.table("data"), _params(ctx, SOMParams)
    n_columns = sum(var.is_continuous for var in table.domain.attributes)
    if not n_columns:
        raise refuse(NO_COLUMNS)
    about = {"rows": len(table), "columns": n_columns, "cells": _grid(params, len(table)).n_cells}
    check_free(ctx, copied_bytes(table), TOO_LARGE, **about)
    run = JobProgress(ctx, f"Training the map with {len(table):,} rows")
    rows = ScaledRows(table, run.progress(0.0, 0.05))
    n_rows = rows.n_rows
    if n_rows < 2:
        raise refuse(TOO_FEW_ROWS)
    grid = _grid(params, n_rows)
    about |= {"rows": n_rows, "cells": grid.n_cells}
    batch = (
        rows.sparse
        or n_rows * grid.n_cells * (n_columns + ORANGE_COLUMNS) > ORANGE_WORK
        or (params.initialization == "pca" and n_columns > MOST_PCA_COLUMNS)
    )
    check_free(ctx, training_bytes(rows, grid, run.threads), TOO_LARGE, **about)
    values = {"rows": n_rows, "expected_seconds": 0.0}
    if batch:
        training = BatchMap(rows, grid, run.threads)
        values["expected_seconds"] = seconds = training.seconds()
        if run.only_says(seconds, params.most_seconds, TOO_LONG.format(**about)):
            return values
        weights = training.start(params.initialization == "pca", params.seed)
        shares = np.linspace(0.05, 0.95, PASSES + 1)
        weights = training.train(weights, lambda i: run.progress(shares[i], shares[i + 1]))
        found, errors = training.cells_of_rows(weights, run.progress(0.95, 1.0))
    else:
        found, errors = _as_orange(rows, grid, params, run.progress(0.05, 0.95))
    ctx.check_cancelled()
    cells = np.full(len(table), -1, dtype=np.int16)
    distances = np.full(len(table), np.nan)
    cells[rows.complete], distances[rows.complete] = found, errors
    trained = TrainedMap(grid, cells, distances)
    ctx.add_object("map", trained, ObjectKind.OTHER, "Self-organizing map")
    return values | {
        "missing": len(table) - n_rows,
        "size_x": grid.size_x,
        "size_y": grid.size_y,
        "counts": np.bincount(found, minlength=grid.n_cells).tolist(),
        "batch": batch,
    }


def _bins(var: Any, values: np.ndarray) -> Any:
    """The bins with which Orange's widget colours the cells by a numeric column; ``None`` if
    it has no values."""
    from Orange.preprocess.discretize import decimal_binnings, time_binnings

    values = values[np.isfinite(values)]
    if not len(values):
        return None
    if not var.is_time:
        return decimal_binnings(values, min_bins=4)[-1]
    try:
        binnings = time_binnings(values, min_bins=4)
    except (ValueError, OverflowError) as exc:  # not from the years 1 to 9999
        raise refuse(NO_RANGES.format(var.name)) from exc
    if not binnings:
        raise refuse(NO_RANGES.format(var.name))
    return binnings[-1]


@operation(JobKind.SOM_COLORS)
def som_colors(ctx: JobContext) -> dict[str, Any]:
    """Count the rows with each value of a column of ``inputs["data"]`` in the cells of the map
    ``inputs["map"]``, with :class:`SOMColorsParams`. The result is the object ``colors``, a
    :class:`CellColors`."""
    table, trained = ctx.table("data"), ctx.object("map")
    domain, column = table.domain, _params(ctx, SOMColorsParams).column
    if not -len(domain.metas) <= column < len(domain.variables):
        raise refuse(f"The table has no column {column}.")
    var = domain[column]
    if not var.is_primitive():
        raise refuse(f"'{var.name}' is a text column.")
    if len(trained) != len(table):
        raise refuse(MapRows.OTHER_ROWS.format(len(trained), len(table)))
    there = trained.cells >= 0
    values, binning = table.get_column(var)[there].astype(float), None
    if var.is_discrete:
        n_values, codes = len(var.values), values
    else:
        binning = _bins(var, values)
        n_values = 0 if binning is None else len(binning.thresholds) - 1
        codes = np.zeros(len(values)) if binning is None else _codes(binning, values)
    codes = np.where(np.isnan(values), n_values, codes).astype(np.int64)
    ctx.check_cancelled()
    pairs = trained.cells[there] * np.int64(n_values + 1) + codes
    pairs, counts = np.unique(pairs, return_counts=True)
    colors = CellColors(n_values, *np.divmod(pairs, n_values + 1), counts, binning)
    ctx.add_object("colors", colors, ObjectKind.OTHER, f"Self-organizing map by {var.name}")
    return {}


def _codes(binning: Any, values: np.ndarray) -> np.ndarray:
    """The number of each value's bin. As in Orange, those before the first one are in it, and
    those after the last one in that."""
    return np.digitize(values, np.asarray(binning.thresholds)[1:-1])
