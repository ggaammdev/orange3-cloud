"""Replaying recorded steps on all rows: ``POST /v1/tables/{id}/derive``.

Orange's own data-changing widgets (Select Columns, Select Rows, Feature
Constructor, Continuize, ...) work on the add-on's placeholder table, which
records their steps instead of applying them: ``("transform", Domain)`` and
``("filter", Filter)``. The ``derive`` job replays the steps on all rows of a
table with Orange's own ``Table.transform`` and filters, keeps the result as
a new table, and drops the tables in between as it goes.

Steps that learned something from the data learned it from the placeholder's
single row of missing values, so the machine refuses them with the error
``unsupported_step`` instead of computing wrong results:

* every new column must come from a computation that holds no numbers taken
  from the data (:data:`ALLOWED_COMPUTE_VALUES`); Orange's steps that learn
  from data, such as ``Normalizer`` or ``ReplaceUnknowns``, belong in Cloud
  Preprocess, discretizing (``Discretizer``) in Cloud Discretize, and Edit
  Domain's "as categorical" (a ``MappingTransform`` of the values it saw) in
  Cloud Categories; Create Class keeps only its first rule on the
  placeholder and belongs in Cloud Create Class, and Split, which finds no
  values of a text column there, in Cloud Split; anything else isn't
  supported;
* a mapping of categories (``Lookup``, e.g. Edit Domain's renaming or
  merging) must keep some of them, unlike Purge Domain's "remove unused
  values" on the placeholder (Cloud Purge Domain decides it on all rows);
* a categorical column made by Feature Constructor must give, on all rows,
  only values in its list of values.

Steps that learn their settings from the data come as ``("preprocess",
recipe)``: from Cloud Preprocess, a recipe from Orange's Preprocess widget;
from Cloud Purge Domain, Orange's ``Remove``; from Cloud Discretize, Cloud
Categories and Cloud Create Class, the add-on's recipes
(:mod:`orangecontrib.cloud.protocol.recipes`: ``DiscretizeColumns``,
``ColumnCategories``, ``CreateClass``). The other Cloud widgets that change data
(Cloud Data Sampler, ...) and the Cloud viewers, for what is selected in them
(``SelectedRows``, ``AnnotatedRows``), send theirs the same way.
The machine fits it on all rows with Orange's own code, after checking that
the fitted table can fit in memory (``payload_too_large`` otherwise; a
recipe's result is a new table, at least as large as the arrays of the
table it starts from, see :func:`check_fit_memory`). Its result has columns
computed with numbers learned from all rows (``Normalizer``, ...), so the
add-on sends the steps after it in a separate request that starts from the
fitted table and refers to its columns by position (``refs`` in
:func:`~orangecontrib.cloud.protocol.pickles.dumps`): they are this table's own
columns, which the checks accept, and not copies learned from the placeholder.

A recipe can use other tables than the one it is a step of (``TablesRecipe``,
such as Cloud Concatenate's). The add-on has derived them already, so a
``derive`` job never waits for another one's result; the request says which
table stands for which key in the recipe, and the job holds them like its input.

The result is kept per parent table and ``steps_key``, so the same steps on
the same table are replayed once. Widgets downstream of the same steps share
their first steps (e.g. Feature Constructor and Select Rows, then a second
Select Rows in one branch and Select Columns in another), so ``derive`` jobs
run one at a time, and each starts from the longest of its first steps
already replayed on the same table (the request's ``prefix_keys`` name
them); while replaying, a job keeps the table after a step as an extra
output when a waiting job starts with the same steps and then goes on with
other ones. So a long first step (Feature Constructor on many rows) runs
once, and the machine's memory holds one replay at a time. A job's time
waiting for its turn is left out of its runtime (the replaying job's counts
it), so a widget's time and cost don't count another's. A table kept so
is dropped when a ``derive`` job ends and no other waiting or running one
starts with its steps, unless a request got it as its result meanwhile
(:func:`claim_kept`); derived tables that were deleted are forgotten.

When a step needs more memory than is free, the derived tables unused longest
are dropped first (:mod:`orangecontrib.cloud.server.room`): replaying their
steps makes them again. That isn't so for steps with random results
(:func:`repeatable`), whose tables stay, and those made from them as another
table too.
"""

from __future__ import annotations

import functools
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool

from orangecontrib.cloud.protocol.errors import ErrorCode, RecipeError
from orangecontrib.cloud.protocol.jobs import JobInfo, JobKind
from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable, TablesRecipe
from orangecontrib.cloud.protocol.tables import DeriveRequest
from orangecontrib.cloud.server.expressions import RANDOM_NAMES
from orangecontrib.cloud.server.jobs import get_jobs, read_multipart
from orangecontrib.cloud.server.ops.parts import RecipeParts, parallel_plan
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation, worker_store

__all__ = [
    "ALLOWED_COMPUTE_VALUES",
    "AS_CATEGORICAL_MESSAGE",
    "CREATE_CLASS_MESSAGE",
    "DISCRETIZED_MESSAGE",
    "IMPUTED_MESSAGE",
    "LEARNED_MESSAGE",
    "NO_VALUES_MESSAGE",
    "SPLIT_MESSAGE",
    "UNSUPPORTED_MESSAGE",
    "check_categorical",
    "check_fit_memory",
    "check_transform",
    "claim_kept",
    "derive_operation",
    "fit_memory",
    "repeatable",
    "replay",
    "router",
]

_FEATURE_FUNC = "Orange.widgets.data.owfeatureconstructor.FeatureFunc"
_MAPPING_CAST = "Orange.widgets.data.owfeatureconstructor.MappingTransformCast"
_LOOKUP = "Orange.preprocess.transformation.Lookup"
_MAPPING_TRANSFORM = "Orange.preprocess.transformation.MappingTransform"
_DISCRETIZER = "Orange.preprocess.discretize.Discretizer"
_CREATE_CLASS = "Orange.widgets.data.owcreateclass"
_SPLIT = "Orange.widgets.data.owsplit"

#: Kinds of ``compute_value`` that carry no numbers learned from data: copies,
#: one-hot coding from a column's own categories, Feature Constructor's
#: expressions, and mappings of a column's own categories (Edit Domain's
#: renaming, merging and turning categories into numbers or text; checked
#: further by :func:`_check_lookup`). Add a kind only after checking that it
#: learns nothing.
ALLOWED_COMPUTE_VALUES = frozenset({
    "Orange.preprocess.transformation.Identity",
    "Orange.preprocess.transformation.Indicator",
    "Orange.preprocess.transformation.Indicator1",
    _FEATURE_FUNC,
    _LOOKUP,
})  # fmt: skip

#: Preprocess's recipes, and Impute's methods, that give the same result each
#: time (not PCA, CUR and random values or columns). Add a kind only after
#: checking that it does.
REPEATABLE_RECIPES = frozenset({
    "Orange.preprocess.fss.SelectBestFeatures",
    "Orange.preprocess.impute.AsValue",
    "Orange.preprocess.impute.Average",
    "Orange.preprocess.impute.Default",
    "Orange.preprocess.impute.DoNotImpute",
    "Orange.preprocess.preprocess.Continuize",
    "Orange.preprocess.preprocess.Discretize",
    "Orange.preprocess.preprocess.Normalize",
    "Orange.preprocess.preprocess.RemoveNaNColumns",
    "Orange.preprocess.preprocess.RemoveNaNRows",
    "Orange.preprocess.preprocess.RemoveSparse",
    "Orange.preprocess.preprocess.Scale",
    "Orange.preprocess.remove.Remove",
})  # fmt: skip
#: The add-on's own recipes: all are repeatable unless they say so, see the package.
_OWN_RECIPES = "orangecontrib.cloud.protocol.recipes."

#: The formulas of imputed columns: Orange's, and the add-on's around them.
_IMPUTED = ("Orange.preprocess.impute.", f"{_OWN_RECIPES}learned.")

LEARNED_MESSAGE = (
    "'{name}' was made by a step that learns its settings from the data. "
    "On cloud data, use Cloud Preprocess for this step."
)
IMPUTED_MESSAGE = (
    "The missing values of '{name}' were filled in by a step that learns from the data. "
    "On cloud data, use Cloud Impute for this step."
)
UNSUPPORTED_MESSAGE = "'{name}' was made by a step that isn't supported on cloud data ({kind})."
CREATE_CLASS_MESSAGE = (
    "'{name}' was made by Create Class, which isn't supported on cloud data: "
    "it counts matches on the laptop's empty placeholder row and so keeps "
    "only its first rule. On cloud data, use Cloud Create Class for this step."
)
SPLIT_MESSAGE = (
    "'{name}' was made by Split, which isn't supported on cloud data. "
    "On cloud data, use Cloud Split for this step."
)
AS_CATEGORICAL_MESSAGE = (
    "'{name}' took its categories from the laptop's empty placeholder row, "
    "not from the data. On cloud data, use Cloud Categories to make a "
    "column categorical."
)
NO_VALUES_MESSAGE = (
    "'{name}' keeps none of the values of '{source}': the step chose them "
    "from the laptop's empty placeholder row, which has no values. On cloud "
    "data, use Cloud Purge Domain to remove unused values."
)
DISCRETIZED_MESSAGE = (
    "'{name}' was discretized by a widget that sees only the laptop's empty "
    "placeholder row. On cloud data, use Cloud Discretize, or Discretize in "
    "Cloud Preprocess."
)
VALUES_MESSAGE = (
    "'{name}' gives values that aren't in its list ({values}). "
    "List all values in Feature Constructor."
)
#: Rows whose Feature Constructor values are checked at a time.
CHECK_ROWS = 1_000_000

TOO_LARGE_MESSAGE = (
    "{work} on {rows:,} rows needs at least {needed:.1f} GB of memory, but "
    "the machine has {free:.1f} GB free. Choose a larger machine size in Cloud settings."
)


def _class_name(obj: Any) -> str:
    cls = type(obj)
    return getattr(cls, "orange_class", None) or f"{cls.__module__}.{cls.__qualname__}"


def _refuse(message: str) -> OperationError:
    return OperationError(ErrorCode.UNSUPPORTED_STEP, message)


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------


def _new_variables(domain: Any, source: Any) -> Iterator[Any]:
    """Variables of ``domain`` that ``source`` (a Domain) doesn't have."""
    for var in domain.variables + domain.metas:
        if var not in source:
            yield var


def _sources(compute_value: Any) -> list[Any]:
    """The variables an allowed ``compute_value`` reads."""
    if _class_name(compute_value) == _FEATURE_FUNC:
        return [var for _, var in compute_value.args]
    return [compute_value.variable]


def _not_allowed(var: Any, compute_value: Any) -> OperationError:
    """The refusal for a column made by a kind that isn't allowed."""
    kind = _class_name(compute_value)
    if kind == _MAPPING_TRANSFORM:
        return _refuse(AS_CATEGORICAL_MESSAGE.format(name=var.name))
    if kind == _DISCRETIZER:
        return _refuse(DISCRETIZED_MESSAGE.format(name=var.name))
    if kind.startswith(f"{_CREATE_CLASS}."):
        return _refuse(CREATE_CLASS_MESSAGE.format(name=var.name))
    if kind.startswith(f"{_SPLIT}."):
        return _refuse(SPLIT_MESSAGE.format(name=var.name))
    if kind.startswith(_IMPUTED):
        return _refuse(IMPUTED_MESSAGE.format(name=var.name))
    if kind.startswith("Orange.") and not kind.startswith("Orange.widgets."):
        # Orange's own transformations that aren't allowed hold numbers from
        # data (normalizing, projections, models).
        return _refuse(LEARNED_MESSAGE.format(name=var.name))
    return _refuse(UNSUPPORTED_MESSAGE.format(name=var.name, kind=kind.rpartition(".")[2]))


def _check_lookup(var: Any, lookup: Any) -> None:
    """Refuse a mapping of categories that keeps none of them, as steps that
    chose the used values on the placeholder row do."""
    source = lookup.variable
    if var.is_discrete and len(var.values) == 0 and len(getattr(source, "values", ())) > 0:
        raise _refuse(NO_VALUES_MESSAGE.format(name=var.name, source=source.name))


def _check_variable(var: Any, source: Any, seen: set[int]) -> None:
    if var in source or id(var) in seen:
        return
    seen.add(id(var))
    compute_value = var.compute_value
    if compute_value is None:
        return  # Orange gives missing values for it, here as on the laptop
    if _class_name(compute_value) not in ALLOWED_COMPUTE_VALUES:
        raise _not_allowed(var, compute_value)
    if _class_name(compute_value) == _LOOKUP:
        _check_lookup(var, compute_value)
    for source_var in _sources(compute_value):
        _check_variable(source_var, source, seen)


def check_transform(domain: Any, source: Any) -> None:
    """Refuse a transform to ``domain`` from the ``source`` domain if a new
    column, or a column it is computed from, learned from data."""
    seen: set[int] = set()
    for var in _new_variables(domain, source):
        _check_variable(var, source, seen)


def _outside_values(var: Any, func: Any, table: Any) -> bool:
    """Whether Feature Constructor's ``func`` gives values outside ``var``'s
    list on any row of ``table``."""
    if _class_name(func.cast) == _MAPPING_CAST:
        # No list was given, so Feature Constructor took the values that the
        # expression gave on the placeholder row. Orange alone takes them from
        # all rows: as text, the same way.
        as_text = type(func)(func.expression, func.args, use_values=func.use_values)
        found = {str(value) for value in as_text(table)}
        return not found <= set(var.values)
    for start in range(0, len(table), CHECK_ROWS):
        # In parts: an expression makes Python objects for every row.
        codes = np.asarray(func(table[start : start + CHECK_ROWS]), dtype=float)
        codes = codes[np.isfinite(codes)]
        valid = (codes >= 0) & (codes < len(var.values)) & (codes == np.round(codes))
        if not valid.all():
            return True
    return False


def check_categorical(domain: Any, table: Any) -> None:
    """Refuse a transform of ``table`` to ``domain`` if a categorical column
    made by Feature Constructor gives values that aren't in its list."""
    for var in _new_variables(domain, table.domain):
        func = var.compute_value
        if not var.is_discrete or _class_name(func) != _FEATURE_FUNC:
            continue
        if _outside_values(var, func, table):
            values = ", ".join(var.values)
            raise _refuse(VALUES_MESSAGE.format(name=var.name, values=values))


def _random_column(var: Any, source: Any) -> bool:
    """Whether a column that ``source`` (a Domain) doesn't have may get other
    values each time it is computed."""
    compute_value = var.compute_value
    if var in source or compute_value is None:
        return False
    if _class_name(compute_value) not in ALLOWED_COMPUTE_VALUES:
        return True
    if _class_name(compute_value) == _FEATURE_FUNC and not RANDOM_NAMES.isdisjoint(
        re.findall(r"\w+", compute_value.expression)
    ):
        return True
    return any(_random_column(of, source) for of in _sources(compute_value))


def _repeatable_recipe(recipe: Any) -> bool:
    if (items := getattr(recipe, "preprocessors", None)) is not None:
        return all(_repeatable_recipe(item) for item in items if item is not None)
    name = _class_name(recipe)
    if name == "Orange.preprocess.preprocess.Impute":
        name = _class_name(recipe.method)
    if name == "Orange.preprocess.preprocess.Randomize":
        return recipe.rand_seed is not None
    if name.startswith(_OWN_RECIPES):
        return getattr(recipe, "repeatable", True)
    return name in REPEATABLE_RECIPES


def repeatable(steps: list[tuple[str, Any]], domain: Any) -> bool:
    """Whether replaying the steps on a table with ``domain`` gives the same
    rows and values each time, as far as we know."""
    for kind, value in steps:
        if kind == "preprocess":
            same = _repeatable_recipe(value)
        elif kind == "filter":
            same = _class_name(value) != "Orange.data.filter.Random"
        else:
            same = not any(_random_column(var, domain) for var in value.variables + value.metas)
            domain = value
        if not same:
            return False
    return True


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


def _recipe_names(recipe: Any) -> str:
    """E.g. "Impute, Normalize, Discretize" for a Preprocess recipe."""
    items = getattr(recipe, "preprocessors", None)
    items = [recipe] if items is None else items
    names = [type(item).__name__.lstrip("_") for item in items if item is not None]
    return ", ".join(names) or "nothing"


def describe(kind: str, value: Any) -> str:
    """One short line for a step, e.g. "transform: 4 columns"."""
    if kind == "transform":
        n = len(value.variables) + len(value.metas)
        return f"transform: {n} column{'s' if n != 1 else ''}"
    if kind == "preprocess":
        return f"preprocess: {_recipe_names(value)}"
    return f"filter: {type(value).__name__}"


def _validate(steps: Any) -> list[tuple[str, Any]]:
    from Orange.data import Domain
    from Orange.data.filter import Filter
    from Orange.preprocess.preprocess import Preprocess

    expected = {"transform": Domain, "filter": Filter, "preprocess": Preprocess}
    if not isinstance(steps, (tuple, list)):
        raise OperationError(ErrorCode.BAD_REQUEST, "'steps' must be a list of steps.")
    for step in steps:
        if not (
            isinstance(step, tuple)
            and len(step) == 2
            and step[0] in expected
            and isinstance(step[1], expected[step[0]])
        ):
            raise OperationError(
                ErrorCode.BAD_REQUEST,
                "Each step must be ('transform', Domain), ('filter', Filter) "
                "or ('preprocess', Preprocess).",
            )
    return list(steps)


def fit_memory(table: Any, recipe: Any) -> int:
    """The memory fitting ``recipe`` on ``table`` needs at least: its result,
    a new table, holds new arrays as large as ``table``'s (the text in meta
    columns is shared), or the share of them that the recipe's
    ``result_share(table)`` gives. A recipe with ``result_bytes(table)``, such as
    one that also uses other tables, says itself how much it needs."""
    result_bytes = getattr(recipe, "result_bytes", None)
    if result_bytes is not None:
        return result_bytes(table)
    needed = array_bytes(table)
    result_share = getattr(recipe, "result_share", None)
    return needed if result_share is None else int(needed * result_share(table))


def check_fit_memory(table: Any, recipe: Any, budget: int, needed: int | None = None) -> int:
    """:func:`fit_memory` (``needed``, if it is known); fails with
    ``payload_too_large`` above ``budget``. The message starts with the recipe's
    ``size_reason``, if it has one."""
    needed = fit_memory(table, recipe) if needed is None else needed
    if needed > budget:
        rows = sum(len(t) for t in (table, *getattr(recipe, "tables", ())))
        # The names of the add-on's own recipes mean nothing to the user.
        own = _class_name(recipe).startswith(_OWN_RECIPES)
        work = "This step" if own else f"Fitting {_recipe_names(recipe)}"
        message = TOO_LARGE_MESSAGE.format(
            work=work, rows=rows, needed=needed / 1e9, free=budget / 1e9
        )
        reason = getattr(recipe, "size_reason", "")
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, f"{reason} {message}".strip())
    return needed


def _fit(recipe: Any, table: Any, ctx: JobContext | None, done: tuple[int, int]) -> Any:
    """``recipe`` fitted on all rows of ``table``, with Orange's own code.
    A recipe with a ``progress_text`` reports each column and can be cancelled
    between them, and one with ``parallel_parts`` works on as many at a time as the
    machine has cores and memory for, in processes that end with a cancelled job;
    ``done`` is (this step, number of steps)."""
    prepare_bytes = getattr(recipe, "prepare_bytes", None)
    if prepare_bytes is not None:  # it computes a lot to find out how much it needs
        needed = prepare_bytes(table)
        check_fit_memory(table, recipe, make_room(ctx, needed), needed)
    needed = fit_memory(table, recipe)
    budget = make_room(ctx, needed)
    check_fit_memory(table, recipe, budget, needed)
    options: dict[str, Any] = {}
    if hasattr(recipe, "parallel_parts"):
        parts, part_bytes = recipe.parallel_parts(table)
        parallel, n_jobs = parallel_plan(parts, worker_threads(), part_bytes, budget)
        options["at_once"] = parallel
        if ctx is not None and RecipeParts.available():
            options["workers"] = functools.partial(RecipeParts, ctx, n_jobs)
    progress_text = getattr(recipe, "progress_text", None)
    if ctx is None or progress_text is None:
        return recipe(table, **options)
    step, steps = done

    def progress(column: int, columns: int) -> None:
        ctx.check_cancelled()
        message = progress_text.format(column=column + 1, columns=columns)
        ctx.progress((step + column / columns) / steps, message)

    return recipe(table, progress=progress, **options)


def _transform_memory(table: Any, domain: Any) -> int:
    """The memory of ``table`` transformed to ``domain``, about, and at most:
    columns in the same places share their arrays."""
    columns, before = (len(d.variables) + len(d.metas) for d in (domain, table.domain))
    needed = array_bytes(table) * columns // max(1, before)
    numbers = sum(var.is_primitive() for var in domain.metas)
    if numbers < len(domain.metas):  # next to text they become Python's, of 24 bytes each
        needed += 24 * numbers * len(table)
    return needed


def replay(
    table: Any,
    steps: list[tuple[str, Any]],
    ctx: JobContext | None = None,
    after_step: Callable[[int, Any], None] | None = None,
) -> Any:
    """``table`` after the steps, checked as the module describes.
    ``after_step(i, table)`` gets the table after each step but the last."""
    for i, (kind, value) in enumerate(steps):
        if ctx is not None:
            ctx.check_cancelled()
            ctx.progress(i / len(steps), f"Step {i + 1} of {len(steps)}: {describe(kind, value)}")
        if kind == "preprocess":
            try:
                table = _fit(value, table, ctx, (i, len(steps)))
            except RecipeError as exc:
                raise _refuse(str(exc)) from exc
        elif kind == "filter":
            make_room(ctx, array_bytes(table))  # at most: all rows
            table = value(table)
        elif value != table.domain:
            check_transform(value, table.domain)
            check_categorical(value, table)
            make_room(ctx, _transform_memory(table, value))
            table = table.transform(value)
        if after_step is not None and i < len(steps) - 1:
            after_step(i, table)
    return table


# --------------------------------------------------------------------------
# One replay at a time, from the longest replayed beginning
# --------------------------------------------------------------------------

#: Held by the ``derive`` job that is replaying (see the module's documentation).
_REPLAYING = threading.Lock()
#: Guards :data:`_DERIVED` and :data:`_WAITING`.
_STATE = threading.Lock()
#: Tables this worker derived: (parent table ID, key of the steps) -> TableInfo.
_DERIVED: dict[tuple[str, str], Any] = {}
#: ``derive`` jobs in this worker: job ID -> (parent table ID, keys of their
#: first 1, 2, ... n steps).
_WAITING: dict[str, tuple[str, list[str]]] = {}
#: Tables kept after a step for waiting jobs (``steps-<k>`` outputs), which no
#: widget uses: table ID -> (parent table ID, key of the steps).
_KEPT: dict[str, tuple[str, str]] = {}


@contextmanager
def _turn(ctx: JobContext, parent_id: str, keys: list[str]) -> Iterator[None]:
    """Wait (cancellably) for the other ``derive`` jobs, then replay."""
    with _STATE:
        _WAITING[ctx.job_id] = (parent_id, keys)
    _start(ctx, parent_id, keys)  # keeps the table until this job's turn
    try:
        if not _REPLAYING.acquire(blocking=False):
            ctx.progress(0.0, "Waiting for another table to be derived")
            with ctx.waiting():  # the replaying job's runtime counts it
                while not _REPLAYING.acquire(timeout=0.5):
                    ctx.check_cancelled()
        try:
            yield
        finally:
            _REPLAYING.release()
    finally:
        with _STATE:
            _WAITING.pop(ctx.job_id, None)


def _derived(ctx: JobContext, parent_id: str, key: str) -> Any:
    """The TableInfo of a table derived from ``parent_id`` with the steps of
    ``key`` that the worker still has, else ``None``."""
    with _STATE:
        info = _DERIVED.get((parent_id, key))
    return info if info is not None and info.id in ctx.store.tables else None


def _forget_deleted(ctx: JobContext) -> None:
    """Forget the derived tables that were deleted or dropped."""
    with _STATE:
        for where, info in list(_DERIVED.items()):
            if info.id not in ctx.store.tables:
                del _DERIVED[where]
                _KEPT.pop(info.id, None)


def _release_unwanted(ctx: JobContext) -> None:
    """Drop the tables kept after a step that no other waiting or running
    ``derive`` job starts with."""
    with _STATE:
        for table_id, (parent_id, key) in list(_KEPT.items()):
            wanted = any(
                job_id != ctx.job_id and parent == parent_id and key in keys
                for job_id, (parent, keys) in _WAITING.items()
            )
            if not wanted:
                del _KEPT[table_id]
                _DERIVED.pop((parent_id, key), None)
                ctx.release_table(table_id)


def claim_kept(table_id: str) -> bool:
    """Keep a derived table that a request now gets as its result (a table
    kept after a step is otherwise dropped once no job wants it). False if
    the worker no longer has it. Runs in the worker (``run_on_worker``)."""
    with _STATE:
        _KEPT.pop(table_id, None)
    return worker_store().claim(table_id)


def _start(ctx: JobContext, parent_id: str, keys: list[str]) -> tuple[Any, int]:
    """The longest beginning of the steps already replayed on the table (its
    TableInfo, or ``None``) and how many steps it has; the job holds it."""
    for k in range(len(keys), 0, -1):
        info = _derived(ctx, parent_id, keys[k - 1]) if keys[k - 1] else None
        if info is not None and not ctx.store.hold(ctx.job_id, [info.id]):
            return info, k
    return None, 0


def _keep_wanted(
    ctx: JobContext, parent_id: str, keys: list[str], steps: list[tuple[str, Any]], done: int
) -> Callable:
    """``after_step`` for :func:`replay` from the step ``done`` on: keep the
    table after a step when a waiting job starts with the same steps and goes
    on with other ones (a job that shares the next step too starts from a
    later table)."""

    def after_step(i: int, table: Any) -> None:
        key, next_key = keys[done + i], keys[done + i + 1]
        with _STATE:
            waiting = [
                job_id
                for job_id, (parent, their_keys) in _WAITING.items()
                if job_id != ctx.job_id
                and parent == parent_id
                and key in their_keys
                and next_key not in their_keys
            ]
        if waiting and key and _derived(ctx, parent_id, key) is None:
            replayed = steps[: done + i + 1]
            info = _remember(ctx, key, f"steps-{len(replayed)}", table, replayed)
            with _STATE:
                _KEPT[info.id] = (parent_id, key)
                for job_id in _WAITING.keys() & set(waiting):  # not one that ended
                    ctx.store.hold(job_id, [info.id])

    return after_step


def _remember(
    ctx: JobContext, key: str, name: str, table: Any, steps: list[tuple[str, Any]]
) -> Any:
    """Keep ``table`` as output ``name``, derived from the job's input with
    ``steps``, whose key is ``key``, with what the last one says about it."""
    parent_id, others = str(ctx.inputs["data"]), ctx.inputs.get("tables") or []
    info = ctx.add_table(name, table, table_name=ctx.params.get("name"), parent_id=parent_id)
    info.steps_key = key
    info.steps = [describe(kind, value) for kind, value in steps]
    info.messages = list(getattr(steps[-1][1], "messages", ()))
    same_again = repeatable(steps, ctx.table("data").domain)
    with ctx.store.lock:
        ctx.store.derived_from[info.id] = (parent_id, *others)
        if not same_again or ctx.store.unrepeatable.intersection(others):
            ctx.store.unrepeatable.add(info.id)
    with _STATE:
        _DERIVED[(parent_id, key)] = info
    return info


def _with_inputs(ctx: JobContext, steps: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """The steps with this worker's tables in the recipes that use other ones,
    which the request names by their keys (``params["tables"]``), and with its objects
    in those that name one by its ID."""
    keys = ctx.params.get("tables") or []
    tables = dict(zip(keys, ctx.table("tables"), strict=True)) if keys else {}

    def table_for(other: OtherTable) -> Any:
        if other.table not in tables:
            message = f"The request doesn't say which table '{other.table}' is."
            raise OperationError(ErrorCode.BAD_REQUEST, message)
        return tables[other.table]

    def with_inputs(step: Any) -> Any:
        if isinstance(step, TablesRecipe):
            step = step.with_tables(table_for)
        return step.with_objects(ctx.store.objects) if hasattr(step, "with_objects") else step

    return [(kind, with_inputs(step)) for kind, step in steps]


@operation(JobKind.DERIVE, public=False)
def derive_operation(ctx: JobContext) -> dict[str, Any]:
    """Replay ``parts["steps"]`` on ``inputs["data"]``, with ``inputs["tables"]``
    for the recipes that use other tables. Params: ``name``, ``steps_key``,
    ``prefix_keys``, ``tables`` (the keys of the other tables). Result: table
    ``table`` (and tables after some steps that waiting jobs start with) and
    values ``rows`` and ``replayed_steps``."""
    steps = _with_inputs(ctx, _validate(ctx.parts.get("steps")))
    parent_id = str(ctx.inputs["data"])
    prefix_keys = list(ctx.params.get("prefix_keys") or [])[: len(steps) - 1]
    keys = prefix_keys + [""] * (len(steps) - 1 - len(prefix_keys))
    keys.append(ctx.params.get("steps_key") or "")
    with _turn(ctx, parent_id, keys):
        _forget_deleted(ctx)
        start, done = _start(ctx, parent_id, keys)
        if done == len(steps):  # another job replayed the same steps meanwhile
            claim_kept(start.id)
            ctx.tables["table"] = start
            _release_unwanted(ctx)
            return {"rows": start.n_rows, "replayed_steps": 0}
        table = ctx.table("data") if start is None else ctx.store.tables[start.id]
        after_step = _keep_wanted(ctx, parent_id, keys, steps, done)
        table = replay(table, steps[done:], ctx, after_step)
        _remember(ctx, keys[-1], "table", table, steps)
        _release_unwanted(ctx)
    ctx.progress(1.0, "Done")
    return {"rows": len(table), "replayed_steps": len(steps) - done}


# --------------------------------------------------------------------------
# Route
# --------------------------------------------------------------------------

router = APIRouter()


@router.post("/tables/{table_id}/derive", status_code=202, response_model=JobInfo)
async def derive_table(table_id: str, request: Request) -> JobInfo:
    """Start a ``derive`` job, or answer with a finished one when the same
    steps were already replayed on this table."""
    manager = get_jobs(request)
    parent = manager.table_info(table_id)
    spec, parts = await read_multipart(request, DeriveRequest, ("steps",))
    cached = manager.find_derived(table_id, spec.steps_key)
    if cached is not None and await run_in_threadpool(manager.run_on_worker, claim_kept, cached.id):
        return manager.finished_job(JobKind.DERIVE.value, {"table": cached})
    params = {
        "name": spec.name or parent.name,
        "steps_key": spec.steps_key,
        "prefix_keys": spec.prefix_keys,
        "tables": list(spec.tables),
    }
    inputs = {"data": table_id, "tables": list(spec.tables.values())}
    return await run_in_threadpool(manager.submit, JobKind.DERIVE.value, inputs, params, parts)
