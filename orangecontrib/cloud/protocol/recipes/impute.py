"""Cloud Impute's recipe: Orange's Impute widget on all rows.

:class:`ImputeColumns` has the settings of the widget, a default method and the
methods of single columns, and does with them what the widget does (adapted from
Orange 3.41, GPL-3.0-or-later: ``Orange/widgets/data/owimpute.py``, whose module
needs Qt), with Orange's own methods (``Orange.preprocess.impute``). So the new
columns have formulas, as Orange's: a model trained on them fills in the missing
values of other data with what was learned here.

Three things are different, with the same results:

* **Random values** come from Orange's distribution of the column, but which one a
  row gets depends only on a seed, the column and the row's ID (:class:`RandomValues`).
  Orange draws them from NumPy's one sequence for the whole process, so its next
  values depend on what else runs, and can't be drawn again.
* **Models** don't keep the data that they were trained on. Orange's do, which would
  be a copy of the table for each column.
* **Models are fitted side by side**, as in Orange's widget, but no more at a time
  than fit in the machine's memory, and each one predicts its column's missing values
  at once. The machine fits them in processes of their own, which it can stop when
  the step is cancelled (:class:`Workers`).
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from enum import IntEnum
from typing import Any, NamedTuple, Protocol

import numpy as np
from Orange.base import Learner
from Orange.classification import SimpleTreeLearner
from Orange.classification.simple_tree import ContinuousNode, PredictorNode, SimpleTreeModel
from Orange.data import Domain, Table, Variable
from Orange.data.util import get_unique_names
from Orange.preprocess import impute
from Orange.preprocess.preprocess import Preprocess
from Orange.preprocess.transformation import Transformation

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.recipes.learned import LearnedFormula

__all__ = [
    "ImputeColumns",
    "Key",
    "Method",
    "RandomValues",
    "SPARSE_MESSAGE",
    "State",
    "Workers",
    "default_learner",
    "make_method",
    "row_numbers",
    "variable_key",
]


class Method(IntEnum):
    """The methods of Orange's Impute widget, with its numbers."""

    AS_DEFAULT = 0  #: the default method (only for a column)
    LEAVE = 1
    AVERAGE = 2
    AS_VALUE = 3
    MODEL = 4
    RANDOM = 5
    DROP = 6
    FIXED = 7


#: A method and its fixed values, as Orange's widget keeps those of a column:
#: ``(2, ())`` for the average, ``(7, (1.5,))`` for a column's fixed value, a
#: number or the number of a category. The default method has two fixed values,
#: ``(7, (0.0, 0))``: for numeric columns, and for times.
State = tuple[int, tuple]
#: A column as Orange's widget keys its settings: the class of its type and its name.
Key = tuple[str, str]

_SIMPLE_METHODS: dict[int, type[impute.BaseImputeMethod]] = {
    Method.LEAVE: impute.DoNotImpute,
    Method.AVERAGE: impute.Average,
    Method.AS_VALUE: impute.AsValue,
    Method.RANDOM: impute.Random,
    Method.DROP: impute.DropInstances,
    Method.FIXED: impute.Default,
}
#: The methods that are to fill in every missing value.
_FILLING = frozenset({Method.AVERAGE, Method.AS_VALUE, Method.MODEL, Method.RANDOM})

# Orange's widget's messages, and one of ours.
FAILED = "Imputation failed for '{name}': {reason}"
SPARSE_MESSAGE = "Model based imputer does not work for sparse data"
NOT_FILLED = (
    "Some values of {names} are still missing: the column has no known values, or the "
    "model has no prediction for them."
)

#: Memory for a model, besides two copies of the columns that it learns from, in
#: bytes per row (measured for Orange's simple tree on Linux, rounded up).
FIT_BYTES = 400
#: Seconds between two looks at whether the step was cancelled.
POLL_SECONDS = 0.5


def variable_key(var: Variable) -> Key:
    """The key of ``var`` in the widget's settings, as Orange's ``var_key``."""
    return f"{type(var).__module__}.{type(var).__name__}", var.name


def default_learner() -> Learner:
    """The learner of the model-based method if the user gives none, as Orange's."""
    return SimpleTreeLearner(min_instances=10, max_depth=10)


def make_method(state: State, learner: Learner | None = None) -> impute.BaseImputeMethod:
    """Orange's method for ``state``."""
    method, values = state
    if method == Method.MODEL:
        return impute.Model(learner or default_learner())
    if method == Method.FIXED and len(values) == 2:
        return impute.FixedValueByType(default_continuous=values[0], default_time=values[1])
    return _SIMPLE_METHODS[method](*values)


def _clear_unused(node: Any) -> None:
    """Set what the nodes of Orange's simple tree don't use to 0. Its C code leaves there
    what was in the memory, so equal trees would have different pickles, and keys."""
    contents = node.contents
    if contents.type != ContinuousNode:
        contents.split = 0
    if contents.type == PredictorNode:
        contents.split_attr = 0
    for i in range(contents.children_size):
        _clear_unused(contents.children[i])


# --------------------------------------------------------------------------
# Random values


def row_numbers(seed: int, ids: np.ndarray) -> np.ndarray:
    """A random number from 0 to 1 for each row, by its ID: the ones at the places
    ``ids`` in the sequence of the SplitMix64 generator that starts with ``seed``."""
    x = np.asarray(ids).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)) * 2.0**-53


class RandomValues(Transformation):
    """Fills in values drawn from the distribution of ``variable`` that ``fitted``,
    the formula of Orange's method, has found. A row gets the same value in every
    table that it is in."""

    def __init__(self, variable: Variable, fitted: impute.ReplaceUnknownsRandom, seed: int):
        super().__init__(variable)
        shares = np.cumsum(fitted.sample_prob)
        #: The share of the values up to each different one, and these values, or
        #: ``None`` for the categories 0, 1, ... (NumPy finds 0 or -0: always 0 here).
        self.shares = shares / shares[-1]
        self.values = None if variable.is_discrete else np.array(fitted.distribution)[0] + 0.0
        self.seed = seed

    def __call__(self, data: Table) -> np.ndarray:
        """The column's values for ``data``."""
        column = data.transform(self._target_domain).get_column(self.variable, copy=True)
        rows = np.flatnonzero(np.isnan(column))
        # What NumPy's ``choice`` does with its random numbers.
        drawn = self.shares.searchsorted(row_numbers(self.seed, data.ids[rows]), side="right")
        column[rows] = drawn if self.values is None else self.values[drawn]
        return column


# --------------------------------------------------------------------------
# The recipe


class _Imputed(NamedTuple):
    """What becomes of a column."""

    columns: list[Variable]  #: none if its method can't be used for it
    #: Its values where they were missing, if they were already computed.
    values: np.ndarray | None = None


class Workers(Protocol):
    """Where the models are fitted. It is made with a function of a column's index
    whose results can be pickled."""

    def run(self, i: int) -> bytes | str:
        """The function's result for the column ``i``. Called from several threads."""

    def close(self) -> None:
        """Stop what still runs, if that is possible."""


class _Threads:
    """Fits the models in the threads that call :meth:`run`, where nothing can stop
    them: for the machine's tests on a computer that can't fork processes."""

    def __init__(self, work: Callable[[int], bytes | str]):
        self.run = work

    def close(self) -> None:
        """What still runs goes on to its end."""


def _in_parallel(
    work: Callable[[int], Any],
    n: int,
    progress: Callable[[int, int], Any],
    at_once: int,
    stop: Callable[[], None],
) -> list[Any]:
    """``work(i)`` for the ``n`` columns, ``at_once`` at a time, until one fails or
    ``progress(done, n)`` raises an exception. Then no other starts, and ``stop()``
    has to end those that run."""
    pool = ThreadPoolExecutor(max(1, at_once))
    try:
        futures = [pool.submit(work, i) for i in range(n)]
        running = set(futures)
        while running:
            progress(n - len(running), n)
            done, running = wait(running, POLL_SECONDS, FIRST_COMPLETED)
            for future in done:
                future.result()  # raises what went wrong, without waiting for the rest
        return [future.result() for future in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        stop()
        pool.shutdown()


class ImputeColumns(Preprocess):
    """Orange's Impute widget's settings as a recipe. The features and targets of the
    table without a method in ``states`` have the ``default`` one. ``learner`` is the
    user's one for the model-based method, ``seed`` for the random values."""

    #: For the machine's progress messages.
    progress_text = "Imputing column {column} of {columns}"

    def __init__(
        self,
        default: State,
        states: Mapping[Key, State] | None = None,
        learner: Learner | None = None,
        seed: int = 0,
    ):
        self.default: State = (int(default[0]), tuple(default[1]))
        #: In sorted order, so equal settings pickle the same.
        self.states: dict[Key, State] = dict(
            sorted(
                (tuple(key), (int(method), tuple(values)))
                for key, (method, values) in (states or {}).items()
            )
        )
        self.learner = learner
        self.seed = seed
        self.messages: tuple[str, ...] = ()

    # ------------------------------------------------------------------
    # What it does, without the data

    @property
    def repeatable(self) -> bool:
        """Whether it gives the same values again. Many of Orange's learners are
        random, so that isn't known for the user's one."""
        return self.learner is None

    def state(self, var: Variable) -> State:
        """The method for ``var``: its own, or the default one."""
        return self.states.get(variable_key(var), self.default)

    def _having(self, domain: Domain, *methods: Method) -> list[Variable]:
        """The features and targets with one of the ``methods``."""
        return [var for var in domain.variables if self.state(var)[0] in methods]

    def uses(self, method: Method, domain: Domain) -> bool:
        """Whether any column of ``domain`` has the ``method``."""
        return bool(self._having(domain, method))

    def _no_value(self, var: Variable) -> bool:
        """Whether the method is the default's fixed values, and ``var`` is categorical:
        there is none for it. (Orange makes a new column that never equals itself.)"""
        method, values = self.state(var)
        return method == Method.FIXED and len(values) == 2 and var.is_discrete

    def changes(self, domain: Domain) -> bool:
        """Whether the methods change any column or remove rows."""
        return any(
            self.state(var)[0] != Method.LEAVE and not self._no_value(var)
            for var in domain.variables
        )

    def unsupported(self, domain: Domain) -> list[str]:
        """The columns whose method can't be used for their type: a model-based one
        with a learner for other targets. The result doesn't have them, as in Orange."""
        method = make_method((Method.MODEL, ()), self.learner)
        columns = self._having(domain, Method.MODEL)
        return [var.name for var in columns if not method.supports_variable(var)]

    # ------------------------------------------------------------------
    # Memory

    def result_bytes(self, data: Table) -> int:
        """The memory of the result, with the rows that stay, the new columns of "As a
        distinct value", the models' predictions and the distributions for random
        values, or that of fitting a model if it is more."""
        n_rows, domain = len(data), data.domain
        needed = array_bytes(data) * (2 if self.uses(Method.DROP, domain) else 1)
        needed += 8 * n_rows * len(self._having(domain, Method.AS_VALUE, Method.MODEL))
        needed += 16 * n_rows * len(self._having(domain, Method.RANDOM))
        return max(needed, self._fit_bytes(data))

    def _fit_bytes(self, data: Table) -> int:
        """The memory of fitting one model; 0 if there is none to fit."""
        if not self.uses(Method.MODEL, data.domain):
            return 0
        return len(data) * (16 * len(data.domain.variables) + FIT_BYTES)

    def parallel_parts(self, data: Table) -> tuple[int, int]:
        """How many models there are to fit, and the memory of each."""
        return max(1, len(self._having(data.domain, Method.MODEL))), self._fit_bytes(data)

    # ------------------------------------------------------------------

    def __call__(
        self,
        data: Table,
        progress: Callable[[int, int], Any] | None = None,
        at_once: int = 1,
        workers: Callable[[Callable[[int], Any]], Workers] = _Threads,
    ) -> Table:
        """``data`` with its missing values imputed; ``progress(i, n)`` is called
        while the ``n`` columns are fitted, ``at_once`` of them at a time, and the
        models by ``workers``."""
        self.messages = ()
        if not len(data):  # as in Orange
            return data[:]
        columns, kept = data.domain.variables, self._rows_kept(data)
        # Models go with references to these columns, because some, such as principal
        # components, equal only themselves.
        refs = {"data": columns + data.domain.metas}
        with_model = self._having(data.domain, Method.MODEL)

        def pickled(i: int) -> bytes | str:
            try:
                return dumps(self._imputed(data, kept, i), refs)
            except RecipeError as exc:
                return str(exc)

        def work(i: int) -> _Imputed:
            if columns[i] not in with_model:
                return self._imputed(data, kept, i)
            answer = models.run(i)
            if isinstance(answer, str):
                raise RecipeError(answer)
            return loads(answer, refs)

        models = workers(pickled) if with_model else _Threads(pickled)
        imputed: list[_Imputed] = _in_parallel(
            work, len(columns), progress or (lambda done, n: None), at_once, models.close
        )
        result = self._result(kept, imputed)
        self.messages = tuple(self._messages(data, result, imputed))
        return result

    def _rows_kept(self, data: Table) -> Table:
        """``data`` without the rows that "Remove instances" removes. The methods of
        the other columns learn from all rows, as in Orange."""
        removed = np.zeros(len(data), dtype=bool)
        for var in self._having(data.domain, Method.DROP):
            removed |= impute.DropInstances()(data, var)
        return data[~removed] if removed.any() else data

    def _imputed(self, data: Table, kept: Table, i: int) -> _Imputed:
        """What becomes of the column ``i`` of ``data``."""
        var = data.domain.variables[i]
        state = self.state(var)
        if state[0] in (Method.LEAVE, Method.DROP) or self._no_value(var):
            return _Imputed([var])
        with_model = state[0] == Method.MODEL
        method = make_method(state, copy.deepcopy(self.learner) if with_model else None)
        if not method.supports_variable(var) or (with_model and data.is_sparse()):
            return _Imputed([])
        try:
            new = method(data, var)
            if with_model:
                return self._from_model(kept, var, new.compute_value)
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - any learner may fail; the widget shows it, as Orange's
            raise RecipeError(FAILED.format(name=var.name, reason=exc)) from exc
        if state[0] == Method.RANDOM:
            seed = np.random.SeedSequence([self.seed, i]).generate_state(1, np.uint64)[0]
            formula = RandomValues(var, new.compute_value, int(seed))
            return _Imputed([var.copy(compute_value=LearnedFormula(var, formula))])
        return _Imputed(list(new) if isinstance(new, tuple) else [new])

    def _from_model(
        self, kept: Table, var: Variable, formula: impute.ReplaceUnknownsModel
    ) -> _Imputed:
        model = formula.model
        model.original_data = None
        if var.is_continuous:  # all its different values, which only a class needs
            model.used_vals = None
        if isinstance(model, SimpleTreeModel):
            _clear_unused(model.node)
        key = None if self.repeatable else uuid.uuid4().hex
        new = var.copy(compute_value=LearnedFormula(var, formula, key))
        # The model predicts from the features alone. Rows taken with their metas
        # count one more use of each text, and a process of its own that writes this
        # into the memory it shares with the worker gets its own copy of the text.
        domain = kept.domain
        features = kept.transform(Domain(domain.attributes, domain.class_vars))
        return _Imputed([new], formula(features[np.isnan(kept.get_column(var))]))

    def _result(self, kept: Table, imputed: Iterable[_Imputed]) -> Table:
        """The rows with their new columns, computed by their formulas or already."""
        domain, n_attributes = kept.domain, len(kept.domain.attributes)
        names = {var.name for var in domain.variables + domain.metas}
        parts: tuple[list, list] = [], []  # features and targets: (new, computed from)
        for i, (var, new) in enumerate(zip(domain.variables, imputed, strict=True)):
            for column in new.columns:
                if column.name != var.name and column.name in names:  # Orange stops here
                    column = column.copy(name=get_unique_names(list(names), column.name))
                names.add(column.name)
                source = column if new.values is None else var
                parts[i >= n_attributes].append((column, source, new.values))

        def domain_of(which: int) -> Domain:
            attributes, class_vars = ([column[which] for column in part] for part in parts)
            return Domain(attributes, class_vars, domain.metas)

        result = kept.transform(domain_of(1))
        computed = [column for part in parts for column in part if column[2] is not None]
        if computed:
            with result.unlocked_reference():
                if np.may_share_memory(result.X, kept.X):
                    result.X = result.X.copy(order="K")
                if np.may_share_memory(result.Y, kept.Y):
                    result.Y = result.Y.copy(order="K")
            with result.unlocked(result.X, result.Y):
                for _, source, values in computed:
                    column = result.get_column(source)
                    column[np.isnan(column)] = values
        result.domain = domain_of(0)
        return result

    def _messages(self, data: Table, result: Table, imputed: Iterable[_Imputed]) -> Iterable[str]:
        """What only the data could tell."""
        if self.uses(Method.MODEL, data.domain) and data.is_sparse():
            yield SPARSE_MESSAGE
        missing = [
            new.columns[0].name
            for var, new in zip(data.domain.variables, imputed, strict=True)
            if new.columns
            and self.state(var)[0] in _FILLING
            and np.isnan(result.get_column(new.columns[0].name)).any()
        ]
        if missing:
            yield NOT_FILLED.format(names=", ".join(f"'{name}'" for name in missing))
