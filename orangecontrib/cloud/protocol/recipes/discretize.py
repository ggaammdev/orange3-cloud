"""Cloud Discretize's recipe: Orange's Discretize widget on all rows.

Orange has no recipe for the settings of its Discretize widget (a method for
each column). :class:`DiscretizeColumns` does what the widget does with them,
with Orange's own discretizers (``Orange.preprocess.discretize``). The
functions with which the widget does this are repeated here, with their
numbers and messages (adapted from Orange 3.41, GPL-3.0-or-later:
``Orange/widgets/data/owdiscretize.py``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from enum import IntEnum
from typing import Any

import Orange.preprocess.discretize as disc
from Orange.data import ContinuousVariable, Domain, Table, TimeVariable, Variable
from Orange.preprocess.preprocess import Preprocess

__all__ = [
    "DiscretizeColumns",
    "Hint",
    "Key",
    "Method",
    "discretize_variable",
    "is_discretizable",
    "known_outcome",
    "variable_key",
]


class Method(IntEnum):
    """The methods of Orange's Discretize widget, with its numbers (``Methods``)."""

    DEFAULT = 0  #: the general preset (only for a column)
    KEEP = 1
    MDL = 2
    EQUAL_FREQ = 3
    EQUAL_WIDTH = 4
    REMOVE = 5
    CUSTOM = 6
    BINNING = 7
    FIXED_WIDTH = 8
    FIXED_WIDTH_TIME = 9


#: A method and its arguments as Orange's widget keeps them (``VarHint``):
#: e.g. ``(3, (4,))`` for equal frequency with 4 intervals, ``(6, ("1, 2",))``
#: for custom cut points, ``(9, ("2", 3))`` for a time interval of 2 weeks.
Hint = tuple[int, tuple]
#: A column as Orange's widget keys its settings: its name and whether it is
#: a time column.
Key = tuple[str, bool]
#: What a column becomes: a discretized column, the column itself (kept), or
#: ``None`` (removed).
Outcome = Variable | None

# Orange's Discretize widget's messages for columns it can't discretize.
INVALID_WIDTH = "invalid width"
TOO_MANY_INTERVALS = "too many intervals"
NO_DISCRETE_CLASS = "no discrete class"
INVALID_CUTS = "invalid cuts"
KEEP_TIME = ": <keep, time var>"
KEEP_NOT_TIME = ": <keep, not time>"

_CUT_SEPARATOR = re.compile(r"\s*,\s*")


def variable_key(var: Variable) -> Key:
    """The key of ``var`` in the widget's settings, as Orange's ``variable_key``."""
    return var.name, isinstance(var, TimeVariable)


def is_discretizable(var: Variable) -> bool:
    """Whether Orange's Discretize widget lists ``var`` (numeric and time columns)."""
    return isinstance(var, ContinuousVariable)


def _width(text: str) -> float | None:
    """A fixed width typed by the user, or ``None`` if it isn't a positive number."""
    try:
        width = float(text)
    except ValueError:
        return None
    return width if width > 0 else None


def _time_width(text: str) -> int | None:
    try:
        width = int(text)
    except ValueError:
        return None
    return width if width > 0 else None


def _cuts(text: str) -> list[float] | None:
    """Custom cut points typed by the user, or ``None`` unless they increase."""
    try:
        cuts = [float(x) for x in _CUT_SEPARATOR.split(text.strip())]
    except ValueError:
        return None
    if not cuts or any(x >= y for x, y in zip(cuts, cuts[1:], strict=False)):
        return None
    return cuts


# The discretization of each method, as Orange's widget calls it: a
# discretized variable, ``var`` itself, ``None``, or a message. They are only
# called when :func:`known_outcome` can't tell the outcome without the data.


def _fixed_width(data: Table, var: Variable, text: str) -> Outcome | str:
    digits = len(text) - text.index(".") - 1 if "." in text else 0
    try:
        return disc.FixedWidth(_width(text), digits)(data, var)
    except disc.TooManyIntervals:
        return TOO_MANY_INTERVALS


def _fixed_time_width(data: Table, var: Variable, text: str, unit: int) -> Outcome | str:
    width = _time_width(text)
    if unit == 3:  # weeks: days in Orange's discretizer
        width *= 7
    unit -= unit >= 3
    try:
        return disc.FixedTimeWidth(width, unit)(data, var)
    except disc.TooManyIntervals:
        return TOO_MANY_INTERVALS


def _custom(data: Table, var: Variable, text: str) -> Outcome:
    return disc.Discretizer.create_discretized_var(var, _cuts(text))


_DISCRETIZE: dict[int, Callable[..., Outcome | str]] = {
    Method.MDL: lambda data, var: disc.EntropyMDL()(data, var),
    Method.EQUAL_FREQ: lambda data, var, k: disc.EqualFreq(k)(data, var),
    Method.EQUAL_WIDTH: lambda data, var, k: disc.EqualWidth(k)(data, var),
    Method.BINNING: lambda data, var, n: disc.Binning(n)(data, var),
    Method.FIXED_WIDTH: _fixed_width,
    Method.FIXED_WIDTH_TIME: _fixed_time_width,
    Method.CUSTOM: _custom,
}


def _known_error(method: int, args: tuple, domain: Domain) -> str | None:
    """Orange's message for settings that can't work on any data."""
    if method == Method.MDL and not domain.has_discrete_class:
        return NO_DISCRETE_CLASS
    if method == Method.FIXED_WIDTH and _width(args[0]) is None:
        return INVALID_WIDTH
    if method == Method.FIXED_WIDTH_TIME and _time_width(args[0]) is None:
        return INVALID_WIDTH
    if method == Method.CUSTOM and _cuts(args[0]) is None:
        return INVALID_CUTS
    return None


def known_outcome(var: Variable, hint: Hint, domain: Domain) -> tuple[Outcome, str] | None:
    """What ``var`` becomes with ``hint`` when that doesn't depend on the
    data (kept, removed, or settings that can't work), and Orange's note for
    the list of columns; ``None`` when only the data can tell."""
    method, args = hint
    is_time = isinstance(var, TimeVariable)
    if is_time and method in (Method.FIXED_WIDTH, Method.CUSTOM):
        return var, KEEP_TIME
    if not is_time and method == Method.FIXED_WIDTH_TIME:
        return var, KEEP_NOT_TIME
    if method == Method.KEEP:
        return var, ""
    if method == Method.REMOVE:
        return None, ""
    error = _known_error(method, args, domain)
    if error is not None:
        return None, f" <{error}>"
    if method not in _DISCRETIZE:
        raise ValueError(f"Unknown discretization method {method!r}.")
    return None


def discretize_variable(data: Table, var: Variable, hint: Hint) -> tuple[Outcome, str]:
    """``var`` discretized on all rows of ``data`` as Orange's Discretize
    widget does it (its ``_discretize_var``), and its note: the cut points
    (as newer Orange shows them), or why the column was kept or removed."""
    known = known_outcome(var, hint, data.domain)
    if known is not None:
        return known
    method, args = hint
    dvar = _DISCRETIZE[method](data, var, *args)
    if isinstance(dvar, str):
        return None, f" <{dvar}>"
    thresholds = dvar.compute_value.points
    if len(thresholds) == 0:
        return None, " <removed>"
    return dvar, "(" + ", ".join(map(var.repr_val, thresholds)) + ")"


class DiscretizeColumns(Preprocess):
    """Orange's Discretize widget's settings as a recipe: every numeric or
    time column (features, target and metas) discretized on all rows with
    its own method, or with the general preset."""

    #: For the machine's progress messages, one for each column.
    progress_text = "Discretizing column {column} of {columns}"

    def __init__(self, default: Hint = (Method.KEEP, ()), hints: Mapping[Key, Hint] | None = None):
        self.default: Hint = (int(default[0]), tuple(default[1]))
        #: The columns' own methods, in sorted order, so equal settings pickle the same.
        self.hints: dict[Key, Hint] = dict(
            sorted(
                (tuple(key), (int(method), tuple(args)))
                for key, (method, args) in (hints or {}).items()
            )
        )

    def hint(self, var: Variable) -> Hint:
        """The method for ``var``: its own, or the general preset."""
        return self.hints.get(variable_key(var), self.default)

    def changes(self, domain: Domain) -> bool:
        """Whether the recipe changes any column of ``domain`` (False when
        every numeric column is kept)."""
        for var in domain.variables + domain.metas:
            if is_discretizable(var):
                known = known_outcome(var, self.hint(var), domain)
                if known is None or known[0] is not var:
                    return True
        return False

    def __call__(self, data: Table, progress: Callable[[int, int], Any] | None = None) -> Table:
        """``data`` with its columns discretized; ``progress(i, n)`` is called
        before each of the ``n`` numeric columns (e.g. to cancel)."""
        domain = data.domain
        columns = [var for var in domain.variables + domain.metas if is_discretizable(var)]
        outcomes: dict[Key, Outcome] = {}
        for i, var in enumerate(columns):
            if progress is not None:
                progress(i, len(columns))
            outcomes[variable_key(var)] = discretize_variable(data, var, self.hint(var))[0]

        def part(variables: tuple[Variable, ...]) -> list[Variable]:
            kept = (outcomes.get(variable_key(var), var) for var in variables)
            return [var for var in kept if var is not None]

        new = Domain(part(domain.attributes), part(domain.class_vars), part(domain.metas))
        return data.transform(new)
