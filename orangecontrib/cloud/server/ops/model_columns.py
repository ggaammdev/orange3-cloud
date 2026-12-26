"""Which columns a model needs that a table hasn't.

Orange computes a column of a model that the table hasn't with the column's formula, from the
columns that the formula reads. If the table hasn't these either, their values count as
missing. Then the model still predicts, but from nothing: principal components, for example,
take missing values as the averages. So :func:`missing_columns` follows the formulas, also
those that read several columns, to what they read in the end.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np

__all__ = ["few_names", "missing_columns"]

#: Names listed in a message; more are only counted.
COLUMNS_NAMED = 5

#: What a formula holds that says nothing about the columns that it reads.
_WITHOUT_COLUMNS = (
    *(str, bytes, int, float, complex, type(None), type, np.ndarray, np.generic),
    *(types.ModuleType, types.FunctionType, types.BuiltinFunctionType),
)


def _inside(obj: Any) -> Iterable[Any]:
    """What an object of a formula consists of."""
    if isinstance(obj, dict):
        return obj.values()
    if isinstance(obj, (list, tuple, set, frozenset)):
        return obj
    if isinstance(obj, types.MethodType):
        return [obj.__self__]
    if isinstance(obj, functools.partial):
        return obj.func, obj.args, obj.keywords
    return getattr(obj, "__dict__", {}).values()


def _columns_in(formula: Any, without: Any = None) -> list[Any]:
    """The columns that a formula holds, and the features of the domains that it holds, such
    as that of a model or a projection. The object ``without`` is left out."""
    from Orange.data import Domain, Table, Variable

    found: dict[int, Any] = {}
    seen, following = {id(formula), id(without)}, [formula]
    while following:
        obj = following.pop()
        if isinstance(obj, (Variable, Domain)):
            columns = obj.attributes if isinstance(obj, Domain) else [obj]
            found.update((id(column), column) for column in columns)
        elif not isinstance(obj, Table):  # what a model learned from
            for part in _inside(obj):
                if id(part) not in seen and not isinstance(part, _WITHOUT_COLUMNS):
                    seen.add(id(part))
                    following.append(part)
    return list(found.values())


class _Found(NamedTuple):
    """What a table hasn't of a column."""

    everything: bool  #: it hasn't the column, nor anything that this is computed from
    columns: list[Any]  #: those that it hasn't, at the end of all formulas


class _Missing:
    """Follows the formulas of columns for a table with ``domain``."""

    def __init__(self, domain: Any):
        self.domain = domain
        #: For each column; ``None`` until it is found: a formula may hold its own column too.
        self._missing: dict[int, _Found | None] = {}
        #: What the formulas read that several columns share.
        self._shared: dict[int, list[Any]] = {}

    def _read_by(self, var: Any) -> list[Any]:
        """The columns that the formula of ``var`` reads, without those that the same formula
        makes, such as the other principal components."""
        shared = getattr(var.compute_value, "compute_shared", None)
        columns = _columns_in(var.compute_value, without=shared)
        if shared is not None:
            if id(shared) not in self._shared:
                self._shared[id(shared)] = [
                    column
                    for column in _columns_in(shared)
                    if getattr(column.compute_value, "compute_shared", None) is not shared
                ]
            columns += self._shared[id(shared)]
        return columns

    def of(self, var: Any) -> _Found | None:
        """What the table hasn't of ``var`` or of what it is computed from."""
        if id(var) in self._missing:
            return self._missing[id(var)]
        self._missing[id(var)] = None
        if var in self.domain:
            found = _Found(False, [])
        elif var.compute_value is None:
            found = _Found(True, [var])
        else:
            parts = [part for column in self._read_by(var) if (part := self.of(column))]
            # Without parts, the formula doesn't say what it reads.
            everything = bool(parts) and all(part.everything for part in parts)
            columns = {id(column): column for part in parts for column in part.columns}
            found = _Found(everything, list(columns.values()))
        self._missing[id(var)] = found
        return found


def missing_columns(needed: Iterable[Any], domain: Any) -> list[str]:
    """The names of the columns ``needed`` that a table with ``domain`` hasn't, nor anything
    that they are computed from. If it has some of that, the names of what it hasn't."""
    missing = _Missing(domain)
    names: dict[str, None] = {}
    for var in needed:
        found = missing.of(var)
        columns = [var] if found.everything else found.columns
        names.update((column.name, None) for column in columns)
    return list(names)


def few_names(names: list[str]) -> str:
    """E.g. "'a', 'b' and 3 more"."""
    listed = ", ".join(f"'{name}'" for name in names[:COLUMNS_NAMED])
    more = len(names) - COLUMNS_NAMED
    return f"{listed} and {more} more" if more > 0 else listed
