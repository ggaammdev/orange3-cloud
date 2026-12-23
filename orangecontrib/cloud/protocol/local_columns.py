"""The columns of a table from this computer on their way to the machine (Cloud
Upload).

Orange matches two columns by their name, their type and the formula that they
were computed with (``Variable.__eq__``). So for a model trained on the uploaded
table to work on the local one, and the other way round, a column needs its
formula on the machine too, although its values are there already. But any
add-on can make a formula, and not every one can go there: it may not be made
for pickling, be another one after it (without its own ``__eq__``), be huge, or
need Qt or a package that the machine hasn't. Such a column goes without its
formula. It then matches neither the local column nor its models, so the widget
says which columns these are.

A table has notes of its own too (``Table.attributes``): a transposed one keeps the
columns that it had before, so that it can be turned back. They go along, except those
that can't be sent or that the machine can't read.

Positions of columns are those in ``domain.variables + domain.metas``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from orangecontrib.cloud.protocol.pickles import dumps, loads, stable_digest

__all__ = [
    "MAX_FORMULA_BYTES",
    "LocalColumns",
    "different_columns",
    "pickled_notes",
    "without_formulas",
]

log = logging.getLogger(__name__)

#: Formulas and notes with larger pickles stay here, e.g. a model with its training data.
MAX_FORMULA_BYTES = 20 * 1024**2


def _columns(domain: Any) -> list[Any]:
    return [*domain.variables, *domain.metas]


def _with_columns(domain: Any, columns: Sequence[Any]) -> Any:
    """A ``Domain`` like ``domain`` with other ``columns`` in the same places."""
    from Orange.data import Domain

    n, m = len(domain.attributes), len(domain.variables)
    return Domain(columns[:n], columns[n:m], columns[m:])


def _plain(var: Any) -> Any:
    """``var`` without its formula, otherwise the same."""
    copy = var.copy(compute_value=None)
    copy.__dict__.update({k: v for k, v in var.__dict__.items() if k != "_compute_value"})
    copy.source_variable = None  # what the formula used
    return copy


def different_columns(domain: Any, other: Any) -> list[int]:
    """Where the columns of ``domain`` are that Orange doesn't match with the
    columns in the same places of ``other``."""
    pairs = zip(_columns(domain), _columns(other), strict=True)
    return [i for i, (var, other_var) in enumerate(pairs) if var != other_var]


def without_formulas(domain: Any, positions: Iterable[int]) -> Any:
    """``domain`` whose columns at ``positions`` have no formula."""
    positions = set(positions)
    if not positions:
        return domain
    columns = [_plain(var) if i in positions else var for i, var in enumerate(_columns(domain))]
    return _with_columns(domain, columns)


def _can_travel(var: Any) -> bool:
    """Whether ``var`` still equals itself after pickling."""
    try:
        data = dumps(var)
        if len(data) > MAX_FORMULA_BYTES:
            return False
        copy = loads(data)
        return bool(copy == var) and hash(copy) == hash(var)
    except Exception as exc:  # noqa: BLE001 - any class can be a formula; the widget names the column
        log.info("The formula of column '%s' can't be sent: %r", var.name, exc)
        return False


def pickled_notes(attributes: Mapping[str, Any]) -> dict[str, bytes]:
    """The pickles of a table's notes (``Table.attributes``) that can be sent."""
    notes = {}
    for name, value in attributes.items():
        try:
            data = dumps(value)
            loads(data)
        except Exception as exc:  # noqa: BLE001 - any add-on can add a note
            log.info("The table's note '%s' can't be sent: %r", name, exc)
            continue
        if len(data) <= MAX_FORMULA_BYTES:
            notes[name] = data
    return notes


@dataclass
class LocalColumns:
    """The columns as they are sent, with the table's notes."""

    domain: Any  #: the ``Domain`` without any formulas
    #: Where the columns with a formula are, and a pickle of these columns: the
    #: machine may not be able to read it.
    positions: list[int]
    formulas: bytes
    #: A pickle of each of the table's ``attributes``.
    notes: dict[str, bytes] = field(default_factory=dict)

    @classmethod
    def of(cls, domain: Any, attributes: Mapping[str, Any] | None = None) -> LocalColumns:
        """The columns of a local table, with the formulas and those of its
        ``attributes`` that can be sent."""
        columns = _columns(domain)
        computed = [i for i, var in enumerate(columns) if var.compute_value is not None]
        positions = [i for i in computed if _can_travel(columns[i])]
        plain = without_formulas(domain, computed)
        formulas = dumps([columns[i] for i in positions])
        return cls(plain, positions, formulas, pickled_notes(attributes or {}))

    def restored(self) -> Any:
        """On the machine: the ``Domain``, with the formulas that can be used
        here."""
        try:
            computed = loads(self.formulas)
        except Exception as exc:  # noqa: BLE001 - e.g. no such package; the widget names the columns
            log.warning("Can't read the formulas of the uploaded columns: %r", exc)
            return self.domain
        columns = _columns(self.domain)
        for i, var in zip(self.positions, computed, strict=True):
            # Not a stand-in for a class that needs Qt, which can't be pickled.
            if _can_travel(var):
                columns[i] = var
        return _with_columns(self.domain, columns)

    def table_attributes(self) -> dict[str, Any]:
        """On the machine: the table's ``attributes`` that can be read here."""
        attributes = {}
        for name, data in self.notes.items():
            try:
                attributes[name] = loads(data)
            except Exception as exc:  # noqa: BLE001 - e.g. a class that needs Qt
                log.info("Can't read the uploaded table's note '%s': %r", name, exc)
        return attributes

    def digest(self, content: str) -> str:
        """The key of the table with these columns and the values that
        ``content`` names (:func:`~orangecontrib.cloud.protocol.table_file.
        content_key`): the same whenever Orange reads the same table."""
        domain = self.domain
        plain = (domain.attributes, domain.class_vars, domain.metas)
        computed = loads(self.formulas) if self.positions else []
        notes = {name: loads(data) for name, data in self.notes.items()}
        return stable_digest((content, plain, self.positions, computed, notes))
