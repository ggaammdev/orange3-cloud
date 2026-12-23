"""Cloud Concatenate's recipe: the rows of several cloud tables in one.

:class:`Concatenate` does with whole tables what Orange's Concatenate does
(adapted from Orange 3.41, GPL-3.0-or-later:
``Orange/widgets/data/owconcatenate.py``, whose module needs Qt): it finds the
columns of the result, transforms each table to them and stacks the tables with
Orange's ``Table.concatenate``. :func:`merged_domain` needs only the tables'
columns, so the widget calls it too, for its warnings.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from enum import IntEnum
from functools import reduce
from itertools import chain, count, zip_longest
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from Orange.data import DiscreteVariable, Domain, Table, Variable
from Orange.data.util import get_unique_names, get_unique_names_duplicates

from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable, TablesRecipe

__all__ = [
    "Concatenate",
    "Merged",
    "MergeType",
    "SourceColumn",
    "SourceRole",
    "merged_domain",
    "same_types",
    "without_formulas",
]


#: The parts of a domain.
PARTS = ("attributes", "class_vars", "metas")


class MergeType(IntEnum):
    """The columns of the result when there is no primary table."""

    UNION = 0  #: "all variables that appear in input tables"
    INTERSECTION = 1  #: "only variables that appear in all tables"


class SourceRole(IntEnum):
    """Where the column goes that says which table a row comes from."""

    CLASS = 0
    ATTRIBUTE = 1
    META = 2


class SourceColumn(NamedTuple):
    """The column that says which table a row comes from."""

    name: str  #: changed if the tables have such a column, as Orange does
    role: int  #: a :class:`SourceRole`
    values: tuple[str, ...]  #: a name for each table, in their order


class Merged(NamedTuple):
    """The columns of several tables as one domain."""

    domain: Domain
    renamed: bool  #: whether columns with the same name got other ones
    #: Columns whose attributes (Edit Domain's labels) differ between tables.
    conflicting: tuple[str, ...]


# --------------------------------------------------------------------------
# The columns of the result


class _Column(NamedTuple):
    template: Variable
    original: bool  #: the template has the values and decimals of all tables
    values: Any
    number_of_decimals: Any


def _unique_vars(variables: Iterable[Variable]) -> list[Variable]:
    """The different ones of ``variables``, in their order: a categorical one
    with the values of all that equal it, a numeric one with the most decimals."""
    columns: dict[Variable, _Column] = {}
    for var in variables:
        found = columns.get(var)
        if found is None:
            columns[var] = _Column(
                var,
                True,
                var.is_discrete and var.values,
                var.is_continuous and var.number_of_decimals,
            )
        elif found.template.is_discrete:
            known = set(found.values)
            missing = tuple(value for value in var.values if value not in known)
            if missing:
                columns[var] = found._replace(original=False, values=found.values + missing)
        elif found.template.is_continuous and var.number_of_decimals > found.number_of_decimals:
            columns[var] = found._replace(original=False, number_of_decimals=var.number_of_decimals)
    return [_new_variable(column) for column in columns.values()]


def _new_variable(column: _Column) -> Variable:
    var = column.template
    if column.original:
        return var
    if not var.is_discrete:
        return var.copy(number_of_decimals=column.number_of_decimals)
    new = var.copy()
    for value in column.values[len(var.values) :]:
        new.add_value(value)
    return new


def _part(domains: Sequence[Domain], combine: Callable, part: str) -> list[Variable]:
    """The columns that ``combine`` (of sets) keeps of one ``part`` of the domains."""
    parts = [getattr(domain, part) for domain in domains]
    valid = reduce(combine, map(set, parts))
    return _unique_vars(var for var in chain(*parts) if var in valid)


def _with_attributes(
    var: Variable, attributes: list[tuple[str, Any]], conflicting: list[str]
) -> Variable:
    """``var`` with the ``attributes`` of all tables. A name that has different
    values there puts the column's name into ``conflicting``."""
    if not attributes:
        return var
    new = var.copy()
    new.attributes = dict(attributes)
    names = Counter(name for name, _ in attributes)
    for repeated in [name for name, times in names.items() if times > 1]:
        first, *others = [value for name, value in attributes if name == repeated]
        if any(first != value for value in others) and new.name not in conflicting:
            conflicting.append(new.name)
    return new


def merged_domain(domains: Sequence[Domain], merge_type: int = MergeType.UNION) -> Merged:
    """The columns that are in any or, with INTERSECTION, in all of the
    ``domains``, as Orange's Concatenate finds them. Columns with the same name
    that aren't the same (another type, role or formula) are renamed."""
    attributes: dict[Variable, list] = defaultdict(list)
    for var in set(chain.from_iterable(d.variables + d.metas for d in domains)):
        for domain in domains:
            if var in domain:
                attributes[var].extend(domain[var].attributes.items())
    combine = set.union if merge_type == MergeType.UNION else set.intersection
    parts = [_part(domains, combine, part) for part in PARTS]
    unique_names = iter(get_unique_names_duplicates([var.name for var in chain(*parts)]))
    renamed, conflicting = False, []
    for part in parts:
        for i, var, name in zip(count(), part, unique_names, strict=False):
            if var.name != name:
                part[i] = var.renamed(name)
                renamed = True
    parts = [
        [_with_attributes(var, attributes[var], conflicting) for var in part] for part in parts
    ]
    return Merged(Domain(*parts), renamed, tuple(conflicting))


def without_formulas(domains: Sequence[Domain]) -> list[Domain]:
    """The ``domains`` with plain columns in the place of those that have the
    same name, type and role but are computed differently ("Treat variables with
    the same name as the same variable, even if they are computed using different
    formulae")."""

    def parts(domain: Domain) -> Iterable[tuple[int, tuple[Variable, ...]]]:
        return enumerate((domain.attributes, domain.class_vars, domain.metas))

    formulas = defaultdict(set)
    for domain in domains:
        for part, variables in parts(domain):
            for var in variables:
                formulas[var.name, type(var), part].add(var.compute_value)

    def plain(var: Variable, part: int) -> Variable:
        several = len(formulas[var.name, type(var), part]) > 1
        return var.copy(compute_value=None) if several else var

    return [
        Domain(*[[plain(var, part) for var in variables] for part, variables in parts(domain)])
        for domain in domains
    ]


def same_types(primary: Domain, other: Domain) -> bool:
    """Whether the columns of ``other`` can go below those of ``primary`` by
    their place, whatever their names: the same types, and values."""
    pairs = chain(
        zip_longest(primary.attributes, other.attributes),
        zip_longest(primary.class_vars, other.class_vars),
        zip_longest(primary.metas, other.metas),
    )
    return all(
        type(var) is type(below) and not (var.is_discrete and var.values != below.values)
        for var, below in pairs
    )


# --------------------------------------------------------------------------
# The recipe


def _with_domain(table: Table, domain: Domain) -> Table:
    """The arrays of ``table`` with other columns, in the same places."""
    if domain is table.domain:
        return table
    # Not Table.from_numpy: it replaces infinity by missing values, in the arrays
    # it gets, so the table on the machine would change.
    new = table[:]
    new.domain = domain
    return new


def _same_columns(variables: Sequence[Variable], others: Sequence[Variable]) -> bool:
    """Whether they are the same columns, with the same values, in the same places."""
    return len(variables) == len(others) and all(
        var == other and (not var.is_discrete or var.values == other.values)
        for var, other in zip(variables, others, strict=True)
    )


def _same_domain(domain: Domain, other: Domain) -> bool:
    return all(_same_columns(getattr(domain, part), getattr(other, part)) for part in PARTS)


class Concatenate(TablesRecipe):
    """The rows of the table and then those of the other ones, as Orange's
    Concatenate gives them. With ``primary``, the result has the columns of the
    table, and with ``ignore_names`` the other tables' columns go below them by
    their place. Otherwise it has the columns of all tables (``merge_type``)."""

    widget = "Cloud Concatenate"

    def __init__(
        self,
        others: Iterable[OtherTable],
        *,
        primary: bool = False,
        merge_type: int = MergeType.UNION,
        ignore_names: bool = False,
        ignore_compute_value: bool = False,
        source: SourceColumn | None = None,
    ):
        super().__init__("Primary Data" if primary else "Additional Data", others)
        self.primary = primary
        self.merge_type = MergeType(merge_type)
        self.ignore_names = ignore_names
        self.ignore_compute_value = ignore_compute_value
        self.source = source

    def columns(self, domains: Sequence[Domain]) -> tuple[Domain, Variable | None]:
        """The result's columns for tables with ``domains``, and the one of
        them that says which table a row comes from."""
        if self.primary:
            domain = domains[0]
        else:
            domain = merged_domain(self._read_as(domains), self.merge_type).domain
        source = self.source
        if source is None:
            return domain, None
        var = DiscreteVariable(get_unique_names(domain, source.name), values=source.values)
        parts = [domain.class_vars, domain.attributes, domain.metas]
        parts[source.role] += (var,)
        class_vars, attributes, metas = parts
        return Domain(attributes, class_vars, metas), var

    def _read_as(self, domains: Sequence[Domain]) -> Sequence[Domain]:
        """The columns to read the arrays of tables with ``domains`` as."""
        if self.primary:
            return [domains[0]] * len(domains) if self.ignore_names else domains
        return without_formulas(domains) if self.ignore_compute_value else domains

    def _prepared(self, data: Table) -> tuple[list[Table], Domain, Variable | None]:
        """The tables to put together, and :meth:`columns`."""
        tables = [data, *self.tables]
        domains = [table.domain for table in tables]
        read_as = zip(tables, self._read_as(domains), strict=True)
        return [_with_domain(t, d) for t, d in read_as], *self.columns(domains)

    def result_bytes(self, data: Table) -> int:
        """The memory of the result, with its rows' IDs and what Orange makes
        on the way: other IDs, a mask, and first a copy of the columns that a
        table doesn't have in the same places."""
        tables, domain, _ = self._prepared(data)
        n_columns = len(domain.variables) + len(domain.metas)
        cells = 0.0
        for table in tables:
            per_row, dense = 2.0, n_columns
            for part in PARTS:
                columns = getattr(domain, part)
                same = _same_columns(getattr(table.domain, part), columns)
                if same and part == "attributes" and sp.issparse(table.X):
                    cells += 3 * table.X.nnz  # each with its place, in two copies
                    dense -= len(columns)
                else:  # other columns make a table dense
                    per_row += len(columns) * (1 if same else 2)
            per_row += dense / 8
            if not _same_domain(table.domain, domain):
                # Numbers in meta columns become Python's, of 24 bytes each.
                per_row += 3 * sum(var.is_primitive() for var in domain.metas)
            cells += len(table) * per_row
        return int(cells * 8)

    def __call__(self, data: Table) -> Table:
        """The rows of ``data`` and of the other tables."""
        tables, domain, var = self._prepared(data)
        result = Table.concatenate([
            # The same columns share their arrays; "transform" would copy some.
            _with_domain(table, domain)
            if _same_domain(table.domain, domain)
            else table.transform(domain)
            for table in tables
        ])  # fmt: skip
        if var is not None:
            rows = np.repeat(np.arange(len(tables), dtype=float), [len(t) for t in tables])
            with result.unlocked((result.Y, result.X, result.metas)[self.source.role]):
                result.set_column(var, rows)
        return result
