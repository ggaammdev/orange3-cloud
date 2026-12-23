"""Recipes that use more cloud tables than the one they are a step of, such as
Cloud Concatenate's.

:class:`TablesRecipe` is recorded as a step of the widget's first table, like
any other recipe, and names the other ones in ``others``. What stands there for
a table depends on where the recipe is:

* on the user's computer, in the recorded steps, the table's reference
  (``CloudRef``: its loaded table and its own steps, which may name further
  tables);
* in a request to the machine, the table's *key*, a hash of the same. So the
  key of the recipe's result changes when a table that it uses does, and stays
  the same when the machine drops a derived table and makes it again, with
  another ID;
* on the machine, when the recipe is fitted, the table itself. The request says
  which table has which key.

:meth:`TablesRecipe.with_tables` gets from one to the next.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

from Orange.data import Table
from Orange.preprocess.preprocess import Preprocess

__all__ = ["OtherTable", "TablesRecipe"]


class OtherTable(NamedTuple):
    """Another table that a recipe uses."""

    input: str  #: the widget's input that it came from, for messages
    table: Any  #: its reference, its key or the table: see the module


class TablesRecipe(Preprocess):
    """A recipe that also uses ``others``, in ``__call__(data)`` as ``tables``."""

    #: The widget that makes the recipe, for messages.
    widget = ""

    def __init__(self, data_input: str, others: Iterable[OtherTable]):
        #: The widget's input that the table came from which has the recipe as a step.
        self.data_input = data_input
        self.others = tuple(others)

    @property
    def tables(self) -> tuple[Any, ...]:
        """What stands for the other tables here."""
        return tuple(other.table for other in self.others)

    def with_tables(self, table_for: Callable[[OtherTable], Any]) -> TablesRecipe:
        """The same recipe with ``table_for(other)`` in the place of each table."""
        recipe = copy.copy(self)
        recipe.others = tuple(o._replace(table=table_for(o)) for o in self.others)
        return recipe

    def result_bytes(self, data: Table) -> int:
        """The memory that fitting needs with ``data`` and the other tables:
        that of its result, and of what it makes on the way."""
        raise NotImplementedError("Subclasses say how much memory they need")
