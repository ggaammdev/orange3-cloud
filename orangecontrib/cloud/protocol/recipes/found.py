"""What a job found and left on the machine, in the recipes that use it: which rows are
outliers, or how far each row is from the reference rows. A recipe names the object by its
ID, and the machine puts the object in its place before it runs the recipe.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from Orange.data import Table

from orangecontrib.cloud.protocol.errors import RecipeError

__all__ = ["UsesFound"]


class UsesFound:
    """A recipe with what a job ``found`` for each row of the table: a mixin. It is the
    object's ID, or the object on the machine."""

    found: Any
    #: The message when the object is gone, and when it has another number of rows.
    GONE = OTHER_ROWS = ""

    def with_objects(self, objects: Mapping[str, Any]) -> UsesFound:
        """The same recipe with the object in the place of its ID, if it's still there: the
        table that the recipe makes may be, and then nothing needs the object."""
        if self.found not in objects:
            return self
        recipe = copy.copy(self)
        recipe.found = objects[self.found]
        return recipe

    def found_for(self, data: Table) -> Any:
        """The object, if it is that of ``data``."""
        if isinstance(self.found, str):
            raise RecipeError(self.GONE)
        if len(self.found) != len(data):
            raise RecipeError(self.OTHER_ROWS.format(len(self.found), len(data)))
        return self.found
