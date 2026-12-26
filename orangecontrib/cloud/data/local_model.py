"""An Orange model from this computer on its way to the machine (Cloud Predictions).

:func:`prepare` finds out how large the model's pickle is and names it by its contents,
without sending or keeping it. The machine keeps the name with the model, so a model that is
there isn't sent again: neither for another widget, nor after a workflow was opened again
while the machine runs. (A model that was saved can get another name than when it was
trained: it is sent once more then.)

**What stays here.** Orange's learner widgets put their training data into the model, and
Orange's trees and CN2's rules keep which of its rows are in each node and which each rule
covers. Orange's widgets show that; nothing that predicts reads it, and it can be thousands of
times as large as the rest. So a model of Orange goes without it. Other add-ons' models are
sent as they are.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any

from Orange.base import Model
from Orange.classification.rules import Rule
from Orange.tree import Node

from orangecontrib.cloud.client.errors import CloudError
from orangecontrib.cloud.protocol.pickles import PICKLE_PROTOCOL, Pickler, StablePickler

__all__ = ["LocalModel", "model_name", "prepare"]

#: For each of Orange's classes, what of its state only Orange's widgets read.
FOR_WIDGETS = (
    (Model, ("instances",)),
    (Node, ("subset",)),
    (Rule, ("covered_examples", "parent_rule")),
)

CANT_SEND = "The model '{name}' can't be sent to the machine: {reason}"


class _ModelPickler(Pickler):
    """Pickles a model without :data:`FOR_WIDGETS`."""

    def reducer_override(self, obj: Any) -> Any:
        """The reduction without them for Orange's models, nodes and rules."""
        reduced = super().reducer_override(obj)
        names = next((names for cls, names in FOR_WIDGETS if isinstance(obj, cls)), ())
        if not names or not type(obj).__module__.startswith("Orange."):
            return reduced
        if reduced is NotImplemented:
            reduced = obj.__reduce_ex__(PICKLE_PROTOCOL)
        func, args, state, *rest = reduced
        if not isinstance(state, dict):
            return reduced
        return func, args, {**state, **{n: None for n in names if n in state}}, *rest


class _StableModelPickler(_ModelPickler, StablePickler):
    """The same for the model's name, which must not change with the run of Orange."""


class _Writer:
    """Notes the size and the hash of what is written, and writes it to ``file``, if any."""

    def __init__(self, check: Callable[[], None], file: IO[bytes] | None = None):
        self.size = 0
        self.hash = hashlib.sha256()
        self._check = check
        self._file = file

    def write(self, data: Any) -> int:
        """Count ``data``, and write it."""
        self._check()
        view = memoryview(data)
        self.size += view.nbytes
        self.hash.update(view)
        if self._file is not None:
            self._file.write(view)
        return view.nbytes


def model_name(model: Any) -> str:
    """What Orange's Predictions calls the model."""
    return str(getattr(model, "name", None) or type(model).__name__)


@dataclass(frozen=True)
class LocalModel:
    """A model from this computer, ready to be sent."""

    model: Any
    name: str
    size_bytes: int  #: of its pickle
    key: str  #: names the model by its contents

    def file(self, check: Callable[[], None]) -> IO[bytes]:
        """An open temporary file with the model's pickle, at its beginning. It goes when it
        is closed. ``check``: as in :func:`prepare`."""
        file = tempfile.TemporaryFile()  # noqa: SIM115 - the caller closes it
        try:
            _dump(_ModelPickler, self.model, self.name, _Writer(check, file))
            file.seek(0)
        except BaseException:
            file.close()
            raise
        return file


def _dump(pickler: type[Pickler], model: Any, name: str, file: _Writer) -> None:
    try:
        pickler(file, protocol=PICKLE_PROTOCOL).dump(model)
    except (CloudError, OSError, MemoryError):
        raise
    except Exception as exc:  # noqa: BLE001 - reported: pickling runs the code of any class
        raise CloudError(None, CANT_SEND.format(name=name, reason=exc)) from exc


def prepare(model: Any, check: Callable[[], None] = lambda: None) -> LocalModel:
    """What is sent for ``model``. ``check`` is called now and then, and may raise to stop."""
    name, pickled, named = model_name(model), _Writer(check), _Writer(check)
    _dump(_ModelPickler, model, name, pickled)
    _dump(_StableModelPickler, model, name, named)
    return LocalModel(model, name, pickled.size, named.hash.hexdigest())
