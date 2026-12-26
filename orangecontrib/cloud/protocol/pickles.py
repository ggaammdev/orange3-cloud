"""Pickles between the add-on and the machine: :func:`dumps` and :func:`loads`,
and :func:`dump` and :func:`load` for files; :func:`digest` names a payload.
:func:`dumps_light` leaves out what the columns' formulas learned from the data.

Both sides use them for every pickle, never plain ``pickle``. Their
:class:`Pickler` handles Orange objects that plain ``pickle`` can't, and the
classes of Orange's widget modules (which need Qt) that recipes and recorded
steps carry. Like the rest of :mod:`orangecontrib.cloud.protocol`, this
module imports nothing from the rest of the add-on, and no Qt. It imports
Orange's widget modules (which need Qt) only to unpickle their classes, when a
pickle has one: :func:`class_by_name` only those of :data:`BY_NAME_MODULES`.
"""

from __future__ import annotations

import copyreg
import hashlib
import importlib
import io
import pickle
from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from typing import IO, Any

__all__ = [
    "BY_NAME_CLASSES",
    "BY_NAME_MODULES",
    "PICKLE_PROTOCOL",
    "SUBSTITUTES",
    "VARIABLE_CACHES",
    "Pickler",
    "Refs",
    "StablePickler",
    "Unavailable",
    "class_by_name",
    "digest",
    "dump",
    "dumps",
    "dumps_light",
    "is_light",
    "load",
    "loads",
    "qualified_class_name",
    "stable_digest",
]

#: Pickle protocol for payloads (supported by every Python the add-on runs on).
PICKLE_PROTOCOL = 5

#: Classes that pickles carry by name and rebuild with :func:`_rebuild`.
#: Feature Constructor keeps its expressions in these, Create Class its rules,
#: Split the formulas of its columns, Preprocess's "Remove numeric features"
#: is one, and so are the learner and the model of CN2 Rule Induction, but their
#: modules are Orange's widget modules, which import Qt, and the machine has no Qt.
#: Where the module can't be imported or hasn't the class (an older Orange has no
#: Split), the stand-in registered in :data:`SUBSTITUTES` is used instead (the server
#: registers its own, and Split's recipe Split's).
_FEATURE_CONSTRUCTOR = "Orange.widgets.data.owfeatureconstructor"
_CREATE_CLASS = "Orange.widgets.data.owcreateclass"
_SPLIT = "Orange.widgets.data.owsplit"
_RULES = "Orange.widgets.model.owrules"
BY_NAME_CLASSES = frozenset(
    [
        *(
            f"{_FEATURE_CONSTRUCTOR}.{name}"
            for name in ("FeatureFunc", "MappingTransformCast", "DateTimeCast")
        ),
        *(
            f"{_CREATE_CLASS}.{name}"
            for name in ("ValueFromStringSubstring", "ValueFromDiscreteSubstring")
        ),
        *(
            f"{_SPLIT}.{name}"
            for name in (
                "SplitColumnOneHot",
                "SplitColumnCounts",
                "OneHotStrings",
                "CountStrings",
                "DiscreteEncoding",
            )
        ),
        "Orange.widgets.data.owpreprocess._NoneDisc",
        f"{_RULES}.CustomRuleLearner",
        f"{_RULES}.CustomRuleClassifier",
    ]
)

#: The modules of :data:`BY_NAME_CLASSES`, the only modules that
#: :func:`class_by_name` imports. Importing this package imports none of them.
BY_NAME_MODULES = frozenset(name.rpartition(".")[0] for name in BY_NAME_CLASSES)

#: Orange's widget modules: their other classes unpickle as
#: :class:`Unavailable` where the module can't be imported.
_WIDGET_MODULES = "Orange.widgets."

#: Stand-ins for :data:`BY_NAME_CLASSES` by qualified name, used only where
#: the original can't be imported. A stand-in names the class it stands for in
#: its ``orange_class`` attribute, so it pickles as that class.
SUBSTITUTES: dict[str, Callable[..., Any]] = {}


def qualified_class_name(obj: Any) -> str:
    """The name of the object's class, for a stand-in that of Orange's class."""
    cls = type(obj)
    return getattr(cls, "orange_class", None) or f"{cls.__module__}.{cls.__qualname__}"


def class_by_name(name: str) -> Any:
    """The class ``name`` of :data:`BY_NAME_CLASSES`: Orange's own, or its
    stand-in where Orange's can't be imported. Other names are refused without
    importing anything."""
    if name not in BY_NAME_CLASSES:
        raise pickle.UnpicklingError(f"'{name}' can't be rebuilt from a pickle.")
    module, _, qualname = name.rpartition(".")
    try:
        return getattr(importlib.import_module(module), qualname)
    except (ImportError, AttributeError):
        if name not in SUBSTITUTES:
            raise
        return SUBSTITUTES[name]


def _rebuild(name: str, args: tuple, new: bool) -> Any:
    """Unpickle an object of a class in :data:`BY_NAME_CLASSES`, without its state."""
    cls = class_by_name(name)
    return cls.__new__(cls, *args) if new else cls(*args)


def _set_state(obj: Any, state: Any) -> None:
    """Give an object of :func:`_rebuild` its state, as plain ``pickle`` would. It comes
    after the object, so it may refer to the object, as that of CN2's learner does."""
    if hasattr(obj, "__setstate__"):
        obj.__setstate__(state)  # e.g. Orange's transformations rebuild a cache
    else:
        obj.__dict__.update(state)


class Unavailable:
    """Stands for an object of a class in one of Orange's widget modules that
    this side can't import (the machine has no Qt) and that has no stand-in.

    It keeps the object's state and names the class in ``orange_class``, so
    the machine can refuse a step that uses it with a message that names the
    column. It can't compute anything and can't be pickled again. The class itself
    can: Orange's Create Instance marks its column with its own class, and such a
    mark comes back to the add-on as what it was.
    """

    orange_class = ""

    def __new__(cls, *args: Any, **kwargs: Any) -> Unavailable:
        return super().__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any):
        self.args = args

    def __setstate__(self, state: Any) -> None:
        """Keep the state as attributes, as plain ``pickle`` would."""
        for part in state if isinstance(state, tuple) else (state,):
            self.__dict__.update(part or {})

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse: the class isn't available here."""
        raise TypeError(f"'{self.orange_class}' isn't available on this machine.")

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise pickle.PicklingError(f"'{self.orange_class}' isn't available on this machine.")


_UNAVAILABLE: dict[str, type[Unavailable]] = {}


def _unavailable(name: str) -> type[Unavailable]:
    """A subclass of :class:`Unavailable` that stands for class ``name``."""
    if name not in _UNAVAILABLE:
        qualname = name.rpartition(".")[2]
        _UNAVAILABLE[name] = type(qualname, (Unavailable,), {"orange_class": name})
    return _UNAVAILABLE[name]


def _widget_class(name: str) -> type:
    """Unpickle a class that was :class:`Unavailable` where it was pickled."""
    module, _, qualname = name.rpartition(".")
    if not module.startswith(_WIDGET_MODULES):
        raise pickle.UnpicklingError(f"'{name}' isn't one of Orange's widget classes.")
    try:
        return getattr(importlib.import_module(module), qualname)
    except (ImportError, AttributeError):
        return _unavailable(name)


#: Attributes that Orange's widgets set on variables as they draw them
#: (colors and palettes, cached on first use; the user's own choices are in
#: ``Variable.attributes``). They don't change what a recorded step computes,
#: but they would change its pickle, and the machine can't unpickle a palette,
#: whose class is in one of Orange's widget modules.
VARIABLE_CACHES = frozenset({"_colors", "_palette"})


def _is_variable(obj: Any) -> bool:
    from Orange.data import Variable

    return isinstance(obj, Variable)


#: Orange's distance matrix, which travels without a copy of its values.
DIST_MATRIX = "Orange.misc.distmatrix.DistMatrix"


def _dist_matrix(values: Any, row_items: Any, col_items: Any, axis: int) -> Any:
    """Unpickle Orange's ``DistMatrix``."""
    from Orange.misc.distmatrix import DistMatrix

    return DistMatrix(values, row_items, col_items, axis)


#: Orange's domain, which gets a new cache for comparing when it is unpickled.
DOMAIN = "Orange.data.domain.Domain"


def _restore_domain(domain: Any, state: Any) -> None:
    """Set the state of an unpickled ``Domain``, with the cache for comparing
    that a new one has. Orange's ``Domain.__setstate__`` puts a plain ``dict``
    there, which looks its keys up by comparing them: ``==`` of two equal
    domains then calls itself without end."""
    domain.__setstate__(state)
    new = type(domain)(())
    if hasattr(new, "_eq_cache"):
        domain._eq_cache = new._eq_cache


#: Orange's formula of a discretized column. Some methods give it an array of cut points,
#: which can't be compared with ``==``.
DISCRETIZER = "Orange.preprocess.discretize.Discretizer"


def _enum_member(module: str, path: str, member: str) -> Any:
    """Unpickle a member of an Enum class kept as a class attribute."""
    owner: Any = importlib.import_module(module)
    for part in path.split("."):
        owner = getattr(owner, part)
    return owner[member]


def _enum_path(enum_class: type[Enum]) -> str | None:
    """Where a class attribute of the Enum's module holds it, e.g.
    ``FilterContinuous.Type``; ``None`` if nowhere."""
    module = importlib.import_module(enum_class.__module__)
    for name, owner in vars(module).items():
        if isinstance(owner, type):
            for attr, value in vars(owner).items():
                if value is enum_class:
                    return f"{name}.{attr}"
    return None


class Pickler(pickle.Pickler):
    """Pickles Orange objects that plain ``pickle`` can't, or that need Qt.

    * Members of Enums made with Orange's functional ``Enum(...)`` inside a
      class (``FilterContinuous.Type``, ``FilterString.Type``, the operators of
      Select Rows' conditions) aren't found by their qualified name, so they
      travel as the class attribute that holds them.
    * Objects of :data:`BY_NAME_CLASSES` travel by name (see there).
    * Orange's ``DistMatrix`` travels as a plain array plus its items, so
      that pickling it doesn't copy its values (``DistMatrix.__reduce__``
      makes a copy, gigabytes for a large matrix).
    * Variables travel without :data:`VARIABLE_CACHES`.
    * Domains can be compared after unpickling (:func:`_restore_domain`), and so can the
      columns of :data:`DISCRETIZER`.
    * Classes of Orange's widget modules that this side can't import travel by name.
    """

    def reducer_override(self, obj: Any) -> Any:
        """The reduction for the cases above; ``NotImplemented`` otherwise."""
        if isinstance(obj, Enum):
            return self._reduce_enum(obj)
        if isinstance(obj, type):
            missing = issubclass(obj, Unavailable) and obj.orange_class
            return (_widget_class, (missing,)) if missing else NotImplemented
        name = qualified_class_name(obj)
        if name == DIST_MATRIX:
            import numpy as np

            values = obj.view(np.ndarray)
            return _dist_matrix, (values, obj.row_items, obj.col_items, obj.axis)
        if name == DOMAIN:
            func, args, state = obj.__reduce_ex__(PICKLE_PROTOCOL)[:3]
            return func, args, state, None, None, _restore_domain
        if name == DISCRETIZER and hasattr(obj.points, "tolist"):
            func, args, state = obj.__reduce_ex__(PICKLE_PROTOCOL)[:3]
            return func, args, {**state, "points": obj.points.tolist()}
        if name in BY_NAME_CLASSES:
            func, args, *rest = obj.__reduce_ex__(PICKLE_PROTOCOL)
            new = func is copyreg.__newobj__
            made = _rebuild, (name, tuple(args[1:] if new else args), new)
            state = rest[0] if rest else None
            return (*made, state, None, None, _set_state) if state else made
        if VARIABLE_CACHES & getattr(obj, "__dict__", {}).keys() and _is_variable(obj):
            func, args, state, *rest = obj.__reduce__()
            return func, args, {k: v for k, v in state.items() if k not in VARIABLE_CACHES}, *rest
        return NotImplemented

    @staticmethod
    def _reduce_enum(member: Enum) -> Any:
        cls = type(member)
        module = importlib.import_module(cls.__module__)
        if getattr(module, cls.__qualname__, None) is cls:
            return NotImplemented
        path = _enum_path(cls)
        if path is None:
            return NotImplemented
        return _enum_member, (cls.__module__, path, member.name)


#: An object whose class has this attribute, such as the formula of an imputed
#: column, can be much larger than the column: it holds a model, or all different
#: values. The attribute names the one that holds this, which :func:`dumps_light`
#: leaves out. The machine sends a table's columns and rows to the user's computer that
#: way, where only it computes with them.
LEARNED = "learned_attribute"


class _LightPickler(Pickler):
    """Pickles ``None`` for what objects learned from the data (:data:`LEARNED`)."""

    def reducer_override(self, obj: Any) -> Any:
        name = getattr(type(obj), LEARNED, None)
        if name is None:
            return super().reducer_override(obj)
        func, args, state, *rest = obj.__reduce_ex__(PICKLE_PROTOCOL)
        return func, args, {**state, name: None}, *rest


class _LightFinder(Pickler):
    """Notes in ``found`` whether an object has lost what it learned."""

    found = False

    def reducer_override(self, obj: Any) -> Any:
        name = getattr(type(obj), LEARNED, None)
        self.found |= name is not None and getattr(obj, name) is None
        return super().reducer_override(obj)


def is_light(obj: Any) -> bool:
    """Whether ``obj``, for example a domain, came out of a pickle of
    :func:`dumps_light` that left something out."""
    finder = _LightFinder(io.BytesIO(), protocol=PICKLE_PROTOCOL)
    finder.dump(obj)
    return finder.found


#: ``refs`` of :func:`dumps` and :func:`loads`: named sequences of objects
#: that both sides already have, e.g. the columns of a job's input table.
Refs = Mapping[str, Sequence[Any]]

#: ``aside`` of :func:`dump`: gets the values of each array, and returns false if it keeps
#: them itself, so that the pickle hasn't them. :func:`load` then needs them, in this order.
Aside = Callable[[pickle.PickleBuffer], bool]


class _RefPickler(Pickler):
    """Writes the objects of ``refs`` as ``("ref", name, position)``."""

    def __init__(self, file: IO[bytes], refs: Refs, aside: Aside | None = None):
        super().__init__(file, protocol=PICKLE_PROTOCOL, buffer_callback=aside)
        self._refs = {
            id(obj): (name, i) for name, objs in refs.items() for i, obj in enumerate(objs)
        }

    def persistent_id(self, obj: Any) -> tuple[str, str, int] | None:
        found = self._refs.get(id(obj))
        return None if found is None else ("ref", *found)


class _Unpickler(pickle.Unpickler):
    """Reads the references that :class:`_RefPickler` writes, and classes of
    Orange's widget modules that can't be imported as :class:`Unavailable`."""

    def __init__(self, file: IO[bytes], refs: Refs | None, arrays: Iterable[Any] | None = None):
        super().__init__(file, buffers=arrays)
        self._refs = refs or {}

    def find_class(self, module: str, name: str) -> Any:
        """The class, or a stand-in for one in an unavailable widget module."""
        try:
            return super().find_class(module, name)
        except ImportError:
            if not module.startswith(_WIDGET_MODULES):
                raise
            return _unavailable(f"{module}.{name}")

    def persistent_load(self, pid: Any) -> Any:
        if isinstance(pid, tuple) and len(pid) == 3 and pid[0] == "ref":
            objs, position = self._refs.get(pid[1], ()), pid[2]
            if isinstance(position, int) and 0 <= position < len(objs):
                return objs[position]
        raise pickle.UnpicklingError(f"The pickle refers to an unknown object {pid!r}.")


def digest(obj: Any, refs: Refs | None = None) -> str:
    """The SHA-256 of ``obj`` pickled as :func:`dumps` does. The same recorded
    steps have the same digest before and after a widget drew their columns
    (:data:`VARIABLE_CACHES`)."""
    return hashlib.sha256(dumps(obj, refs)).hexdigest()


class StablePickler(Pickler):
    """Pickles equal objects the same, also in another run of Orange (never to
    be unpickled). A pickle notes which texts are one and the same object, and
    has the elements of a set in an order that changes with each run."""

    def persistent_id(self, obj: Any) -> Any:
        if type(obj) is str:
            return obj.encode("utf-8", "surrogatepass")
        if type(obj) in (set, frozenset):
            return sorted(map(repr, obj))
        return None


def stable_digest(obj: Any) -> str:
    """The SHA-256 of ``obj``'s contents, the same for equal columns that were
    read in another run of Orange, unlike :func:`digest`."""
    buffer = io.BytesIO()
    StablePickler(buffer, protocol=PICKLE_PROTOCOL).dump(obj)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def dump(obj: Any, file: IO[bytes], refs: Refs | None = None, aside: Aside | None = None) -> None:
    """Pickle ``obj`` into ``file`` with :class:`Pickler` and
    :data:`PICKLE_PROTOCOL`. Objects in ``refs`` (by identity) are written as
    references to them, and ``aside`` may keep the values of arrays."""
    if refs:
        pickler: Pickler = _RefPickler(file, refs, aside)
    else:
        pickler = Pickler(file, protocol=PICKLE_PROTOCOL, buffer_callback=aside)
    pickler.dump(obj)


def dumps(obj: Any, refs: Refs | None = None) -> bytes:
    """Pickle a payload as :func:`dump` does, into bytes."""
    buffer = io.BytesIO()
    dump(obj, buffer, refs)
    return buffer.getvalue()


def dumps_light(obj: Any) -> bytes:
    """Pickle a payload without what formulas learned from the data
    (:data:`LEARNED`), for a side that doesn't compute with them."""
    buffer = io.BytesIO()
    _LightPickler(buffer, protocol=PICKLE_PROTOCOL).dump(obj)
    return buffer.getvalue()


def load(file: IO[bytes], refs: Refs | None = None, arrays: Iterable[Any] | None = None) -> Any:
    """Unpickle an object that :func:`dump` wrote to ``file``, with the same
    ``refs``, and with the ``arrays`` that were kept aside."""
    return _Unpickler(file, refs, arrays).load()


def loads(data: bytes, refs: Refs | None = None) -> Any:
    """Unpickle a payload made by :func:`dumps`, with the same ``refs``."""
    return load(io.BytesIO(data), refs)
