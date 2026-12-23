"""Recipes that draw rows or shuffle values at random, with a seed: Cloud Data
Sampler's and Cloud Randomize's.

:class:`Sampling` holds the settings of Orange's Data Sampler and the seed, and
chooses the rows on the machine, as Orange's widget does here for the same seed
(adapted from Orange 3.41, GPL-3.0-or-later: the ``Sample...`` classes of
``Orange/widgets/data/owdatasampler.py``, whose module needs Qt).
:class:`Sample` is the step for one of the widget's outputs: the rows in the
sample, or the remaining ones. Both choose the rows again, from the same
settings and the same table, so they always agree.

:class:`ShuffledValues` does what Orange's Randomize widget does
(``Orange/widgets/data/owrandomize.py``), with Orange's own ``Randomize``.

Orange's widgets use fixed seeds when they are to be replicable: Data Sampler
:data:`SAMPLING_SEED`, Randomize ``True``, which counts as :data:`SHUFFLING_SEED`.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import IntEnum
from itertools import islice
from typing import Any

import numpy as np
import scipy.sparse as sp
from Orange.data import Domain, Table
from Orange.preprocess import Randomize
from Orange.preprocess.preprocess import Preprocess
from sklearn import model_selection as skl

from orangecontrib.cloud.protocol.memory import array_bytes

__all__ = [
    "SAMPLING_SEED",
    "SHUFFLING_SEED",
    "Sample",
    "Sampling",
    "SamplingType",
    "ShuffledValues",
]

#: The seeds of Orange's widgets with "replicable" on.
SAMPLING_SEED = 42
SHUFFLING_SEED = 1

#: Memory for choosing rows, in bytes per row of the table (measured peaks on
#: 1M rows, rounded up): while a sample is drawn, a stratified one, and rows to
#: shuffle; and what of it stays while the result is made.
DRAWING_BYTES, STRATIFYING_BYTES, DRAWN_BYTES = 30, 80, 12
SHUFFLE_DRAWING_BYTES, SHUFFLE_DRAWN_BYTES = 50, 24


class SamplingType(IntEnum):
    """Data Sampler's sampling types, numbered as its setting."""

    PROPORTION = 0  #: "Fixed proportion of data"
    SIZE = 1  #: "Fixed sample size"
    FOLDS = 2  #: "Cross validation": all folds but one
    BOOTSTRAP = 3  #: "Bootstrap"


@dataclass(frozen=True)
class Sampling:
    """Data Sampler's settings and the seed: which rows are in the sample."""

    type: SamplingType
    seed: int = SAMPLING_SEED
    percentage: int = 70  #: PROPORTION: of the rows, from 0 to 100
    size: int = 1  #: SIZE: number of rows
    replacement: bool = False  #: SIZE: a row can be in the sample several times
    folds: int = 10  #: FOLDS: "Number of subsets"
    unused_fold: int = 1  #: FOLDS: "Unused subset", from 1
    stratified: bool = False  #: like the categorical target, if there is one

    def sample_size(self, n_rows: int) -> int:
        """The rows in the sample of a table with ``n_rows`` rows. Stratified,
        a sample can have a few more."""
        if self.type == SamplingType.PROPORTION:
            return math.ceil(n_rows * (self.percentage / 100))
        if self.type == SamplingType.SIZE:
            return self.size
        if self.type == SamplingType.FOLDS:
            return n_rows - n_rows // self.folds - (self.unused_fold <= n_rows % self.folds)
        return n_rows

    @property
    def repeats_rows(self) -> bool:
        """Whether a row can be in the sample several times."""
        with_replacement = self.type == SamplingType.SIZE and self.replacement
        return with_replacement or self.type == SamplingType.BOOTSTRAP

    def rows(self, data: Table, stratified: bool) -> tuple[np.ndarray, np.ndarray]:
        """The rows of ``data`` in the sample and the remaining ones, in
        Orange's order. ``ValueError`` if they can't be ``stratified``."""
        if self.type == SamplingType.BOOTSTRAP:
            sample = np.random.RandomState(self.seed).randint(0, len(data), len(data))
            sample.sort()
            return sample, _others(sample, len(data))
        if self.type == SamplingType.FOLDS:
            return self._fold(data, stratified)
        size = self.sample_size(len(data))
        if self.repeats_rows:
            sample = np.random.RandomState(self.seed).randint(0, len(data), size)
            return sample, _others(sample, len(data))
        return self._part(data, size, stratified)

    def _fold(self, data: Table, stratified: bool) -> tuple[np.ndarray, np.ndarray]:
        kind = skl.StratifiedKFold if stratified else skl.KFold
        splitter = kind(self.folds, shuffle=True, random_state=self.seed)
        folds = splitter.split(data.Y, data.Y if stratified else None)
        return next(islice(folds, self.unused_fold - 1, None))

    def _part(self, data: Table, size: int, stratified: bool) -> tuple[np.ndarray, np.ndarray]:
        if size in (0, len(data)):
            shuffled = np.arange(len(data))
            np.random.RandomState(self.seed).shuffle(shuffled)
            return shuffled[:size], shuffled[size:]
        if stratified:
            size = max(len(data.domain.class_var.values), size)
            splitter = skl.StratifiedShuffleSplit(
                n_splits=1,
                test_size=size,
                train_size=len(data) - size,
                random_state=self.seed,
            )
        else:
            splitter = skl.ShuffleSplit(n_splits=1, test_size=size, random_state=self.seed)
        # Only the number of the first argument's rows counts.
        remaining, sample = next(splitter.split(data.Y, data.Y if stratified else None))
        return sample, remaining


def _others(sample: np.ndarray, n_rows: int) -> np.ndarray:
    """The rows that aren't in ``sample``."""
    others = np.ones(n_rows, dtype=bool)
    others[sample] = False
    return np.flatnonzero(others)


class Sample(Preprocess):
    """The rows in the sample ("Data Sample") or, with ``remaining``, the other
    ones ("Remaining Data"). If a sample can't be stratified, it isn't, as in
    Orange, and ``messages`` says why."""

    def __init__(self, sampling: Sampling, remaining: bool = False):
        self.sampling = sampling
        self.remaining = remaining
        self.messages: tuple[str, ...] = ()

    def _stratified(self, data: Table) -> bool:
        return self.sampling.stratified and data.domain.has_discrete_class

    def result_bytes(self, data: Table) -> int:
        """The memory that choosing the rows needs, or the result if it is more,
        with its rows' IDs."""
        n_rows = len(data)
        share = self.sampling.sample_size(n_rows) / max(1, n_rows)
        if self.remaining:
            # Of n rows drawn with replacement, each row is missed by all with
            # the chance (1 - 1/n_rows)^n.
            share = math.exp(-share) if self.sampling.repeats_rows else 1 - share
        drawing = STRATIFYING_BYTES if self._stratified(data) else DRAWING_BYTES
        result = share * (array_bytes(data) + 8 * n_rows) + DRAWN_BYTES * n_rows
        return int(max(drawing * n_rows, result))

    def __call__(self, data: Table) -> Table:
        """The chosen rows of ``data``."""
        self.messages = ()
        try:
            sample, remaining = self.sampling.rows(data, self._stratified(data))
        except ValueError as exc:
            if not self._stratified(data):
                raise
            self.messages = (str(exc),)
            sample, remaining = self.sampling.rows(data, stratified=False)
        return data[remaining if self.remaining else sample]


def _replaced(matrix: Any, rows: np.ndarray, new: Any) -> Any:
    """A copy of ``matrix`` (dense or sparse) with ``new`` in the ``rows``."""
    if not sp.issparse(matrix):
        matrix = matrix.copy()
        matrix[rows] = new
        return matrix
    others = _others(rows, matrix.shape[0])
    stacked = sp.vstack([matrix.tocsr()[others], new], format="csr")
    order = np.argsort(np.concatenate([others, rows]))
    return stacked[order].asformat(matrix.format)


class ShuffledValues(Preprocess):
    """The table with the values of some rows shuffled within their columns, each
    column on its own. ``parts`` is a sum of ``Randomize.Type``: the classes, the
    features and the metas. ``percentage`` of the rows, drawn at random, take part."""

    def __init__(self, parts: int, percentage: int, seed: int = SHUFFLING_SEED):
        self.parts = int(parts)
        self.percentage = percentage
        self.seed = seed

    def _chosen(self, domain: Domain) -> Domain:
        """The columns to shuffle."""
        return Domain(
            domain.attributes if self.parts & Randomize.RandomizeAttributes else (),
            domain.class_vars if self.parts & Randomize.RandomizeClasses else (),
            domain.metas if self.parts & Randomize.RandomizeMetas else (),
        )

    def _rows(self, n_rows: int) -> np.ndarray:
        size = int(n_rows * self.percentage / 100)
        if size == n_rows:
            return np.arange(n_rows)
        return np.sort(random.Random(self.seed).sample(range(n_rows), size)).astype(int)

    def result_bytes(self, data: Table) -> int:
        """The memory that drawing the rows needs, or the shuffled columns if it is
        more, with a copy of these rows. The result shares the other columns."""
        domain, chosen, n_rows = data.domain, self._chosen(data.domain), len(data)
        n_columns = len(domain.variables) + len(domain.metas)
        share = (len(chosen.variables) + len(chosen.metas)) / max(1, n_columns)
        columns = share * array_bytes(data) * (1 + self.percentage / 100)
        return int(max(SHUFFLE_DRAWING_BYTES * n_rows, columns + SHUFFLE_DRAWN_BYTES * n_rows))

    def _only(self, data: Table, domain: Domain) -> Table:
        """``data`` with only the columns of ``domain`` (see :meth:`_chosen`), sharing them."""
        part, nothing = data[:], np.empty((len(data), 0))
        part.domain = domain
        with part.unlocked_reference():
            part.X = data.X if domain.attributes else nothing
            part.Y = data.Y if domain.class_vars else nothing
            part.metas = data.metas if domain.metas else nothing.astype(object)
        return part

    def __call__(self, data: Table) -> Table:
        """``data`` with shuffled values."""
        rows, domain = self._rows(len(data)), self._chosen(data.domain)
        # Orange's Randomize shuffles a part of the table in the same way
        # whichever other parts there are, so it copies only the chosen ones.
        shuffled = Randomize(self.parts, self.seed)(self._only(data, domain)[rows])
        result = data[:]
        with result.unlocked_reference():
            if domain.attributes:
                result.X = _replaced(data.X, rows, shuffled.X)
            if domain.class_vars:
                result.Y = _replaced(data.Y, rows, shuffled.Y)
            if domain.metas:
                result.metas = _replaced(data.metas, rows, shuffled.metas)
        return result
