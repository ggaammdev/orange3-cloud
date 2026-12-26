"""Tables: uploading files, loading them into tables, the tables' metadata,
pages of their rows, whole tables as files, replaying recorded steps
(``derive``) and statistics on all rows (``stats``)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from itertools import pairwise

from pydantic import BaseModel, Field, field_validator, model_validator

from orangecontrib.cloud.protocol.projections import Projection

__all__ = [
    "CONTINGENCY_BINS",
    "DEFAULT_PAGE_ROWS",
    "FORMAT_EXTENSIONS",
    "GZIP_EXTENSIONS",
    "MAX_CONTINGENCY_CELLS",
    "MAX_CONTINGENCY_COLUMNS",
    "MAX_FILES",
    "MAX_PAGE_ROWS",
    "MAX_PAIR_VALUES",
    "STATS_FITS",
    "STATS_KERNELS",
    "ColumnRole",
    "ColumnSpec",
    "ColumnType",
    "DeriveRequest",
    "DomainParams",
    "Region",
    "RowsParams",
    "StatsKind",
    "StatsRequest",
    "TableCreateRequest",
    "TableFileRequest",
    "TableFormat",
    "TableInfo",
    "TableList",
    "URI_SCHEMES",
    "UploadInfo",
    "UploadParams",
    "without_extensions",
]

#: The schemes of a :class:`TableCreateRequest`'s ``uri`` that the machine
#: reads itself (``gs://`` and ``gcs://`` with its Google credentials). A
#: provider whose storage the machine can't read turns its locations into one
#: of these first, e.g. a signed ``https://`` link.
URI_SCHEMES = ("https://", "http://", "gs://", "gcs://")


class UploadParams(BaseModel):
    """Query parameters of ``POST /v1/uploads``."""

    #: Original file name; its extension tells the format (``.csv``,
    #: ``.csv.gz``, ``.parquet``).
    filename: str


class UploadInfo(BaseModel):
    """``POST /v1/uploads``: a file stored on the machine."""

    id: str
    filename: str
    size_bytes: int
    created_at: datetime


class TableFormat(str, Enum):
    """The format of a table file."""

    CSV = "csv"
    PARQUET = "parquet"


#: File name extensions of each format, in lower case. One of
#: :data:`GZIP_EXTENSIONS` may follow (a gzip-compressed file).
FORMAT_EXTENSIONS = {
    TableFormat.CSV: (".csv", ".tsv", ".tab", ".txt"),
    TableFormat.PARQUET: (".parquet", ".pq"),
}
#: File name extensions of gzip-compressed files, in lower case.
GZIP_EXTENSIONS = (".gz", ".gzip")


def without_extensions(name: str) -> str:
    """A file name without its compression's and its format's extensions,
    e.g. "trips" for "trips.csv.gz"."""
    for suffixes in (GZIP_EXTENSIONS, *FORMAT_EXTENSIONS.values()):
        for suffix in suffixes:
            if name.lower().endswith(suffix):
                name = name[: -len(suffix)]
                break
    return name


class ColumnRole(str, Enum):
    """Role of a column, as in Orange's File widget."""

    FEATURE = "feature"
    TARGET = "target"
    META = "meta"
    SKIP = "skip"


class ColumnType(str, Enum):
    """Orange variable type for a column."""

    NUMERIC = "numeric"  #: ContinuousVariable
    CATEGORICAL = "categorical"  #: DiscreteVariable
    TEXT = "text"  #: StringVariable
    DATETIME = "datetime"  #: TimeVariable


class ColumnSpec(BaseModel):
    """Override the inferred role or type of one column when loading."""

    name: str
    role: ColumnRole | None = None
    type: ColumnType | None = None


#: Most files that one ``POST /v1/tables`` loads into one table (``uris``).
MAX_FILES = 1000


class TableCreateRequest(BaseModel):
    """``POST /v1/tables``: load a file, or several files with the same
    columns, into a table on the machine.

    Exactly one of ``uri``, ``uris`` and ``upload_id`` is set.
    """

    #: A URL with one of :data:`URI_SCHEMES` (e.g. ``gs://bucket/path``,
    #: ``https://...``), or an absolute path on the machine's disk.
    uri: str | None = None
    #: Several files, each as ``uri``, all CSV or all Parquet, loaded one
    #: after the other into one table, e.g. the months of a year. The first
    #: file's columns are the table's; the other files' columns are matched
    #: by name (``docs/api-v1.md`` says how they may differ).
    uris: list[str] | None = Field(default=None, min_length=1, max_length=MAX_FILES)
    #: ID from ``POST /v1/uploads``.
    upload_id: str | None = None
    #: ``None``: from the file extension. ``.gz`` files are decompressed.
    format: TableFormat | None = None
    name: str | None = None
    #: Overrides for the inferred domain; columns not listed keep theirs.
    columns: list[ColumnSpec] = Field(default_factory=list)
    #: Copy an ``http(s)://`` file (each of ``uris``) to the machine's disk
    #: with one request before reading it, e.g. a signed link that may expire
    #: before a long load ends. (``http(s)://`` Parquet files are always
    #: copied first.)
    copy_first: bool = False

    @model_validator(mode="after")
    def _one_source(self) -> TableCreateRequest:
        sources = (self.uri, self.uris, self.upload_id)
        if sum(source is not None for source in sources) != 1:
            raise ValueError("set exactly one of 'uri', 'uris' and 'upload_id'")
        return self

    @property
    def locations(self) -> list[str] | None:
        """The files to load, as a list (``None`` for an upload)."""
        if self.uris is not None:
            return list(self.uris)
        return None if self.uri is None else [self.uri]


class TableFileRequest(BaseModel):
    """``spec`` part of ``POST /v1/tables/file``: load a table from the
    add-on's computer from its file (:mod:`.table_file`).

    The ``columns`` part is a pickled :class:`~.local_columns.LocalColumns`.
    Exactly one of ``uri`` and ``upload_id`` is set, as in
    :class:`TableCreateRequest`.
    """

    uri: str | None = None
    upload_id: str | None = None
    name: str
    #: Names the table by its columns and values
    #: (:meth:`~.local_columns.LocalColumns.digest`), so that the add-on finds
    #: it when it has the same table again.
    content_key: str = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _one_source(self) -> TableFileRequest:
        if (self.uri is None) == (self.upload_id is None):
            raise ValueError("set exactly one of 'uri' and 'upload_id'")
        return self


class TableInfo(BaseModel):
    """Metadata of a table stored on the machine.

    The table's Orange ``Domain`` comes as a pickle from
    ``GET /v1/tables/{id}/domain``.
    """

    id: str
    name: str
    n_rows: int
    #: Attributes, class variables and metas, as in Orange's Domain.
    n_attributes: int
    n_class_vars: int
    n_metas: int
    #: Memory the table's arrays use on the machine.
    memory_bytes: int
    #: Highest extra memory measured while loading or deriving the table.
    peak_load_memory_bytes: int | None = None
    #: Where the data came from: a URI, ``upload:<id>``, or ``table:<id>``
    #: for tables derived from another one (``derive`` or a job). For
    #: several files, the first one's URI and how many more there were, e.g.
    #: ``https://example.com/2025-01.parquet (+11 more files)``.
    source: str
    format: TableFormat | None = None
    #: The table this one was derived from, if any.
    parent_id: str | None = None
    #: For tables made by ``derive``: the replayed steps, one short line each
    #: (e.g. ``"transform: 4 columns"``), and the request's ``steps_key``.
    steps: list[str] = Field(default_factory=list)
    steps_key: str | None = None
    #: Where the values came from at first: the ``source`` of the table at the start of
    #: this one's parents. And all the steps since then, as in ``steps``; a table that
    #: a job of another kind made has that kind, e.g. ``"job: kmeans"``.
    origin: str = ""
    history: list[str] = Field(default_factory=list)
    #: What the last step's recipe says about the result that only the data
    #: could tell (its ``messages``), for the widget to show, e.g. why a sample
    #: isn't stratified.
    messages: list[str] = Field(default_factory=list)
    #: For tables from the add-on's computer (``POST /v1/tables/file``): the
    #: request's ``content_key``.
    content_key: str | None = None
    created_at: datetime


class TableList(BaseModel):
    """``GET /v1/tables``."""

    tables: list[TableInfo] = Field(default_factory=list)


#: Most rows that one ``GET /v1/tables/{id}/rows`` returns.
MAX_PAGE_ROWS = 100_000

#: Rows that ``GET /v1/tables/{id}/rows`` returns when ``stop`` isn't given.
DEFAULT_PAGE_ROWS = 1000


class DomainParams(BaseModel):
    """Query parameters of ``GET /v1/tables/{id}/domain``."""

    #: With what the columns' formulas learned from the data (a model that fills in
    #: missing values, ...), to compute the columns from other data. Up to 100 MB:
    #: larger ones never leave the machine this way.
    complete: bool = False


class RowsParams(BaseModel):
    """Query parameters of ``GET /v1/tables/{id}/rows``: a page of rows,
    ``start`` (inclusive) to ``stop`` (exclusive), counted from 0 in the
    order of the table or, with ``sort``, in sorted order."""

    start: int = Field(default=0, ge=0)
    #: ``None``: ``start`` + :data:`DEFAULT_PAGE_ROWS`. At most
    #: :data:`MAX_PAGE_ROWS` rows per request; past the end, fewer rows.
    stop: int | None = Field(default=None, ge=0)
    #: Name of the column to sort by (a feature, target or meta column);
    #: ``None``: the table's own order. Missing values come last.
    sort: str | None = None
    descending: bool = False


class DeriveRequest(BaseModel):
    """``spec`` part of ``POST /v1/tables/{id}/derive``.

    The ``steps`` part is a pickled tuple of the steps that Orange's widgets
    recorded, in order: ``("transform", Domain)``, ``("filter", Filter)`` or
    ``("preprocess", recipe)``. The machine replays them on all rows of the table
    and keeps the result.
    """

    name: str | None = None
    #: A hash of the pickled steps. The machine keeps the result for each
    #: table and key, so the same steps aren't replayed twice.
    steps_key: str = Field(min_length=1, max_length=128)
    #: The same hashes of the first 1, 2, ... n-1 steps (pickled as a tuple
    #: of their own): the machine starts from a table it already derived
    #: with some of the first steps, e.g. for another branch of a workflow.
    prefix_keys: list[str] = Field(default_factory=list, max_length=1000)
    #: The other tables that recipes among the steps use: the key that stands
    #: for the table in the recipe -> its ID now. The key names the table by its
    #: loaded table and steps, so that it, and ``steps_key`` with it, stays the
    #: same when the machine makes a derived table again under a new ID.
    tables: dict[str, str] = Field(default_factory=dict)


class StatsKind(str, Enum):
    """What ``POST /v1/tables/{id}/stats`` computes, on all rows."""

    #: Per column, the numbers of Orange's Feature Statistics widget.
    BASIC = "basic"
    #: Per column, counts per value or per bin, as Orange's Distributions.
    DISTRIBUTION = "distribution"
    #: Per column and group, the numbers of Orange's Box Plot.
    QUANTILES = "quantiles"
    #: Per column and group, the density curve and the box of Orange's Violin Plot.
    DENSITY = "density"
    #: How much numeric columns differ between the values of categorical ones (the
    #: order of the columns in Orange's Violin Plot).
    ANOVA = "anova"
    #: Counts on a grid of two numeric columns, or of a projection's coordinates (a
    #: scatter plot's density).
    HISTOGRAM2D = "histogram2d"
    #: The rows with each combination of the values of several columns (Orange's
    #: Mosaic Display and Sieve Diagram).
    CONTINGENCY = "contingency"
    #: The rows with each pair of values of two categorical columns, for all pairs of
    #: several columns (Orange's Correspondence Analysis).
    PAIR_COUNTS = "pair_counts"
    #: Per column, its values and how many rows have each (Cloud Categories,
    #: Cloud Create Class).
    VALUES = "values"
    #: The rows in regions selected on a plot (rectangles on a scatter plot's
    #: density, ranges of values of violins), per group.
    REGIONS = "regions"
    #: How many different values text columns of two tables have in common
    #: (Cloud Merge Data's first choice of columns).
    SHARED_VALUES = "shared_values"
    #: Which text and categorical columns have a different value in each row
    #: (Cloud Melt's row identifiers).
    UNIQUE = "unique"
    #: The missing values among the features, the targets and the metas (Cloud Data
    #: Info).
    MISSING = "missing"


#: ``contingency`` puts a numeric column into at most this many bins, with about as many
#: rows in each, as Orange's two widgets do.
CONTINGENCY_BINS = 4
#: Most columns of ``contingency``: the four of a mosaic and the one that colours it.
MAX_CONTINGENCY_COLUMNS = 5
#: Most counts in the answer to ``contingency`` (8 MB), those of rows with missing
#: values included.
MAX_CONTINGENCY_CELLS = 1_000_000
#: Most values that the columns of ``pair_counts`` have together. The answer has a count for
#: each two of them (up to 16 MB), and the analysis of 2,000 values takes about 2 seconds.
MAX_PAIR_VALUES = 2_000


#: Curves that ``distribution`` can fit: those of Orange's Distributions
#: widget (``kde`` is its "Kernel density").
STATS_FITS = ("norm", "beta", "gamma", "rayleigh", "pareto", "expon", "kde")


#: Kernels of ``density``: those of Orange's Violin Plot, by scikit-learn's names.
STATS_KERNELS = ("gaussian", "epanechnikov", "linear")


class Region(BaseModel):
    """The rows whose values are within bounds, ends included. With a ``projection``, the
    bounds are those of its coordinates: ``(0, low, high)`` of x and ``(1, low, high)`` of y."""

    #: The group these rows go into (a later region wins); 0: into none.
    group: int = Field(ge=0, le=10_000)
    #: ``(column, low, high)``, columns as in :class:`StatsRequest`; of a
    #: categorical one, the values' indices.
    bounds: list[tuple[int, float, float]] = Field(min_length=1)
    projection: Projection | None = None
    #: The columns that it projects.
    columns: list[int] = Field(default_factory=list)


class StatsRequest(BaseModel):
    """``POST /v1/tables/{id}/stats``. The answer is a pickled ``dict``;
    ``docs/api-v1.md`` lists its keys for each kind."""

    kind: StatsKind
    #: Columns as indices into Orange's Domain: attributes and class variables
    #: from 0, metas from -1 down. ``None``: all columns (``basic`` and
    #: ``distribution``). ``histogram2d`` takes exactly two (x and y), or with a
    #: ``projection`` those that it projects, and ``contingency`` up to
    #: :data:`MAX_CONTINGENCY_COLUMNS`, in the order of the dimensions of its counts (a
    #: column may be there twice).
    columns: list[int] | None = None
    #: A categorical column to split by (``distribution``, ``quantiles``,
    #: ``density``, ``histogram2d``).
    group_by: int | None = None
    #: ``distribution`` of numeric columns: which of the binnings that
    #: Orange's Distributions widget offers (0 is the finest). ``None``: 10
    #: bins of equal width.
    binning: int | None = Field(default=None, ge=0)
    #: ``distribution`` of numeric columns: the ascending edges of the bins, instead of a
    #: ``binning``. A bin has its lower edge, and only the last one its upper edge too.
    thresholds: list[float] | None = Field(default=None, min_length=2)
    #: ``distribution``: a curve to fit to the values of each group, one of
    #: :data:`STATS_FITS`.
    fit: str | None = None
    #: Smoothing of the ``kde`` curve, as in Orange's Distributions (1–20).
    smoothing: int = Field(default=10, ge=1, le=20)
    #: ``density``: one of :data:`STATS_KERNELS`.
    kernel: str = "gaussian"
    #: ``density``: a table with at most this many rows is small enough to draw them
    #: all. Its curves are computed from every row, and its values come with them.
    values_up_to: int = Field(default=0, ge=0)
    #: ``histogram2d``: bins on each axis.
    grid: int = Field(default=100, ge=2, le=1000)
    #: ``histogram2d``: count the rows by the coordinates of this projection of the
    #: ``columns``. The answer then also has their extent.
    projection: Projection | None = None
    #: ``histogram2d``: a numeric column whose mean in each cell is wanted.
    mean_of: int | None = None
    #: ``regions``: applied in order.
    regions: list[Region] = Field(default_factory=list)
    #: ``shared_values``: the other table's ID and its columns. ``anova``: the
    #: categorical columns of this table. ``pair_counts``: the columns of this table whose
    #: values are paired with those of ``columns``; empty: ``columns`` themselves.
    other_table: str | None = None
    other_columns: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _known_names(self) -> StatsRequest:
        if self.fit is not None and self.fit not in STATS_FITS:
            raise ValueError(f"'fit' must be one of {', '.join(STATS_FITS)}")
        if self.kernel not in STATS_KERNELS:
            raise ValueError(f"'kernel' must be one of {', '.join(STATS_KERNELS)}")
        return self

    @field_validator("thresholds")
    @classmethod
    def _ascending(cls, thresholds: list[float] | None) -> list[float] | None:
        if thresholds is not None and any(a >= b for a, b in pairwise(thresholds)):
            raise ValueError("'thresholds' must ascend")
        return thresholds
