"""Jobs: starting one (``POST /v1/jobs``), its state and its result, and the
objects (models, distance matrices, ...) that jobs store on the machine."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, JsonValue, model_validator

from orangecontrib.cloud.protocol.errors import ErrorResponse
from orangecontrib.cloud.protocol.projections import Projection
from orangecontrib.cloud.protocol.self_organizing_map import LARGEST_SIDE, SMALLEST_SIDE
from orangecontrib.cloud.protocol.tables import TableInfo

__all__ = [
    "CorrelationsParams",
    "DBSCANParams",
    "HeatMapParams",
    "JobInfo",
    "JobKind",
    "JobRequest",
    "JobResult",
    "JobState",
    "KDistancesParams",
    "LoadModelRequest",
    "LouvainParams",
    "NeighborGraphParams",
    "NeighborsParams",
    "ObjectInfo",
    "ObjectKind",
    "ObjectList",
    "OutliersParams",
    "OverlapsParams",
    "OverlapsResult",
    "PCAParams",
    "PermuteParams",
    "PermuteResult",
    "PlotScoresParams",
    "ProjectParams",
    "ProjectResult",
    "SOMColorsParams",
    "SOMParams",
    "ValidateParams",
    "ValidateResult",
]


class JobState(str, Enum):
    """Where a job is in its life."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def finished(self) -> bool:
        """True once the job is done, failed or cancelled."""
        return self in (JobState.DONE, JobState.FAILED, JobState.CANCELLED)


class JobKind(str, Enum):
    """Known job kinds.

    ``POST /v1/jobs`` accepts the kinds from ``fit`` to ``sleep``; the table
    endpoints create the jobs after it.
    The machine may register more kinds, so job models hold the kind as a
    plain string.
    """

    FIT = "fit"
    EVALUATE = "evaluate"
    VALIDATE = "validate"  #: scores of learners on their training data and on other rows
    PERMUTE = "permute"  #: the same for a learner on tables with a shuffled target
    PREDICT = "predict"
    KMEANS = "kmeans"
    TSNE = "tsne"
    DISTANCES = "distances"
    HCLUST = "hclust"
    MDS = "mds"
    RANK = "rank"
    SCORE_PLOTS = "score_plots"  #: which combinations of columns make informative plots
    HEAT_MAP = "heat_map"  #: what Orange's Heat Map draws: rows or their clusters, and trees
    PROJECT = "project"  #: a projection into a plane: LDA, PCA, Radviz or FreeViz
    PCA = "pca"  #: the principal components of all features
    CORRELATIONS = "correlations"  #: the correlations between numeric columns
    OUTLIERS = "outliers"  #: which rows are outliers
    NEIGHBORS = "neighbors"  #: how far each row is from the nearest reference row
    K_DISTANCES = "k_distances"  #: how far each row's kth nearest row is
    DBSCAN = "dbscan"  #: the clusters that DBSCAN finds
    NEIGHBOR_GRAPH = "neighbor_graph"  #: which rows have many of their nearest rows in common
    LOUVAIN = "louvain"  #: the communities in such a graph
    MANIFOLD = "manifold"  #: places the rows in a few dimensions (Manifold Learning)
    SOM = "som"  #: trains a self-organizing map
    SOM_COLORS = "som_colors"  #: how many rows of its cells have each value of a column
    OVERLAPS = "overlaps"  #: how many rows tables have in common (a Venn diagram)
    ORDER_DISTANCES = "order_distances"  #: sorts the items of a distance matrix by clustering
    SELECT_DISTANCES = "select_distances"  #: the distances between some of the items
    TRANSFORM_DISTANCES = "transform_distances"  #: normalized or inverted distances
    LOAD_DISTANCES = "load_distances"  #: a distance matrix from a file
    EXPORT_DISTANCES = "export_distances"  #: a distance matrix as a file
    SLEEP = "sleep"  #: test operation: sleeps, reports progress, can fail
    LOAD_TABLE = "load_table"
    LOAD_TABLE_FILE = "load_table_file"  #: a table from the add-on's computer
    LOAD_MODEL = "load_model"  #: a model from the add-on's computer
    WRITE_TABLE_FILE = "write_table_file"  #: a whole table, to download
    EXPORT_TABLE = "export_table"  #: a table as a file for other programs
    SEND_FILE = "send_file"  #: a file that a job wrote, to storage
    DERIVE = "derive"


class ObjectKind(str, Enum):
    """What a stored object is."""

    MODEL = "model"
    DISTANCES = "distances"
    RESULTS = "results"  #: Orange evaluation ``Results``
    TABLE = "table"  #: a small, local Orange ``Table`` (e.g. centroids)
    STATS = "stats"
    OTHER = "other"


class ObjectInfo(BaseModel):
    """A Python object stored on the machine, downloadable as a pickle."""

    id: str
    kind: ObjectKind
    #: Qualified class name, e.g. ``Orange.classification.RandomForestModel``.
    type: str
    #: Size of the pickle, so the add-on can warn before large downloads.
    size_bytes: int | None = None
    #: Array shape, for distance matrices.
    shape: list[int] | None = None
    description: str = ""
    #: For models from the add-on's computer (``POST /v1/models``): the request's
    #: ``content_key``.
    content_key: str | None = None
    created_at: datetime


class ObjectList(BaseModel):
    """``GET /v1/objects``."""

    objects: list[ObjectInfo] = Field(default_factory=list)


class LoadModelRequest(BaseModel):
    """``POST /v1/models``: keep an Orange model from the add-on's computer on the machine.
    The uploaded file is its pickle, and goes when it is read."""

    #: ID from ``POST /v1/uploads``.
    upload_id: str
    #: The model's name, for messages.
    name: str
    #: Names the model by its contents, so that the add-on finds it when it has the same
    #: model again.
    content_key: str = Field(min_length=1, max_length=128)


class JobRequest(BaseModel):
    """``spec`` part of ``POST /v1/jobs``.

    Other parts of the multipart body are pickles, named in ``parts``.
    """

    kind: str
    #: Named references to things already on the machine: table IDs, object
    #: IDs, or lists of them (e.g. several models).
    inputs: dict[str, str | list[str]] = Field(default_factory=dict)
    #: Options of the operation, as JSON.
    params: dict[str, JsonValue] = Field(default_factory=dict)
    #: Names of the pickle parts sent with the request, e.g. ``["learners"]``.
    parts: list[str] = Field(default_factory=list)


class ValidateParams(BaseModel):
    """The ``params`` of a ``validate`` job, whose part ``learners`` is a list of learners.
    Its values are a :class:`ValidateResult`."""

    #: The folds of the cross-validation.
    folds: int = Field(default=7, ge=2)
    #: What the job's status and errors call the learners; ``None``: their own names.
    names: list[str] | None = None
    #: As for ``evaluate``: if learners of CN2 Rule Induction take longer than this
    #: (seconds), the job only says so.
    most_seconds: float | None = Field(default=None, ge=0)


class ValidateResult(BaseModel):
    """The values of a ``validate`` job's result. While it runs, its :attr:`JobInfo.values`
    has the ``scores`` so far."""

    #: The rows with a target value: the others aren't used.
    rows: int
    rows_without_target: int = 0
    #: Orange's scorer: ``AUC`` for a categorical target, ``R2`` for a numeric one.
    scorer: str
    #: For each learner, trained and scored on all rows, and cross-validated; ``None`` where
    #: a score can't be computed. While the job runs, ``None`` for a learner that isn't done.
    scores: list[tuple[float | None, float | None] | None]
    #: How the parts ran, as for ``evaluate``.
    parts: int
    parallel: int
    threads_per_part: int
    part_memory_bytes: list[int]
    parts_run_again: int


class PermuteParams(BaseModel):
    """The ``params`` of a ``permute`` job, whose part ``learner`` is a learner. Its values are
    a :class:`PermuteResult`."""

    #: How often the target is shuffled for each score: 0 for the target as it is, and 5 for
    #: the one that the fourth one is shuffled to. The same number gives the same target in
    #: every job, that of Orange's Permutation Plot.
    permutations: list[Annotated[int, Field(ge=0, le=100_000)]] = Field(min_length=1)
    #: The folds of the cross-validation.
    folds: int = Field(default=7, ge=2)
    #: As for ``evaluate``.
    most_seconds: float | None = Field(default=None, ge=0)


class PermuteResult(ValidateResult):
    """The values of a ``permute`` job's result: those of a ``validate`` job, for the
    permutations instead of the learners. While it runs, its :attr:`JobInfo.values` has the
    ``scores`` so far, all ``correlations`` and ``expected_seconds``: about how long the parts
    take in all."""

    #: For each permutation, how much its target is like the true one: Spearman's rank
    #: correlation in percent, without its sign.
    correlations: list[float]


class PlotScoresParams(BaseModel):
    """The ``params`` of a ``score_plots`` job. A job scores the combinations of columns
    from ``first`` on, for about ``seconds`` and at most ``limit`` of them; the next one
    goes on after its scores."""

    #: The widget whose scores they are: Orange's Mosaic Display, Sieve Diagram, Linear
    #: Projection or Radviz.
    plot: Literal["mosaic", "sieve", "linear_projection", "radviz"]
    #: The columns to combine, as in :class:`~.tables.StatsRequest`.
    columns: list[int] = Field(min_length=1)
    #: How many combinations earlier jobs have scored.
    first: int = Field(default=0, ge=0)
    seconds: float = Field(default=1.0, ge=0)
    limit: int = Field(default=2000, ge=1)
    #: Combinations with more combinations of values than this (four for a numeric
    #: column) can't be drawn, and aren't scored.
    max_cells: int = Field(default=20_000, ge=1)
    #: The least and the most columns of a mosaic or a projection.
    least: int = Field(default=1, ge=1)
    most: int = Field(default=4, ge=1)
    #: The column that colours the mosaic or the projection.
    color: int | None = None
    #: ``linear_projection``: how the anchors are found.
    placement: Literal["circular", "lda", "pca"] = "circular"
    #: Put the columns into Orange's order first (not for ``sieve``). The result has it, for
    #: the next job.
    sort: bool = False

    @model_validator(mode="after")
    def _up_to_four_columns_in_a_mosaic(self) -> PlotScoresParams:
        if self.plot == "mosaic" and self.most > 4:
            raise ValueError("a mosaic has at most 4 columns")
        return self


class HeatMapParams(BaseModel):
    """The ``params`` of a ``heat_map`` job. Columns are indices as in
    :class:`~.tables.StatsRequest`. Its result is a :class:`~.heat_map.HeatMap`."""

    #: The numeric features to draw.
    columns: list[int] = Field(min_length=1)
    #: Merge the rows into ``clusters`` clusters by k-means. A table with more rows than
    #: ``max_rows``, or more values than ``max_values``, is merged anyway.
    merge: bool = False
    clusters: int = Field(default=50, ge=2)
    max_rows: int = Field(default=20_000, ge=1)
    max_values: int = Field(default=5_000_000, ge=1)
    #: The categorical column that splits the rows; not with merged rows.
    split_by: int | None = None
    #: Groups of the ``columns``, for columns that are split; ``None``: all in one.
    column_groups: list[list[int]] | None = None
    #: At most this many groups of rows times groups of columns.
    max_parts: int = Field(default=1000, ge=1)
    #: Order the rows and the columns of each group by hierarchical clustering:
    #: 0: no, 1: yes, 2: also with the optimal order of the leaves.
    row_clustering: int = Field(default=0, ge=0, le=2)
    column_clustering: int = Field(default=0, ge=0, le=2)
    #: Columns that annotate the rows with text and with a colour.
    text: int | None = None
    color: int | None = None


class ProjectParams(BaseModel):
    """The ``params`` of a ``project`` job. Columns are indices as in
    :class:`~.tables.StatsRequest`. Its result is a :class:`ProjectResult`."""

    method: Literal["lda", "pca", "radviz", "freeviz"]
    columns: list[int] = Field(min_length=1)
    #: The target of ``lda`` (categorical) and ``freeviz`` (categorical or numeric).
    target: int | None = None
    #: ``freeviz``: optimize for about this long; 0: only scale the columns.
    seconds: float = Field(default=0.0, ge=0)
    #: ``freeviz``: go on from this projection, which an earlier job gave (its anchors may
    #: have been moved); ``None``: from anchors on a circle.
    start: Projection | None = None
    #: ``freeviz``: how many iterations led to ``start``, and where the anchors were
    #: (``[x, y]`` per column) when that was last a multiple of ten.
    iteration: int = Field(default=0, ge=0)
    ten_before: list[tuple[float, float]] | None = None
    #: ``freeviz``: how strong the attraction is, compared to the repulsion; ``None``: as
    #: the forces are.
    gravity: float | None = Field(default=None, gt=0)


class ProjectResult(BaseModel):
    """The values of a ``project`` job's result."""

    projection: Projection
    #: ``freeviz``: for the next job, as in :class:`ProjectParams`.
    iteration: int = 0
    ten_before: list[tuple[float, float]] | None = None
    #: ``freeviz``: the farthest that an anchor moved, along an axis, in the last ten
    #: iterations that this job counted to the end; ``None`` if it didn't.
    moved: float | None = None
    #: ``freeviz``: the anchors have come to rest.
    done: bool = False
    #: ``freeviz``: whether the forces were computed for each two rows. Of more rows, those
    #: of far groups are computed together (``server/ops/pair_forces.py``).
    every_pair: bool = True


class PCAParams(BaseModel):
    """The ``params`` of a ``pca`` job, whose result is the object ``components``, a
    :class:`~.principal_components.PrincipalComponents`."""

    #: At most this many components: there are no more than rows or columns.
    components: int = Field(default=100, ge=1)
    #: Divide each column by its standard deviation, but for times.
    normalize: bool = True


class CorrelationsParams(BaseModel):
    """The ``params`` of a ``correlations`` job, whose result is the object
    ``correlations``, a :class:`~.correlations.Correlations`."""

    method: Literal["pearson", "spearman"] = "pearson"
    #: A missing value counts as the column's mean. Else a pair of columns is compared on
    #: the rows that have values in both.
    impute: bool = True
    #: Only the pairs with this column, as an index into the table's domain.
    feature: int | None = None
    #: At most this many pairs, the strongest ones. A million, all of 1,414 columns, are
    #: 32 MB to send, and the widget lists them in 0.1 s.
    limit: int = Field(default=1_000_000, ge=1)


class OutliersParams(BaseModel):
    """The ``params`` of an ``outliers`` job: one of the methods of Orange's Outliers, and the
    parameters of its learner. The result is the object ``outliers``, a
    :class:`~.outliers.FoundOutliers`, which stays on the machine for the recipes of
    :mod:`~.recipes.outliers`."""

    method: Literal["svm", "covariance", "lof", "isolation_forest"]
    #: About how many of the rows are outliers, as a share; not for ``svm``.
    contamination: float = Field(default=0.1, gt=0, le=0.5)
    #: ``svm``: at most this share of the rows is outside, and the kernel's coefficient.
    nu: float = Field(default=0.5, gt=0, le=1)
    gamma: float = Field(default=0.01, gt=0)
    #: ``covariance``: the share of the rows that are certainly no outliers; ``None``: half.
    support_fraction: float | None = Field(default=None, gt=0, le=1)
    #: ``lof``: how many of the nearest rows a row is compared with, and by which distance.
    n_neighbors: int = Field(default=20, ge=1)
    metric: Literal["euclidean", "manhattan", "cosine", "jaccard", "hamming", "minkowski"] = (
        "euclidean"
    )
    #: ``covariance`` and ``isolation_forest``: the seed; ``None``: a random one.
    random_state: int | None = Field(default=None, ge=0)
    #: A job that would take longer than this finds nothing, and only says how long: the
    #: value ``expected_seconds``.
    most_seconds: float | None = Field(default=None, ge=0)


class NeighborsParams(BaseModel):
    """The ``params`` of a ``neighbors`` job, whose inputs are the tables ``data`` and
    ``reference``. The result is the object ``distances``, a
    :class:`~.neighbors.ReferenceDistances`, which stays on the machine for the recipe of
    :mod:`~.recipes.neighbors`."""

    metric: Literal[
        "euclidean",
        "manhattan",
        "cosine",
        "mahalanobis",
        "hamming",
        "pearson",
        "pearson_absolute",
        "spearman",
        "spearman_absolute",
        "jaccard",
    ] = "euclidean"
    #: ``euclidean`` and ``manhattan``: divide each numeric feature by its deviation.
    normalize: bool = False
    #: As in :class:`OutliersParams`.
    most_seconds: float | None = Field(default=None, ge=0)


class KDistancesParams(BaseModel):
    """The ``params`` of a ``k_distances`` job: how Cloud DBSCAN compares the rows. The result is
    the object ``neighbors``, which stays on the machine for ``dbscan`` jobs, and the values of
    the plot of the distances."""

    metric: Literal["euclidean", "manhattan", "cosine"] = "euclidean"
    #: Normalize the features first.
    normalize: bool = True
    #: How many rows a core row has within the distance, itself included.
    min_samples: int = Field(default=4, ge=1)
    #: As in :class:`OutliersParams`.
    most_seconds: float | None = Field(default=None, ge=0)


class DBSCANParams(BaseModel):
    """The ``params`` of a ``dbscan`` job, whose input is the object ``neighbors`` of a
    ``k_distances`` job. The result is the object ``clusters``, a
    :class:`~.clusters.FoundClusters`, which stays on the machine for the recipe of
    :mod:`~.recipes.clusters`."""

    #: The distance within which rows are neighbors.
    eps: float = Field(gt=0)
    #: As in :class:`OutliersParams`.
    most_seconds: float | None = Field(default=None, ge=0)


class NeighborGraphParams(BaseModel):
    """The ``params`` of a ``neighbor_graph`` job: how Cloud Louvain Clustering compares the rows.
    The result is the object ``graph``, which stays on the machine for ``louvain`` jobs."""

    metric: Literal["euclidean", "manhattan", "cosine"] = "euclidean"
    #: Normalize the features first.
    normalize: bool = True
    #: Compare this many principal components of the rows; ``None``: their features.
    components: int | None = Field(default=25, ge=1)
    #: With how many of its nearest rows each row is connected, itself included. At most as
    #: many as in Orange: the machine counts common ones in a byte.
    neighbors: int = Field(default=30, ge=1, le=200)
    #: As in :class:`OutliersParams`.
    most_seconds: float | None = Field(default=None, ge=0)


class LouvainParams(BaseModel):
    """The ``params`` of a ``louvain`` job, whose input is the object ``graph`` of a
    ``neighbor_graph`` job. The result is as that of :class:`DBSCANParams`."""

    resolution: float = Field(default=1.0, ge=0)
    #: As in :class:`OutliersParams`.
    most_seconds: float | None = Field(default=None, ge=0)


class ManifoldParams(BaseModel):
    """The ``params`` of a ``manifold`` job: one of the methods of Orange's Manifold Learning, and
    its parameters. The result is the object ``embedding``, an array with a row for each row of
    the table and a column for each component, which stays on the machine for the recipe of
    :mod:`~.recipes.embedding`."""

    method: Literal["tsne", "mds", "isomap", "lle", "spectral"]
    n_components: int = Field(default=2, ge=1, le=10)
    #: ``tsne`` and ``mds``: the positions that the search begins with.
    initialization: Literal["pca", "random"] = "pca"
    #: ``tsne``: how the rows are compared, about how many near rows count, and the search.
    metric: Literal["euclidean", "manhattan", "chebyshev", "jaccard"] = "euclidean"
    perplexity: float = Field(default=30, ge=1, le=100)
    early_exaggeration: float = Field(default=12, ge=1, le=100)
    learning_rate: float = Field(default=200, ge=1, le=1000)
    #: ``tsne``, ``mds`` and ``lle``: at most this many iterations.
    max_iter: int = Field(default=1000, ge=1, le=10_000)
    #: ``isomap`` and ``lle``: the nearest rows that a row is connected with.
    n_neighbors: int = Field(default=5, ge=1, le=100)
    #: ``lle``: how these describe the row.
    lle_method: Literal["standard", "modified", "hessian", "ltsa"] = "standard"
    #: ``spectral``: which rows are connected.
    affinity: Literal["nearest_neighbors", "rbf"] = "nearest_neighbors"
    #: As in :class:`OutliersParams`.
    most_seconds: float | None = Field(default=None, ge=0)


class SOMParams(BaseModel):
    """The ``params`` of a ``som`` job, the settings of Orange's Self-Organizing Map. The result
    is the object ``map``, a :class:`~.self_organizing_map.TrainedMap`, which stays on the
    machine for the recipe of :mod:`~.recipes.map_cells` and for ``som_colors`` jobs."""

    #: The columns and rows of the map; ``None`` for both: as many as Orange proposes for the
    #: number of rows.
    size_x: int | None = Field(default=None, ge=SMALLEST_SIDE, le=LARGEST_SIDE)
    size_y: int | None = Field(default=None, ge=SMALLEST_SIDE, le=LARGEST_SIDE)
    #: The cells are hexagons, or else squares.
    hexagonal: bool = True
    #: What the training begins with: the rows' principal components, or random numbers.
    initialization: Literal["pca", "random"] = "pca"
    #: Of the random numbers.
    seed: int = Field(default=0, ge=0, lt=2**32)
    #: As in :class:`OutliersParams`.
    most_seconds: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _both_sides(self) -> SOMParams:
        if (self.size_x is None) != (self.size_y is None):
            raise ValueError("'size_x' and 'size_y' go together")
        return self


class SOMColorsParams(BaseModel):
    """The ``params`` of a ``som_colors`` job, whose inputs are the table ``data`` and the object
    ``map`` of a ``som`` job. The result is the object ``colors``, a
    :class:`~.self_organizing_map.CellColors`."""

    #: A categorical or numeric column, as an index in the table's domain.
    column: int


class OverlapsParams(BaseModel):
    """The ``params`` of an ``overlaps`` job, whose input ``tables`` is a list of one to
    five tables. Its result is an :class:`OverlapsResult`."""

    #: What makes rows of two tables the same: the ``identity`` that rows keep in all tables
    #: made from the same loaded table, ``equality`` of all values, or the same text in the
    #: ``column``.
    by: Literal["identity", "equality", "column"] = "identity"
    #: The name of the text column that all tables have.
    column: str | None = None

    @model_validator(mode="after")
    def _column_to_match_by(self) -> OverlapsParams:
        if (self.by == "column") != (self.column is not None):
            raise ValueError("'column' goes with 'by': 'column', and only with that")
        return self


class OverlapsResult(BaseModel):
    """The values of an ``overlaps`` job's result."""

    #: The number of different rows (IDs, values or texts) in each region of a Venn diagram:
    #: number 5, for example, has those that the first and the third table have (bits 0 and
    #: 2), and no other one. Number 0 has none.
    counts: list[int]
    #: The rows of each table; by a column, those with a text in it.
    rows: list[int]


class JobInfo(BaseModel):
    """State of a job: ``GET /v1/jobs/{id}`` and the answer to every call
    that starts or cancels one."""

    id: str
    kind: str
    state: JobState
    #: From 0 to 1.
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    #: Short human-readable status, e.g. ``"Fold 3 of 10"``.
    status: str = ""
    #: Set when the job failed or was cancelled; its message says why, e.g.
    #: that the machine cancelled it because Orange had been silent too long.
    error: ErrorResponse | None = None
    #: What a job that finds one thing after the other (``validate``, ``permute``) has found so
    #: far, as in :attr:`JobResult.values`.
    values: dict[str, JsonValue] = Field(default_factory=dict)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobResult(BaseModel):
    """``GET /v1/jobs/{id}/result`` of a finished job.

    Large outputs stay on the machine and are referenced here: tables (fetch
    rows or the domain from the table endpoints) and objects (download
    the pickle from ``GET /v1/objects/{id}``).
    """

    job_id: str
    kind: str
    tables: dict[str, TableInfo] = Field(default_factory=dict)
    objects: dict[str, ObjectInfo] = Field(default_factory=dict)
    #: Small JSON results, e.g. scores or silhouette values.
    values: dict[str, JsonValue] = Field(default_factory=dict)
    runtime_seconds: float | None = None
