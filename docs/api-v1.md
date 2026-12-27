# API v1

The add-on talks to its cloud machine only through this HTTP API. The machine runs it with FastAPI over HTTPS on port 8443; Dask and everything else on the machine stays private.

The models named below are Pydantic models in [`orangecontrib/cloud/protocol/`](../orangecontrib/cloud/protocol/), which both the add-on and the server import: errors in `errors.py`, the machine's info in `machine.py`, uploads, tables and statistics in `tables.py`, jobs and stored objects in `jobs.py`, and the version, headers and content types in `wire.py`. The list of endpoints in `endpoints.py`, `ENDPOINTS`, is the reference; this page explains it.

The table endpoints that replay recorded steps and compute statistics (`derive`, `stats`), and the inputs and options of each job kind, can change in any release of the add-on. The add-on and the machine always run the same version, so only code that calls the API by itself has to follow.

## Conventions

- Every path starts with `/v1` (`API_PREFIX`). An incompatible change gets a new prefix. `GET /v1/info` reports `api_version`; the add-on refuses to work with a machine whose API version or `orange3-cloud` version differs from its own (error `version_mismatch`).
- JSON bodies use `Content-Type: application/json`. Times are ISO 8601 in UTC. Sizes are in bytes and durations in seconds.
- IDs (tables, jobs, objects, uploads, downloads) are opaque strings chosen by the machine.

## Auth

Every request carries the machine's token:

```
Authorization: Bearer <token>
```

Each machine gets its own random token when it starts. A missing or wrong token gets `401` with the error code `unauthorized`. Requests go over HTTPS with a self-signed certificate that the add-on generates for the machine and trusts exclusively.

## Errors

Every error response, whatever the status, has a JSON body (`ErrorResponse`):

```json
{"code": "not_found", "message": "No table with ID 't-42'.", "remote_traceback": null}
```

`remote_traceback` holds the formatted Python traceback from the machine when an exception caused the error, so the add-on can show it.

| `code` | HTTP status | Meaning |
|---|---|---|
| `bad_request` | 400 | Malformed request or invalid parameters. |
| `unauthorized` | 401 | Missing or wrong token. |
| `not_found` | 404 | Unknown endpoint, table, job, object, upload or download. Also a derived table that the machine dropped to make room: derive it again (see `derive`). |
| `conflict` | 409 | The request doesn't fit the current state, e.g. the result of a job that hasn't finished. |
| `version_mismatch` | 409 | API or package versions of the add-on and the machine don't match. |
| `cancelled` | 409 | The job was cancelled. |
| `payload_too_large` | 413 | The request would need more than the machine can hold, e.g. a distance matrix bigger than its memory. |
| `job_failed` | 500 | The operation raised an exception. |
| `worker_crashed` | 500 | The process that runs jobs crashed for a reason other than memory, e.g. a segfault in a compiled library. The message names the signal or exit code; `remote_traceback` has the last lines of the process's log. Tables and objects in memory were lost. |
| `internal` | 500 | Anything else that went wrong on the machine. |
| `out_of_memory` | 507 | The machine ran out of memory. The message is "The machine ran out of memory. Choose a larger machine size." |
| `shutting_down` | 503 | The machine is shutting down. |
| `unsupported_step` | 422 | A recorded step can't be replayed on all rows, for example because it learned its settings from the add-on's placeholder row. The message names the column and what to do instead (see `derive`). |

A failed or cancelled job has the same object in its `error` field (see **Jobs**).

## Payloads

Orange objects (learners, domains, filters, models, evaluation results, pages of table rows) travel as Python pickles. The add-on and the machine run the same versions of Python and every package (Python can differ in the last part of its version, see `GET /v1/info`), so pickles load the same on both sides.

Pickles never go inside JSON. Each one has its own body:

- `Content-Type: application/octet-stream`
- `X-Orange-Cloud-Payload: pickle`

The receiver unpickles a body only if it carries that header. Pickles use protocol 5.

Both sides pickle with `dumps` and unpickle with `loads` (in `protocol/pickles.py`), never with plain `pickle`. Its pickler handles two kinds of Orange objects that plain `pickle` can't, and one it would copy:

- the operators of row filters (`FilterContinuous.Type`, `FilterString.Type`), Enums that Orange defines inside a class, travel as the class attribute that holds them,
- Feature Constructor's `FeatureFunc`, `MappingTransformCast` and `DateTimeCast`, Create Class's `ValueFromStringSubstring` and `ValueFromDiscreteSubstring`, Split's `SplitColumnOneHot`, `SplitColumnCounts`, `OneHotStrings`, `CountStrings` and `DiscreteEncoding`, and Preprocess's `_NoneDisc` ("Remove numeric features"), travel by name. Their modules are Orange's widget modules, which import Qt, and the machine has no Qt, so the machine rebuilds them as its own stand-ins (`server/expressions.py`, `server/preprocessors.py`, `protocol/recipes/split.py`) that do the same. The add-on does so too for Split's classes where an older Orange has no Split. The stand-ins pickle as Orange's classes again, so the add-on gets Orange's own objects back.
- Other classes of Orange's widget modules (`Orange.widgets.*`) that the receiver can't import unpickle as `protocol.pickles.Unavailable` objects that keep their state and the class name. The machine refuses a step that uses one, naming the column; they can't compute or be pickled again. Such a class itself (Orange's Create Instance marks its column with its own) comes back to the add-on as the class.
- Orange's `DistMatrix` travels as a plain array plus its `row_items`, `col_items` and `axis`, because `DistMatrix.__reduce__` copies the values (gigabytes for a large matrix, also when the machine measures an object's `size_bytes`).

A pickle part of a job may also refer to the columns of the job's input tables instead of carrying copies: the persistent ID `("ref", <input name>, <position>)` stands for column `<position>` of `domain.variables + domain.metas` of the input table named `<input name>` (`refs` in `dumps`/`loads`). An unknown reference fails the job.

**Requests** that send pickles are `multipart/form-data`:

- a part named `spec`, with `Content-Type: application/json`, holding the endpoint's JSON model,
- one part per pickled object, with the two headers above, named as the endpoint says (for example `steps`, or the names listed in a job's `parts`). Pickle parts are file parts: their `Content-Disposition` has a `filename` (any, e.g. the part name), because only file parts keep their own headers.

A list of objects, such as several learners, is sent as one pickled list in one part.

**Responses** that return a pickle return it as the whole body, with the two headers above. One response carries one object.

**File uploads and downloads** (`POST /v1/uploads`, `GET /v1/downloads/{id}`) are raw `application/octet-stream` bodies without the payload header: they are data files, never unpickled.

Unpickling runs code, so the machine accepts pickles only from requests with its token, and the add-on only from its own machine over the pinned certificate.

## Jobs

Anything slow runs as a job: loading a table, replaying recorded steps, and everything started with `POST /v1/jobs`. An endpoint that starts a job answers `202 Accepted` with a `JobInfo`:

```json
{
  "id": "j-7", "kind": "evaluate", "state": "running",
  "progress": 0.3, "status": "Fold 3 of 10", "error": null, "values": {},
  "created_at": "2026-11-19T10:00:00Z", "started_at": "2026-11-19T10:00:01Z", "finished_at": null
}
```

- `state` (`JobState`): `queued` → `running` → one of `done`, `failed`, `cancelled`.
- `progress`: from 0 to 1.
- `status`: a short text for the widget's status line.
- `error`: an `ErrorResponse` when the job failed (`job_failed`, `out_of_memory`, `worker_crashed`) or was cancelled (`cancelled`).
- `values`: what a job that finds one thing after the other has found so far (only `validate` and `permute`; `{}` for the others). It stays there when the job fails or is cancelled.

The add-on polls `GET /v1/jobs/{id}` until the state is final, then reads `GET /v1/jobs/{id}/result` (`JobResult`):

- `job_id` and `kind`: the job's ID and kind,
- `tables`: new tables on the machine, by output name, as `TableInfo`,
- `objects`: stored objects (models, distance matrices, evaluation results), by output name, as `ObjectInfo`, downloadable with `GET /v1/objects/{id}`,
- `values`: small JSON results such as scores,
- `runtime_seconds`: the job's own time on the machine. Time it spent waiting for another job isn't in it: a `derive` job waits while another one replays steps, and that job's runtime counts that time.

Large results stay on the machine; the result only references them. Asking for the result of a job that hasn't finished gives `409 conflict`; of a failed or cancelled job, the job's error.

**Jobs nobody waits for.** With an idle timeout, the machine cancels its queued and running jobs when it hasn't had any request (`GET /v1/info` included) for that long, for example after Orange crashed or while the laptop slept. Each job's `error` is then `cancelled`, with the message "The machine cancelled the job: Orange hadn't been in touch for 30 minutes." The add-on reads `/v1/info` every 30 seconds while it is connected and polls the jobs it waits for, so this doesn't happen while Orange runs. Without an idle timeout, jobs aren't cancelled this way.

**Out of memory and crashes.** The machine runs jobs in one worker process with a memory limit, and keeps tables and stored objects in that process's memory. A job that allocates more than the machine can give fails with `out_of_memory`. If the worker as a whole goes over its limit, the machine restarts it: every job that was running fails with `out_of_memory`, and the tables and objects in memory are lost (their IDs then give `404`). The same happens when the system's out-of-memory killer stops the worker. If the worker dies for any other reason, such as a crash in a compiled library, running jobs fail with `worker_crashed` instead, with the same loss of tables and objects. The API server itself keeps running and restarts the worker.

## Endpoints

| Endpoint | Request | Response | Job |
|---|---|---|---|
| `GET /v1/info` | | `InfoResponse` | |
| `POST /v1/shutdown` | | `ShutdownResponse` | |
| `POST /v1/uploads` | raw file, query `UploadParams` | `UploadInfo` | |
| `POST /v1/tables` | `TableCreateRequest` | `JobInfo` | yes |
| `POST /v1/tables/file` | multipart: `TableFileRequest` + `columns` | `JobInfo` | yes |
| `GET /v1/tables` | | `TableList` | |
| `GET /v1/tables/{id}` | | `TableInfo` | |
| `GET /v1/tables/{id}/domain` | query `DomainParams` | pickled `Domain` | |
| `GET /v1/tables/{id}/rows` | query `RowsParams` | pickled `Table` | |
| `POST /v1/tables/{id}/derive` | multipart: `DeriveRequest` + `steps` | `JobInfo` | yes |
| `POST /v1/tables/{id}/stats` | `StatsRequest` | pickle | |
| `POST /v1/tables/{id}/file` | | `JobInfo` | yes |
| `POST /v1/tables/{id}/export` | `ExportRequest` | `JobInfo` | yes |
| `DELETE /v1/tables/{id}` | | `DeleteResponse` | |
| `GET /v1/downloads/{id}` | | raw file | |
| `POST /v1/downloads/{id}/send` | `SendFileRequest` | `JobInfo` | yes |
| `DELETE /v1/downloads/{id}` | | `DeleteResponse` | |
| `POST /v1/jobs` | multipart: `JobRequest` + pickles | `JobInfo` | yes |
| `GET /v1/jobs/{id}` | | `JobInfo` | |
| `GET /v1/jobs/{id}/result` | | `JobResult` | |
| `DELETE /v1/jobs/{id}` | | `JobInfo` | |
| `GET /v1/objects` | | `ObjectList` | |
| `GET /v1/objects/{id}` | | pickle | |
| `GET /v1/objects/{id}/info` | | `ObjectInfo` | |
| `DELETE /v1/objects/{id}` | | `DeleteResponse` | |
| `POST /v1/models` | `LoadModelRequest` | `JobInfo` | yes |
| `POST /v1/distances` | `LoadDistancesRequest` | `JobInfo` | yes |
| `GET /v1/distances/{id}` | | `MatrixInfo` | |
| `POST /v1/distances/{id}/cells` | `CellsRequest` | pickle | |
| `POST /v1/distances/{id}/export` | `ExportDistancesRequest` | `JobInfo` | yes |

### Machine

#### `GET /v1/info`

Returns `InfoResponse`:

- `api_version`, `server_version` (the machine's `orange3-cloud`),
- `python_version` (installed on the machine) and `python_version_requested` (the user's, from the EnvironmentSpec; `null` if unknown). They differ when uv has no build of the user's exact version: the machine then installs the newest release of the same minor version, so a request for 3.11.2 gets the newest 3.11. Releases within a minor version only fix bugs, so pickles still load the same,
- `packages`: installed packages and their versions,
- `install_failures`: optional packages from the user's environment that failed to install at boot (`name`, `version`, `error`),
- `machine`, `cpu_count`,
- memory: `memory_total_bytes`, `memory_free_bytes` (available for new work, with the memory of the derived tables, at most: the machine drops them when work needs it, see `derive`), `memory_tables_bytes` (held by stored tables); disk: `disk_total_bytes`, `disk_free_bytes`,
- `uptime_seconds`, `idle_seconds` (since the last request or running job; `GET /v1/info` itself doesn't count, so polling it doesn't keep the machine alive, though it keeps running jobs from being cancelled),
- limits: `idle_timeout_seconds` (also how long the machine waits for any request before it cancels its jobs) and `max_lifetime_seconds` (`null`: off); the time left until the idle shutdown, `idle_time_left_seconds` (`null` while jobs are queued or running), and until the end of the lifetime, `lifetime_left_seconds`; and `time_left_seconds`, the smaller of the two, until the machine shuts down by itself,
- `jobs_running`, `jobs_queued`.

#### `POST /v1/shutdown`

Shuts the machine down after answering. Returns `ShutdownResponse`. Locally the container exits; on a cloud the VM powers off (Google Cloud, AWS) or deallocates itself (Azure).

The machine also shuts down by itself, the same way, after the idle timeout (no requests and no queued or running jobs; default 30 minutes) or at the end of its maximum lifetime (default 12 hours, even with jobs running). Running jobs are cancelled. Jobs keep the machine running only while the add-on is in touch: after an idle timeout without any request, the machine cancels them (see "Jobs nobody waits for"), and the idle shutdown follows one idle timeout later.

### Uploads

#### `POST /v1/uploads`

Streams a file to the machine's disk. Used in local mode; on a cloud, Cloud File and Cloud Upload upload files to the cloud's storage instead, and they are loaded from there (from `gs://` on Google Cloud, through a signed `https://` link on AWS and Azure).

- Query: `UploadParams`: `filename`, whose extension tells the format (`.csv`, `.csv.gz`, `.parquet`, ...).
- Body: the raw file, `application/octet-stream`, no payload header.
- Returns `UploadInfo`: `id`, `filename`, `size_bytes`, `created_at`.
- The file stays on the machine's disk until the machine stops, so it can be loaded again (for example with other column roles). A body bigger than the free disk space is refused with `payload_too_large`.

### Tables

A table is an Orange `Table` held in the machine's memory. The add-on refers to it by ID.

#### `POST /v1/tables`

Loads a CSV or Parquet file (optionally `.gz`), or several files with the same columns, into a table. Runs as a job of kind `load_table`; its result has the new table under `tables["table"]`.

`TableCreateRequest`:

- exactly one of `uri`, `uris` and `upload_id` (from `POST /v1/uploads`). `uri` is `gs://bucket/path` (read with the machine's Google credentials), `https://...` (or `http://...`), or an absolute path on the machine's own disk (`/path` or `file:///path`). `uris` is a list of 1 to 1,000 such locations, all CSV or all Parquet, loaded one after the other into one table (see "Several files" below),
- `format`: `csv` or `parquet`, or `null` to use the file extension (`.csv`, `.tsv`, `.tab`, `.txt`, `.parquet`, `.pq`, each optionally followed by `.gz`),
- `name`: defaults to the file name without its extensions (for `uris`, the first file's, followed by "and N more"),
- `columns`: optional `ColumnSpec` overrides of the inferred domain: `name`, `role` (`feature`, `target`, `meta`, `skip`) and `type` (`numeric`, `categorical`, `text`, `datetime`),
- `copy_first` (default `false`): copy an `http(s)://` file to the machine's disk with one request, then read it from there. Cloud File sets it for a signed link that the provider made for a file in its storage (e.g. `s3://`): such a link may stop working before a long load ends, while a download that has started keeps going. `http(s)://` Parquet files are always copied first, since they are read with many requests (`.parquet.gz` files are decompressed to the disk anyway). A file bigger than the free disk space fails the job with `payload_too_large`.

Unknown uploads and missing local files answer `404` at once; other problems with the source (an unreadable URL, a broken file) fail the job. The table's `source` is the `uri` without its query for `http(s)://` URLs, so the machine keeps no link's signature; for `uris`, the first one's, followed by how many more files there were, e.g. `https://example.com/2025-01.parquet (+11 more files)`.

**Several files.** The files of `uris` become one table, their rows in the order of the list, e.g. the twelve monthly files of a year. The first file decides the table's columns, with their roles and types (from `columns`, or inferred from the first file; categories collect the values of all files). The other files' columns are matched to them by name, or, when no name is the same, by a unique name that differs only in letter case (e.g. `Airport_fee` and `airport_fee`). Files whose columns changed a little over time load as follows:

- a column's type may differ between the files as long as it is read the same way: numbers of any width (`int32`, `int64`, `double`), text (`string`, `large_string`, dictionary-encoded), dates and times in any unit,
- a column that a later file doesn't have is missing in that file's rows, and a column that only later files have is skipped; each gives one warning that names the files,
- in CSV files, a column that holds numbers in the first file and text in a later one is read as text, with the same warning as text further down one file,
- in Parquet files, such a column fails the job with `bad_request`, unless `columns` sets its type, which says how to read it in every file,
- a later file with none of the first file's columns fails the job with `bad_request`, and so do a missing or unreadable file (the message names it) and a mix of CSV and Parquet files (answered at once).

With `copy_first`, every `http(s)://` file is copied at the start of the load, before any is read (so each link is used soon after it was made), and the copies stay until the load ends or fails; the disk needs room for all of them together (checked before copying, `payload_too_large` otherwise). Other `http(s)://` Parquet files are copied, read and deleted one at a time, so the disk needs room for the largest one. The progress text says which file is being copied or read ("Copying file 3 of 12: …", "File 3 of 12: Read 9,123,456 rows").

CSV files are UTF-8 with a header row; the delimiter (comma, tab, semicolon or `|`) is detected from the header (in `.tab` and `.tsv` files a tab, if the header has one). Empty cells, `?`, `NA`, `NaN`, `null`, `N/A` and similar are missing values. Spaces around text values are dropped, as Orange's reader does.

**Orange's header rows.** A CSV or `.tab` file may start with Orange's three header rows: names; types (`continuous`/`c`, `discrete`/`d` or a list of values such as `low mid high`, `string`/`s`, `time`/`t`, or empty); and flags (`class`/`c`, `meta`/`m`, `ignore`/`i`, `weight`/`w`, `key=value` attributes, or empty). The file has them when its second row holds only types and its third only flags, the same test as Orange's. Then the file is read as Orange's File widget reads it: the types and roles come from these rows, an empty type is inferred as below, text columns are metas (also when flagged as the class, and a text class column without a type is categorical only with few values), ignored columns are skipped, weight columns too (with a warning: tables have no weights), listed values keep their order (other values are missing), names and texts in quotes may have several lines, `key=value` flags become the variable's `attributes`, and `.` and `~` are missing values too. `columns` overrides still win over these rows.

The domain is inferred like Orange's File widget does:

| Column | Orange variable |
|---|---|
| numbers whose values are all in {0, 1} or all in {1, 2} | `DiscreteVariable` |
| other numbers | `ContinuousVariable` |
| text (and true/false) with at most 100 distinct values, and at most `round(n_rows ** 0.7)` | `DiscreteVariable` (values in natural order) |
| other text | `StringVariable`, always a meta column |
| dates, timestamps, times | `TimeVariable` (seconds since 1970-01-01 UTC) |
| no values at all | `ContinuousVariable` |

Every column is a feature unless Orange's header rows or `columns` say otherwise. A text column that is the target is always categorical. Values that don't fit a requested type (e.g. text in a `numeric` column) become missing. Columns of unsupported Parquet types (lists, structs, binary) are skipped with a warning.

**Parquet files saved by the machine** (`POST /v1/tables/{id}/export`) describe their columns in the file's metadata, under the key `orange3-cloud.columns`: a JSON list with each column's `name`, `role`, `type`, `values` (a categorical column's, in their order) and `attributes`. The loader reads them as it reads Orange's header rows, and keeps spaces around texts. It ignores a description that doesn't fit the file's columns.

The job's result `values` has `load_seconds` and `warnings` (a list of notes, e.g. skipped columns, or a column read as text because some of its values weren't numbers).

Loading reads the file in batches and frees each batch's file data once it is converted, so it needs about the table's final size plus a little working memory, not two or three times the table.

#### `POST /v1/tables/file`

Loads a table from the add-on's computer (Cloud Upload) exactly as it is there: its columns with everything Orange keeps about them, and its values. Runs as a job of kind `load_table_file`; its result has the new table under `tables["table"]` and the value `rows`.

- Multipart: `spec` part `TableFileRequest`, and a pickle part `columns`: a `protocol.local_columns.LocalColumns`.
- `TableFileRequest`: exactly one of `uri` and `upload_id`, as in `POST /v1/tables` (a remote file is always copied to the machine's disk first), `name`, and `content_key`, which the machine keeps in the table's `TableInfo`. The add-on makes the key from the columns and values (not the name), the same whenever Orange reads the same table, so it finds a table that it uploaded before in `GET /v1/tables` and doesn't send it again.
- The file (`protocol/table_file.py`) is an `.npz`, a zip file of NumPy arrays without pickles, since it may lie in the user's cloud storage: `X.npy`, `Y.npy`, `W.npy` if the table has weights, and for each meta column `metas/<i>.npy` (numbers) or `metas/<i>.utf8` with `metas/<i>.lengths.npy` (text: the UTF-8 bytes of all rows one after the other and the length of each, −1 for `None` and −2 for NaN). A sparse matrix has the members `<name>.data.npy`, `.indices.npy`, `.indptr.npy`, `.shape.npy` and `.format.npy` (0: CSR, 1: CSC).
- `LocalColumns` has the `Domain` without its columns' formulas (`compute_value`), and beside it the formulas, as a pickle in the pickle. Orange matches two columns by name, type and formula, so the machine puts the formulas back; one that it can't read (it needs Qt, or a package that the machine doesn't have) or that isn't equal to itself after pickling is left out, and the add-on compares the new table's domain with its own to say which columns these are.
- `LocalColumns` also has the table's own `attributes` (`notes`: a pickle of each), such as the old columns that Orange's Transpose keeps in a transposed table. Those that can't be pickled, take more than 20 MB or can't be read on the machine are left out.
- A table that doesn't fit in memory, also after making room (see `derive`), fails with `payload_too_large` before it is read, and a file that doesn't belong to the columns with `bad_request`.

#### `GET /v1/tables`

Returns `TableList`: `tables`, a list of `TableInfo`.

#### `GET /v1/tables/{id}`

Returns `TableInfo`: `id`, `name`, `n_rows`, `n_attributes`, `n_class_vars`, `n_metas`, `memory_bytes` (the table's arrays, including an estimate of the text in meta columns), `peak_load_memory_bytes` (the highest extra memory of the machine's worker measured while loading), `source` (a URI, `upload:<id>`, or `table:<id>` for derived tables), `format`, `parent_id` (the table it was derived from), `steps` and `steps_key` (for tables made by `derive`: one short line per replayed step, e.g. `transform: 4 columns`, and the request's key), `messages` (what the last step's recipe says about the result that only the data could tell, for the widget to show, e.g. why a sample couldn't be stratified), `origin` (where the values came from at first: the `source` of the loaded table that this one goes back to) and `history` (all the steps since then, as in `steps`; a table that a job of another kind made has that kind there, e.g. `job: kmeans`; both stay when the tables in between are gone), `content_key` (for tables made by `POST /v1/tables/file`: the request's), `created_at`.

#### `GET /v1/tables/{id}/domain`

Returns the table's Orange `Domain` as a pickle. It is separate from `GET /v1/tables/{id}` because pickles never go inside JSON.

- Query: `DomainParams`: `complete` (default `false`). Some columns' formulas hold something large that the machine learned from all rows, such as Cloud Impute's models (`protocol.recipes.learned.LearnedFormula`). They go without it, here and in `GET /v1/tables/{id}/rows`: such a column equals the machine's, but can't be computed from other data. `complete=true` asks for the formulas with all they have, for Cloud Download. If that is more than 100 MB, the machine still leaves it out.

#### `GET /v1/tables/{id}/rows`

Returns a page of the table's rows as a pickled Orange `Table` with the table's domain. Viewers such as Cloud Data Table use it to show real rows; nothing is computed from them.

- Query: `RowsParams`:
  - `start` (default 0) and `stop` (exclusive; default `start` + 1000): row positions counted from 0. At most 100,000 rows per request; past the end of the table, fewer rows (or none) come back,
  - `sort`: the name of a column (feature, target or meta) to sort all rows by on the machine before the page is taken; by default the table's own order. Categorical columns sort by the order of their values, text alphabetically, missing values always last,
  - `descending` (default `false`).
- An unknown column, `stop` smaller than `start` or too many rows give `400 bad_request`. The machine keeps the last few sort orders, so paging through a sorted table sorts it only once.

#### `POST /v1/tables/{id}/derive`

Replays the steps that Orange's own data-changing widgets (Select Columns, Select Rows, Feature Constructor, Continuize, ...) recorded on the add-on's placeholder table, on every row of the table, and keeps the result as a new table. Runs as a job of kind `derive`; the result has the new table under `tables["table"]` and the value `rows`.

- Multipart: `spec` part `DeriveRequest` (`name`, `steps_key`, `prefix_keys`, `tables`), and a pickle part `steps`: a tuple of steps in order, each `("transform", Domain)`, `("filter", Filter)` or `("preprocess", Preprocess)`.
- `("preprocess", recipe)` comes from Cloud Preprocess (a recipe from Orange's Preprocess widget: an `Orange.preprocess` `Preprocess`, often a `PreprocessorList`), from Cloud Purge Domain (Orange's `Remove`), from Cloud Impute (`protocol.recipes.impute.ImputeColumns`: Orange's Impute widget's settings, a default method and those of single columns, with Orange's own methods), from Cloud Discretize (`protocol.recipes.DiscretizeColumns`: Orange's Discretize widget's settings, a method per numeric or time column, with Orange's own discretizers), from Cloud Categories (`protocol.recipes.ColumnCategories`: one column made categorical with the values of all rows and its values merged by their counts on all rows, as Edit Domain does) or from Cloud Create Class (`protocol.recipes.CreateClass`: Create Class's rules, kept as Create Class keeps them on all rows, and its `ValueFromStringSubstring` or `ValueFromDiscreteSubstring`; on the machine, which has no Qt, stand-ins that pickle back as Orange's classes), or from a selection in a Cloud viewer (`protocol.recipes.selection`: `SelectedRows`, the rows of its "Selected Data", and `AnnotatedRows`, all rows with the columns of its "Data"; both name the rows as filters: Orange's own for what a plot shows, `RowsAt`, ranges of row positions in the table's order or sorted by a column, `RowsAtOrder`, ranges of positions in the order that an `order_distances` job left on the machine, and `Crossing`, the rows whose lines over some numeric columns, as Orange's Line Plot draws them, cross the straight lines that the user drew, each of which replaces, adds, removes or toggles rows), or from Cloud Concatenate (`protocol.recipes.concatenate.Concatenate`, which also uses other tables, see `tables` below), or from Orange's Apply Domain with a cloud table as the template (`protocol.recipes.template.TemplateColumns`: the columns of that table, computed with the machine's own formulas), or from Cloud Data Sampler and Cloud Randomize (`protocol.recipes.sampling`: `Sample`, the rows of one of the sampler's outputs, and `ShuffledValues`; both hold the settings and the seed, not the rows), or from Cloud Unique (`protocol.recipes.unique.UniqueRows`: one row of each group of equal rows), Cloud Aggregate Columns (`protocol.recipes.aggregate.AggregatedColumn`: a new column from several ones) and Cloud Split (`protocol.recipes.split.SplitColumn`: a column for each value in a text or categorical column, with the formulas of Orange's Split), or from Cloud Group By (`protocol.recipes.group_by.GroupBy`: a row for each group of rows, with aggregated values), or from Cloud Pivot Table (`protocol.recipes.pivot`: `PivotTable`, aggregated values for each pair of values of two columns with their totals; `WithoutTotals`, the step after it; and `GroupedData`, a row for each pair; a table with too many values has no rows, and `messages` says why), or from Cloud Melt and Cloud Transpose (`protocol.recipes.reshape`: `Melt`, a row for each value, and `Transpose`, the rows as columns, with Orange's `Table.transpose`), or from Cloud Merge Data and Cloud Select by Data Index (`protocol.recipes.merge.MergeData` and `protocol.recipes.data_index.ByDataIndex`, which use another table: its columns next to the matching rows, and the rows that are in it too), or from Cloud Venn Diagram (`protocol.recipes.venn`: `VennRows`, the rows in some regions of the diagram or all of them, and `VennColumns`, the same for columns; both use the other tables, and name the regions, not the rows; `messages` says which columns got other names), or from Cloud Silhouette Plot (`protocol.recipes.silhouette.SilhouetteColumn`: a column with the silhouette of each row, whose name says whether it is a simplified one; `messages` says which rows have none), or from Cloud PCA (`protocol.recipes.components.ComponentColumns`: the principal components of each row, from the numbers that a `pca` job found), or from Cloud Outliers (`protocol.recipes.outliers`: `OutlierRows`, the rows that an `outliers` job found to be outliers, or the others, and `OutlierColumns`, all rows with a column that says which), or from Cloud Neighbors (`protocol.recipes.neighbors.NeighborRows`: the rows that a `neighbors` job found to be nearest to the reference rows, sorted, with a column for the distance, and with `reference` those rows after them, see `tables` below), from Cloud DBSCAN or Cloud Louvain Clustering (`protocol.recipes.clusters`: `DensityColumns` and `CommunityColumn`, all rows with columns for the clusters that a `dbscan` or `louvain` job found), from Cloud Manifold Learning (`protocol.recipes.embedding.EmbeddingColumns`: all rows with the coordinates that a `manifold` job found), from Cloud Self-Organizing Map (`protocol.recipes.map_cells.MapRows`: the rows in some cells of the map that a `som` job trained, or in all of them, with columns for the selection, the cell and the distance from it), or from Cloud Create Instance (`protocol.recipes.instance`: `CreatedInstance`, one row with given values, and `WithInstance`, the table with that row and a column that says where each row is from). The machine fits it on all rows of the table at that point with Orange's own code (`recipe(table)`), so its new columns hold numbers learned from all rows. Before fitting, it checks that a table as large as the arrays of the table at that point (without the text in meta columns) (or what the recipe says it needs) fits in the memory the worker may still use, makes room if not (below), and fails with `413 payload_too_large` if that isn't enough. A recipe can also refuse the table itself, with `422 unsupported_step` and its reason: `SplitColumn` does when it would make more than 5,000 columns, `Transpose` when the table has more rows than its limit (at most 20,000), `MergeData` when several rows match one, `VennColumns` when the tables have different rows, and `SilhouetteColumn` when a feature has infinite values, no feature has any value, a sparse table has missing values, or the distances that it names aren't on the machine any more, `RowsAtOrder` when the order that it names isn't there any more, and `OutlierRows` and `OutlierColumns` when the outliers that they name aren't, or the table has another number of rows. A recipe can name an object that another job left on the machine by its ID: `SilhouetteColumn` does with the distance matrix of a `distances` job, `RowsAtOrder` with the order of an `order_distances` job, and `OutlierRows` and `OutlierColumns` with the outliers of an `outliers` job. The machine then puts the object in the ID's place (`with_objects`). `DiscretizeColumns` reports progress per column and can be cancelled between columns.
- The `steps` pickle may refer to the columns of the table (`domain.variables + domain.metas`) by position instead of carrying copies (see "Pickles"; the input's name is `data`). The add-on does this for the steps after a `preprocess` step: it sends them in a second request that starts from the fitted table, so they use the machine's own fitted columns.
- `steps_key` is a hash of the pickled steps (the add-on sends the SHA-256 of the pickle). The machine keeps the result for each table and key: when it already has one, it answers with a job that is already `done` and has that table as its result.
- `tables` (optional): the other tables that recipes among the steps use, `{key: table ID}`. In the pickled recipe (a `TablesRecipe`, `protocol.recipes.other_tables`), the key stands for the table. The add-on makes it from the ID of the loaded table and the keys of the steps that lead to the table, so it is the same when the machine derives a dropped table again under a new ID, and `steps_key`, which covers the recipe with its keys, changes when an input of the step changes. The add-on derives those tables first, with their own requests: a `derive` job never waits for another one's result. The job keeps them until it ends, and its memory check counts the rows of all of them. An unknown ID gives `404 not_found`, and a key that isn't in `tables` `400 bad_request`.
- **Making room.** When a step, or another job, needs more memory than is free, the machine first drops derived tables, those unused longest first, until it fits, and fails with `413 payload_too_large` only if that isn't enough. It never drops loaded tables, the results of other jobs, tables that a queued or running job or a request is using, or derived tables whose steps would give other values a second time (random functions in Feature Constructor, Orange's PCA, CUR, random imputation in a Preprocess recipe, random feature selection, Randomize without a seed, and Cloud Impute with a learner of the user's). It keeps the derived tables that lead to one of these as well, and those made with one of them as another table (`tables`). A table used in the last 5 seconds is waited for. A dropped table's ID gives `not_found`; the same `derive` requests from the loaded table on make the same table again, under a new ID.
- `prefix_keys` (optional): the same hashes of the first 1, 2, … n−1 steps, each pickled as a tuple of its own. Widgets in different branches of a workflow share their first steps (e.g. Feature Constructor and Select Rows, then another Select Rows in one branch and Select Columns in another), and replaying a long first step on many rows twice wastes time and memory. So `derive` jobs run one at a time on the machine (a job waits with the status "Waiting for another table to be derived"), and each starts from the table it derived from the same table with the longest of its first steps, if it still has it. While replaying, a job keeps the table after a step as an extra output (`steps-<k>` in `tables`, with that step's key as `steps_key`) when a waiting job starts with the same steps and then goes on with other ones.
- Transforms run with Orange's `Table.transform`, filters with Orange's own filters (`Orange.data.filter`). The tables between the steps are dropped as soon as the next step is done, unless a waiting job needs them (above).
- The result's `values`: `rows` (of the new table) and `replayed_steps` (the steps this job replayed; fewer than all when it started from a table derived before, 0 when another job had just derived the same steps).
- **Checks.** Steps that learned something from the data learned it from the placeholder row, whose values are all missing. The machine refuses them with `422 unsupported_step` and a message that names the column:
  - Every new column (one that isn't a column of the table at that step), and every new column it is computed from, must come from `Identity`, `Indicator`, `Indicator1` (one-hot coding from a column's own categories), Feature Constructor's `FeatureFunc` or `Lookup` (a mapping of a categorical column's own values: Edit Domain's renaming and merging of categories, and categories turned into numbers or text). Otherwise:
    - `Discretizer` (Orange's Discretize or Preprocess on the placeholder row): "'x1' was discretized by a widget that sees only the laptop's empty placeholder row. On cloud data, use Cloud Discretize, or Discretize in Cloud Preprocess."
    - Orange's own transformations that learn from data, such as `Normalizer`: "'x1' was made by a step that learns its settings from the data. On cloud data, use Cloud Preprocess for this step."
    - The formulas of imputed columns (`Orange.preprocess.impute`'s, such as `ReplaceUnknowns`, and Cloud Impute's `LearnedFormula`): "The missing values of 'x1' were filled in by a step that learns from the data. On cloud data, use Cloud Impute for this step."
    - `MappingTransform` (Edit Domain's "as categorical", with the values it saw on the placeholder row): "'x1' took its categories from the laptop's empty placeholder row, not from the data. On cloud data, use Cloud Categories to make a column categorical."
    - Create Class's `ValueFromStringSubstring` and `ValueFromDiscreteSubstring`: Create Class keeps rules only until the rows it sees are all matched, so on the placeholder only its first rule; the message says so and points to Cloud Create Class.
    - Split's `DiscreteEncoding`: "'a' was made by Split, which isn't supported on cloud data. On cloud data, use Cloud Split for this step."
    - Anything else, for example classes of Orange's widget modules that the machine can't import: "'id' was made by a step that isn't supported on cloud data (ToContinuousTransform)."
  - A `Lookup` to a categorical column must keep some of its source's values: "'color' keeps none of the values of 'color': the step chose them from the laptop's empty placeholder row, which has no values. On cloud data, use Cloud Purge Domain to remove unused values." (Purge Domain's "remove unused values" on the placeholder gives such a mapping. A `preprocess` step's columns aren't checked: Cloud Purge Domain's `Remove`, fitted on all rows, may keep none of a column's values when no row uses them.)
  - A categorical column made by Feature Constructor must give, on all rows, only values in its list of values. Without a list, Feature Constructor took the values from the placeholder row. Otherwise: "'big' gives values that aren't in its list (no). List all values in Feature Constructor."
- A malformed `steps` part gives `400 bad_request`.

Can change in any release.

#### `POST /v1/tables/{id}/stats`

Computes statistics on all rows of the table, for the Cloud viewers, and returns them as a pickled `dict`. Each kind computes what one of Orange's widgets computes, in the same way. Quick: it doesn't run as a job. The machine keeps the last answers per table and request, so asking again costs nothing.

- Body: `StatsRequest`:
  - `kind`: `basic`, `distribution`, `quantiles`, `density`, `anova`, `histogram2d`, `values`, `regions`, `contingency`, `pair_counts`, `shared_values`, `unique` or `missing` (below),
  - `columns`: indices into the table's Orange `Domain`: attributes and class variables from 0, metas from -1 down (`domain.index(var)`); `null` for all columns (`basic`, `distribution`),
  - `group_by`: the index of a categorical column to split by (`distribution`, `quantiles`, `density`, `histogram2d`),
  - `binning`: for the `distribution` of a numeric column, which of the binnings Orange's Distributions widget offers (`decimal_binnings` or `time_binnings` of all rows; 0 is the finest; too large means the coarsest); `null` gives 10 bins of equal width,
  - `thresholds`: for the `distribution` of numeric columns, the ascending edges of the bins instead of a `binning`, at least two. A bin has the values from its lower edge to before its upper one, and the last bin also those at its upper edge. Values outside all bins aren't counted,
  - `fit`: for `distribution`, a curve to fit to each group's values: `norm`, `beta`, `gamma`, `rayleigh`, `pareto`, `expon` (SciPy's `fit`) or `kde` (Distributions' "Kernel density", with `smoothing` from 1 to 20),
  - `kernel`: for `density`: `gaussian` (default), `epanechnikov` or `linear`,
  - `values_up_to`: for `density`: a table with at most this many rows is small enough to draw every row: its curves are computed from every row, and its values come with them (default 0),
  - `grid`: for `histogram2d`, bins on each axis (2 to 1000, default 100),
  - `projection`: for `histogram2d`: count the rows by their coordinates in this projection of the `columns` (any number of them), instead of by two columns. It is what a `project` job gives, a `Projection` of `protocol/projections.py`: `components` (a list of the anchors' x and one of their y), and per column `offsets` and `factors` (a value `v` counts as `(v - offset) * factor`), `fill` (what a missing value counts as, or `null`: the row has no place) and `by_sum` (Radviz: divide by the sum of the row's values),
  - `mean_of`: for `histogram2d`: the index of a numeric column whose mean in each cell is wanted.
- Every answer has `n_rows` and, except `anova`, `histogram2d`, `regions`, `contingency`, `pair_counts`, `shared_values`, `unique` and `missing`, `columns`: a `dict` from column index to that column's numbers:
  - `basic` (Feature Statistics): `missing`, `min`, `max`, `mean`, `median`, `mode`, `dispersion` (coefficient of variation of a numeric column, entropy of a categorical one). NaN where Feature Statistics shows nothing; text columns have only `missing`.
  - `distribution` (Distributions): `counts` per value of a categorical column, or per bin of a numeric one; with `group_by`, a 2D array, one column per group value (rows whose group is missing aren't counted there: `group_missing` has their counts per value or bin, and `value_missing`, for a categorical column, the rows without a value per group, and last those without a group either). `n_valid` is the number of rows with a value (and a group), also of those outside the request's `thresholds`, which are in no bin, and `missing` the rows where the column is missing. A numeric column also has `thresholds` (the bin edges, those of the request if it has some) and, with `binning`, `binnings` (Orange's `BinDefinition`s) and `binning` (the index used). With `fit`: `curve_x` (100 points) and `curves`, one per group: `{"params": ..., "y": ...}`, or `None` for an empty group. Without `columns`, text columns are left out.
  - `quantiles` (Box Plot and Line Plot, numeric columns): `groups`, one per group value (one without `group_by`): `n` and, when `n > 0`, `min`, `max`, `mean`, `var` (population variance) and `q25`, `median`, `q75` (NumPy's `midpoint` quantiles).
  - `density` (Violin Plot, numeric columns): `groups`, one per group value (one without `group_by`): `n`, the number of its values (missing and infinite ones don't count), and, when `n > 0`, its box: `median`, `q25`, `q75` (NumPy's default quantiles), and `low` and `high`, the last values within 1.5 times the distance of the quartiles from them. A group with two different values or more also has its curve: `bandwidth` (Scott's rule), `x` (1,000 values, from two bandwidths below the lowest to two above the highest) and `y` (the density there, as scikit-learn's `KernelDensity` gives it). In a table with more than `values_up_to` rows, the values of groups with more than 5,000 are binned first, and `y` is then within a ten-thousandth of its highest value in what was compared. In a smaller table, `values` has the group's values, in the order of the rows.
  - `anova` (the order of the columns in Violin Plot): `p`, a `dict` from `(column, other column)` to the p-value of a one-way ANOVA of each of the numeric `columns` in the groups of each of the categorical `other_columns` of the same table (SciPy's `f_oneway`; NaN where there is no test, as with fewer than two groups).
  - `histogram2d` (two numeric columns, x then y): `n_valid` (the rows that are counted: those where both are numbers, neither missing nor infinite), `x_edges`, `y_edges`, `counts` (x first; `None` without rows) and, with `group_by`, `group_counts` (one grid per group value, so none for a column without values), with `mean_of`, `means` (a grid; NaN in a cell without values), and with `projection`, `extent` (an `Extent`: `low`, `high` and `mean` of x and of y, and `radius`, the largest distance from the origin; `null` without rows).
  - `values` (Cloud Categories, Cloud Create Class; any column): `values` (a categorical column's values; the distinct values of a numeric or text column, sorted, as Edit Domain's "as categorical" orders them), `counts` (rows with each value), `first_seen` (indices into `values` in the order the values first appear in the rows; values no row has are left out), `missing` (rows where the column is missing) and `n_values`. A column with more than 100,000 values has `n_values` and `missing`, and `None` for the others.
  - `regions` (a selection on Cloud Scatter Plot's density or in Cloud Violin Plot): how many rows are in some regions. The request's `regions` is a list of `{"group": 1, "bounds": [[0, 1.5, 3], [1, -2, 0.25]]}`: the rows whose values in the numeric columns 0 and 1 are within the bounds, ends included, go into group 1. For a categorical column, the bounds are indices of its values. The regions are applied in order, a later one wins, and group 0 takes rows out of the others. A region with a `projection` and its `columns` (as for `histogram2d`) has the bounds of the coordinates instead: `[0, low, high]` of x and `[1, low, high]` of y. The answer has `n_rows` and `counts`, the rows in no group and in group 1, 2, …
  - `contingency` (Mosaic Display and Sieve Diagram): how many rows have each combination of the values of one to five categorical or numeric `columns` (a column may be there twice). Numeric columns are put into four bins with as many rows in each, as in Orange (`EqualFreq`; a column with a single value has one bin). The answer has `n_rows`, `columns`, a list with `{"values": [...], "points": [...]}` for each: the names of its values or bins, and where one bin ends and the next one starts (a bin has its lower end; `None` for a categorical column), and `counts`, an array with a dimension per column and in each a place per value and a last one for the rows in which the column is missing. More than 1,000,000 combinations give `400 bad_request`.
  - `pair_counts` (Correspondence Analysis): how many rows have each pair of values of two categorical columns, for each of `columns` with each of `other_columns` (none: with each of `columns`). The answer has `n_rows` and `counts`, an array of whole numbers in the smallest type that can hold them, with a row for each value of each of `columns`, one column after the other, and a column for each value of `other_columns`. Where a column meets itself, the diagonal has the rows with each of its values, and the rest is 0. A row whose value is missing in one of two columns isn't counted for this pair. More than 2,000 values, in the columns of one side together, give `400 bad_request`.
  - `shared_values` (Cloud Merge Data's first choice of columns; text columns): how many different values the `columns` have in common with the columns `other_columns` of the table `other_table` (its ID). The answer has `n_rows` and `shared`, an array with a row for each of `columns` and a column for each of `other_columns`. An unknown `other_table` gives `404 not_found`.
  - `unique` (Cloud Melt's row identifiers): which of the `columns` have a different value in each row, not counting the rows in which they are missing. The answer has `n_rows` and `unique`, the list of their indices.
  - `missing` (Cloud Data Info): the missing values of whole parts of the table. The answer has `n_rows` and `parts`, a `dict` with `attributes`, `class_vars` and `metas`, each with `missing` (how many values are missing), `cells` (how many there are) and `sparse` (whether they are stored as a sparse matrix).
- A column that doesn't exist, isn't numeric where it must be, or a `group_by` that isn't categorical gives `400 bad_request` with a message.

Can change in any release.

#### `POST /v1/tables/{id}/file`

Writes all rows of the table to a file on the machine's disk, in the format of `POST /v1/tables/file`, for Cloud Download. Runs as a job of kind `write_table_file`; its values are `download_id` and `size_bytes`. The file holds the values; the columns come from `GET /v1/tables/{id}/domain`. A table that may not fit on the disk fails with `payload_too_large`.

#### `POST /v1/tables/{id}/export`

Writes all rows of the table to a file for other programs on the machine's disk, for Cloud Save Data. Runs as a job of kind `export_table`; its values are `download_id`, `size_bytes` and `warnings` (a sentence for each thing that the file can't keep, such as a text "NA", which every reader takes for a missing value).

- Body: `ExportRequest`: `format` (`tab`, `csv` or `parquet`), `gzip` (compress the file, default `false`) and `type_annotations` (default `true`; for `tab` and `csv`: Orange's second and third header row, with the columns' types and roles).
- The file has the columns in the order of Orange's Save Data: targets, metas, features. Numbers have all their digits. Text files are UTF-8 with Orange's header rows, or with the names only, and a column of the rows' weights if the table has any. Parquet files have typed columns, and the columns' roles, categories and labels in their metadata (see `POST /v1/tables`), but no weights.
- `POST /v1/tables` gives a table with the same columns and rows for the file.
- The job writes some rows at a time, so it never has a second copy of the table in memory, reports progress and can be cancelled. The file gets its place, and its ID, only when it is complete.
- A sparse table gives `400 bad_request`, and a full disk, or header rows that would be too long, `payload_too_large`.

#### `GET /v1/downloads/{id}`

The file that a job wrote, as a raw body with `Range` support and an `ETag`, so that a download that broke off continues where it stopped (as for `GET /v1/objects/{id}`).

#### `POST /v1/downloads/{id}/send`

Sends the file to storage in the user's cloud account, for Cloud Save Data. The machine has no access of its own to that storage: the add-on makes links with the user's sign-in, for this one file and a short time. Runs as a job of kind `send_file`.

- Body: `SendFileRequest`, with exactly one of:
  - `parts` (S3, Azure Blob Storage): 1 to 100 `FilePart`s: `url` (a link that takes a `PUT` of this part), `offset` and `length` (the bytes of the file), `with_md5` (send the header `Content-MD5` too). The machine sends them one after the other.
  - `session` (Google Cloud Storage): an `UploadSession`: `url` (the address of a resumable upload) and `stop` (a multiple of 256 KiB). The machine asks the session how much of the file it has, and sends the bytes from there to `stop`.
- Its values: `etags`, the storage's names of the parts that it took (the first ones of `parts`); `refused`, the storage's answer if it refused a link (such as `403 AccessDenied` for one that expired), else empty; and for a session `rest`, the bytes from `stop` on, in base64. A refused link isn't an error: the add-on makes new links for the parts that are missing and asks again. A broken connection is tried again for about a minute, then the job fails.
- **The machine doesn't finish the file** (the links of S3 and Azure couldn't; Google's address would take the last bytes from anyone who has it). The add-on does that itself with the user's sign-in when all parts have arrived: it completes the S3 upload, commits the Azure blocks, or sends `rest` to the session. Until then, nothing shows at the file's place, so a save that failed, was cancelled or ran out of time leaves no broken file.
- **The links are secrets:** anyone who has one can write this part of the file until it expires. Neither side logs them, and they are in no `JobInfo`, error or message.

#### `DELETE /v1/downloads/{id}`

Deletes the file, which the add-on does as soon as it is done with it. Of the files that nobody deleted, the machine keeps the newest 4, and those used in the last 10 minutes.

#### `DELETE /v1/tables/{id}`

Frees the table. Returns `DeleteResponse` (`id`, `deleted`).

### Jobs

#### `POST /v1/jobs`

Starts a computation on the machine. Returns `JobInfo` with `202`.

- Multipart: `spec` part `JobRequest`, plus one pickle part for each name in its `parts`.
- `JobRequest`:
  - `kind`: one of the kinds below,
  - `inputs`: named references to things on the machine: table IDs, object IDs, or lists of them,
  - `params`: the operation's options, as JSON,
  - `parts`: names of the pickle parts sent with the request.

Example `spec` for cross-validation of two learners, with a pickle part `learners` holding a list of two learners:

```json
{"kind": "evaluate", "inputs": {"data": "t-1"}, "params": {"method": "cross_validation", "folds": 10, "stratified": true}, "parts": ["learners"]}
```

Job kinds (`JobKind`). Inputs, options and outputs are indicative and can change in any release:

| Kind | Inputs and parts | Result |
|---|---|---|
| `fit` | input `data`, part `learner` (an Orange learner, with its preprocessors); param `most_seconds` (default `null`) | object `model` (kind `model`; its `size_bytes` is the download size), values `rows`, `learner` (its name), `model_type` and `training_seconds`, and for the learner of Feature as Predictor `intercept` and `coefficient` (`null` if the column's values are used as they are). A random forest, a CN2 model and a logistic regression have a small table in `instances` with what Orange's viewers read of the training data (see `server/ops/viewer_data.py`), not the training data. `payload_too_large` if the memory isn't enough to take over the trained model. If the learner is that of CN2 Rule Induction, or has it inside, and takes longer than `most_seconds`: no object, and only the values `rows`, `learner` and `expected_seconds` (a rough estimate) |
| `evaluate` | input `data` (and `test_data` with `method` `test_on_test_data`), part `learners` (a list of Orange learners); params `method` (`cross_validation`, the default, or `test_on_test_data`), `folds` (default 10), `stratified` (default true), `max_parallel` (optional: most parts at a time; default as many as the machine's threads and memory allow), `most_seconds` (default `null`; as for `fit`, and `learner` then has the names of the learners with CN2 Rule Induction). Rows without a target value aren't used, neither those of `data` nor those of `test_data`. The folds are those of Orange's Test & Score (`CrossValidation(k, stratified, random_state=42)`; not stratified, with a text in `warnings`, if a class has fewer rows than there are folds); every learner × fold runs as its own task, in a forked process | object `results` (kind `results`: Orange's `Results` for all rows with a target value, whose `row_indices` are the rows' numbers in the whole table, without the learners that failed; none if all failed; its `size_bytes` is the download size), values `rows` (those that were predicted), `rows_without_target` and `test_rows_without_target` (those left out of each table), `method`, `folds`, `learners` (`name`, `failed` (error text or `null`), `train_time`, `test_time` per learner), `scorers` (`id`, `name`, `long_name`, Orange's scorers for the target), `scores` (per target: `""` is the average over classes, then each class value one against the rest; rows are learners, columns scorers, `null` where a score can't be computed), `warnings` (also a text if `test_data` hasn't all columns that the learners are trained on), `parallel` (most parts run at a time), `threads_per_part`, `part_memory_bytes` (memory counted per part, per learner), `processes` (per learner: its parts ran in forked processes) and `parts_run_again` (parts stopped for memory and run again). `payload_too_large` if the predictions and the scores don't fit in the memory |
| `validate` | input `data` (with one target), part `learners` (a list of Orange learners); params `ValidateParams`: `folds` (default 7), `names` (optional: what the status and errors call the learners; default their names), `most_seconds` (as for `evaluate`). Each learner is trained and scored on all rows, and cross-validated, with the folds and the scorer of Orange's Parameter Fitter (`CrossValidation(k)` with its default seed 0; AUC, or R² for a numeric target). Rows without a target value aren't used. Every learner × fold, and every learner on all rows, runs as its own task, as for `evaluate` | values `ValidateResult`: `rows`, `rows_without_target`, `scorer` (`AUC` or `R2`), `scores` (per learner: on its training data and cross-validated, `null` where a score can't be computed), `parts`, `parallel`, `threads_per_part`, `part_memory_bytes` (per learner) and `parts_run_again`. While the job runs, `JobInfo.values` has the `scores` so far, with `null` for a learner that isn't done. A learner that fails ends the job with `job_failed` |
| `permute` | input `data` (with one target), part `learner` (an Orange learner); params `PermuteParams`: `permutations` (a list of numbers: how often the target is shuffled for each score, 0 for the target as it is), `folds` (default 7), `most_seconds` (as for `evaluate`). The learner is scored for each permutation as each learner of `validate` is, with folds that follow the shuffled target. The permutations are those of Orange's Permutation Plot (`np.random.seed(0)`, then `np.random.shuffle` of the target, which stays shuffled for the next one), so a number gives the same one in every job. Rows without a target value aren't used | values `PermuteResult`: those of `validate`, with `scores` and `part_memory_bytes` per permutation, and `correlations` (per permutation: Spearman's rank correlation of the shuffled target and the true one in percent, without its sign). While the job runs, `JobInfo.values` has the `scores` so far, all `correlations`, and `expected_seconds` (about how long the parts take in all). If the learner fails, the job ends with `job_failed` |
| `predict` | inputs `data` and `models` (a list of model object IDs, e.g. from `fit`); params `names` (optional: a column name per model; default the model's name). Every model predicts every row, on the data without its target, as in Orange's Predictions | table `table` (none if every model failed): the data plus, as meta attributes, a prediction column per model and, for a categorical target, a probability column per class value ("name (value)"). Values `rows`, `models` (`name`, `failed` (error text or `null`), `target` (the model's target), `scored`, `seconds` and `missing_columns` (the columns that the model was trained on, that the data hasn't and that can't be computed from it; if a formula has only some of what it reads, those that it hasn't; they count as missing values) per model; a model that gets no value at all fails), `scorers`, `scores` (as for `evaluate`, but a target class is the scorers' target, as in Orange's Predictions, not one against the rest; `null` rows for models without scores; empty without a target), `scored_rows` (rows with a known target), `missing_targets` and `predict_seconds`. A deleted model gives `not_found`. `payload_too_large` if the predictions, the scores and the new table don't fit in the memory |
| `kmeans` | input `data`; params `ks` (a list of numbers of clusters, each at least 2), `init` (`k-means++`, the default, or `random`), `n_init` (default 10), `max_iter` (default 300), `normalize` (default true), `silhouette_rows` (default 100000). Clusters as Orange's k-Means widget does (its preprocessing and seed) | for each k that didn't fail, table `k<k>` (e.g. `k3`): the data plus meta columns "Cluster" and "Silhouette" (scaled `arctan(s) / pi + 0.5` as in Orange; named "Simplified silhouette" above `silhouette_rows`); object `outputs` (kind `other`: `{k: {"domain": the table's domain, "centroids": the centroids table}}`). Values `rows`, `silhouette` (`exact`: scikit-learn's `silhouette_samples`, up to `silhouette_rows` rows; `simplified`: centroid-based, above), `silhouette_rows`, `normalized`, `clusterings` (`k`, `score` (mean silhouette), `failed` (error text or `null`), `iterations`, `seconds` per k), `fit_seconds` and `silhouette_seconds` |
| `tsne` | input `data`; params `perplexity` (1 to 500, default 30), `multiscale` (default false: "Preserve global structure"), `exaggeration` (1 to 4, default 1), `initialization` (`pca`, the default, or `spectral`), `metric` (`l2`, the default, `l1` or `cosine`), `normalize` (default true), `pca` (default true) and `pca_components` (2 to 50, default 20, at most the number of columns). Embeds as Orange's t-SNE widget does, with `Orange.projection.TSNE` and its seed, using all the worker's threads | table `table`: the data plus meta columns "t-SNE-x" and "t-SNE-y". Values `rows`, `n_jobs` (threads), `iterations` (750), `kl_divergence` and `seconds` (`prepare`, `affinities`, `optimize`). Fails with `bad_request` and Orange's message for fewer than 2 rows or columns, or constant data |
| `distances` | input `data`; params `metric` (`euclidean`, the default, `manhattan`, `cosine`, `mahalanobis`, `hamming`, `pearson`, `pearson_absolute`, `spearman`, `spearman_absolute` or `jaccard`: `Orange.distance`'s metrics), `normalize` (default false; Euclidean and Manhattan only) and `axis` (`rows`, the default, or `columns`). Checks and fixes the data as Orange's Distances widget does (categorical columns ignored where the metric can't use them, missing values imputed), without its limit of 20,000 rows. First compares the memory it needs (`distances_memory_bytes`: n × n × 8 bytes times the metric's working matrices, from 1.2 for Manhattan to 5.1 for Spearman, plus 4 copies of the data) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | object `distances` (kind `distances`: Orange's `DistMatrix` as the widget outputs it, `shape` [n, n]). Values `items`, `axis`, `metric` (Orange's name, e.g. "Euclidean (normalized)"), `warnings` (the widget's, e.g. "Missing values were imputed"), `labels` (the column names, between columns; else `null`), `memory_needed_bytes`, `memory_budget_bytes` and `seconds`. Fails with `bad_request` and Orange's message where the widget refuses the data (e.g. "No binary features") |
| `hclust` | inputs `distances` (a `distances` object), `data` (between rows: the table the distances were computed from) and, optionally, `linkage` (the `linkage` object of an earlier `hclust` job on the same distances and linkage: only cuts again); params `linkage` (`single`, `average`, `weighted`, `complete` or `ward`, the default), `cut` (`clusters`, the default, or `height`), `clusters` (1 to 1000, default 3), `height_ratio` (0 to 100, percent of the root's height, default 75) and `top` (leaves of the dendrogram's tree, 1 to 200, default 50). Clusters as Orange's Hierarchical Clustering widget does: SciPy's `linkage` on the matrix's upper triangle, Orange's tree, its top N clusters or the clusters below the height, numbered in the dendrogram's order. First compares the memory the linkage needs (the upper triangle, n (n - 1) / 2 × 8 bytes, 1.2 times for single linkage and 2.2 times for the others) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | object `linkage` (kind `other`: SciPy's linkage matrix; not when given), between rows table `table`: the data plus a meta column "Cluster" (C1, C2, ...); object `outputs` (kind `other`: `domain` (the table's; `null` between columns), `labels` (each column's cluster index, between columns), `sizes` (items per cluster), `cut` (each cluster's leaf range) and `tree` (the top of Orange's tree, its top clusters as leaves)). Values `items`, `axis`, `linkage`, `clusters` (0 when the height is below every merge: then no table), `height` (the root's), `cut_height`, `memory_needed_bytes`, `linkage_reused`, `linkage_seconds` and `seconds`. Fails with `bad_request` and Orange's message where the widget refuses the matrix (e.g. "Distance matrix is not symmetric.") |
| `order_distances` | input `distances` (a `distances` object); params `OrderDistancesParams`: `ordered_leaves` (default false: also put the leaves in the optimal order, for at most 2,000 rows or columns) and `merges` (default 1000: the most merges in `tree`). Orders the rows and columns as Orange's Distance Map does, by a clustering with average linkage. First checks the memory of the linkage as `hclust` does, and fails with `payload_too_large` (413) if it doesn't fit | object `order` (an array: the item at each position), object `tree` (a `TreeTop`: the highest merges as lines to draw), values `items`, `digest` (the same for the same order), `memory_needed_bytes`, `linkage_seconds` and `seconds` |
| `select_distances` | input `distances` (a `distances` object); params `SelectDistancesParams`: `ranges` (ranges of positions, one after another: the first one and the one after the last). First compares the memory that the copy needs with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | object `distances` (kind `distances`): the distances between these items, as Orange's `DistMatrix.submatrix`. Values `items` and `labels` (between columns, their names) |
| `transform_distances` | input `distances` (a `distances` object); params `TransformDistancesParams`: `normalization` (`none`, the default, `unit`: to [0, 1], `symmetric`: to [-1, 1], or `sigmoid`: 1/(1+exp(-X))) and then `inversion` (`none`, the default, `negative`: -X, `one_minus`: 1 - X, `largest_minus`: max(X) - X, or `reciprocal`: 1/X), as Orange's Distance Transformation. The least and the largest distance are those of all known ones. First compares the memory of the second matrix with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | object `distances` (kind `distances`): an `Orange.misc.DistMatrix` between the same items. Values `items`, `infinite` and `missing` (how many of the new distances are), `memory_needed_bytes` and `seconds` |
| `mds` | input `distances` (a `distances` object) and/or `data` (the output's table; without `distances`, the table to compute Euclidean distances from, after `Orange.projection.MDS`'s preprocessors); params `initialization` (`pca`, the default: Torgerson's classical MDS, or `random`, seeded), `max_iter` (1 to 10000, default 300) and `step` (iterations per step, default 25). Optimizes as Orange's MDS widget does: `Orange.projection.MDS` (SMACOF) in steps, each from the last positions, until `max_iter` or until the stress stops improving. First compares the memory it needs (`mds_memory_bytes`: 6 matrices of n × n × 8 bytes besides the distances; 7 and 4 copies of the data from a table) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | with `data`, table `table`: the data plus meta columns "mds-x" and "mds-y"; otherwise object `embedding` (kind `other`: the n × 2 positions). Values `items`, `axis`, `iterations` (SMACOF's), `steps`, `converged` (stopped before `max_iter`), `stress` (Kruskal's, as the widget shows it), `memory_needed_bytes`, `memory_budget_bytes` and `seconds` (`distances`, `initialization`, `optimize`). Fails with `bad_request` and Orange's message where the widget refuses the input (e.g. "Data and distances dimensions do not match.") |
| `rank` | input `data`; params `methods` (a list of `Orange.preprocess.score` classes by name: `InfoGain`, `GainRatio`, `Gini`, `ANOVA`, `Chi2`, `ReliefF`, `FCBF`, `UnivariateLinearRegression`, `RReliefF`); part `scorers` (optional: a list of learners that score features, e.g. random forest or logistic regression). Scores the features on all rows as Orange's Rank widget does, with its fallbacks (a method that refuses the table is called for each feature; one that still fails gives no scores). First compares 12 copies of the features and target (n × columns × 8 bytes; measured up to 10 for the methods, 14 for a random forest) with what the worker may still use, and fails with `payload_too_large` (413) if they don't fit | values `methods` (per method, a score per feature), `scorers` (per scorer, a list of rows of scores per feature: one row, or one per class value; `null` if it failed), `failed` (names of the methods and scorers without scores), `has_missing` (the features or target have missing values), `rows` and `seconds`. A missing score is `null`, an infinite one `"inf"` or `"-inf"` |
| `score_plots` | input `data`; params `PlotScoresParams`: `plot` (`mosaic`, `sieve`, `linear_projection` or `radviz`), `columns` (the indices of the columns to combine), `first` (how many combinations earlier jobs scored, default 0), `seconds` (about how long to score, default 1), `limit` (at most this many scores, default 2000), `max_cells` (default 20000), `least` and `most` (not for `sieve`: the numbers of columns of a combination; at most 4 for `mosaic`), `color` (the index of the column that colours the plot, or `null`; a projection needs one), `placement` (`linear_projection`: `circular`, the default, `lda` or `pca`) and `sort` (put the columns into Orange's order first). Scores the next combinations of columns as Orange's Mosaic Display ("Find Informative Mosaics"), Sieve Diagram ("Score Combinations"), Linear Projection ("Suggest Features") and Radviz ("Suggest features") do, always on all rows | values `scores`, `total` (the number of combinations), `columns` (in the order that the combinations follow: the next job's `columns`) and `failed`. For the projections, a score is Orange's (from the nearest rows in the plot; the smaller, the better), and `null` for a combination with fewer than ten rows without missing values, or one that can't be scored for a reason in `failed`: the reasons, with the number of combinations of this job (for example that LDA fails, because a column is constant); the others are scored. For the others, it is the p-value of a χ² test, so smaller is better; its base-10 logarithm, which is negative, where the p-value is too small for a number; 2 if there is no test; `null` for a combination with more than `max_cells` cells (four per numeric column), which isn't scored |
| `project` | input `data`; params `ProjectParams`: `method` (`lda`, `pca`, `radviz` or `freeviz`), `columns` (the indices of the columns to project), `target` (`lda` and `freeviz`: the index of the target), and for `freeviz` `seconds` (about how long to optimize, at least one iteration; default 0: only scale the columns and put the anchors on a circle), `gravity` (or `null`) and, to go on after an earlier job, its result's `projection` as `start`, its `iteration` and its `ten_before`. Finds the projection that Orange's Linear Projection, Radviz or FreeViz finds, on all rows. First compares the memory it needs (32 bytes per value, and for FreeViz 900 per row and 50 MB per thread) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | values: a `ProjectResult`: `projection` (as in `StatsRequest`), and for `freeviz` `iteration`, `ten_before` (where the anchors were when `iteration` was last a multiple of ten), `moved` (the farthest that one moved in the last ten iterations; `null` if the job didn't count ten to the end), `done` (they have come to rest, as in Orange) and `every_pair` (whether the forces were computed for each two rows: up to 10,000 rows). Fails with `bad_request` and Orange's message where the widget refuses the data (e.g. "At least two data instances are required") |
| `pca` | input `data`; params `PCAParams`: `components` (at most this many, default 100) and `normalize` (default true: divide each column by its standard deviation, but for times). Finds the principal components of all features on all rows, as Orange's PCA widget prepares them: a column for each value of a categorical feature, and the column's mean for a missing value. Always exact, from the products of the columns with each other, from the singular values of a table with fewer rows than columns, or by Lanczos' method for a sparse table with more than 2000 columns. First compares the memory it needs (up to 80 bytes for each two columns, or 44 per value with fewer rows than columns, or 7 copies of a sparse table) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | object `components` (kind `other`: a `PrincipalComponents` of `protocol/principal_components.py`: the columns, their means and factors, the loadings and the share of the variance of each component, NaN if the data is constant). Value `rows`. The recipe `protocol.recipes.components.ComponentColumns` adds the rows' components to the table. Fails with `bad_request` and Orange's message where the widget refuses the data (e.g. "At least 1 feature is required"), or with the names of the features that have infinite values |
| `correlations` | input `data`; params `CorrelationsParams`: `method` (`pearson`, the default, or `spearman`), `impute` (default true: a missing value counts as the column's mean; otherwise each pair is compared on the rows that have values in both columns), `feature` (the index of a numeric column, for only the pairs with it; default `null`: all pairs) and `limit` (at most this many pairs, the strongest ones, default 1000000). Compares the numeric columns (target, metas and features) on all rows, but for constant ones, as Orange's Correlations widget. First compares the memory it needs (130 bytes for each pair, or 220 without `impute`, 80 bytes per row for each thread, and for `spearman` 4 bytes per value) with what the worker may still use, takes fewer threads if there isn't enough for all, and fails with `payload_too_large` (413) if there isn't enough for one | object `correlations` (kind `other`: a `Correlations` of `protocol/correlations.py`: for each pair, the strongest first, the indices of its columns, the correlation, its p-value and its false discovery rate among all pairs, NaN where there is no correlation; the number of all pairs, of those without a correlation, and the constant columns). Values `rows` and `pairs`. Fails with `bad_request` and Orange's message where the widget refuses the data ("At least two numeric features are needed."), or if `feature` is constant |
| `outliers` | input `data`; params `OutliersParams`: `method` (`svm`, `covariance`, `lof` or `isolation_forest`), the parameters of Orange's learner of the method: `nu` (default 0.5) and `gamma` (default 0.01) for `svm`, `contamination` (more than 0, at most 0.5, default 0.1) for the others, `support_fraction` (`covariance`, default `null`: half of the rows), `n_neighbors` (default 20) and `metric` (`euclidean`, the default, `manhattan`, `cosine`, `jaccard`, `hamming` or `minkowski`) for `lof`, `random_state` (`covariance` and `isolation_forest`, default `null`: random); and `most_seconds` (default `null`). Finds which rows are outliers as Orange's Outliers widget does: the method learns from all rows with a target value, prepared as Orange's learner prepares them, and judges all rows. First compares the memory it needs with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit; then times a small part of the work, and fails with `bad_request` if all of it would take more than 2 hours, as for values that can't be used | object `outliers` (kind `other`: a `protocol.outliers.FoundOutliers`, which rows are outliers and, for `covariance`, their squared Mahalanobis distances), which the recipes `OutlierRows` and `OutlierColumns` of a `derive` job name by its ID. Values `rows`, `outliers` (how many), `learned_from` (the rows with a target value) and `expected_seconds` (how long the machine expected it to take). If that is more than `most_seconds`, there is only this value and no object |
| `neighbors` | inputs `data` and `reference` (two tables with the same features, in any order); params `NeighborsParams`: `metric` (`euclidean`, the default, `manhattan`, `cosine`, `mahalanobis`, `hamming`, `pearson`, `pearson_absolute`, `spearman`, `spearman_absolute` or `jaccard`), `normalize` (default false; for `euclidean` and `manhattan`: divide each numeric feature by its deviation) and `most_seconds` (default `null`). Finds the distance of each row of `data` to the nearest row of `reference`, as Orange's Neighbors widget does: what the metric needs is learned from `data`. It compares some rows at a time and keeps no matrix. First compares the memory it needs (up to 137 bytes per row, 24 per value of `reference`, 44 MB for each thread, and for `mahalanobis` 48 bytes for each two features) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit; then times a small part of the work, and fails with `bad_request` if all of it would take more than 2 hours, as for features that can't be compared | object `distances` (kind `other`: a `protocol.neighbors.ReferenceDistances`: the distance of each row, NaN where it isn't defined, and which rows of `data` are rows of `reference`, by their IDs), which the recipe `NeighborRows` of a `derive` job names by its ID. Values `rows`, `references`, `excluded` (the rows of `data` that are rows of `reference`), `undefined` (how many of the others have no distance), `imputed` (whether missing values were replaced), `as_numbers` (the categorical features that count as numbers), `left_out` (the features that can't be normalized) and `expected_seconds` (how long the machine expected it to take). If that is more than `most_seconds`, or if all rows are rows of `reference`, there is no object, and only the first three values, in the first case with `expected_seconds` |
| `k_distances` | input `data`; params `KDistancesParams`: `metric` (`euclidean`, the default, `manhattan` or `cosine`), `normalize` (default true: center the features and divide them by their deviations), `min_samples` (at least 1, default 4: the rows that a core row needs within the neighbourhood distance, itself included) and `most_seconds` (default `null`). Finds the nearest rows of each row, prepared as Orange's DBSCAN widget prepares them. First compares the memory it needs with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit; then times a small part of the work, and fails with `bad_request` if all of it would take more than 2 hours, as for values that can't be used | object `neighbors` (kind `other`), for `dbscan` jobs. Values `rows`, `neighbor` (`min_samples` + 1: whose distances the curve shows), `ranks` and `distances` (some points of the curve of all rows' distances, the largest first), `eps` (the distance that a tenth of the rows exceed, but at least 0.01) with its rank `cut`, `last` (the rank of the last distance above 0.01) and `expected_seconds`. If that is more than `most_seconds`, there are only `rows` and `expected_seconds`, and no object |
| `dbscan` | input `neighbors` (the object of a `k_distances` job); params `DBSCANParams`: `eps` (the neighbourhood distance, more than 0) and `most_seconds` (default `null`). Finds the clusters that scikit-learn's `DBSCAN` finds, with the same numbers. Checks the memory as `k_distances` does. Fails with `bad_request` for more than 100,000 clusters | object `clusters` (kind `other`: a `protocol.clusters.FoundClusters`, the number of each row's cluster, -1 for none, and which rows are core rows), which the recipe `DensityColumns` of a `derive` job names by its ID. Values `rows`, `clusters`, `core` (how many core rows), `unclustered` (rows in no cluster) and `expected_seconds`, as for `k_distances` |
| `neighbor_graph` | input `data`; params `NeighborGraphParams`: `metric` (`euclidean`, the default, `manhattan` or `cosine`), `normalize` (default true: divide the features by their deviations), `components` (at most this many principal components are compared, default 25; `null`: the features), `neighbors` (1 to 200, default 30: the nearest rows that each row is connected with, itself included) and `most_seconds` (default `null`). Connects the rows as Orange's Louvain Clustering widget does; the weight of a connection is the share of the nearest rows that two rows have in common. Checks the memory and the time as `k_distances` does | object `graph` (kind `other`), for `louvain` jobs. Values `rows` and `expected_seconds`. If that is more than `most_seconds`, no object |
| `louvain` | input `graph` (the object of a `neighbor_graph` job); params `LouvainParams`: `resolution` (at least 0, default 1) and `most_seconds` (default `null`). Finds the clusters that python-louvain finds with Orange's seed, numbered by their size. Checks the memory as `k_distances` does (4,000 bytes per row), estimates the time from a small part, and fails with `bad_request` for more than 2 hours or more than 100,000 clusters | object `clusters` (a `FoundClusters` without core rows), which the recipe `CommunityColumn` of a `derive` job names by its ID. Values `rows`, `clusters` and `expected_seconds`. If that is more than `most_seconds`, no object and no `clusters` |
| `manifold` | input `data`; params `ManifoldParams`: `method` (`tsne`, `mds`, `isomap`, `lle` or `spectral`), `n_components` (1 to 10, default 2) and the parameters of Orange's Manifold Learning for the method: `metric` (`euclidean`, the default, `manhattan`, `chebyshev` or `jaccard`), `perplexity` (default 30), `early_exaggeration` (default 12) and `learning_rate` (default 200) for `tsne`; `initialization` (`pca`, the default, or `random`) for `tsne` and `mds`; `max_iter` (at least 1, default 1000) for these two and `lle`; `n_neighbors` (1 to 100, default 5) for `isomap` and `lle`; `lle_method` (`standard`, the default, `modified`, `hessian` or `ltsa`); `affinity` (`nearest_neighbors`, the default, or `rbf`) for `spectral`; and `most_seconds` (default `null`). Finds the numbers that Orange's widget finds, but for the axes' directions. First compares the memory it needs (`embedding_memory_bytes` in `protocol/memory.py`) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit; then times a small part of the work, and fails with `bad_request` if all of it would take more than 2 hours, as for values and parameters that can't be used | object `embedding` (kind `other`: an array with a row for each row of the table and a column for each component), which the recipe `EmbeddingColumns` of a `derive` job names by its ID. Values `rows`, `expected_seconds` and, by the method, `groups` (how many groups of rows have no connection with each other in the graph of the neighbors), `undetermined` (whether other embeddings fit as well) and `not_placed` (rows without a place, whose coordinates are missing). If it would take more than `most_seconds`, there are only `rows` and `expected_seconds`, and no object |
| `som` | input `data`; params `SOMParams`: `size_x` and `size_y` (the cells in a row and the rows of cells, 5 to 100; both `null`, the default: as Orange proposes for the number of rows), `hexagonal` (default true: every other row is half a cell further to the right and has one cell less), `initialization` (`pca`, the default, or `random`), `seed` (default 0, also for what `pca` takes at random) and `most_seconds` (default `null`). Trains a self-organizing map with the numeric features of all rows without missing values, scaled to values from 0 to 1: with Orange's algorithm if that takes less than about half a minute, else, and for sparse tables, with the batch algorithm. First compares the memory it needs with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit; then times a small part of the batch algorithm, and fails with `bad_request` if all of it would take more than 2 hours, as for a table without numeric features or with fewer than two such rows | object `map` (kind `other`: a `protocol.self_organizing_map.TrainedMap`, the number of each row's cell, -1 for none, and its squared distance from what the cell stands for), which the recipe `MapRows` of a `derive` job names by its ID. Values `rows` (in the map), `missing` (rows that aren't), `size_x`, `size_y`, `counts` (the rows in each cell, row by row), `batch` (whether the batch algorithm trained it) and `expected_seconds` (0 for Orange's algorithm). If that is more than `most_seconds`, no object and only `rows` and `expected_seconds` |
| `som_colors` | inputs `data` (the table of the `som` job) and `map` (its object); params `SOMColorsParams`: `column`, the index of a numeric or categorical column. Counts the rows with each of its values in each cell; those of a numeric column in at least four bins, which Orange makes from the values of all rows in the map | object `colors` (kind `other`: a `protocol.self_organizing_map.CellColors`) |
| `overlaps` | input `tables`: a list of one to five tables; params `OverlapsParams`: `by` (`identity`, the default: rows made from the same loaded row; `equality`: rows with the same values, for tables with the same columns; or `column`: rows with the same text) and, for `column`, `column`, the name of a text column that all tables have. Counts how many rows the tables have in common, over all rows. First compares the memory it needs (85 to 110 bytes per row of all tables) with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | values: an `OverlapsResult`: `counts` (the different rows in each region of a Venn diagram: number 5 = 1 + 4 has those that only the first and the third table have; number 0 is always 0) and `rows` (the rows of each table; by a column, those with a text). No IDs or texts are in it |
| `heat_map` | input `data`; params `HeatMapParams`: `columns` (the indices of the numeric features to draw), `merge` (default false: merge the rows into `clusters` clusters, default 50, by k-means; a table with more than `max_rows` rows, default 20000, or `max_values` values, default 5000000, is merged anyway), `split_by` (the index of a categorical column that splits the rows, not with merged rows), `column_groups` (lists of indices from `columns`, if the columns are split), `max_parts` (at most this many groups of rows times groups of columns, default 1000), `row_clustering` and `column_clustering` (0: none, the default, 1: clustering, 2: with the optimal order of the leaves), `text` and `color` (the indices of columns that annotate the rows). Computes what Orange's Heat Map draws, on all rows. First compares the memory that k-means and the clustering need with what the worker may still use, and fails with `payload_too_large` (413) if it doesn't fit | object `heat_map` (kind `other`: a `HeatMap` of `protocol/heat_map.py`: the values of each drawn row, its place in the groups of rows and columns, SciPy's linkage matrix of each group, how many rows a merged row stands for, the clusters' centres, and the annotations). Values `rows`, `drawn` (0 without any value to draw), `merged` and `seconds`. Clustering that would take longer than Orange allows is left out: the object says how far each went. Fails with `bad_request` and Orange's message where the widget refuses the data (e.g. "Not enough instances for clustering") |
| `sleep` | none; params `seconds` (default 1), `steps` (default 10), `fail` (default false) | values `seconds` and `steps`; a test operation that reports progress once per step, can be cancelled, and with `fail` raises an error at the end |

The table endpoints start jobs of kinds `load_table` and `derive`; they can't be started through `POST /v1/jobs`.

#### `GET /v1/jobs/{id}`

Returns `JobInfo`: state, progress, status text and error.

#### `GET /v1/jobs/{id}/result`

Returns `JobResult` for a job in state `done`. See **Jobs** above.

#### `DELETE /v1/jobs/{id}`

Cancels a queued or running job. Returns its `JobInfo`, already in state `cancelled`; a running operation stops at its next cancellation check. Cancelling a finished job changes nothing.

### Objects

Objects are results kept on the machine: models, distance matrices, evaluation results and other Python objects. They are listed in job results as `ObjectInfo`: `id`, `kind` (`model`, `distances`, `results`, `table`, `stats`, `other`), `type` (the qualified class name), `size_bytes` (size of the pickle, so the add-on can warn before large downloads), `shape` (for distance matrices), `description`, `content_key` (for models from `POST /v1/models`, else `null`), `created_at`.

#### `GET /v1/objects`

All objects on the machine, oldest first, as `ObjectList`. The add-on looks for a model's `content_key` in it before it sends the model.

#### `GET /v1/objects/{id}`

Returns the object as a pickle, for example to download a trained model.

The machine pickles the object once into a file and serves that file, with `Content-Length`, an `ETag` and `Accept-Ranges: bytes`. A download that broke off continues with `Range: bytes=<received>-` and `If-Range: <ETag>`: the answer is `206` with the rest of the same file, or `200` with the whole file if it changed. The machine keeps the files of the 4 most recently downloaded objects; deleting an object deletes its file.

#### `GET /v1/objects/{id}/info`

What the object is, as `ObjectInfo`. `not_found` if the machine doesn't have it any more, for example after its worker restarted. The add-on asks before it uses an earlier job's object in a step again.

#### `DELETE /v1/objects/{id}`

Frees the object. Returns `DeleteResponse`.

#### `POST /v1/models`

Keeps an Orange model from the user's computer on the machine, for Cloud Predictions. Runs as a job of kind `load_model`.

- Body: `LoadModelRequest`: `upload_id` (from `POST /v1/uploads`; the file is the model's pickle, made with `dumps`), `name` (for messages) and `content_key` (names the model by its contents).
- The job gives the object `model` with the `content_key`, for `predict` like the models of `fit`, and the uploaded file is deleted when the job ends, also when it fails or is cancelled before it runs. Values: `model_type`.
- `bad_request` if the file isn't an Orange model, or needs a package or a class that the machine hasn't: the message names it. `payload_too_large` if the machine hasn't the memory: about 2.5 times the file's size while it reads the model.

### Distances

Distance matrices on the machine: from a file, to a file, and parts of them for the widgets that show them. `{id}` is the object ID of a matrix (kind `distances`). Rows and columns are named by their positions from 0.

#### `POST /v1/distances`

Reads a distance matrix from a file, for Cloud Distance File. Runs as a job of kind `load_distances`.

- Body: `LoadDistancesRequest`: `uri` or `upload_id` (where the file is, as in `POST /v1/tables`), `format` (`dst`: Orange's text format, or `xlsx`: Excel; default: by the file's name), `name` (default: the file's) and `auto_symmetric` (default `true`: if one side of the diagonal has no distances, copy the other side).
- The job gives the object `distances` (an `Orange.misc.DistMatrix`) and the table `items`, which says what the distances are between: between rows, a row for each with the meta column `label`, if the file has labels; between columns, a numeric column for each and no rows. Values: `items`, `axis` (`rows` or `columns`), `labels` (the columns' names, else `null`), `missing` (how many distances the file doesn't have; they are 0), `notes` (sentences on how the file was read) and `seconds`.
- The file is copied to the machine's disk first. Its first lines say how large the matrix is, and the memory is checked before it is made: `payload_too_large` if it doesn't fit. A file that isn't a distance matrix, is damaged or ends too early gives `bad_request` with the reason.

#### `POST /v1/distances/{id}/export`

Writes the matrix to a file on the machine's disk, for Cloud Save Distance Matrix. Runs as a job of kind `export_distances`; its values are `download_id`, `size_bytes` and `warnings`, as for `POST /v1/tables/{id}/export`, and the file is fetched or sent to storage in the same way.

- Body: `ExportDistancesRequest`: `format` (`dst` or `xlsx`).
- The numbers have all their digits, so `POST /v1/distances` gives the same matrix for the file. A `.dst` file has only the distances below the diagonal if those above it are the same. An `.xlsx` file always has all of them, and more than 16,384 columns (with labels, 16,383) give `payload_too_large`.

#### `GET /v1/distances/{id}`

What a widget has to know of all distances, as `MatrixInfo`: `n_items`, `axis` (`rows` or `columns`: what was compared), `symmetric`, `least` and `largest` (of all distances), `zero_diagonal`, `label_columns` (the columns of the table that can label the rows, or "Attribute names" between columns) and `label` (the one that Orange's Distance Matrix shows first, or `null`). `infinite` says whether a distance is infinite, or so large that averages would be; `least` and `largest` are then those of the others. The machine reads the whole matrix once and remembers the answer.

#### `POST /v1/distances/{id}/cells`

Some of the distances, or averages of blocks of them. Body `CellsRequest`:

- `rows` and `columns`: the first position and the one after the last.
- `block` (default 1): each cell is the average of all distances between this many rows and this many columns. The last blocks may have fewer, and their averages are of those they have. An answer has at most 1,000,000 cells.
- `order` (optional): the ID of the object `order` of an `order_distances` job. The positions, and the blocks, are then in this order.
- `labels` (optional): label the rows and columns by this one of `label_columns`; or `numbers` (default false): by their numbers from 1 in the order of the matrix.

Returns a pickled `MatrixCells`: `cells` (an array, a row for each row or block), and with labels `row_labels` and `column_labels` (`ItemLabels`: `texts`; and for single rows and a column with colors, `values` and the `span` of the whole column). The text of a block has its first items and how many more it has.
