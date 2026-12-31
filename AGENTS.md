# AGENTS.md

Notes for AI coding agents, and for people, working on this repository. [README.md](README.md) says what the project is for users. [docs/dev.md](docs/dev.md) has the full development guide.

## What this is

`orange3-cloud` is an add-on for [Orange Data Mining](https://orangedatamining.com). Users build workflows in Orange on their own computer as usual, and the heavy computation runs on a machine in their own cloud account: a Google Cloud project, an AWS account or an Azure subscription. The same machine can also run locally in Docker ("local mode"), which is how most development and tests work. The add-on also has an assistant, a panel in Orange where users describe what they want and Claude draws the workflow, with their own Anthropic API key and with or without a cloud machine.

The code has two sides in one Python package:

- **The add-on** runs inside Orange on the user's computer: Cloud widgets, the Cloud settings dialog, and a client that starts machines and talks to them.
- **The machine** (`orangecontrib/cloud/server/`) is an HTTP API server that runs headless on the cloud machine. It keeps tables in memory and runs jobs on a local Dask cluster.

How they fit together:

- They talk over a versioned HTTP API (v1), defined in `protocol/` and documented in [docs/api-v1.md](docs/api-v1.md). Requests carry a bearer token, over TLS with a self-signed certificate that the add-on pins.
- At boot, the machine installs the user's exact Python and package versions (`docker/bootstrap.py`). So Orange objects such as learners, models and domains can travel between the two sides as pickles.
- Data stays on the machine. The laptop holds handles to it, such as `RemoteTable` and `CloudModel`, plus small samples.

## Layout

```
orangecontrib/cloud/
    protocol/       API v1, shared by both sides: wire.py (version, headers), errors.py, machine.py, tables.py, jobs.py,
                    memory.py (estimates), formulas.py (which columns' formulas hold nothing learned from data), endpoints.py (ENDPOINTS), the pickler (pickles.py: dumps/loads, dump/load),
                    the χ² numbers of a table of counts (contingency.py), what a heat map draws (heat_map.py), a projection's numbers (projections.py), principal components (principal_components.py), correlations (correlations.py), which rows are outliers (outliers.py), how far rows are from reference rows (neighbors.py), parts of a distance matrix (distances.py), distance matrices in files (distance_files.py), silhouettes (silhouettes.py), the clusters that a job found (clusters.py), a self-organizing map (self_organizing_map.py), whole tables on their way between the sides (table_file.py: their values as a file,
                    local_columns.py: their columns), tables saved as files (exports.py), rough durations in words (durations.py), the anonymous usage statistics' two messages (usage.py, which the collector uses too, so it imports only pydantic) and the add-on's own recipes (recipes/: a module per family)
    env.py          the user's Python and package versions (EnvironmentSpec)
    settings.py     the add-on's settings, in Orange's settings store, with each provider's own (ProviderSettings)
    client/         HTTP client (api.py, with errors.py, downloads.py and connections.py), CloudSession, machine providers
                    (providers/: the interface in base.py, registry.py, sizes.py, prices.py (each cloud's
                    <cloud>_prices.json), setup_checks.py (the setup checks' results), cli_tools.py (the clouds'
                    command-line tools), cloud_vm.py (this computer's address, boot progress), cloud_init.py and
                    machine_images.py (machines that get their settings as files), uploads.py (what the clouds'
                    storage of uploaded files shares), saving.py (files that the machine sends to storage
                    through links; <cloud>_saving.py), local Docker, Google Cloud (gcp*.py), AWS (aws*.py),
                    Azure (azure*.py)), usage.py (the anonymous usage statistics: counting, the one guard, and
                    sending), and for the assistant claude.py (the models, their prices, the connection and
                    the conversation), claude_errors.py (problems with Claude in words for users),
                    claude_key.py (the API key in the computer's password store) and background.py
                    (requests that the user can stop at any moment)
    data/           RemoteTable, CloudModel, CloudDistances, local_table.py and local_model.py (a local
                    table and a local model on their way to the machine), viewer_data.py (a downloaded model
                    for Orange's viewers), memory estimates
    gui/            Cloud settings dialog, each provider's page (provider_page.py; account_page.py, the base of the
                    clouds' pages: gcp_page.py, aws_page.py, azure_page.py), size picker, relay.py (results from
                    background threads), stop_machine.py (Stop: when it can, its question, the machine's cost),
                    downloads.py (the question before a large download), quit_question.py (the question when
                    Orange quits with a cloud machine running), usage_notice.py (the notice about the usage
                    statistics), usage_box.py (their box in Cloud settings), the assistant's panel
                    (assistant_panel.py, with assistant_parts.py: the widgets it is made of,
                    assistant_style.py: its colors and what it draws itself,
                    assistant_examples.py: its example messages, assistant.py: what it talks to,
                    assistant_account.py: the API key and the model, shared by all windows,
                    assistant_setup.py: the page for them, assistant_dock.py: its place in
                    Orange's windows, and assistant_button.py: the button that shows and hides it), what answers there (assistant_claude.py: what happens to a
                    message, assistant_instructions.py: what Claude gets and the form of its answers,
                    assistant_widgets.py: the widgets that it can use, assistant_cloud_data.py: which
                    of them work on cloud tables, assistant_canvas.py: what is on the canvas,
                    assistant_plan.py: what a workflow of Claude's changes there and what is wrong
                    with it, assistant_layout.py: where new widgets go, assistant_drawing.py: the
                    drawing, in one step to undo)
                    and fit_screen.py (the Cloud settings dialog's scrolling, fitted to the screen)
    widgets/        Cloud widgets; sections.py has their sections in Orange's toolbox, base.py is their
                    base class, summaries.py what the status bar says about a cloud table, task.py what its background work gets, left_on_machine.py what its jobs left on the machine and when that is deleted, step.py the
                    base of the widgets that change a table with one step, finding.py the base of those whose job leaves what it found on the machine and may take long, clustering.py the base of those of them that find clusters in two jobs, training.py the base of those that train Orange's learners, uploads.py the base of those that use the cloud's storage, local_models.py sends models on this computer to the machine, reading.py the base of those that load a file, saving.py the base of those that save one, save_targets.py where they save, viewer.py the viewers', plots.py what the viewers' plots share, cells.py and mosaic.py what the viewers with cells of value combinations share and where a mosaic's cells are, heat_map.py the view of Cloud Heat Map, projections.py the base of the projections (with projection_graph.py, their plots, and color_regions.py, the colours between the points), distances_output.py the base of those that make a distance matrix, distances_viewer.py the base of those that show one (with distance_matrix_view.py, its table, and distance_map.py, its image), silhouette.py the view of Cloud Silhouette Plot, map_view.py that of Cloud Self-Organizing Map, vizrank.py the dialogs that rank a viewer's plots with jobs, selection.py what their selections share and point_selection.py those of points, help/ their help pages and the assistant's, dev/ holds
                    test widgets
    server/         the API server on the machine: app, jobs (worker.py: the operations' side, with the table store; room.py: which derived tables go when memory runs out; blas_threads.py: all threads for matrix calculations after each job), file loader (loader.py, with csv_file.py and parquet_file.py) and sources, table_writer.py (tables saved as files), distance_reader.py (with excel_sheet.py, which reads Excel files with little memory) and distance_writer.py (distance matrices from and to files), links.py (sends them to storage), rules.py (CN2 Rule Induction's classes without Qt), object downloads and downloads.py (files that jobs wrote), ops/ (a module per job kind, listed in registration.py; cross_products.py: the products of columns that covariances and correlations come from; nearest_rows.py: the nearest rows of each row; model_columns.py: which columns a model needs that a table hasn't; parallel.py and parts.py: work side by side, in threads and processes; new_columns.py: the columns of Feature Constructor, blocks of rows side by side; learners.py: what is inside of a learner and how many cores it gets; logistic.py: Logistic Regression on large tables, in fewer steps; sparse_rows.py: rows without the zeros that categories become; folds.py: the rows with a target value and the folds of a cross-validation; stacking.py: Stacking's folds side by side; viewer_data.py: what Orange's viewers need with a model; rule_time.py: how long CN2 takes; stats/: a module per kind of statistics, listed in its registration.py)
docker/             the machine image (Dockerfile), bootstrap.py and boot_platforms.py (a small Platform class per
                    place it runs)
collector/          the service that takes the usage statistics' messages and writes them to BigQuery (app.py,
                    bigquery.py), its image and setup.sh, which sets up its Google Cloud project and deploys it; not
                    part of the Python package. No version of the add-on sends anything to it yet
scripts/            dev setup, local machine, demo data, benchmark, cloud test accounts, dev registry setup, the
                    clouds' bundled prices (update-<cloud>-prices.py), the release's checks (release.py) and the
                    daily check's report (daily-check.py)
examples/           demo workflows (.ows)
tests/              smoke tests
docs/               dev.md (setup and how things work), api-v1.md, setup-gcp.md, setup-aws.md and
                    setup-azure.md (users' Google Cloud, AWS and Azure setup), gcp-checklist.md,
                    aws-checklist.md and azure-checklist.md (manual tests on each cloud), supported-widgets.md
                    (Orange's widgets on cloud data), images/ (the docs' screenshots), demo-taxi.md (a year
                    of NYC taxi trips) and demo-higgs.md (the 11M-row demo)
.github/            workflows/ (CI, image, daily check, release), ISSUE_TEMPLATE/ (bug report, feature request),
                    dependabot.yml
CHANGELOG.md        a section per release (## X.Y.Z), which the release workflow requires and uses as the notes
CONTRIBUTING.md, SECURITY.md   how to contribute, and how to report a vulnerability privately
```

## Commands

Run these from the repository root. [docs/dev.md](docs/dev.md) explains each one.

```sh
scripts/dev-setup.sh                           # create .venv with Orange and the add-on (editable)
scripts/run-orange.sh                          # start Orange from .venv
.venv/bin/ruff check .                         # style check, function size, swallowed errors
.venv/bin/ruff format --check .                # formatting (ruff format . fixes it)
.venv/bin/lint-imports                         # import rules (architecture rules 1-5)
QT_QPA_PLATFORM=offscreen .venv/bin/pytest     # tests (add -m slow for the slow ones)
scripts/local-machine.sh up|status|logs|down   # the machine in Docker, at https://localhost:8443
```

CI runs the style check, the formatting check, the import rules and the tests on Ubuntu with Python 3.11 and Orange 3.40, the oldest versions the add-on supports. Code in `orangecontrib/` must run on Python 3.11. `docker/bootstrap.py` and `docker/boot_platforms.py` run on the image's own Python 3.13. A daily check runs the tests of `main` and of the latest release with the newest Orange on the newest Python it supports, and reports new failures in an issue, the image workflow scans the image with Trivy, and Dependabot proposes updates. The release workflow (`release.yml`) runs when a version tag `vX.Y.Z` is pushed: the same checks, then, after the maintainer approves the `release` environment's deployment, it publishes the version to the public image, PyPI and GitHub releases. Started by hand, it is a trial that only checks and builds.

## Architecture rules

These keep changes in one place: a new API version, a second cloud provider or another widget should touch one module, not many.

1. `protocol/` (the API models, the pickler and the recipes) imports nothing from the rest of the add-on, and no Qt. It is the contract both sides share.
2. `server/` runs headless. It imports only `server/`, `protocol/` and its own libraries. It never imports Qt, Orange's widget code (`Orange.widgets`, `orangewidget`), or the add-on's `client/`, `data/`, `gui/`, `widgets/` or `settings.py`.
3. The add-on's layers, top to bottom: `widgets/` → `gui/` and `data/` (independent of each other) → `client/` → `protocol/`, `env.py` and `settings.py`. A module imports only from its own layer or lower ones.
4. Network code lives only in `client/`, Anthropic's library (`anthropic`) included. The clouds' code (their libraries `google`, `boto3`, `botocore` and `azure`, and their command-line tools such as `gcloud`) stays in `client/providers/`, behind the `ClusterProvider` interface: another cloud is new modules there and its page in `gui/`. There are two exceptions, both in the server: its storage access through `fsspec`/`gcsfs`, and `links.py`, which sends a file to links that the add-on made (plain HTTP, no cloud's code).
5. Qt appears only in `widgets/` and `gui/`, plus `client/session.py`, the bridge that turns the client's work into Qt signals, and `settings.py`, which reads Orange's settings store (`QSettings`, Qt's core, no GUI) and imports Qt only when it opens it.
6. Functions stay small: complexity at most 12 and at most 6 arguments. Modules stay under about 800 lines; split a long module before adding much to it.
7. Never swallow errors. Catch broad exceptions only at boundaries (the job runner, API handlers, widget callbacks), report them there as a protocol error code or a widget error message, and give the reason in a `# noqa: BLE001` comment. No bare `except`, and no `except …: pass`.
8. Public functions and classes have type hints and a one-line docstring.

Ruff checks rules 6 and 7, and `lint-imports` checks rules 1 to 5 with the contracts in `pyproject.toml`.

## Conventions

- **Don't change Orange.** Never edit Orange's files or monkey-patch its classes at runtime, and don't rely on unreleased Orange changes. Everything lives in this add-on.
- **API changes:** `protocol/` and [docs/api-v1.md](docs/api-v1.md) change together. An incompatible change needs a new API version. The add-on refuses to work with a machine whose API or `orange3-cloud` version differs from its own.
- **Cloud widgets** subclass `OWCloudBaseWidget` in `widgets/base.py` (one that changes a table with one step `OWCloudStepWidget` in `widgets/step.py`), and each has a help page in `widgets/help/`. A widget's `category` (a section of `widgets/sections.py`) and `priority` are those of the Orange widget whose work it does. See "Writing a Cloud widget" in [docs/dev.md](docs/dev.md).
- **Modules, not `__init__.py`:** a package's `__init__.py` holds only its docstring, and code is imported from the module that defines it (no re-exports). The one exception is `widgets/__init__.py`: what Orange looks for there (`widget_discovery` from `widgets/sections.py`, and where the help pages are) and the import that registers `widgets/summaries.py`. A test checks it.
- **Pickles** between the add-on and the machine go through `dumps` and `loads` in `protocol/pickles.py` (`dump` and `load` for files), never plain `pickle`: they handle Orange objects that plain `pickle` can't, and the classes of Orange's widget modules that recipes and steps use (Feature Constructor's expressions, Create Class's rules, Split's formulas, Preprocess's "Remove numeric features") or that are learners and models (CN2 Rule Induction's), whose modules need Qt (the machine has none; `server/expressions.py`, `server/preprocessors.py`, `server/rules.py` and `protocol/recipes/split.py` have stand-ins). Importing `protocol/` imports no Qt: the pickler imports a widget module only to unpickle one of its classes, and `class_by_name` only the modules of `BY_NAME_CLASSES`.
- **Code that follows Orange's** (because Orange's widgets can't be subclassed or need Qt) names the Orange functions and classes it follows in `tests/test_orange_copies.py`, with a fingerprint of each; the daily check against the newest Orange fails when one changes.
- **No credentials or connection settings in `.ows` workflow files.**
- **What the assistant sends to Anthropic** is described in three places that change together, and before the code does: `WHAT_IS_SENT` in `gui/assistant_setup.py`, `widgets/help/assistant.html` and "What the assistant sends" in the README. It never sends data, names of columns or files, settings, or titles and texts that users wrote on the canvas.
- **No private details in git:** Google Cloud project IDs, AWS account IDs, Azure subscription IDs, bucket and storage account names, IP addresses, account details or tokens. Local values go in the git-ignored `.orange3-cloud-dev.env`, and CI reads them from GitHub Actions secrets (masked in the logs, which are public).
- **Tests stay small:** smoke tests that prove what changed, and no test matrices.
- **Keep the docs current:** update [docs/dev.md](docs/dev.md) when setup, commands or behaviour change, the README, [docs/setup-gcp.md](docs/setup-gcp.md), [docs/setup-aws.md](docs/setup-aws.md), [docs/setup-azure.md](docs/setup-azure.md) and the widgets' help pages when what users see changes, and this file when the layout, commands or rules change.
- **License:** GPL-3.0-or-later, the same as Orange. New dependencies must be compatible with it.
