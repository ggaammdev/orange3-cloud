# Development setup

How to set up a development environment for orange3-cloud and run Orange from it.

Supported development platform: macOS on Apple Silicon. Linux and Windows should work, but they aren't tested.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) 0.12 or newer. It also installs the Python version the project uses, so you don't need a system Python.
- git.
- Docker Desktop or OrbStack, for local mode (see "Local machine" below).
- For work on a cloud: its command-line tool (`gcloud`, the AWS CLI 2.32 or newer, or the Azure CLI) and a test account (see "Cloud test accounts" below).

## Set up the environment

From the repository root:

```sh
scripts/dev-setup.sh
```

This creates `.venv` in the repository root with a uv-managed Python. It installs Orange, the Qt binding that Orange's README recommends (PyQt6 with PyQt6-WebEngine), and this add-on in editable mode with its `server` and `dev` extras, the same as:

```sh
uv pip install --python .venv/bin/python -e ".[dev,server]"
```

The add-on adds six sections to Orange's toolbox, "Cloud: Data" to "Cloud: Unsupervised". You can safely run it again: it keeps an existing `.venv` with the right Python version and only installs what is missing.

Environment overrides:

| Variable | Default | Meaning |
|---|---|---|
| `PYTHON_VERSION` | `3.12` | Python version for `.venv`. If it changes, `.venv` is recreated. |
| `ORANGE_VERSION` | `3.41.0` | `orange3` version to install. |

Python 3.12 is the version Orange's own install instructions use. `orange3` 3.41.0 requires Python 3.11 or newer and also publishes wheels for 3.13 and 3.14.

## Run Orange

```sh
scripts/run-orange.sh
```

This starts the Orange canvas (`python -m Orange.canvas`) from `.venv`. Any extra arguments go to Orange. For example, this skips the splash screen and welcome dialog and logs more:

```sh
scripts/run-orange.sh --no-splash --no-welcome -l 2
```

## Installed versions

These versions were installed on 2026-11-19 on macOS 26.6 (Apple Silicon), and orange-canvas-core and orange-widget-base on 2026-12-23:

| Package | Version |
|---|---|
| Python | 3.12.13 (uv-managed) |
| orange3 | 3.41.0 |
| orange-canvas-core | 0.2.11 |
| orange-widget-base | 4.30.0 |
| PyQt6 | 6.12.1 (Qt 6.12.0) |
| PyQt6-WebEngine | 6.140.1 |
| AnyQt | 0.2.2 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |

`scripts/dev-setup.sh` prints the main versions when it finishes. To list everything installed, run `uv pip list --python .venv/bin/python`.

## Local machine

The cloud machine runs from one generic image (`docker/Dockerfile`). In local mode the same image runs in Docker on your computer, at `https://localhost:8443`:

```sh
scripts/local-machine.sh up       # build the image, start the machine, wait until it answers
scripts/local-machine.sh status   # is it running, and with which versions
scripts/local-machine.sh logs -f  # follow its output
scripts/local-machine.sh down     # stop it (keeps the download cache)
scripts/local-machine.sh clean    # stop it and delete the download cache
```

`up` builds the image for your computer's architecture, then writes a new random token, a self-signed certificate for `localhost` (valid for 30 days) and the EnvironmentSpec of `.venv` into `~/.orange3-cloud/local-machine/` (`ORANGE3_CLOUD_LOCAL_DIR` changes the folder). It starts the machine with `docker/docker-compose.yml`, waits until `/v1/info` answers, and prints the main versions and the paths of the token and the certificate (the token itself isn't printed). To call the API by hand:

```sh
D=~/.orange3-cloud/local-machine
curl --cacert $D/cert.pem -H "Authorization: Bearer $(cat $D/token)" https://localhost:8443/v1/info
```

When the container starts, `docker/bootstrap.py` turns the generic image into a copy of your environment:

1. It installs the exact Python version of the EnvironmentSpec with `uv python install`, and creates a fresh virtual environment.
2. It installs the **required** packages at your exact versions. If that fails, the machine stops with an error.
3. It installs `orange3-cloud[server]` at your version, from the first of: the repository mounted at `/src` (local mode), a wheel bundled in a development image if its version matches, or the package index. In local mode the machine therefore always runs the code in your working copy; restart it after changing the server code.
4. It installs the **best-effort** packages, and lists the ones that fail in `/v1/info` under `install_failures`.
5. It starts the API server with HTTPS on port 8443.

uv's download cache, the Python installs and the virtual environment are kept in the Docker volume `orange3-cloud-cache`, so only the first start downloads everything. On an Apple Silicon Mac the first start takes a few minutes, mainly to download the packages and to compile the few that have no wheel for Linux on arm64 (the image has a C/C++ compiler for that); later starts take under a minute.

The bootstrap reads its settings from environment variables in local mode, from the instance metadata on Google Cloud, and from files that cloud-init wrote on AWS and Azure: the token, the TLS certificate and key, the EnvironmentSpec, the idle timeout and the maximum lifetime. The docstring of `docker/bootstrap.py` lists the names. Each place the machine runs is a small `Platform` class in `docker/boot_platforms.py`, next to it (`Environment`, `GoogleCloud`, `AmazonEC2`, `AzureVM`): where the settings come from (`read`), how to tell it runs there (`detect`, for `ORANGE3_CLOUD_CONFIG=auto`), and how the machine stops at the end (`power_off`). Another cloud adds one to `PLATFORMS`. `ORANGE3_CLOUD_IDLE_TIMEOUT` and `ORANGE3_CLOUD_MAX_LIFETIME` (seconds) are passed through by `local-machine.sh`.

The machine stops by itself after the idle timeout (default 30 minutes without requests or jobs; `GET /v1/info` doesn't count) and at the end of the maximum lifetime (default 12 hours); `0` turns a limit off. Jobs keep it running only while Orange is in touch: after an idle timeout without any request, `GET /v1/info` included, it cancels its queued and running jobs (see "When Orange closes or crashes"), and the idle shutdown follows an idle timeout later. Locally the container then exits (compose doesn't restart it); on a cloud the VM powers off (Google Cloud, AWS) or deallocates itself (Azure), so it stops costing compute. The container's exit code says why: `0` after `POST /v1/shutdown`, `3` after the idle timeout, `4` after the maximum lifetime, `143` after `docker stop`. To try it:

```sh
ORANGE3_CLOUD_IDLE_TIMEOUT=20 scripts/local-machine.sh up
docker wait orange3-cloud-local-machine-1   # prints 3 about 20 s later
```

To build the image by hand, from the repository root (`--platform linux/amd64` builds the image the cloud machines use):

```sh
docker buildx build -f docker/Dockerfile -t orange3-cloud-machine:local --load .
```

The machine installs the Python version of your environment. When uv has no build of that exact version (for example 3.10.10 or 3.11.2), it installs the newest release of the same minor version instead; `GET /v1/info` reports both (`python_version_requested`, `python_version`), and `scripts/local-machine.sh up` and the Cloud settings dialog show the difference.

The build context is only `docker/bootstrap.py` and `docker/boot_platforms.py` (see `.dockerignore`). CI (`.github/workflows/image.yml`) builds the amd64 image on pull requests that change `docker/`, `orangecontrib/` or `pyproject.toml` and on every push to `main`, with the add-on wheel of that commit inside. It starts the image without a source folder, so the machine installs the bundled wheel, and checks the versions in `/v1/info` and the idle shutdown. It also scans the image with Trivy and fails on critical problems that have a fix available. The base image is pinned by digest, so Dependabot proposes each new Debian base.

## Development images

Cloud machines can't mount your working copy, so they run a **development image**: the machine image with the add-on wheel of one commit inside (`/opt/orange3-cloud/wheels`). The bootstrap installs that wheel when its version matches yours. To build one by hand:

```sh
uv build --wheel --out-dir /tmp/wheels
docker buildx build -f docker/Dockerfile --platform linux/amd64 \
    --build-context wheels=/tmp/wheels -t orange3-cloud-machine:dev --load .
```

On every push to `main`, CI publishes the tested image to a **private** Artifact Registry repository in the Google Cloud test project:

```
<region>-docker.pkg.dev/<project>/orange3-cloud/machine:dev          # the latest push to main
<region>-docker.pkg.dev/<project>/orange3-cloud/machine:dev-<sha>    # one commit (first 7 characters of its hash)
```

The registry keeps the newest three images and deletes older ones by itself, within about a day (`KEEP_IMAGES` in `scripts/setup-dev-registry.sh`). For an older commit, build the image again from its checkout, as above.

Development images contain unreleased code, so they never go to a public registry. Only amd64 is built, because the cloud machines are x86-64.

CI signs in to Google Cloud without a stored key (Workload Identity Federation): GitHub's OIDC token is accepted only for pushes to `main` of this repository, and lets the workflow act as a service account that can push to that one repository and do nothing else. `scripts/setup-dev-registry.sh` sets this up once in the test project and can safely be run again. It reads the project, region and `gcloud` configuration from `.orange3-cloud-dev.env`, creates the Artifact Registry repository `orange3-cloud` with its cleanup rule, the service account, the workload identity pool and provider, and stores these GitHub Actions secrets and variable, which the workflow reads (the repository itself contains none of these values). The project's ID and number are secrets, so that the workflow's logs, which anyone can read in a public repository, show them masked:

| Name | Kind | Value |
|---|---|---|
| `GCP_PROJECT` | secret | the test project's ID |
| `GCP_WIF_PROVIDER` | secret | the full name of the workload identity provider (it contains the project's number, which the workflow masks too) |
| `GCP_DEV_IMAGES_SA` | secret | the service account's email |
| `GCP_REGION` | variable | the registry's region |

To pull a development image yourself, sign in with your own Google account (an owner or Artifact Registry reader of the project). A short-lived token keeps your Docker configuration unchanged:

```sh
source .orange3-cloud-dev.env
REGISTRY=$ORANGE3_CLOUD_GCP_REGION-docker.pkg.dev
gcloud --configuration=$ORANGE3_CLOUD_GCLOUD_CONFIG auth print-access-token \
    | docker login -u oauth2accesstoken --password-stdin https://$REGISTRY
docker pull --platform linux/amd64 $REGISTRY/$ORANGE3_CLOUD_GCP_PROJECT/orange3-cloud/machine:dev
docker logout https://$REGISTRY
```

(`gcloud auth configure-docker $REGISTRY` instead sets up a permanent credential helper.) Without credentials the registry refuses the pull.

Machines on AWS and Azure can't use Google's service accounts. `scripts/setup-dev-registry.sh` also creates the service account `orange3-cloud-image-reader`, which may only read the repository, and lets you (the signed-in developer) make its short-lived tokens. Development machines on those clouds pull with such a token:

```sh
gcloud --configuration=$ORANGE3_CLOUD_GCLOUD_CONFIG auth print-access-token \
    --impersonate-service-account=orange3-cloud-image-reader@$ORANGE3_CLOUD_GCP_PROJECT.iam.gserviceaccount.com
```

## Releasing

The release workflow (`.github/workflows/release.yml`) publishes a version when its tag `vX.Y.Z` is pushed, after the maintainer approves it. To release `X.Y.Z`:

1. On `main`, set `version = "X.Y.Z"` in `pyproject.toml` and add a section for it to `CHANGELOG.md` (`## X.Y.Z` or `## [X.Y.Z]`, optionally followed by a date). Commit and push.
2. Tag that commit and push the tag:

   ```sh
   git tag vX.Y.Z && git push origin vX.Y.Z
   ```

   Only tags of this form start it; a tag such as `v1.0.1rc1` starts nothing.
3. The workflow runs the CI checks (it calls `ci.yml`) and checks that the version can be released: the tag's commit is on `main`, `pyproject.toml` has the version, `CHANGELOG.md` has its section, and neither PyPI nor GitHub releases have it yet. It builds the sdist and wheel and checks them (`scripts/release.py check-dist`: one of each, of that version, with none of the files that git ignores as internal; and `twine check`).
4. Then it waits for the approval: on the run's page in the Actions tab, **Review deployments**, tick `release`, **Approve and deploy**. The `release` environment's required reviewer approves, and only tags `v*.*.*` may deploy to it.
5. After the approval it publishes, in this order:
   1. the machine image, built for `linux/amd64` and `linux/arm64`, to `ghcr.io/ggaammdev/orange3-cloud-machine`, tagged `X.Y.Z` and `latest`. Release images have no wheel inside: the machine installs `orange3-cloud[server]==X.Y.Z` from PyPI at boot;
   2. the sdist and wheel to PyPI, with Trusted Publishing: PyPI trusts this repository's `release.yml`, so no token is stored anywhere;
   3. the GitHub release for the tag, with the version's section of `CHANGELOG.md`, the sdist and the wheel.
6. Set `main` to the next development version (such as `1.0.2.dev0`), so that checkouts use the development images again.

The image job holds the approval because it is the first that publishes: PyPI and the release need it, so nothing is published before the approval. The image goes first because it can be pushed again, while a version on PyPI can never be replaced. If a check fails, nothing is published: fix the cause on `main`, then delete the tag (`git push origin :refs/tags/vX.Y.Z`, `git tag -d vX.Y.Z`) and tag again; if only the tag's commit wasn't on `main` yet, push it to `main` and re-run the failed jobs. If a publishing job fails, fix the cause and re-run the failed jobs.

**Working on a release version.** While a checkout's version is a release (such as `1.0.0`, from the commit that sets it until the next development version), the add-on on a cloud runs the public image of that version: before the release it doesn't exist, and after it, it has the released code rather than your changes. Local mode from a source checkout isn't affected: it builds its image and mounts the checkout. On a cloud, point the add-on at a development image, which has the wheel of its commit inside, with `ORANGE3_CLOUD_GCP_IMAGE`, `ORANGE3_CLOUD_AWS_IMAGE` or `ORANGE3_CLOUD_AZURE_IMAGE`, for example the `:dev-<sha>` tag that CI pushed for the commit you work on (see "Development images"; on AWS and Azure the add-on makes the token to pull it as for a development version). An installed add-on in local mode uses `ORANGE3_CLOUD_LOCAL_IMAGE`. The tests that start real machines need the same variables.

PyPI shows the README without the repository's files, and a GitHub release doesn't resolve relative links. So the workflow makes the relative links and images of the README and of the version's section of `CHANGELOG.md` absolute, pointing to the repository at the tag (`scripts/release.py prepare`).

A package's first push to ghcr.io makes it private, whatever the repository's visibility. After the first release, make it public on GitHub (the package's settings, "Danger Zone", "Change visibility"), or released add-ons can't pull it; the workflow warns while it is private.

**A trial** publishes nothing: start the workflow by hand. Publishing happens only from a tag. A trial runs the checks, builds the sdist and wheel, keeps them as the run's artifact `dist`, and builds the image for both architectures without pushing it, in a job without the `release` environment, so it never waits for an approval. Any PEP 440 version works, for example a release candidate, which the workflow writes into `pyproject.toml` for its build:

```sh
gh workflow run release.yml -f version=1.0.0rc1
gh run download <run-id> -n dist -D /tmp/rc1
```

An add-on whose version is a release runs the public image of that version, and for a release candidate such as `1.0.0rc1` that image doesn't exist (only `.dev` and local versions are development versions). To try a trial's wheel on a cloud, build a development image with it (see "Development images"), push it to the private registry with its own tag, for example `dev-1.0.0rc1`, and point the add-on at it with `ORANGE3_CLOUD_GCP_IMAGE`, `ORANGE3_CLOUD_AWS_IMAGE` or `ORANGE3_CLOUD_AZURE_IMAGE`. The registry deletes it once three newer images are there, so don't push to `main` too often while you test, or push it again.

## Cloud test accounts

Development and tests on the clouds use separate test accounts. Their private details (IDs, regions) go in `.orange3-cloud-dev.env`, which git ignores. Each setup script checks the current state first, changes only what is missing, and leaves the other scripts' lines in that file alone (`scripts/env-file.sh`), so you can safely run it again.

| Cloud | Script | What it sets up |
|---|---|---|
| Google Cloud | `scripts/setup-gcp-test-project.sh` | a test project with billing, a budget with alerts, the needed APIs, and the `gcloud` configuration `orange3-cloud` |
| AWS | `scripts/setup-aws-test-account.sh --email ADDRESS` | for the AWS CLI profile `orange3-cloud`: a monthly budget with email alerts, and a request for the EC2 vCPU quota (32 by default) |
| Azure | `scripts/setup-azure-test-subscription.sh --email ADDRESS` | for the Azure CLI's subscription: the resource providers, a monthly budget with email alerts, requests for the vCPU quotas of the Dsv6 and Esv6 families and the region (32 by default), and a check that the region offers the machine sizes |

Sign in to AWS first, as an IAM user with administrator rights rather than the account's root user. The AWS CLI's browser sign-in uses your console session:

```sh
aws login --profile orange3-cloud --region us-east-1
```

For Azure, `az login` signs in with your browser. New subscriptions start with no quota for older machine families (for example Dsv5), and Azure refuses to raise those at once, which is why the sizes are v6.

## Cloud session from Python

Orange's side uses the machine through `CloudSession` (`orangecontrib/cloud/client/session.py`), one shared object that holds the machine provider, the running machine and the API client. It also works from a plain Python shell:

```python
from orangecontrib.cloud.client.session import CloudSession

session = CloudSession.instance()  # default provider: local Docker
session.start_machine(wait=True)  # build the image, start, wait for /v1/info
print(session.info())  # GET /v1/info
session.client  # the CloudClient, for jobs and tables
session.stop_machine(wait=True)  # stop and remove the machine
```

Without `wait=True`, these calls run on a background thread and return a `concurrent.futures.Future`. The session reports through Qt signals, which arrive in the GUI thread: `statusChanged(state)` (`disconnected`, `starting`, `connecting`, `connected`, `reconnecting`, `stopping`, `error`), `messageChanged(text)`, `connected()`, `disconnected()`, `error(text)`, `infoChanged(info)` and `signInFinished(error)` (see "Google Cloud sign-in" and "AWS sign-in and setup checker"). While connected in Orange, a heartbeat reads `/v1/info` every 30 seconds, whether or not a dialog is open (a `QTimer` of the session, started when it connects). It notices when the machine has stopped (for example after its idle timeout), says why, deletes what is left of it, and reconnects after network failures. A Google Cloud VM's console, where the server writes why it stopped, is cleared when the VM powers off, so the session takes the reason from the last `/v1/info`: the idle timeout or the maximum lifetime was due by now, or, with jobs running, Orange hadn't been in touch for twice the idle timeout (after a long sleep, for example).

The local provider (`LocalDockerProvider`) runs the container `orange3-cloud-local` at `https://127.0.0.1:8443`. When the add-on runs from a source checkout, the provider builds `orange3-cloud-machine:local` from `docker/` before each start (cached, so it takes about a second) and mounts the checkout at `/src`. An installed add-on uses `ORANGE3_CLOUD_LOCAL_IMAGE` if set; otherwise a release uses its public image `ghcr.io/ggaammdev/orange3-cloud-machine:<version>` (pulled on the first start, "Downloading the machine image"), and a development version `orange3-cloud-machine:local`, which must exist. It uses the same cache volume as `scripts/local-machine.sh` and gets a new token and certificate on every start. Both publish port 8443, so only one of them can run at a time, and each says so when the other is running.

The handle of the running machine, including its token and certificate, is kept in `machine.json` in the add-on's private folder: `~/Library/Application Support/Orange/orange3-cloud/` on macOS, or `ORANGE3_CLOUD_STATE_DIR` if set. The folder has mode `0700` and the files `0600`. The local machine's key is kept in `local-machine/` in the same folder. None of this goes into workflows. After Orange restarts, `CloudSession.instance()` reconnects to that machine if it's still running (`session.reattach(wait=True)` does the same from a shell). A `machine.json` that can't be read doesn't stop the add-on: `HandleStore.load()` returns nothing and keeps the reason in `load_error`, and the Cloud settings dialog names the file and says that the machine it pointed to may still run (on Google Cloud it is then listed as another machine to delete). The next machine's record replaces the file.

The test that starts the real local machine is skipped unless you ask for it:

```sh
ORANGE3_CLOUD_DOCKER_TESTS=1 .venv/bin/pytest tests/test_session.py
```

### When Orange closes or crashes

- **Quitting Orange** (File > Quit, or closing its window) cancels the running jobs. The canvas closes the workflow's widgets, and each Cloud widget's `onDeleteWidget` waits for its thread, which cancels its job on the machine (`DELETE /v1/jobs/{id}`), before Orange exits. It waits at most `CANCEL_WAIT` (3 s, `widgets/base.py`), so a machine that can't be reached doesn't hold Orange up: the cancel is sent once with a short timeout (`CANCEL_TIMEOUT`), and once a task is cancelled its failed calls aren't repeated (`CloudClient.giving_up_when`), so its thread ends as soon as its call fails. `tests/test_widget_base.py` checks this through a proxy that drops everything, as a broken network does. Then `CloudSession.shutdown` (on `aboutToQuit`) stops the session's background work. What the widgets' jobs left on the machine is being deleted by then (see "What a job leaves on the machine" in "Writing a Cloud widget"). `shutdown` waits at most `CLEAN_UP_WAIT` (2 s) for that and drops the rest, which goes with the machine. Unless the user chose to stop it (see below), the machine keeps running, is reattached when Orange opens again, and stops after its idle timeout. `tests/test_orange_quit.py` checks this with Orange's own main window in another process: after File > Quit, the job on the machine is `cancelled`.
- **The question on quitting.** When Orange is about to quit while a machine that costs money is running or starting, it asks once: **Stop and quit** (stop it as Stop does, with a modal "Stopping the cloud machine…" until the stop is done; if it fails, the error and "Quit anyway" or Cancel), **Keep it running**, or **Cancel** (Orange stays open). A machine that is stopping already is waited for in the same way, without a question. A machine on this computer is free and stops after its idle timeout, so local mode quits without a question. `aboutToQuit` comes too late for dialogs, so `gui/quit_question.py` installs an event filter (`QuitQuestion`) on Orange's canvas windows (`CanvasMainWindow`, one per workflow; an event filter changes nothing in Orange) when a Cloud widget is created. File > Quit (`QApplication.closeAllWindows`), Cmd+Q, the Dock's Quit (Qt sends the application a `Quit` event, which closes all windows) and closing a window all send each canvas window a `Close` event, and Orange quits when the last one closes. The filter asks only on the `Close` event of the last visible canvas window, before Orange's own `closeEvent` (which may then ask to save the workflow), so Quit with several workflows open asks once; ignoring the event keeps the window and Orange open. Every `Close` event also installs the filter on the canvas windows opened since: Orange opens a window only from another one, so the last window to close has it. The filter is a child of the application, so Qt removes it with the windows and the application. The Cloud settings dialog is a top-level window that doesn't keep Orange running (`WA_QuitOnClose` off), so closing the last workflow window quits Orange as the question says. `tests/test_orange_quit.py` answers each button in Orange's own main window (Stop and quit, Cancel then Keep it running, no question without a machine or with a free one), and `tests/test_widget_base.py` the error after a failed stop.
- **If Orange crashes, is force-quit, loses the network or can't reach the machine as it quits,** nothing cancels the jobs. The machine keeps the time of the add-on's last request (`ServerState.last_contact`; any request counts, `GET /v1/info` too, and while Orange runs the heartbeat and the widgets' job polls come every 30 seconds or more often). When jobs are queued or running and nothing has come for the idle timeout, the server's watchdog cancels them (`cancel_unattended_jobs` in `server/app.py`), with the message "The machine cancelled the job: Orange hadn't been in touch for 30 minutes." in each job's error, and logs it. The jobs counted as activity until then, so the idle shutdown follows an idle timeout later, unless Orange gets in touch again. Without this, such a job would keep the machine running until its maximum lifetime. With the idle timeout off, jobs are never cancelled this way. The test above also kills Orange while its job runs and checks that the machine cancels the job.
- **A laptop that sleeps** with Orange open is silent too, which is why the limit is the idle timeout and not something shorter: a job started before a short sleep keeps running and is collected on waking. After a sleep longer than the idle timeout, the widget's next poll gets the job `cancelled`, and the widget shows the message with "Run it again." (`Error.job_cancelled`). After a sleep longer than twice the idle timeout the machine has stopped too, and the session says so ("The machine stopped: Orange hadn't been in touch for longer than its idle timeout.").

## Machine providers

Everything that differs between the places a machine runs is behind the `ClusterProvider` interface (`client/providers/base.py`), so another cloud is new modules in `client/providers/`, its page in the dialog and its docs, with no changes elsewhere:

- **Registry** (`client/providers/registry.py`): `registered_providers()` lists the built-in providers (`BUILTIN`: `local`, `gcp`, `aws`, `azure`) and any added with `register_provider(id, factory, label)`, in the dialog's order; `get_provider(id)` makes one (the id is stored in each machine's handle).
- **Sizes:** `machine_sizes` (from the least memory to the most) and `default_size`. Cloud File's suggestion, Cloud Distances' and Cloud MDS's memory checks and the size picker use the sizes of the machine's provider, or of the one chosen in the settings (`OWCloudBaseWidget.size_choices()`); the functions that pick one are in `client/providers/sizes.py`.
- **Prices:** `size_price(machine_type, region, disk_gb)` and `prices_date()`, from the provider's bundled `<id>_prices.json`, read by `prices.load_price_file(id)` (its date, currency, source and prices per region). `machine_price_per_hour(handle)` is the price of a running machine, recorded at start. For a machine that stopped by itself, `stopped_at(handle)` says when, from the cloud's records, and `stopped_price_per_hour(handle)` what it still costs until it is deleted (see "Machine sizes, prices and costs"); both default to `None` (unknown).
- **Storage:** `stores_uploads` and `stage_file` (local files go to the provider's storage), `storage_schemes` (e.g. `gs://`), `machine_location(location, handle)`, which turns a location in the provider's storage, or an uploaded file, into one the machine can read (Google: unchanged; a provider whose machine can't read its storage gives a short-lived signed `https://` link, made anew at each load), `read_stored_head` for Cloud File's memory estimate, and `saving(handle)`, the places where the user can save files (see "Cloud Save Data"). The machine itself reads the schemes in `protocol.tables.URI_SCHEMES`, and its error message names them.
- **Settings:** `CloudSettings.of(id)`, the provider's `ProviderSettings` (account, region, zone, machine size, disk). Settings saved before there were several providers (`gcp_project`, …) are read as Google Cloud's and replaced at the next save.
- **Page:** the dialog shows `PAGE` from `gui/<id>_page.py` (a `ProviderPage`, e.g. `gui/gcp_page.py`), or one given to `register_page`, else `SizesPage`, which has only the size picker. A page's `ready` tells whether Start may run (Google Cloud: the setup check passed). `finds_leftovers` makes the dialog look for the provider's machines that the session doesn't use.
- **Account pages:** the pages of clouds with an account to sign in to subclass `AccountPage` (`gui/account_page.py`): background calls on the page's own thread (their results come back through `gui/relay.py`, so a page deleted meanwhile is left alone), signing in through the session, a message line, and the setup check (a cloud's checker returns a list of `Check` from `client/providers/setup_checks.py`; `setup_key()` says what it depends on, `setup_job()` runs it; another project, profile or subscription, or Reload, drops the shown result with `_clear_setup()`, so Start waits for the new check). `client/providers/cli_tools.py` finds a cloud's command-line tool and runs its browser sign-in.
- **Imports:** a provider's modules import their cloud's libraries (`google`, `boto3`/`botocore`, `azure`) inside the functions that use them, not at the top. So Orange starts without them, and only the libraries of the cloud in use load, when its page is shown or its machine starts: Google's take about 2 s to import, Azure's 0.7 s and AWS's 0.2 s. `test_start_up_imports_no_cloud_library` in `tests/test_package.py` checks that the widgets, the settings and the registry's providers import none of them.

`tests/test_providers.py` registers a provider that exists only in the test, and checks that its sizes and prices appear in the dialog, that Cloud File suggests one of its sizes and loads from its storage through `machine_location`, and that the settings are kept per provider.

## Cloud settings dialog

The Cloud settings dialog (`orangecontrib/cloud/gui/settings_dialog.py`) is where users choose where the machine runs (one of the registered providers: Local (Docker), Google Cloud, AWS or Azure; see "Machine providers"), set the idle timeout and the maximum lifetime, start and stop the machine, and compare the versions on their computer with those on the machine. Each Cloud widget's "Stop machine" button asks first (`confirm_stop` in `gui/stop_machine.py`, with the machine's size, price and cost so far) and then makes the same `CloudSession.stop_machine()` call as the dialog's Stop; `can_stop` decides for both when there is a machine to stop (not while one starts or stops). `show_settings_dialog(parent)` opens the one shared, non-modal dialog. Its boxes are in one scroll area (`FitScroll` in `gui/fit_screen.py`), with Close below it: the dialog opens as tall as its boxes, or as the screen's free area if that is shorter (a laptop's often is), and grows for long setup check results as far as the screen allows; beyond that the boxes scroll and Close stays visible (`fit_to_screen`, also moving the dialog up when its bottom would be off the screen). Starting and stopping run on the session's background thread, so Orange keeps responding. The dialog's own background check for machines left behind, the pages' background calls and Cloud File's "Uploaded files…" dialog (`gui/uploaded_files.py`) hand their results back through `receiver()` in `gui/relay.py`: a long-lived object in the GUI thread calls the dialog or page, which the thread references only weakly, if it still exists. A dialog deleted while a cloud answers slowly is left alone (emitting a deleted dialog's signal from the thread crashed Python).

To try it without Orange's canvas, run the developer test widget (it isn't in the toolbox):

```sh
.venv/bin/python -m orangecontrib.cloud.widgets.dev.owcloudsettingstest
```

The choices are saved in Orange's settings file (`~/.config/biolab.si/Orange.ini`, group `orange3-cloud`, keys `provider`, `idle_timeout` and `max_lifetime` in seconds, and for each provider `providers/<id>/account`, `region`, `zone`, `machine_type` and `disk_gb`; for Google Cloud the account is the project), never in workflows; `CloudSession.start_machine()` uses them unless it gets other values. The file holds no secrets. `ORANGE3_CLOUD_SETTINGS_FILE` points to another `.ini` file instead; the tests use it, so they don't touch your settings.

### Google Cloud sign-in

The dialog's Google Cloud page (`gui/gcp_page.py`, built on `client/providers/gcp_account.py`) does nothing until it is shown. Then, on a background thread, it:

- finds the `gcloud` tool: on `PATH`, in the usual install folders, and on the PATH of your login shell (Orange started from the Dock doesn't get your shell's PATH). If it's missing, the page links to the install instructions.
- reads the application-default credentials with `google.auth.default()`. "Sign in with Google" runs `gcloud auth application-default login`, which opens Google's sign-in page in the browser, and then checks again. The page doesn't run it itself: it calls `CloudSession.sign_in("gcp")`, which runs the provider's `sign_in` (`OwnGCPProvider.sign_in`, then `gcp_account.sign_in`) on a thread of its own and reports with the signal `signInFinished(error)`. "Cancel sign-in" (`cancel_sign_in()`) kills gcloud and what it started.
- lists your projects (Resource Manager API) and the chosen project's regions and zones that are up (Compute Engine API, one call).

The default project is the saved one, else your active `gcloud` configuration's project; the default region and zone are the saved ones, else the configuration's `compute/region` and `compute/zone`, else `us-central1` / `us-central1-a`.

The credentials are used **without a quota project**. `gcloud auth application-default login` sets one, often an unrelated project, and Google then refuses to list projects if the Resource Manager API isn't enabled in it.

`tests/test_gcp_account.py` replaces Google's clients and `gcloud` with fakes, so the tests need no Google account. `test_real_account` lists your projects and regions with your own sign-in, read-only, when `ORANGE3_CLOUD_GCP_PROJECT` is set (for example after `set -a; source .orange3-cloud-dev.env; set +a`).

### Setup checker

Below the project, region and zone, the page shows the setup check (`client/providers/gcp_setup.py`). It runs in the background when the project or region changes, and on "Check again". Choosing a project drops the previous result at once, so Start waits for the new project's check, which runs even when the project's regions can't be listed: a new project's Compute Engine API is off, so the page says so (`gcp_account.ApiDisabledError`) and the check offers "Enable APIs…". Each check shows pass or fail, what was found, how to fix it and a link to the Google Cloud console:

- signed in, and a project selected,
- billing enabled (Cloud Billing API, `billingInfo`),
- the Compute Engine and Cloud Storage APIs enabled (Service Usage API). If any is off, "Enable APIs…" asks first, then enables them (`services:batchEnable`), lists the regions and checks again,
- the CPU quota of the machine type's family in the region (`CPUS` for E2, `N2_CPUS`, `N2D_CPUS`, `C3_CPUS`) and the global `CPUS_ALL_REGIONS` quota, each with enough free vCPUs for the chosen machine type (Compute Engine API),
- the permissions for machines, firewall rules and buckets (`testIamPermissions` on the project; the list is `gcp_setup.PERMISSIONS`). Bucket object permissions aren't checked on the project: owners and editors get them on each bucket.

The machine type is the chosen size (`providers/gcp/machine_type`; default `n2-standard-16`, Medium). When everything passes, the page shows one line, with the checks in its tooltip; `dialog.pages["gcp"].setup_ok` tells whether all passed, and Start waits for it (the page's `ready`).

The calls are plain REST requests with the signed-in credentials (`GoogleSetupApi`), so `tests/test_gcp_setup.py` replaces them with a fake project, ready or not. `test_real_project_is_ready` checks your test project, read-only, when `ORANGE3_CLOUD_GCP_PROJECT` is set.

### Google Cloud machines

With Google Cloud chosen, Start needs the setup check to pass. It then starts the machine in the chosen project and zone (`OwnGCPProvider` in `client/providers/gcp.py`; the VM and firewall requests and the cloud-init are built in `gcp_vm.py` and sent as Compute Engine REST calls with your sign-in by `gcp_compute.py`):

- **Firewall:** the rule `orange3-cloud-https` on the `default` network allows TCP 8443 to the network tag `orange3-cloud` only from your computer's public IPv4 address (`/32`). The address comes from `https://api.ipify.org` (or `https://checkip.amazonaws.com`); `ORANGE3_CLOUD_PUBLIC_IP` overrides it. The session updates the rule when the address changes (before reattaching, and while reconnecting).
- **VM:** `orange3-cloud-<machine id>`, the chosen machine type (`providers/gcp/machine_type`; `CloudSession.start_machine("e2-standard-4")` overrides it), Container-Optimized OS (`cos-stable`), a `pd-balanced` boot disk of the chosen size (`providers/gcp/disk_gb`, default 100 GB) deleted with the VM, an ephemeral external IP, the network tag `orange3-cloud` and the labels `orange3-cloud=true` and `orange3-cloud-session=<machine id>`. It runs as the project's default Compute Engine service account with the read-only Cloud Storage scope.
- **Container:** cloud-init (`user-data`) adds a systemd unit that opens port 8443 in the VM's own firewall, pulls the machine image and runs it with the host's network. Its output goes to the serial console, which the dialog shows as progress while the machine starts. When the container exits (idle timeout, maximum lifetime, a failed boot), the VM powers off.
- **Image:** a released add-on uses the public `ghcr.io/ggaammdev/orange3-cloud-machine:<version>`. A development version uses the private development image `<region>-docker.pkg.dev/<project>/orange3-cloud/machine:dev` in the chosen project and region (see "Development images"; `scripts/setup-dev-registry.sh` lets the default Compute Engine service account pull it). `ORANGE3_CLOUD_GCP_IMAGE` overrides both, for example with a `:dev-<sha>` tag.
- **Secrets:** a new token and a self-signed certificate and key go into the VM's metadata, where the bootstrap reads them. The certificate is issued for the name `<vm name>.orange3-cloud`, because the IP address is known only after the VM exists; the add-on checks the certificate against that name and trusts nothing else. The handle (address, token, certificate, project and zone) is kept in `machine.json` as for local machines, so Orange reattaches after a restart.

Stop deletes the VM with its disk, and the firewall rule when no other `orange3-cloud` machine is left in the project. If Orange quits while a machine starts, the machine is left behind: the dialog lists such machines (labelled `orange3-cloud=true` but not the session's) with a button that deletes them after asking. To check by hand:

```sh
source .orange3-cloud-dev.env
gcloud --configuration=$ORANGE3_CLOUD_GCLOUD_CONFIG --project=$ORANGE3_CLOUD_GCP_PROJECT \
    compute instances list --filter=labels.orange3-cloud=true
```

`tests/test_gcp_provider.py` replaces Compute Engine with a fake project whose VM runs the API server in-process. `test_real_machine` starts a Small machine (`e2-standard-4`) in the test project, checks `/v1/info`, the firewall rule and reattaching, and deletes everything; it runs only when asked:

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_GCP_VM_TESTS=1 .venv/bin/pytest tests/test_gcp_provider.py -k real -s
```

### Machine sizes, prices and costs

The Google Cloud page has a **Machine size** list and a **Boot disk** size (50 to 2000 GB). The list has the add-on's sizes that the chosen zone offers (one Compute Engine `machineTypes.list` call per zone, `gcp_account.available_machine_types`), each with its hourly price in the chosen region. Choosing a size saves it (`providers/gcp/machine_type`) and runs the setup check again (the quotas depend on it). The sizes are `MACHINE_TYPES` in `client/providers/gcp_vm.py`.

- **Prices** come from the bundled `client/providers/gcp_prices.json` (with its date, read by `prices.load_price_file("gcp")`), not from a call at run time: per region, the on-demand list price of a vCPU and a GiB of memory of each family (E2, N2, N2D, C3) and of a GiB-month of `pd-balanced` disk, plus an external IPv4 address. A machine's price is its vCPUs and memory, its disk and its address (`gcp_prices.PriceList.per_hour`); discounts, network traffic and bucket storage aren't included. Refresh the file with your Google sign-in (it reads the Cloud Billing Catalog API, about 35,000 SKUs):

  ```sh
  .venv/bin/python scripts/update-gcp-prices.py
  ```

- **Size suggestion:** Cloud File tells the picker what the chosen file probably needs (its memory estimate and disk size, `gui/machine_size.size_hints()`). The picker marks the smallest offered size that fits ("fits your data"), offers "Use suggested size", and warns when the chosen size or disk is too small.
- **Costs:** a new machine's price is stored in its handle. A job costs its runtime on the machine times that price. The runtime leaves out the time a job waits for another job (`JobContext.waiting`: a `derive` job waits while another one replays steps), which the other job's runtime already counts, so the widgets' times and costs don't count it twice. The Cloud widgets show it in their status line ("Cost about $0.0012 at $0.15/h."). The dialog shows the machine's price and its cost so far (from when it was created; the jobs' share in brackets). The session (its `SessionCosts`, `client/costs.py`) records each job, and each machine when it deletes it, in `costs.jsonl` (one JSON object per line, with the machine's `provider`) in the add-on's private folder; `CostLog.totals()` adds up the machines' costs per provider. Local machines are free and show no cost.
- **A machine's whole session** (`costs.session_entry`) is recorded when the add-on deletes the machine: on Stop, when the heartbeat finds that it stopped by itself, when Orange opens again and finds it stopped (it stopped while Orange was closed), and for leftovers deleted with "Delete them…" in Cloud settings. Its running time, from its creation until it stopped (`seconds`), counts at the full price (`price_per_hour`: VM, disk and address), and its stopped time, until it was deleted (`stopped_seconds`), at the stopped price (`stopped_price_per_hour`): the disk on Google Cloud and AWS, which release a stopped machine's ephemeral address, and the disk and the Standard public IP address on Azure (`<cloud>_prices.stopped_per_hour`). `stopped_at` is when it stopped (empty after Stop). The provider reads that time from the cloud (`stopped_at(handle)`), just before deleting the machine:
  - **Google Cloud:** the instance's `lastStopTimestamp`.
  - **AWS:** after a stop request, the time in the instance's `StateTransitionReason` ("User initiated (2026-11-23 10:15:00 GMT)"). After the machine powered itself off, EC2 writes only "User initiated", so the time comes from the instance's `CPUUtilization` metric in EC2's free basic monitoring (CloudWatch `GetMetricData`, 5-minute values; `AmazonEC2FullAccess` allows it): the end of its last 5-minute period, so at most 5 minutes late. CloudWatch publishes the values a few minutes late, so when Orange opens again within minutes of the stop, the last one may be missing and the time up to 5 minutes early.
  - **Azure:** once the VM is deallocated, the time of the `ProvisioningState` status in its instance view, which the deallocation sets. A VM that only powered off stays allocated and costs compute, so it counts as running until it is deleted.
  - When the heartbeat noticed the stop, never before the last time the session saw the machine answer, and the current time if the cloud doesn't say.
- **If the cloud doesn't say when the machine stopped** (for example AWS without CloudWatch access, or a leftover that was still running), the entry is `approximate`: the machine counts as running until it was deleted, but no longer than its maximum lifetime after it first answered plus 5 minutes to power off (`costs.latest_stop`; the session keeps the maximum lifetime in the handle). An unknown stopped price makes it `approximate` too: the stopped time then counts at the full price. Leftovers are recorded at the price of their size, region and disk (AWS doesn't list the disk size: the default 100 GB); a leftover whose price is unknown, and a machine deleted outside Orange, aren't recorded.

`tests/test_costs.py` checks the prices, the picker's suggestion and the recorded costs, among them a machine found stopped when Orange opens again, a leftover, and the fallback without a stop time; each provider's tests read a stop time from a reply recorded on its cloud (`test_stop_time_and_stopped_price`). `TestRealCost` (with `ORANGE3_CLOUD_GCP_VM_TESTS=1`) lists the sizes of the test project's zone, starts a Small machine from the dialog, runs Cloud File and Cloud Test & Score on the demo data, checks the cost in the status line and the dialog, and stops the machine.

### Storage bucket and uploads

On Google Cloud, Cloud File doesn't send a local file to the machine: it uploads it to the project's storage bucket, and the machine loads it from there with its service account (`ClusterProvider.stage_file`; `client/providers/gcp_storage.py`, with the Cloud Storage REST calls in `gcp_storage_api.py`). The file stays in the bucket for later sessions, so it's uploaded only once.

- **Bucket:** `orange3-cloud-<project>-<6 random hex digits>` (bucket names are global), in the machine's region, labelled `orange3-cloud=true`, with uniform access, public access prevention and no soft delete (deleted files are gone at once and cost nothing). The first local file asks before the bucket is created. The default Compute Engine service account, which the machine runs as, gets `roles/storage.objectViewer` on the bucket.
- **Files:** `uploads/<key>/<file name>`, where the key comes from the file's path, size and modification time. A file already in the bucket with the same size isn't uploaded again.
- **Resumable:** 16 MB chunks through Google's resumable uploads. A broken connection is retried (for about a minute), each time from where Google's copy ends. If the upload still stops, or Orange quits, or the user cancels, the upload session is kept in the add-on's private folder (`gcs-uploads.json`), and loading the same file again continues where it stopped (sessions last about a week).
- **Deleting:** "Uploaded files…" in Cloud File lists the bucket's files and deletes the checked ones after asking. Deleting a file doesn't affect tables already loaded from it.
- **Memory estimate of `gs://` files:** made when you click Load, from the file's size and its first bytes, read with your Google sign-in (`OwnGCPProvider.read_stored_head`).

`tests/test_gcp_storage.py` replaces Cloud Storage with a fake. `test_real_bucket` uploads a small file to the test project's bucket (creating it if there is none), estimates it and deletes it; it runs with the same `ORANGE3_CLOUD_GCP_VM_TESTS=1` as above.

### AWS sign-in and setup checker

The dialog's AWS page (`gui/aws_page.py`, provider `aws` in `client/providers/aws.py`) works like the Google Cloud page: Start waits until the setup check passes.

- **The AWS CLI** (`client/providers/aws_account.py`): found like `gcloud`. If it's missing, the page links to the install instructions.
- **Profile:** the profiles in the AWS CLI's `~/.aws/config` and `~/.aws/credentials` (`AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE` if set). The default is the saved one, else `AWS_PROFILE`, else `default`. The profile is the AWS settings' `account`.
- **Sign in to AWS** runs `aws login --profile <profile>` (with `--region` when the profile has none, since the CLI would ask for one on the console), or `aws sso login --profile <profile>` for a profile of IAM Identity Center, through `CloudSession.sign_in("aws")`. The credentials are read with `boto3` for that profile; profiles of `aws login` need `botocore[crt]`, which is why the add-on depends on `boto3[crt]`.
- **Region:** the regions enabled for the account (EC2 `DescribeRegions`). The default is the saved one, else the profile's region, else `us-east-1`.
- **Sizes:** `client/providers/aws_vm.py` (default `m7i.4xlarge`, Medium), those the region offers, with prices (see "AWS sizes, prices and costs").

The setup check (`client/providers/aws_setup.py`) runs like Google's and checks, with a fix and a link for each: the sign-in (STS `GetCallerIdentity`), that the region is enabled, the region's default VPC with a default subnet, the permissions, and the vCPU quota `L-1216C47A` ("Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances") against the vCPUs of the region's running instances that count against it, naming an open request to raise it. The permissions are tried rather than read from policies: EC2 calls with `DryRun` (`RunInstances` without and with tags, `DescribeInstances`, and for security groups `Describe`, `Create`, `AuthorizeIngress`, `RevokeIngress` and `Delete` on the default VPC's `default` group, which is never changed), the image's SSM parameter, and S3 `ListBuckets`. Stopping and terminating instances and reading their console can't be tried without an instance (EC2 checks that it exists first), and S3 has no dry run, so `ec2:StopInstances`, `ec2:TerminateInstances`, `ec2:GetConsoleOutput`, `s3:CreateBucket` and `s3:PutObject` are asked of IAM's policy simulator (`SimulatePrincipalPolicy` for the signed-in user, or for a role session's role, found with `GetRole` for its path; the root user may do everything). Without the right to use the simulator, the check passes and lists them as not checked. The calls go through `SetupApi` (`BotoSetupApi` with `boto3`).

`tests/test_aws_account.py` and `tests/test_aws_setup.py` replace AWS and `aws` with fakes, so the tests need no AWS account. `test_real_account` and `test_real_account_is_ready` read your test account (read-only and dry-run calls, nothing is created) when `ORANGE3_CLOUD_AWS_PROFILE` is set:

```sh
set -a; source .orange3-cloud-dev.env; set +a
.venv/bin/pytest tests/test_aws_account.py tests/test_aws_setup.py -k real
```

### AWS machines

With AWS chosen, Start starts the machine as an EC2 instance in the chosen region, with the chosen profile's credentials (`AWSProvider` in `client/providers/aws.py`; the requests are built in `aws_vm.py` and sent with `boto3` by `aws_ec2.py`):

- **Security group:** `orange3-cloud-https` in the region's default VPC, tagged `orange3-cloud=true`, allows TCP 8443 only from your computer's public IPv4 address (`/32`, found as for Google Cloud; `ORANGE3_CLOUD_PUBLIC_IP` overrides it). The session updates it when the address changes, and removes other rules.
- **Instance:** the chosen size (`providers/aws/machine_type`), the ECS-optimized Amazon Linux 2023 image (it has Docker; its ID is the public SSM parameter `/aws/service/ecs/optimized-ami/amazon-linux-2023/recommended/image_id`), a `gp3` boot volume of the chosen size (`providers/aws/disk_gb`, default 100 GB) deleted with the instance, a public IPv4 address in a default subnet, instance metadata only through IMDSv2 (hop limit 1), and the tags `Name=orange3-cloud-<machine id>`, `orange3-cloud=true` and `orange3-cloud-session=<machine id>` on the instance and its volume. Its shutdown behaviour is "stop": when the machine powers itself off, the instance stops and compute charges end.
- **User data** (`client/providers/cloud_init.py`): `#cloud-config` followed by JSON, compressed with gzip, because EC2 allows only 16 KB and a typical environment's settings are about that (about 4.5 KB compressed). Cloud-init writes each setting (`token`, `tls-cert`, `tls-key`, `env-spec`, `idle-timeout`, `max-lifetime`, `machine`) to a file in `/run/orange3-cloud/settings` (in memory, root only) and adds a systemd unit. The unit gives the files to the image's user (uid 1000), signs Docker in to the registry for a development image and pulls the image (both retried: right after boot the network may not reach the registry yet), and runs it with the host's network and the folder mounted read-only at `/run/orange3-cloud-settings`, where the bootstrap's `aws` platform reads them. When the container exits for any reason (idle timeout, maximum lifetime, a failed boot after its 10-minute wait), the unit powers the VM off.
- **Image** (`client/providers/machine_images.py`): a released add-on uses the public `ghcr.io/ggaammdev/orange3-cloud-machine:<version>`, with no credentials. A development version uses the development image `:dev` in the Artifact Registry of the project and region chosen on the Google Cloud page (see "Development images"), and the add-on makes a 1-hour token of `orange3-cloud-image-reader` with your Google sign-in, which the unit gives to `docker login`. `ORANGE3_CLOUD_AWS_IMAGE` overrides both, for example with a `:dev-<sha>` tag.
- **Progress:** while the machine starts, the dialog shows the bootstrap's progress from the instance's console (`GetConsoleOutput`, about a minute late).

Stop terminates the instance (its volume goes with it), waits until it is gone, and deletes the security group when no other `orange3-cloud` instance is left in the region. A machine that stops by itself (idle timeout, maximum lifetime) powers off, and the instance is `stopped` with the reason `Client.InstanceInitiatedShutdown`: no compute or public IPv4 charges, but its volume stays. With Orange open, the heartbeat notices within about two minutes and terminates it (from `stopping` or `stopped`); `status` says "The machine stopped." without a reason, so the session explains it from the last `/v1/info` as on Google Cloud. With Orange closed, the instance stays `stopped` until Orange opens again, when `reattach` finds it stopped and deletes it. The dialog lists machines left behind (tagged `orange3-cloud=true` but not the session's) with a button that deletes them. To check by hand:

```sh
set -a; source .orange3-cloud-dev.env; set +a
aws ec2 describe-instances --profile $ORANGE3_CLOUD_AWS_PROFILE --region $ORANGE3_CLOUD_AWS_REGION \
    --filters Name=tag:orange3-cloud,Values=true --query 'Reservations[].Instances[].[InstanceId,State.Name]'
aws ec2 describe-security-groups --profile $ORANGE3_CLOUD_AWS_PROFILE --region $ORANGE3_CLOUD_AWS_REGION \
    --filters Name=group-name,Values=orange3-cloud-https --query 'SecurityGroups[].GroupId'
```

`tests/test_aws_provider.py` replaces EC2 and SSM with a fake account that checks every request against botocore's model of the API and whose instances run the API server in-process. `test_real_machine` starts a Small machine (`m7i.xlarge`) in the test account, checks `/v1/info`, the security group and reattaching, and checks after Stop that the instance is terminated and its volume and the security group are gone; it runs only when asked (a development version also needs `ORANGE3_CLOUD_AWS_IMAGE`, or the Google Cloud project from the env file, for its image):

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_AWS_VM_TESTS=1 .venv/bin/pytest tests/test_aws_provider.py -k real -s
```

### S3 storage and uploads

On AWS, Cloud File uploads a local file to an S3 bucket in the account (`AWSProvider.stage_file`; `client/providers/aws_storage.py`, `S3Storage`), as on Google Cloud. The machine has no AWS access of its own: for each load, the add-on signs a link to the file with your credentials (`machine_location`), and the machine downloads the file through it.

- **Bucket:** `orange3-cloud-<12 random hex digits>`. Bucket names are public and global, so the name has no account ID. The first local file asks before the bucket is created, in the machine's region, tagged `orange3-cloud=true` (in the `CreateBucket` request itself, which needs `s3:TagResource`), with all four "block public access" settings, ACLs off (`BucketOwnerEnforced`) and a lifecycle rule that deletes the parts of uploads left unfinished for 7 days. The add-on finds its bucket by name and tag, preferring one in the machine's region; buckets without the tag are never used.
- **Files:** the same names as on Google Cloud (`uploads/<key>/<file name>`, `client/providers/uploads.py`). A file already in the bucket with the same size isn't uploaded again.
- **In parts:** a multipart upload in 16 MiB parts (more for files over 160 GB, as S3 allows 10,000 parts), each with a CRC32 checksum that S3 checks; a file of one part goes in one request. A broken connection is retried for about a minute, then the upload stops with "Load again to continue where it stopped". The upload ID is kept in the add-on's private folder (`s3-uploads.json`), so loading the same file again sends only the parts S3 doesn't have (`ListParts`), also after Orange restarts.
- **Signed links:** `generate_presigned_url` for `GetObject`, Signature Version 4 on the bucket region's own endpoint (`aws_account.client` configures S3 so; the default links go to the global endpoint, which redirects for buckets in other regions and breaks the signature). Before signing, a `HeadObject` with your credentials checks that you may read the file, so a missing or forbidden file gets a clear error. A link is asked for an hour, but one signed with temporary credentials (`aws login`, IAM Identity Center) works only as long as they do, 5 to 15 minutes. So Cloud File asks the machine to copy the file to its disk with one request first (`copy_first` in `POST /v1/tables`, see `docs/api-v1.md`); a download that has started isn't cut off. A link to a file in another region is signed for that region (`HeadBucket` tells it).
- **`s3://` URLs:** any file your profile may read loads the same way, through a signed link; its memory estimate reads the file's size and first bytes with your credentials (`read_stored_head`).
- **Deleting:** "Uploaded files…" lists the bucket's files and deletes the checked ones after asking, as on Google Cloud.

`tests/test_aws_storage.py` replaces S3 with a fake that checks every request against botocore's model and serves the signed links over HTTP, refusing `HEAD` as S3 does for a link signed for `GET`. Its Cloud File test uploads a file in several parts and loads it on the in-process machine, then loads it as an `s3://` URL. `test_real_bucket` uploads a small file to the test account's bucket (creating it if there is none), estimates it, reads it through a signed link and deletes it:

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_AWS_VM_TESTS=1 .venv/bin/pytest tests/test_aws_storage.py -k real
```

### AWS sizes, prices and costs

The AWS page has the same **Machine size** list and **Boot disk** size as the Google Cloud page (`gui/machine_size.py`), with AWS's sizes (`MACHINE_TYPES` in `client/providers/aws_vm.py`). The list has the sizes the chosen region offers (one EC2 `DescribeInstanceTypeOfferings` call per profile and region, `aws_account.offered_instance_types`; the others are hidden), each with its hourly price there. Choosing a size saves it (`providers/aws/machine_type`) and runs the setup check again, whose vCPU quota check is for that size.

- **Prices** come from the bundled `client/providers/aws_prices.json` (with its date, read by `prices.load_price_file("aws")`): per region, the on-demand price of each of the add-on's instance types (Linux, shared tenancy), of a GB-month of `gp3` volume storage and of an hour of an in-use public IPv4 address. A machine's price is its instance, its boot volume and its address (`aws_prices.per_hour`); discounts, free tiers, network traffic and S3 storage aren't included. Refresh the file with a signed-in AWS CLI profile (it reads the AWS Price List Query API, a few hundred products; any account may, and it costs nothing):

  ```sh
  .venv/bin/python scripts/update-aws-prices.py --profile <profile>
  ```

- **Size suggestion and costs** work as on Google Cloud: a new machine's handle keeps its price (`price_per_hour`), the widgets' status line and the dialog show the costs, and `costs.jsonl` records them with the provider `aws`.

`tests/test_costs.py` checks the bundled AWS prices, the provider's prices, and that a large file in Cloud File makes the picker suggest an AWS size that fits; `tests/test_aws_account.py` checks the dialog's sizes, prices, hidden sizes and the quota check per size. `TestRealAwsCost` (with `ORANGE3_CLOUD_AWS_VM_TESTS=1`, and for a development version `ORANGE3_CLOUD_AWS_IMAGE`) does on AWS what `TestRealCost` does on Google Cloud:

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_AWS_VM_TESTS=1 .venv/bin/pytest tests/test_costs.py -k RealAws -s
```

### Azure sign-in and setup checker

The dialog's Azure page (`gui/azure_page.py`, provider `azure` in `client/providers/azure.py`) works like the AWS page. Start is enabled once the setup check passes (see "Azure machines"). [setup-azure.md](setup-azure.md) is the users' guide to setting up a subscription for it.

- **The Azure CLI** (`client/providers/azure_account.py`): found like `gcloud`. If it's missing, the page links to the install instructions. The add-on runs `az` with `PYTHONWARNINGS=ignore`, because the CLI's own Python may print warnings.
- **Sign in to Azure** runs `az login` through `CloudSession.sign_in("azure")`, with `AZURE_CORE_LOGIN_EXPERIENCE_V2=off`, so the CLI doesn't ask on the console which subscription to use.
- **Subscription:** those of the CLI's sign-in (`az account list`, which reads the CLI's files). The default is the saved one, else the CLI's default subscription. Its ID is the Azure settings' `account`. The credentials are `azure.identity`'s `AzureCliCredential` for the subscription's tenant, which runs `az account get-access-token` for each token; `CachedCredential` keeps a token until five minutes before it expires, so a setup check asks `az` once. `AzureCliCredential` finds `az` only on `PATH`, so the add-on appends the folder of the `az` it found when it isn't there (Orange started from the Dock).
- **Region:** the subscription's physical regions (`Subscriptions.list_locations`), shown as "East US (eastus)". The default is the saved one, else the CLI's default location (`az config set defaults.location=…`, read from `~/.azure/config` or `$AZURE_CONFIG_DIR/config`), else `eastus`.
- **Sizes:** `client/providers/azure_vm.py` (default `Standard_D16s_v6`, Medium), those the region offers to the subscription, with prices (see "Azure sizes, prices and costs").

The setup check (`client/providers/azure_setup.py`) checks, with a fix and a link for each: the sign-in (a token for Azure Resource Manager), that the subscription exists and is enabled, that the resource providers `Microsoft.Compute`, `Microsoft.Network` and `Microsoft.Storage` are registered (the page's **Register…** registers the missing ones after you confirm, and waits up to two minutes), the permissions to create and delete what a machine needs in the resource group `orange3-cloud` (and the storage account for uploaded files, its container and its user delegation keys), the permission to assign roles there (`Microsoft.Authorization/roleAssignments/write` and `delete`: each machine gets the built-in role "Desktop Virtualization Power On Off Contributor" on its own VM, so that it can deallocate itself, and you get "Storage Blob Data Contributor" on the storage account; Owner, User Access Administrator and Role Based Access Control Administrator have it, Contributor doesn't), and the vCPU quotas of the size's family (for example "Standard Dsv6 Family vCPUs") and "Total Regional vCPUs" in the region, naming an open request to raise them (Microsoft.Quota). The permissions are read, not tried: Resource Manager's `Microsoft.Authorization/permissions` lists what you may do on the resource group, or on the subscription while the group doesn't exist yet, and the checker matches the needed actions against it, wildcards and exclusions included. The independent checks run at once; a check takes about 3 seconds. The calls go through `SetupApi` (`AzureSetupApi` with the Azure libraries: `azure-mgmt-resource`, `azure-mgmt-resource-subscriptions` and `azure-mgmt-compute`).

`tests/test_azure_account.py` and `tests/test_azure_setup.py` replace Azure and `az` with fakes, so the tests need no Azure subscription. `test_real_subscription` and `test_real_subscription_is_ready` read your test subscription (read-only calls, nothing is created) when `ORANGE3_CLOUD_AZURE_SUBSCRIPTION` is set:

```sh
set -a; source .orange3-cloud-dev.env; set +a
.venv/bin/pytest tests/test_azure_account.py tests/test_azure_setup.py -k real
```

### Azure machines

With Azure chosen, Start starts the machine as a VM in the chosen subscription and region, with the Azure CLI's credentials (`AzureProvider` in `client/providers/azure.py`). The request bodies are built in `azure_vm.py` (the shared pieces below in `azure_network.py`), and `azure_arm.py` sends them as Resource Manager REST requests through an Azure SDK client's pipeline (`send_request`: the CLI's credentials, timeouts and retries), so the add-on needs no Azure network or authorization library.

- **Shared pieces,** created once in the chosen region and tagged `orange3-cloud=true`: the resource group `orange3-cloud` (everything the add-on creates on Azure is in it), the virtual network `orange3-cloud` (`10.42.0.0/16`, one subnet `default`), and the network security group `orange3-cloud-https`, whose one rule allows TCP 8443 only from your computer's public IPv4 address (`/32`, found as for Google Cloud; `ORANGE3_CLOUD_PUBLIC_IP` overrides it). The session updates the rule when the address changes (a `PUT` of the group, which replaces any other rule). If you choose another region, the network and the group move there once no machine of the add-on is left; while one runs, Start says where.
- **VM** (`orange3-cloud-<machine id>`): the chosen size (`providers/azure/machine_type`), Canonical's Ubuntu 26.04 LTS image (`ubuntu-26_04-lts`/`server`, Gen2, NVMe, Trusted Launch), a Premium SSD OS disk of the chosen size (`providers/azure/disk_gb`, default 100 GB), a network interface with the security group and a Standard static public IP address, the tags `orange3-cloud=true` and `orange3-cloud-session=<machine id>`, boot diagnostics, and a system-assigned managed identity. The disk, the interface and the address have the delete option `Delete`, so they go with the VM. Azure requires an administrator and an SSH key for a Linux VM: the add-on makes a new key and throws its private half away, and port 22 stays closed.
- **Its role:** right after creating the VM, the add-on gives the VM's identity the built-in role "Desktop Virtualization Power On Off Contributor" on the VM itself (a role assignment named by a GUID made from the VM and the machine id), so the machine may deallocate its own VM and nothing else. That needs your permission to assign roles in the resource group (the setup check's "Permission to give machines their role"). It is retried for a while if Azure doesn't know the new identity yet.
- **Custom data** (`client/providers/cloud_init.py`, as on AWS, base64 of the gzip, at most 64 KB): cloud-init installs Docker (`docker.io`, about 25 seconds), writes the settings files and the systemd unit, which runs the image for the bootstrap's `azure` platform. When the container exits for any reason, the unit's `ExecStopPost` runs `/usr/local/sbin/orange3-cloud-deallocate`: it gets a token for the VM's identity from the instance metadata service and asks Resource Manager to deallocate the VM, and powers off only if that fails. A VM that only powers off stays allocated and keeps costing compute. Without the unit (`ORANGE3_CLOUD_POWER_OFF` not `host`), the bootstrap's `azure` platform deallocates the VM the same way.
- **Image:** as on AWS; `ORANGE3_CLOUD_AZURE_IMAGE` overrides it.
- **Progress:** while the machine starts, the dialog shows the bootstrap's progress from the VM's serial log (boot diagnostics, read every 15 seconds). Azure writes the log a minute or two after the VM is created and then lags, so a quick start may show none. While Azure still creates a VM, it sometimes says "stopped" before "starting", so only a VM that was created can have stopped.

Stop asks Azure to deallocate the VM, then deletes its role assignment and the VM (its disk, interface and address go with it), waits until it is gone, and deletes the network security group when no other machine of the add-on is left. The resource group and the virtual network stay for the next machine. A machine that stops by itself (idle timeout, maximum lifetime) deallocates its VM: no compute charges, but its disk and its static public address are still billed until the VM is deleted. With Orange open, the heartbeat notices and deletes it; with Orange closed, the next `reattach` does. The dialog lists machines left behind (VMs tagged `orange3-cloud=true` in the resource group but not the session's) with a button that deletes them. To check by hand:

```sh
set -a; source .orange3-cloud-dev.env; set +a
export PYTHONWARNINGS=ignore
az vm list --subscription $ORANGE3_CLOUD_AZURE_SUBSCRIPTION -g orange3-cloud -d --query '[].[name,powerState]' -o tsv
az resource list --subscription $ORANGE3_CLOUD_AZURE_SUBSCRIPTION -g orange3-cloud --query '[].[type,name]' -o tsv
```

`tests/test_azure_provider.py` replaces Resource Manager with a fake subscription that answers the provider's requests, reads each VM's body through the Azure SDK's own model, and runs the API server in-process for each VM. `test_real_machine` starts a Small machine (`Standard_D4s_v6`) in the test subscription, checks `/v1/info`, the rule, the role and reattaching, and checks after Stop that the VM, its disk, network interface, public address and role, and the network security group are gone, each read directly (only the resource group, the virtual network and the storage account for uploads stay). `test_real_machine_deallocates_itself` closes the session after Start, waits until the VM deallocates itself after a 2-minute idle timeout, checks that it stays deallocated with its disk and address, and that the next session deletes it and records its cost (running until it was deallocated, then the disk and address). They run only when asked (a development version also needs `ORANGE3_CLOUD_AZURE_IMAGE`, or the Google Cloud project from the env file, for its image):

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_AZURE_VM_TESTS=1 .venv/bin/pytest tests/test_azure_provider.py -k real -s
```

### Azure Blob storage and uploads

On Azure, Cloud File uploads a local file to a storage account in the subscription (`AzureProvider.stage_file`; `client/providers/azure_storage.py`, `AzureStorage`), as on the other clouds. The machine has no Azure access of its own: for each load, the add-on makes a read-only link to the file, signed with your sign-in (`machine_location`), and the machine downloads the file through it. The account and its container are managed through Resource Manager (`Arm`, as for machines); the files through the Azure Storage library (`azure-storage-blob`, MIT), with the Azure CLI's credentials (`Arm.credential`).

- **Storage account:** `o3cloud<12 random hex digits>` (account names are global and public, and only lower-case letters and digits, so the name has no subscription ID), in the resource group `orange3-cloud` and the machine's region, tagged `orange3-cloud=true`: StorageV2, Standard_LRS, Hot, TLS 1.2, anonymous access off (`allowBlobPublicAccess`) and access with account keys off (`allowSharedKeyAccess`), so only Microsoft Entra sign-ins and the links they sign work. Its container `orange3-cloud` is private. The first local file asks before the account is created. The add-on finds its account by name prefix and tag in the resource group, preferring one in the machine's region; other accounts are never used for uploads.
- **Your role on it:** signed in with the Azure CLI, you need the data role "Storage Blob Data Contributor" on the account to read and write its files, even as the subscription's Owner (Owner manages accounts but has no data actions). The add-on assigns it to you (the object ID from your Resource Manager token's `oid` claim) when it creates the account, and, when an existing account doesn't give you the data actions (Resource Manager's `Microsoft.Authorization/permissions` on the account, `dataActions`), Cloud File asks before assigning it. Azure takes a minute or two to apply a new role: until then the first upload's requests are refused (`AuthorizationPermissionMismatch`), and it tries again every 10 seconds for up to 5 minutes, each time with one short request without the Azure library's retries (`ROLE_TRY_OPTIONS`), while Cloud File's status says that it waits (`stage_file`'s `on_status`, which also says when a bucket or storage account is being created). Assigning needs `Microsoft.Authorization/roleAssignments/write`, which the setup check already requires.
- **Files:** the same names as on the other clouds (`uploads/<key>/<file name>`, `client/providers/uploads.py`). A file already in the container with the same size isn't uploaded again.
- **In blocks:** a block blob in 16 MiB blocks (more for files over about 800 GB, as a blob has at most 50,000 blocks), each sent with its MD5 checksum, which Azure checks, and committed at the end; a file of one block goes in one request. A broken connection is retried for about two minutes (seven tries with growing pauses, and the library itself tries each request three times), then the upload stops with "Load again to continue where it stopped". The block IDs start with a random prefix kept in the add-on's private folder (`azure-uploads.json`), so loading the same file again sends only the blocks Azure doesn't have yet (`Get Block List`), also after Orange restarts. Azure deletes uncommitted blocks after a week.
- **Signed links:** a user delegation SAS: the add-on gets a user delegation key from the account with your sign-in (kept for a day, so links need no new key), and signs a link for one blob, read only, HTTPS only, for an hour, at each load. Before signing, it reads the blob's properties with your sign-in, so a missing or forbidden file gets a clear error. Cloud File asks the machine to copy the file to its disk with one request first (`copy_first`). The machine keeps and shows the link without its query.
- **`az://` URLs:** `az://<storage account>/<container>/<path>`. The account is in the URL because a workflow has to work without other settings (fsspec's `adlfs` and Polars read `az://<container>/<path>` with the account given separately, so the forms differ). Any file your sign-in may read (the role "Storage Blob Data Reader" or more on its account or container) loads the same way, through a signed link; its memory estimate reads the file's size and first bytes with your sign-in (`read_stored_head`). For a file whose address in the Azure portal is `https://<account>.blob.core.windows.net/<container>/<path>`, write `az://<account>/<container>/<path>`.
- **Deleting:** "Uploaded files…" lists the container's files and deletes the checked ones after asking, as on the other clouds.

`tests/test_azure_storage.py` replaces Resource Manager with the fake subscription of `test_azure_provider.py` (a new account appears after a few reads; your permissions come from your role assignments) and Blob Storage with a fake that checks each call against the Azure Storage library's own method and serves the signed links over HTTP. Its Cloud File test uploads a file in several blocks and loads it on the in-process machine, then loads it as an `az://` URL. `test_real_storage` uploads a small file to the test subscription's account (creating it, with your role, if there is none), estimates it, reads it through a signed link and deletes it:

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_AZURE_VM_TESTS=1 .venv/bin/pytest tests/test_azure_storage.py -k real -s
```

### Azure sizes, prices and costs

The Azure page has the same **Machine size** list and **Boot disk** size as the other clouds' pages (`gui/machine_size.py`), with Azure's sizes (`MACHINE_TYPES` in `client/providers/azure_vm.py`). The list has the sizes the chosen region offers to the subscription, each with its hourly price there: `azure_account.offered_sizes` reads the region's Compute resource SKUs (one Resource Manager call, `Microsoft.Compute/skus` with a location filter, a few MB) and leaves out the sizes that aren't there or whose region is restricted for the subscription (`NotAvailableForSubscription`; restricted zones don't matter, as the machines aren't in a zone). The add-on keeps a region's list for an hour, and the page asks once per subscription and region; **Reload** asks again. While the list is unknown, or if it can't be read, all sizes are shown. Choosing a size saves it (`providers/azure/machine_type`) and runs the setup check again, whose family and regional vCPU quota checks are for that size.

- **Prices** come from the bundled `client/providers/azure_prices.json` (with its date, read by `prices.load_price_file("azure")`): per region, the pay-as-you-go price of each of the add-on's VM sizes (Linux, not Spot), of a month of each Premium SSD tier the add-on's disk sizes fall in (P6 to P40, LRS) and of an hour of a Standard static public IPv4 address. Premium SSD is billed per tier, by the smallest tier that holds the disk (`azure_prices.disk_tier`: 100 GB is a P10 of 128 GiB). A machine's price is its VM, its OS disk and its address (`azure_prices.per_hour`); discounts, network traffic and Blob Storage aren't included. The disk and the address are also billed while a VM that stopped by itself is deallocated, until it is deleted. Refresh the file from Azure's public Retail Prices API (no sign-in; three queries, a few thousand price items):

  ```sh
  .venv/bin/python scripts/update-azure-prices.py
  ```

- **Size suggestion and costs** work as on Google Cloud: a new machine's handle keeps its price (`price_per_hour`), the widgets' status line and the dialog show the costs, and `costs.jsonl` records them with the provider `azure`.

`tests/test_costs.py` checks the bundled Azure prices, the disk tiers, the provider's prices, and that a large file in Cloud File makes the picker suggest an Azure size that fits; `tests/test_azure_account.py` checks the offered sizes (from sample SKUs, and kept), and the dialog's sizes, prices, hidden sizes and the quota checks per size. `TestRealAzureCost` (with `ORANGE3_CLOUD_AZURE_VM_TESTS=1`, and for a development version `ORANGE3_CLOUD_AZURE_IMAGE`) does on Azure what `TestRealCost` does on Google Cloud:

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_AZURE_VM_TESTS=1 .venv/bin/pytest tests/test_costs.py -k RealAzure -s
```

## The assistant's panel

The assistant's panel is a dock on the right side of each of Orange's windows, closed until the user opens it with the button at the top right of the canvas or with **View > Assistant**. It has a conversation, a box for the message, and examples of messages.

**How it gets into Orange's windows** (`gui/assistant_dock.py`): Orange has no place for an add-on's panels. When Orange starts, it calls `widget_discovery` in `widgets/sections.py` to find the widgets, and that also calls `install_assistant()`. No window exists yet, so it connects to the signals of Orange's `WindowListManager`, which keeps the Window menu. `windowAdded` comes while a window is being made: after its menus, and before Orange restores the docks as the user left them. So Orange itself remembers whether the panel was open and how wide it was, and a new window starts like the one it was opened from. `windowRemoved` ends an answer that is on its way when its window closes. Without an application, as in scripts, nothing is installed.

**The button that shows and hides it** (`gui/assistant_button.py`): Orange's window has no bar at the top right. So there are two buttons that look the same, each a click on the View menu's entry: `CornerButton` lies in the corner of the canvas while the panel is closed, and `TitleBar`, the dock's title bar, has the other one in about the same place while the panel is open. Hiding the panel stops nothing: the conversation stays, and an answer on its way still arrives.

**How it looks** (`gui/assistant_style.py`): the panel has a style sheet of its own, made from the palette of Orange's theme, so it suits light and dark ones; the only fixed color is Orange's orange. Buttons say with the property `look` which kind they are: `main` (the one to press next), `plain`, `quiet` or `round`. The cards, the sign next to the name and the widgets on the examples are drawn in code, the widgets as on Orange's canvas, with the icons and colors of the toolbox (`Canvas.picture()`).

**Undo and Redo** (`ArrowButton` in `gui/assistant_parts.py`) are clicks on Orange's own actions of the Edit menu, which `Canvas` finds by their names. So they take back and repeat the last change on the canvas, whoever made it, and they are off whenever Orange turns its own off: when there is nothing to undo or to redo, and while the user places a text or an arrow. They show without messages too, because a new conversation leaves the drawings on the canvas.

**Errors never reach Orange.** If the panel can't be made, its dock says why. If the dock can't be added, Orange's log says why, and Orange and the Cloud widgets work without it. The panel's methods that Qt calls have the decorator `shows_errors`, which shows an error in the conversation and logs it.

**What the panel talks to** (`gui/assistant.py`): each window's panel has one `Assistant`, made by `make_assistant(canvas)` in `gui/assistant_dock.py`. The panel gives it each message as a `Turn` and shows what the assistant reports on it:

| Call | Meaning |
|---|---|
| `Assistant.send(turn)` | Start to answer `turn.message`, and return at once |
| `Assistant.stop()` | The user doesn't wait any more: Stop, New conversation, or the window closed |
| `Assistant.new_conversation()` | Forget the messages so far |
| `Turn.progress(text)` | What the assistant is doing |
| `Turn.confirm(choice, on_decided)` | The user decides something with one of two buttons, and then the turn goes on |
| `Turn.answer(text, note)`, `Turn.ask(text)`, `Turn.fail(text)` | The turn is over: with an answer and a remark of the add-on's own, a question to the user, or an error |

All of it runs in the GUI thread. Another thread reports through `receiver()` in `gui/relay.py`, for example `receiver(turn, Turn.answer)`. After Stop, reports are ignored. A message that failed or was stopped isn't part of the conversation: the panel puts it back into the box, to send it again. All texts are shown as they are, never as HTML.

**The assistant that answers** is `ClaudeAssistant` (`gui/assistant_claude.py`), with Claude and the user's own Anthropic API key: see [How a message becomes a workflow](#how-a-message-becomes-a-workflow). The key and the choice of model are in one `ClaudeAccount` for all of Orange's windows (`gui/assistant_account.py`), and the page for them is `gui/assistant_setup.py`. It also has the text that says what is sent (`WHAT_IS_SENT`), which the panel shows before the first message too. Without a key, the panel shows only that page.

**Help:** the "?" calls `show_help()` of Orange's window, which opens the page where Orange opens those of widgets: in the browser, or in Orange if the user chose that. The page is `widgets/help/assistant.html`. Orange finds the help of widgets by their names, and the assistant isn't a widget, so the panel names the file (`HELP_PAGE`), and the page has its link in `index.html` outside of the list of widgets.

**What users read about their privacy** is in three places, which have to say the same: `WHAT_IS_SENT`, "What is sent, and what isn't" in the help page, and "What the assistant sends" in the README. Whatever changes what is sent changes all three. What Anthropic does with messages comes from its own pages, which the texts link to with a date: read them again before a release, and when the models change, because the rules differ between models.

**The examples** are in `gui/assistant_examples.py` and, with what Claude drew for them, in the help page (a test compares the texts). Each has a function that says whether it fits what is on the canvas (`CanvasContents`, from `gui/assistant_canvas.py`). The panel shows those that fit while the conversation is empty, and when the user clicks **Examples**.

**Tests** (`tests/test_assistant_panel.py`): give `AssistantPanel` an `Assistant` that keeps its turns, and end them in the test. What concerns Orange's windows runs in the real Orange, in another process with a home folder of its own, so it never touches your settings. The daily check runs these tests too, so it notices when a newer Orange changes its windows.

## How a message becomes a workflow

`ClaudeAssistant` (`gui/assistant_claude.py`) takes each message through these steps. Requests run in the background with `run_in_background()` (`client/background.py`), whose future `stop()` cancels. Everything else runs in the GUI thread.

1. **What Claude gets** (`gui/assistant_instructions.py`). When a conversation starts, the instructions are made from the rules and the list of widgets, and the form of the answers from the same list, so Claude can only name widgets that exist. Both stay the same for the whole conversation. Each message has what is on the canvas before the user's text: the widgets with their ids, and the links between them. **Never add titles, texts on the canvas, settings, file names or columns**, which can hold private words. If something else has to be sent, the texts about privacy have to say so first (see [The assistant's panel](#the-assistants-panel)).
   - **The widgets** (`gui/assistant_widgets.py`) come from the registry of the Orange that runs, in the user's language and with those of other add-ons. Sections that the toolbox doesn't show are left out. Of two widgets with the same name, one gets its section's name behind it.
   - **The ids** (`WidgetIds` in `gui/assistant_canvas.py`) stay the same during a conversation. Widgets that Claude drew keep Claude's own ids, and those that the user added get one from the widget's name, such as `box_plot_2`.
   - A widget that isn't in the list is called "(another widget)", and a link that the user turned off is marked. If Claude leaves these out, they stay.
2. **What changes** (`gui/assistant_plan.py`). Claude answers with a kind (a workflow, an answer, a question, or that it isn't possible) and a short text. A workflow is always the whole one, as it should be afterwards. `change_to()` compares it with the canvas that Claude saw, so all else stays as it is.
3. **The check** (`problems_of()`). Orange's own `Scheme` decides whether a link fits, on a trial workflow that is on no canvas. `gui/assistant_cloud_data.py` knows which widgets work on cloud tables. It is the one place in the code for that, and a test compares it with [supported-widgets.md](supported-widgets.md). Only what the change adds is checked. What is wrong goes back to Claude once, and Claude's correction is checked again. If it is still wrong, the user reads why, and nothing is drawn.
4. **What the user did meanwhile** (`rebased()`). The change is fitted to the canvas as it is by then. If it doesn't fit any more, or another workflow is open, the user reads why, and nothing is drawn. While the user drags something on the canvas or a dialog is open, the drawing waits.
5. **The question.** If a widget would go that the user didn't ask to remove, the panel asks first. Claude says in the form which widgets go, and whether the user asked for it. A widget that is just missing counts as not asked for.
6. **The drawing** (`gui/assistant_drawing.py`), with the functions that Orange's own editor uses, in one step to undo. If anything goes wrong in the middle, that step is taken back. `gui/assistant_layout.py` finds the places of the new widgets: from left to right, near what they are linked to, with no link behind a widget. It needs no Qt, and widgets that are there never move.

A message belongs to the conversation only when all of this went well.

**Tests:** `tests/test_assistant_drawing.py` has all these steps on Orange's real canvas with a fake Claude. `tests/test_assistant_panel.py` draws once in the real Orange.

**To try new instructions with the real Claude**, run this with your change. It prints what Claude would draw. `anthropic.AsyncAnthropic()` without arguments takes the sign-in of `ant auth login` or `ANTHROPIC_API_KEY`. The first request costs about 4 cents, and each one after it 1 to 3 cents. Try each description several times, and read the texts too. The descriptions that count are your users' own words: long, vague, in other languages, and with wishes that Orange can't fulfil.

```python
import asyncio

import anthropic
from AnyQt.QtWidgets import QApplication
from Orange.canvas.config import Config
from orangecanvas.registry.qt import QtRegistryHandler, QtWidgetRegistry
from orangecanvas.scheme import Scheme

from orangecontrib.cloud.client.claude import SONNET, Claude, Conversation
from orangecontrib.cloud.gui.assistant_canvas import Snapshot
from orangecontrib.cloud.gui.assistant_instructions import (
    answer_form,
    canvas_message,
    instructions,
)
from orangecontrib.cloud.gui.assistant_plan import Plan, change_to, problems_of
from orangecontrib.cloud.gui.assistant_widgets import offered_widgets

TEXTS = [
    "Which of my customers will leave? I have a table of them, with who left last year.",
    "Show me the 30 million orders in our bucket by region.",
]


async def main():
    registry, orange = QtWidgetRegistry(), Config()
    orange.widget_discovery(QtRegistryHandler(registry=registry)).run(orange.widgets_entry_points())
    widgets, empty = offered_widgets(registry), Snapshot(Scheme(), {}, {})
    start = Conversation(instructions(widgets), answer_form(widgets))
    claude = Claude(client=anthropic.AsyncAnthropic())
    for text in TEXTS:
        answer = await start.send(claude, canvas_message(empty, widgets, text), SONNET)
        content = answer.content
        print(f"\n{text}\n{content['kind']}, ${answer.usd:.4f}: {content['reply']}")
        for link in content["connections"]:
            print(f"  {link['from']}.{link['output']} > {link['to']}.{link['input']}")
        change, wrong = change_to(Plan.from_answer(content), empty, widgets)
        print("  wrong:", wrong or problems_of(change, empty, str))


app = QApplication([])
asyncio.run(main())
```

## Claude

`client/claude.py` talks to Claude with Anthropic's library, `anthropic`. The library is imported when the first request is made, in the background: that takes a second or two.

- **Models:** `MODELS` has their ids, names, prices and what a request cost in our tests. A new version of a model changes only that table, and the settings page follows it. The help page and the README name the models and their costs too, and what Anthropic keeps depends on the model. Orange's settings keep the family (`sonnet`, `opus`), so the user's choice stays. If a new model needs a newer library, raise the lower bound in `pyproject.toml`, and try it with the script below before a release.
- **The connection** (`Claude`): only the key that the user entered counts, and it goes only to `API_URL`. The library also reads keys, sign-ins, an address and headers from environment variables (`ANTHROPIC_…`) and from the sign-in of the `ant` tool. `connect()` rules them all out, and `test_nothing_from_the_environment` checks that with each new version of the library. Proxy settings do count. The library adds headers of its own about the computer: the operating system, the type of processor, and the versions of Python and the library. The texts about privacy name them, and `test_what_the_library_says_about_the_computer` fails when a new version of the library adds another.
- **The conversation** (`Conversation`) never changes: `answer = await conversation.send(claude, text, model)` returns the answer, its tokens and cost, and `answer.conversation`, the longer one. To send a correction in the same turn, send it to `answer.conversation`. Keep the longer conversation only when the turn ends well, so that a message that failed or was stopped leaves no trace. The instructions and the schema are fixed for a conversation. Anthropic refuses a request in which anything before Claude's last thinking changed, so messages go back exactly as they came.
- **What Anthropic remembers:** each request marks two points, the end of the instructions and the last message. Up to there, the next request within 5 minutes costs a twentieth. The second point costs a quarter more for new messages, and still saved 5% in the conversations of our tests.
- **Limits:** a request ends after 240 s, or after 75 s without a sign of life. The library tries twice more when Anthropic is busy or can't be reached, but not when it would have to wait more than 10 s: then the user is told how long.
- **Errors:** `explain()` in `client/claude_errors.py` turns all of them into a `ClaudeError`, whose text is for the user. Where only Anthropic's text tells two problems apart, its own message is shown too.

**The API key** (`client/claude_key.py`) is only in the computer's password store, through `keyring`. Only the backends in `PASSWORD_STORES` count, because Orange also installs `keyrings.alt`, which keeps passwords in files. Without a password store, the key is kept until Orange closes. In memory it is a `SecretStr`, which hides it in Orange's error reports, and `without_key()` removes it from messages and the log. Orange's settings only say that there is a key (`AssistantSettings`), so that nothing asks the password store at Orange's start: macOS may ask the user for permission.

With Orange's log level 5 (`-l 5`), the library logs whole requests, so the conversation is in Orange's log file then. The key isn't.

**Tests:** `tests/test_claude.py` and `tests/test_assistant_claude.py` use a fake API on this computer and a fake password store (`tests/fake_claude.py`, the fixtures `claude_api` and `password_store`). `tests/conftest.py` makes sure that no test reaches the real password store.

To try the client with the real Claude, give the conversation a client of your own, as in [How a message becomes a workflow](#how-a-message-becomes-a-workflow).

## Writing a Cloud widget

Cloud widgets subclass `OWCloudBaseWidget` (`orangecontrib/cloud/widgets/base.py`). It adds a "Cloud" box with the connection indicator, the "Cloud settings…" and "Stop machine" buttons and a status line ("Computed with Orange … and scikit-learn … on <machine> in … s."), and:

- `self.run_cloud_job(kind, inputs=None, params=None, objects=None, on_done=None)` runs a job off the GUI thread, with the widget's progress bar and status text, and gives its `JobResult` to `on_done` or `on_cloud_result(result)` in the GUI thread. It returns `False` and shows "Not connected…" when there's no machine. For several calls in one task, use `self.run_cloud(fn)`, where `fn(task)` gets a `CloudTask` (`widgets/task.py`: `task.client`, `task.run_job(...)`, `task.job_object(...)` for a job whose answer is one object, `task.resolve(data)`, `task.preprocessed(data, recipe)`, `task.set_progress`, `task.set_status`, `task.is_cancelled()`).
- **Progress:** `task.set_progress` and a job's `progress_range` go from 0 to 1 for the task's own work. If the machine first has to replay a table's steps, `task.resolve` takes half of what is left of the bar for them, and nothing for a table that the machine has already. The bar never goes back.
- **A lost connection:** when the connection drops, or a request finds no machine, the task ends, and `self.waits_for_machine` says that its result is still wanted. The base class then calls `drop_results()`, where the widget removes what it shows and sends, because that belongs to earlier settings. Once the machine answers again, it calls `on_cloud_connected()`: do there what `if self.waits_for_machine:` asks for, and nothing else. So a widget goes on by itself with what it was doing, but doesn't start what waits for a button (Cloud Learner without automatic applying, changed options of Cloud t-SNE). After three more tries that a lost connection ended, the user has to start it again. What only the user can ask for once, such as downloading a model, runs with `run_cloud(fn, once=True)`: it drops no results, and isn't repeated. `tests/test_lost_connection.py` checks widgets of each kind; add a new kind there. When the session closes its client, the requests that wait for an answer fail at once (`client/connections.py`): a widget has one thread for its work, and it couldn't go on before they end.
- **What a job leaves on the machine** (a model, a distance matrix, a table with new columns) takes its memory until it is deleted. If it is only for the widget and its outputs, say in `still_used()` which of it the widget sends, shows or needs for its next run. The base class deletes everything else (`widgets/left_on_machine.py`): before the next run does its work, and at the end of a run what the result has replaced. So an output can be read for as long as the widget sends it, and the old object goes as soon as the new one is there. It knows of everything as soon as a job is done, so also of what a run left that was cut off, or whose connection was lost. When the widget is deleted, as when its workflow or Orange is closed, all of it goes. A thread of the session does that (`CloudSession.clean_up`), so nothing waits for it, and without a connection nothing is shown. What an opened workflow uses again stays (`kept_when_deleted()`: the matrix of Cloud Distance File), and so do the tables of Cloud File and Cloud Upload and the models that Cloud Predictions uploaded, which other widgets find there. `tests/test_left_on_machine.py` checks this.
- Call `self.cancel()` in input handlers: a new input makes the running job obsolete. A new run and closing the widget cancel too. The job on the machine is cancelled as well.
- Errors become the widget's messages: `Error.not_connected`, `Error.connection_lost`, `Error.cloud_error`, `Error.out_of_memory` and `Error.job_cancelled` (the machine cancelled the job, for example because Orange hadn't been in touch for its idle timeout; the widget's own cancelling shows nothing). The machine's traceback is under "Show details" and in `self.cloud_error_details`.
- If you override `onDeleteWidget`, call `super().onDeleteWidget()`.
- Keep settings to plain values (numbers, strings, lists, dicts; an enum as its number). A workflow file saves anything else as a pickle, and since orange-canvas-core 0.2.11 Orange shows a security warning before it opens a pickle with classes it doesn't know as safe. If a setting needs a class, list it in the widget's `settings_pickle_types` (`"module:Class"`), as Cloud Discretize does. `tests/test_saved_settings.py` checks the default settings of every Cloud widget, the settings of those that needed more, and that in the demo workflows only Orange's Feature Constructor causes the warning.

Its place in the toolbox:

- **`category`** names the widget's section, a constant of `widgets/sections.py`: the section of the Orange widget whose work it does.
- **`priority`** is that Orange widget's number, so that each section has Orange's order. Where Orange's widget has none, it is the next higher number that keeps the order. Cloud Upload and Cloud Download, which have no counterpart in Orange, come after Cloud File.
- Orange gets the sections and the widgets from `widget_discovery` in `sections.py`, which `widgets/__init__.py` imports because Orange looks for it in the package. Orange's own widgets come in the same way.
- Workflows name a widget by its module and class, not by its section. So a widget can move to another section, but never to another module.
- Orange remembers each widget's description, with its section's name, until the widget's file or the add-on's version changes. After changing a name in `sections.py`, start Orange once with `scripts/run-orange.sh --force-discovery`.

`tests/test_toolbox.py` checks the sections, their order against the installed Orange, the help index, and that the widgets of version 1.0 are still found.

Where the parts of a new widget go:

- **A recipe** (a step that the machine computes from all rows) goes into `protocol/recipes/`, a module per family: a subclass of Orange's `Preprocess` whose `__call__(data)` gives the new table. There is nothing to register, because its pickle names its class. The widget sends it with `preprocessed()` (see "Cloud Discretize and Cloud Purge Domain"), or with `recorded()` if it knows the result's columns without the data, and makes it from its settings. Its result must depend only on the recipe and the table (a random one holds its seed), because the machine may make the table again; and never save a recipe in a setting, or workflows break when the class moves. A recipe that uses more than one cloud table is a `TablesRecipe` (see "Steps that use several cloud tables"). One that uses another object on the machine, such as a distance matrix, names its ID and has `with_objects` (see "Silhouettes").
- **A widget that changes a table with one step** (options, "Apply" and the changed table) subclasses `OWCloudStepWidget`; see "Widgets with one step".
- **A kind of statistics** (numbers of all rows that a viewer draws) is a value of `StatsKind` in `protocol/tables.py`, with its options in `StatsRequest`, and a module in `server/ops/stats/` with a `@statistics(StatsKind.…)` function, listed in `KIND_MODULES` in `server/ops/stats/registration.py`. `columns.py` there reads the columns that a request names.
- **A job kind** (longer work, with progress) is a value of `JobKind` in `protocol/jobs.py` and a module in `server/ops/` with an `@operation(JobKind.…)` function, listed in `OPERATION_MODULES` in `server/ops/registration.py`.
- **A viewer** subclasses `OWCloudViewer`; the top of `widgets/viewer.py` has an example, and `widgets/plots.py` what plots share (see "Cloud viewers"). If its selection goes on as cloud tables, it subclasses `OWCloudSelectionViewer` instead (`widgets/selection.py`, with an example; see "Selections"). If it ranks combinations of columns, it gets Orange's dialog for that with the scores from jobs (`widgets/vizrank.py`, see "Rankings of plots").

A new kind also needs its entry in [api-v1.md](api-v1.md).

### Widgets with one step

Most widgets that change a table have options, "Apply", and the table with one more step as their output. `OWCloudStepWidget` (`widgets/step.py`, with an example at the top) has what these share, so that such a widget is its controls, `recipe()` (the step for its settings, or `None` when they change nothing and the table passes through) and its report. It takes the Data input, refuses local data, applies the step when data arrives, when a machine connects and when the user applies the settings, and shows the errors. The output is `None` whenever there is no valid result, so nothing after the widget uses an old one. `data_changed`, `check`, `compute`, `show_result` and `send_output` are there to override for contexts, the widget's own errors, more questions to the machine, and more outputs. In `compute`, which runs in the worker thread, `task.preprocessed(data, recipe)` and `task.resolve(data)` are the functions of the same names for the connected machine.

- **What only the data can tell** comes back as `messages`: the recipe sets `self.messages` while it runs, the machine keeps them with the table (`TableInfo.messages`), and `preprocessed()` returns them as `table.messages`. Cloud Data Sampler shows why a sample couldn't be stratified this way.
- **Random numbers:** `RandomSeed.draw_seed()` gives the seed for the recipe: a new one each time the user changes or applies the settings, and the last one again for new data. It is saved with the workflow. Where Orange's widget has a fixed seed ("replicable"), use that one, and the result is Orange's.
- **Memory:** a recipe that needs less or more than a copy of its table says so with `result_share(data)` or `result_bytes(data)`. The latter can also set `size_reason`, a sentence that goes before the machine's message when the result doesn't fit (Cloud Split: how many new columns there would be).
  When finding that out takes much memory itself, `prepare_bytes(data)` says how much, and the machine checks that first (Cloud Merge Data matches the rows to know how many the result has).
- **New columns:** a recipe whose result has other columns than the table, also under the same names, has `new_columns = True` (Cloud Melt and Cloud Transpose).
- **Progress:** a recipe that works through the columns has a `progress_text` ("Aggregating column {column} of {columns}"). The machine then calls it with a second argument, `progress(i, n)`, to call before each column, which shows the message and stops a cancelled job.
- **Several parts at once:** a recipe with parts that take long also has `parallel_parts(data)`, which gives their number and the memory that each needs. The machine then calls it with `at_once`, as many as it has cores and memory for, and with `workers`, which runs them in processes that end when the job is cancelled (Cloud Impute's models).
- **Results that may differ:** a recipe that can't promise the same result a second time has `repeatable = False`, and the machine never drops its table (Cloud Impute with a learner of the user's, which may be random).
- **Large formulas:** if a new column's `compute_value` holds something large that was learned from the rows (a model, a distribution), wrap it in `LearnedFormula` (`protocol/recipes/learned.py`). See "Cloud Impute".
- **Columns must equal their copies.** A model that comes back from a forked process, or from the user's computer, has copies of its table's columns, and Orange finds them in a table only if they are equal (name, type and `compute_value`). If not, it computes them again from columns that aren't there either, and the model predicts from missing values, often without an error. Orange's principal components and the columns of its Impute with a model equal only themselves, so the machine replaces their formulas right after it has fitted a recipe (`matching_copies` in `protocol/recipes/learned.py`, called by `_apply` in `server/ops/derive.py`): `LearnedTogether` and `LearnedFormula` have a key made from their contents. A new recipe whose formula holds an object without an `__eq__` of its own needs the same. `test_learned_columns_match_their_copies` checks it.
- **Refusing a table:** a recipe raises `RecipeError` (`protocol/errors.py`), whose message the widget shows as it is, for a table that it can't give a result for. In `result_bytes`, it does so before anything is computed.

Cloud Data Sampler, Cloud Randomize, Cloud Unique, Cloud Group By, Cloud Impute, Cloud Melt, Cloud Transpose, Cloud Aggregate Columns, Cloud Split, Cloud Merge Data and Cloud Select by Data Index are made this way. `tests/step_widgets.py` has what their tests share: a small table with all kinds of columns, and running a Cloud widget and Orange's on the same data and comparing them. The older ones (Cloud Categories, Cloud Create Class, Cloud Discretize, Cloud Purge Domain and Cloud Concatenate) have code of their own for it.

### Cloud tables

Cloud tables reach widgets as a `RemoteTable` (`orangecontrib/cloud/data/remote_table.py`): an Orange `Table` with the cloud table's domain and one placeholder row in which every value is missing, so nothing on the laptop can compute from the data. `table.ref` holds the table ID on the machine, the real row count (`ref.n_rows`, `None` after a row filter) and the steps that Orange's data-changing widgets recorded (`table.steps`: `("transform", Domain)`, `("filter", Filter)`, and `("preprocess", recipe)` from Cloud Preprocess, Cloud Discretize, Cloud Purge Domain, Cloud Categories, Cloud Create Class, Cloud Concatenate and the widgets with one step (Cloud Data Sampler, ...), and from a selection in a Cloud viewer, see "Selections"). Selections in Orange's own widgets and other row subsets give plain local tables, and so does writing values into the table (`Table.unlocked`, as Randomize does).

The status bar of every widget, Orange's own included, shows a cloud table's real row count, or "?" when it isn't known: after Select Rows, only the machine can count the rows. A Cloud widget that has the machine replay the steps of its input (`task.resolve`) shows the number once its run is done: the task keeps what the machine counted (`CloudTask.counted`), and the base class fills it in (`show_counted_rows`). A widget with one step of its own doesn't know the number of its input, only that of its output. `widgets/summaries.py` registers this summary for `RemoteTable` with Orange's `summarize`. `widgets/__init__.py` imports it, because that package is all that Orange imports of the add-on at its start when it knows the widgets from its cache, and a cloud table can come without any Cloud widget (from a file that Orange's Save Data pickled).

Distributions and contingencies of a cloud table (the `Storage` hooks `_compute_distributions` and `_compute_contingency`, which `Orange.statistics` calls) raise `PlaceholderStatisticsError` with a message that names the Cloud widget to use, because computed from the placeholder row they would choose columns from no data: Rank's counting scores (information gain, gain ratio, Gini, FCBF), Discretize's equal frequency and entropy-MDL cut points, and Purge Domain's check for constant numeric columns. Orange shows the error in its error report. Orange code that reads the placeholder's values directly (ANOVA, χ², ReliefF, univariate regression, equal-width discretization, ...) can't be stopped this way; `docs/supported-widgets.md` warns about it. Basic statistics (`_compute_basic_stats`) aren't stopped: Orange's Data Table uses them, and the machine already refuses Normalize's steps with a clearer message.

Which of Orange's own widgets work on cloud tables is in [supported-widgets.md](supported-widgets.md). `tests/test_supported_widgets.py` checks it, with the checks in `tests/widget_checks.py`: each widget gets a cloud table (or a model that Cloud Learner downloaded) offscreen, and every replayed output is compared with the same widget's output on the full table. The default run checks the widgets that work, and that the list has every widget of the installed Orange under its current name, so a widget that a new Orange adds or renames fails the daily check. `pytest -m slow -s tests/test_supported_widgets.py` checks all of them and prints what each did. The machine of these tests has Qt, unlike the real one, so a learner with a class of one of Orange's widget modules counts as failing unless the machine has a stand-in for it (`BY_NAME_CLASSES`). When you change what a widget does on cloud data, update both.

In a Cloud widget, get the table ID to compute on with `resolve(data, task.client, machine_id)` (in the worker thread). It raises a `RemoteTableError`, which the base class shows as an error, for local data ("This is local data, not a cloud table. …", which names Cloud Upload), and for a table whose machine is gone ("This cloud table is no longer available. Run its Cloud File or Cloud Upload again."). `is_cloud_table(data)` checks the input without calling the machine.

With recorded steps, `resolve` asks the machine to replay them on all rows (`POST /v1/tables/{id}/derive`, `server/ops/derive.py`) and returns the new table's ID. The machine keeps the result per table and steps, so a second `resolve` with the same steps costs one quick request. Branches of a workflow share their first steps (the taxi demo's Feature Constructor and Select Rows come before a second Select Rows in one branch and Select Columns in two others), so `CloudClient.derive` also sends the keys of the first 1, 2, … steps (`prefix_keys`), and the machine runs `derive` jobs one at a time, each starting from the table it derived with the longest of its first steps; a job keeps a table between its steps when a waiting job starts with the same steps and then goes on with other ones. Without this, each branch replayed Feature Constructor on all rows, all at once, which needed several times the memory of the table. The machine refuses steps that learned their settings from the placeholder row (Normalize in Continuize or Preprocess, imputation, discretization, ...) and Feature Constructor categorical columns whose values aren't all in the column's list; the client raises `CloudUnsupportedStepError` with a message that names the column and says what to do. See `derive` in [api-v1.md](api-v1.md).

**New columns on all cores.** Feature Constructor's expressions are Python code, which Orange evaluates row by row on one core. A row's values depend on that row only, so from a million values on (rows × columns with an expression), `with_new_columns` in `server/ops/new_columns.py` has forked processes compute them side by side, a block of rows each, with Orange's own `transform` (`in_processes` in `server/ops/parallel.py`; a cancelled job ends them at once). They write numbers and categories straight into the new table's arrays, which they share with the worker, and send texts back as results. The values are Orange's to the last bit: Orange itself computes 5,000 rows at a time, and each block begins where such a part does. Below a million values, starting the processes would take longer than it saves, and sparse tables and steps without an expression are Orange's `transform` as before. Whether a categorical column has only values in its list is checked on the computed values, so each expression is evaluated once. The taxi demo's five columns and Possible Trips on 3 million rows (Linux container, 8 cores of an M1): 13.5 s before, 3.3 s after, with about the same memory.

Derived tables stay on the machine while there is memory. When work needs more than is free, it calls `make_room` (`server/room.py`), which drops derived tables, those unused longest first, until it fits: each step of a `derive` job does, the jobs that check their memory (Distances, MDS, Hierarchical Clustering, Rank) before they refuse, and the other jobs for a copy of their data (Test & Score for its first part; see "Cloud Test & Score" for the others). Loaded tables and the results of other jobs never go, nor does what a queued or running job or a request is using (`WorkerStore.in_use`; `JobManager.submit` has the worker hold a job's inputs before it queues the job), nor a table whose steps wouldn't give the same values again (`repeatable` in `server/ops/derive.py`; a new kind of recipe from Orange isn't dropped until it is listed there), nor the derived tables that lead to such a table, because it is found by its steps and the table that they start from (`WorkerStore.droppable`). A table that shares its arrays with one that stays, such as a slice of a loaded table, counts only with its own.

So a table's ID is good for a moment, and a cloud table's handle for as long as its loaded table is there: keep the handle and `resolve` it for each use, as Cloud Data Table does for each page. If a table goes between `resolve` and its use, `run_cloud` runs the widget's function a second time, which resolves it again; the machine waits until a table wasn't used for 5 seconds, so this is rare. Checked on the local Docker machine (7.7 GiB) with selections of 900,000 of 1,000,000 rows: from the 80th on, 83 tables stayed and the machine's memory at 7.1 GB, each selection still took 2 s to show, and the first one, dropped long before, came back with the same rows. With loaded tables that left room for three such selections and three widgets at once, some had to wait 5 s for each other.

Pickles between the add-on and the machine always go through `dumps` and `loads` in `protocol/pickles.py` (`dump` and `load` for files, such as the results of the forked processes in `server/forked.py`). Importing `protocol/` imports no Qt; the pickler imports one of Orange's widget modules only to unpickle a class of it, and `class_by_name` only those of `BY_NAME_CLASSES`. They handle Select Rows' conditions, which plain `pickle` can't, and Feature Constructor's expressions, Create Class's rules, the formulas of Split's columns, Preprocess's "Remove numeric features", and the learner and model of CN2 Rule Induction, whose modules need Qt: the machine has no Qt, so it uses stand-ins from `server/expressions.py`, `server/preprocessors.py`, `server/rules.py` and `protocol/recipes/split.py`. Orange's domains get a new cache when they are unpickled, or `==` of two equal ones would call itself without end (`_restore_domain`). Other classes of Orange's widget modules unpickle there as `Unavailable` objects, so the machine can refuse the step that uses them with a message that names the column. With `refs`, objects that both sides already have travel as references (`("ref", name, position)`); the job runner resolves them to the columns of the job's input tables. Before it unpickles anything, the job runner imports Orange's packages of learners, models and projections (`import_orange` in `server/worker.py`): jobs run in parallel threads, and two threads that first import such a package and one of its modules at the same moment can both fail.

Every Cloud widget has a help page, which Orange opens with F1 or the widget's "?" button: `orangecontrib/cloud/widgets/help/<name>.html`, with its screenshots in `help/images/`. Orange finds the pages through the `orange.canvas.help` entry point (`html-index` in `pyproject.toml`, pointing to `WIDGET_HELP_PATH` in `widgets/__init__.py`): it reads `help/index.html` and links each widget to the page whose link text in the `widgets` section is the widget's name. A new widget needs a page and a line in that list, at its place in the toolbox (the list has the toolbox's sections and order); `tests/test_package.py` checks that every Cloud widget has one and that its images exist. The screenshots are taken from the widgets with real results on the local machine (`QWidget.grab()`, offscreen), saved as PNG with 256 colours to keep them small. Screenshots never show a real Google Cloud project, account or IP address.

The developer test widget runs a `sleep` job through the base class (start the machine with "Cloud settings…" first):

```sh
.venv/bin/python -m orangecontrib.cloud.widgets.dev.owcloudsleeptest
```

### Cloud Preprocess

**Cloud Preprocess** (`widgets/owcloudpreprocess.py`) fits a recipe from Orange's own Preprocess widget (its "Preprocessor" output; build the recipe without data) on all rows of a cloud table, on the machine: normalizing, imputing, discretizing, PCA, feature selection and the rest of Preprocess's steps, with Orange's own code. Without a recipe the data passes through unchanged; local data is refused.

`preprocessed(data, recipe, client, machine_id, wait)` in `data/remote_table.py` adds `("preprocess", recipe)` to the steps, resolves them (a `derive` job), and returns a `RemoteTable` with the fitted table's domain as the machine sent it (`ref.fitted`). Its row count is the fitted table's.

Steps recorded after it (Select Columns, Continuize, ...) use the fitted columns. Some of them compare equal only to themselves (PCA's components, for example), so a copy that travelled to the laptop and back isn't the machine's column any more, and the checks would refuse it. So `RemoteTable.resolve` splits the steps after each `preprocess` step (`CloudRef.segments()`): the first request ends with the recipe, which the machine already fitted and kept, and the next one starts from the fitted table and sends the fitted columns as references to that table's columns (`CloudClient.derive(..., columns=)`), not as copies. A step that learned from the placeholder after it (Orange's Normalize on the output, say) is still refused.

### Cloud Rank

**Cloud Rank** (`widgets/owcloudrank.py`) is Orange's Rank for a cloud table: the same scoring methods (information gain, gain ratio, Gini, ANOVA, χ², ReliefF and FCBF for a categorical target, univariate regression and RReliefF for a numeric one), learners on its Scorer input (random forest, logistic regression, ...), Orange's own table of scores and its selection (none, all, manual, the best N). The machine scores on all rows in a `rank` job (`server/ops/rank.py`) that calls each method and scorer as Orange's Rank does, with its fallbacks, so the scores are Orange's. Scores are kept per method and scorer: checking another method scores only that one. Reduced Data is the cloud table with the chosen columns, a recorded step that the machine replays; Scores is Orange's scores table (local, one row per feature); Features the chosen columns.

The scorers copy and discretize the data; measured on 1M rows (12 columns), they need up to 10 times the memory of the features and target (14 times for a random forest's scores), so the job first checks 12 times against the worker's free memory and refuses with `payload_too_large`. ReliefF and RReliefF take 50 sampled rows as in Orange and search all rows for their neighbours, so their time grows linearly with the rows. On 1M rows × 12 columns (in-process), each method took 0.2–0.8 s, ReliefF 4.3 s and a random forest of 10 trees 12 s.

### Cloud Discretize and Cloud Purge Domain

Both send a recipe that the machine fits on all rows, through `preprocessed()` as Cloud Preprocess does, so their output is the cloud table with a `("preprocess", recipe)` step that replays.

**Cloud Discretize** (`widgets/owclouddiscretize.py`) is Orange's Discretize for a cloud table: the same list of numeric and time columns (features, target and metas), the same methods and arguments, a general preset and settings per column (`var_hints`, as Orange's), built from the parts of Orange's widget module (its list view and models, `Methods`, `VarHint`); the widget's own code follows Orange's, which can't be subclassed. Orange has no recipe for settings per column, so the widget sends `DiscretizeColumns` (`protocol/recipes/discretize.py`, shared by both sides): it discretizes each column with Orange's own discretizers (`Orange.preprocess.discretize`) as Orange's widget calls them, with its method numbers and messages. After the fit, the list shows the cut points of the fitted columns, as Orange's list does for the whole table; columns whose method depends only on the settings (keep, remove, invalid widths or cut points, entropy-MDL without a categorical target) show Orange's notes before that. When every column is kept, the table passes through without a job.

**Cloud Purge Domain** (`widgets/owcloudpurgedomain.py`) has Orange's Purge Domain's options and settings and sends Orange's own `Remove` with them. Its counts of sorted, reduced and removed columns come from comparing the input's columns with the fitted ones (`purge_counts`), the same numbers Orange's `Remove` reports.

The machine checks before fitting any recipe that a table as large as the input's arrays still fits in the worker's memory (`check_fit_memory` in `server/ops/derive.py`; the text in meta columns is shared, so it doesn't count), makes room if it doesn't (see "Cloud tables"), and refuses with `payload_too_large` if that isn't enough. Measured on 1M rows with 15 features (in-process), discretizing all of them took 0.2–0.5 s per method (entropy-MDL 2.3 s) and Purge Domain 0.4 s, and the result was one copy of the table. `DiscretizeColumns` reports each column and can be cancelled between columns.

### Cloud Impute

**Cloud Impute** (`widgets/owcloudimpute.py`) is Orange's Impute for a cloud table: the same methods, window, contexts and messages. It sends `ImputeColumns` (`protocol/recipes/impute.py`), the default method and those of single columns as plain values, and the learner only if a column uses it. The machine fits each column with Orange's own method (`Orange.preprocess.impute`) on all rows, then removes the rows of "Remove instances", in the order of Orange's widget.

- **Models** are fitted in processes forked from the worker (`RecipeParts` in `server/ops/parts.py`, as Test & Score's parts), as many at a time as there are cores and memory for (16 bytes per row and column, and 400 per row, for each). So learners that hold Python's lock run side by side too, and a cancelled job stops them at once: a fit can take a minute, and the next step waits for this one. A process gives its model back with references to the table's columns. Its model predicts from rows without their metas: a process that takes rows with their text gets its own copy of the text. The machine's tests on other systems than Linux fit them in threads.
- **The same model again:** Orange's C code leaves the fields of a tree's nodes that they don't use as they were in the memory. `_clear_unused` sets them to 0, or equal trees would have different keys.
- **Linux and macOS** round differently in that C code, whose sums are of 32-bit numbers. Of two splits that are nearly equally good, the machine may then choose another one than Orange on a Mac: for the table below in 2 of 11 columns, for 1 and 6 % of their missing values. On Linux, all values are exactly Orange's.
- **What a model keeps:** Orange's models hold the table that they were trained on (`original_data`) and all different values of a numeric target (`used_vals`). `ImputeColumns` removes both, which prediction doesn't need. For the table below, the formulas of all 11 columns are 1.4 MB, instead of 88 MB for each. Without the models, as they go to the laptop, they are 3.5 KB.
- **`LearnedFormula`** (`protocol/recipes/learned.py`) goes around the formulas of models and random values:
  - It has a key made from the model's contents, by which two columns are equal. Orange's compare the model objects, so a table that the machine has made again would have other columns than the first one. For a learner of the user's, which may be random, the key is a random one, and the table is never dropped.
  - `dumps_light` (`protocol/pickles.py`) pickles it without the model. The machine sends a table's domain and rows that way, because the laptop only compares columns. Computing with such a column on the laptop raises an error that says so. Cloud Download asks for the complete domain (`table_domain(..., complete=True)`), so models trained here on the downloaded table fill in values as on the machine.
- **Random values** come from Orange's distribution of the column, and NumPy's way to choose by it. But the random number of a row depends only on the recipe's seed, the column and the row's ID (`row_numbers`, the SplitMix64 generator at that place). Orange draws from NumPy's sequence for the whole process, which other threads use too, and converts 5,000 rows at a time, so its draws can't be repeated.
- **The time of a fixed value:** Orange's widget reads the time field in the computer's time zone, but tables show times in UTC. Cloud Impute's field shows and takes the time as tables do. The setting is a number of seconds, as in Orange's.

Measured on the local Docker machine (8 cores, 7.7 GB) with `examples/demo-data.csv.gz` and a time column, 1,000,000 rows and 11 columns of which 5 % are missing, from the click to the output: average, a distinct value and fixed values 0.3–0.6 s, random values 1.0 s, removing the rows 0.3 s. Orange's simple tree takes 31 s for one column and 88 s for all 11 (the machine's memory went from 1.8 to 4.2 GB), and linear regression 3.8 s for 9 columns. After cancelling a job with trees, the next step was done in 0.6 s.

### Cloud Categories and Cloud Create Class

Both do on all rows what Orange's Edit Domain and Create Class decide from the data they see, and the placeholder row has none. They show counts from the `values` statistics (`value_counts` in `protocol/recipes/value_counts.py`, used by `server/ops/stats/values.py`): a column's values (a categorical column's own, or the sorted distinct values of a numeric or text column, listed up to 100,000), the rows with each, and the order in which they first appear. Both send a recipe from `protocol/recipes/` (`categories.py`, `create_class.py`) through `preprocessed()`, which the machine fits on all rows, so their output is the cloud table with a `("preprocess", recipe)` step. The fitted columns are the machine's own, so the checks on the steps after it accept them, while Edit Domain's own "as categorical" (a `MappingTransform` made on the laptop) and Create Class stay refused.

**Cloud Categories** (`widgets/owcloudcategories.py`) takes a categorical, numeric (not time) or text column, lists its values with their counts and what each becomes, and sends `ColumnCategories`. It repeats what Edit Domain does on the whole table: "as categorical" gives the sorted distinct values as categories, named as the installed Orange names them (Orange 3.41 uses the column's number format, older versions `str`), with Edit Domain's `MappingTransform`; merging gives Edit Domain's `Lookup`, with the modes of its merge dialog. Like the dialog's `Counter`, the modes by count leave out values that no row has, and among equal counts keep the values that appear first. A column with more than 100,000 values isn't made categorical (an error); one that the settings don't change passes through without a job.

**Cloud Create Class** (`widgets/owcloudcreateclass.py`) has Create Class's settings and rules, and its code follows Orange's widget, which can't be subclassed. Create Class keeps a rule only while the rows it sees aren't all matched by the rules above it (`zip(rules, match_counts)`), so on the placeholder only the first rule. `CreateClass` counts the matches as Create Class does, from the counts of the column's values on all rows (on the machine when fitting, and here for the counts next to the rules), keeps the same rules, and makes the class column with Create Class's own classes, which `protocol.pickles.class_by_name` gives: Orange's on the laptop, and on the machine the stand-ins in `server/expressions.py`, which pickle back as Orange's.

Measured on 1M rows (local Docker machine): the `values` statistics of a categorical, a numeric (220,000 values) and a text column (1M values) took 0.1–0.15 s; merging a categorical column 0.1 s, a numeric column as categorical 0.9 s, Create Class on a categorical column 0.1 s and on a text column with 1M values 1.2 s (2.6 s with regular expressions).

### Cloud Data Sampler and Cloud Randomize

Both have the options of Orange's widgets, and their steps hold the settings and a seed, not the rows (`protocol/recipes/sampling.py`). With "replicable" on, the seed is the fixed one of Orange's widget, and the machine draws the same rows and shuffles the values in the same way: it has the same versions of NumPy and scikit-learn.

**Cloud Data Sampler** (`widgets/owclouddatasampler.py`): Orange's sampling classes are in its widget's module, which needs Qt, so `Sampling` follows them. Each output is a step of its own, `Sample`, with the same `Sampling`; the machine draws the rows for each, and both draws agree because the settings, the seed and the table are the same. "Data Sample" is computed at once, and "Remaining Data" is only recorded (`recorded()`), so the machine makes it when a widget uses it. The widget checks the number of rows first, as Orange's does, and asks the machine for it after a filter. If scikit-learn refuses to stratify, the recipe samples without it, and its message becomes Orange's warning. One difference: when a sample isn't possible (more subsets than rows, for example), the outputs are empty, while Orange's widget leaves the ones it sent before.

**Cloud Randomize** (`widgets/owcloudrandomize.py`): `ShuffledValues` draws the rows as Orange's widget does and shuffles the values with Orange's `Randomize`, but writes them back all at once instead of row by row, and copies only the shuffled columns.

Without "replicable", the seed is drawn on this computer (`RandomSeed`) and stays until the user applies the settings again. So the machine can make a dropped table again, a table that Cloud File sends again gives the same sample, and so does a workflow that is opened again. Orange's widgets draw new rows then, but nothing in them needs that, and results that change by themselves would be harder to follow.

On the local Docker machine, sampling `examples/demo-data.csv.gz` (1,000,000 rows, 10 columns) took 0.25 s with each sampling type (0.55 s for a stratified 10 % sample, 0.3 s of it on the machine), and shuffling 0.55 s. A 10 % sample and then Cloud Test & Score of a random forest and logistic regression on it, 5 folds, took 8 s together. A step's memory check counts the index arrays that choosing rows needs, up to 80 bytes per row of the table when stratified; the estimate was 0 to 25 % above the measured peak where the result is the larger part.

### Cloud Unique, Cloud Aggregate Columns and Cloud Split

All three have the options of Orange's widgets and give the same tables. Their recipes hold the columns' names and the options.

**Cloud Unique** (`widgets/owcloudunique.py`, `protocol/recipes/unique.py`): Orange's widget puts the rows of each group in a Python list, by a key of the values in the chosen columns. `row_groups` numbers the groups column by column with pandas instead, with the same result: a missing number is equal to nothing, so its row is alone in its group, while a missing text is an empty string like any other. "Random instance" needs a draw per group, and `RandomState(seed).randint(0, sizes)` draws the same numbers as Orange's calls of `numpy.random.choice` one after the other, so the test compares these rows too. The seed comes from `RandomSeed`.

**Cloud Aggregate Columns** (`widgets/owcloudaggregatecolumns.py`, `protocol/recipes/aggregate.py`): the NumPy functions of Orange's widget, a part of the rows at a time, so that their working copies stay small. In a table with sparse features, Orange's widget gives a column of missing values (`Table.add_column` writes into a copy), and the recipe the right ones. The new column has no `compute_value`, as in Orange: a model trained on it finds it by its name and type in other data, which needs the same step.

**Cloud Split** (`widgets/owcloudsplit.py`, `protocol/recipes/split.py`): the new columns have the formulas of Orange's Split (`OneHotStrings`, `CountStrings`, `DiscreteEncoding`), so a model makes them itself from other data. Their classes are in Orange's widget module, so the machine uses stand-ins, as for Create Class. These are in the recipe's module, not in `server/`. They look at each row once, not once for each new column, which matters with hundreds of them: 500 new columns of 20,000 rows take Orange's classes 0.7 to 0.9 s and the stand-ins 0.03 to 0.05 s. Before it makes anything, the machine finds the values, and refuses more than `MAX_NEW_COLUMNS` (5,000: each step that Orange's widgets record on a table with 10,000 such columns takes over a second on the laptop) or more than fit in its memory. One thing of Orange's stays as it is: in a categorical column, a value with a space next to the delimiter gets a column, which then has "No" in every row. The widget warns about it.

On the local Docker machine, with `examples/demo-data.csv.gz` (1,000,000 rows, 10 columns), from the click to the output: Cloud Unique 0.25 s with 4 groups and with 58,000, 0.55 s with 1,000,000 groups of two numeric columns, and 1 s with all 10 columns; Cloud Aggregate Columns of 8 columns 0.25 to 0.6 s; Cloud Split of a categorical column 0.25 s, and of a text column with 50 values 1 s.

### Cloud Group By

The widget (`widgets/owcloudgroupby.py`) has the options of Orange's Group by, and its recipe (`protocol/recipes/group_by.py`) the names of the group columns and of each column's aggregations. `AGGREGATIONS` has them all, with the kinds of columns that can have each and the kind of the result, as Orange's module does.

- **All groups at once:** Orange calls a Python function for each group for 9 of the 18 aggregations, which takes about 0.5 ms a group for each numeric column. `Groups` (`protocol/recipes/groups.py`) has the rows sorted by their group. `Groups.compute` puts the groups with the same number of rows into one matrix, and calls the function that Orange uses (pandas' `quantile`, `std` and `var`) once for each number of rows, of which 1,000,000 rows can have at most 1,413. So the results are Orange's to the last digit, without a copy of pandas' code. The most frequent value, first, last and random values and the counts come from the sorted rows, and the mean, median, sum, minimum and maximum from pandas' own code for groups, which gets the rows in the table's order, because the last digits of a mean of many values depend on it.
- **"Random value"** has a fixed seed in Orange, so the step needs none of its own.
- **Differences from Orange,** all on purpose, are listed at the top of the recipe's module: values in a column that shows no decimals aren't cut off, results don't depend on today's date, and the new columns have no formula.
- **Memory:** the machine finds the groups first (`prepare_bytes`), then knows the result's rows. "Concatenate" counts each value as often as it is in the column: a text or category that a million rows share takes nothing in the table, but may give gigabytes of texts. On 1,000,000 rows, the estimate was 1.2 to 2.2 times the measured peak. In the machine's container: 170 MB for the first choice of aggregations (112 used) and 552 MB for all of 14 columns (288 used).
- **Very long texts:** 1,000,000 numbers in 8 groups are a million characters a cell. Cloud Data Table's cells show the first 1,000 characters (`MAX_SHOWN`), because Qt lays out the whole text to fit a column's width: 46 s for 80 such cells before, 2 s now.

On the local Docker machine, with `examples/demo-data.csv.gz` (1,000,000 rows, 10 columns), from the click to the output: by the two categorical columns (8 groups) 0.55 s with the first choice of aggregations and 4.7 s with all 160 (Orange's widget on the laptop: 5.2 s); by a numeric column with 58,000 values 0.55 s and 5.7 s. All aggregations of one numeric column by it take 1 s (Orange: 27 s). By a number with 1,000,000 different values, the first choice for 14 columns takes 3.7 s (Orange: 68 s), and all aggregations 22 s, for a table of 210 columns.

### Cloud Pivot Table

The widget (`widgets/owcloudpivottable.py`) is a viewer with a selection (see "Selections"), with the options of Orange's Pivot Table and its view (`PivotTableView`), so clicks and drags select what they select there. The machine makes the table shown, and its recipes are in `protocol/recipes/pivot.py`:

- **`PivotTable`** gives the pivot table with its totals, whose rows the widget downloads (`fetch()` in `widgets/viewer.py`, and `ViewerResult`). It sorts the table's rows by their pair of values, then by one of the two, for the totals, and has `Groups` (see "Cloud Group By") compute each aggregation for all pairs at once with the functions that Orange calls for each pair, so the numbers are Orange's to the last digit.
- **`WithoutTotals`** is the step after it, for the output "Pivot Table": the machine has the table already. The widget runs it on the downloaded rows too, so it knows the output's columns, and records the step (`recorded()`) without asking the machine.
- **`GroupedData`** aggregates all columns, which takes longer, so the machine does it only when a widget uses "Grouped Data". Its columns depend only on the data's.
- **"Filtered Data"** is one of Orange's own filters for the values of the selected cells. The selection is saved as ranges of cells with the number of rows of the table, and comes back when both fit.
- **Limits:** at most 99 columns, as in Orange, and 100,000 cells (`MAX_CELLS`), which the view needs 1 to 2 s to show. The machine counts the values first, and gives a table without rows and the reason in `messages` if there are too many.
- **Differences from Orange,** on purpose: Orange filters by the wrong categories when some of the columns' ones don't occur in the data, and changes some names in the results of "Majority" (see the recipe's module).
- **Memory:** 80 bytes per row, and 55 more for "Mode"; the measured peak was 57 to 74, and 133. The values are found first (`prepare_bytes`, 40 bytes per row).

On the local Docker machine, with `examples/demo-data.csv.gz` (1,000,000 rows), from the click to the table shown, by the two categorical columns: 0.26 s for the count, 0.6 s with the mean or the median, 1.75 s for all ten aggregations (Orange's widget on the laptop: 0.14 to 2.2 s, with "Grouped Data"). "Grouped Data" with all ten for the ten columns takes 2.5 s. By a number with 300 values, all aggregations take 2 s (Orange: 4.6 s). The rows of the selected cells are in Cloud Feature Statistics after 0.6 s (134,287 rows) to 2.1 s (all).

### Cloud Melt and Cloud Transpose

Both have the options of Orange's widgets, and their recipes are in `protocol/recipes/reshape.py`. The columns of their results are new ones, also where a name is the same, so the recipes have `new_columns = True`: `preprocessed()` doesn't put the colors and labels of the old columns on them.

**Cloud Melt** (`widgets/owcloudmelt.py`):

- **`Melt`** makes the values of 500,000 cells at a time into rows, in Orange's order, and so needs little more memory than the result, 32 bytes per row. It counts the values first, for the check of the memory and its message.
- **The row identifiers:** Orange offers the columns that have a different value in each row. Only the machine can tell which do (`unique` in `POST /v1/tables/{id}/stats`), so the widget asks before each step, and shows the answer as a partial result. The choice is saved with the names that were offered (`unique_names`). It counts again if the column is still offered, or if the same ones are, as in Orange's contexts; else the only one offered is chosen, or none.
- **A text identifier becomes a categorical column** with a value per row, as in Orange, and these travel to the laptop with the columns: 0.06 s for 100,000 names, 0.8 s for a million.

**Cloud Transpose** (`widgets/owcloudtranspose.py`):

- **`Transpose`** calls Orange's own `Table.transpose`, which needs no Qt. It keeps the old columns in `table.attributes["old_domain"]`, on the machine as in Orange, so transposing twice gives the table back with its target and types. The widget puts it on its output too, so that a downloaded table can be turned back. Cloud Upload doesn't send a table's attributes: turn a table back where you turned it.
- **Names that repeat** get numbers from `different_names`, not from Orange's `get_unique_names_duplicates`, which looks through all names for each one that repeats: 54 s for 10,000 rows of which each two have the same name. So the recipe gives Orange a text column with the names, all different already.
- **Limit:** every row becomes a column, which all widgets after it have on the laptop. The measured times to show the result of n rows, on the laptop with the local Docker machine:

  | Rows | Columns arrive | Cloud Data Table | Cloud Feature Statistics | Select Columns |
  |---:|---:|---:|---:|---:|
  | 1,000 | 0.01 s | 0.4 s | 0.5 s | 0.02 s |
  | 5,000 | 0.09 s | 1.8 s | 2.1 s | 0.05 s |
  | 10,000 | 0.09 s | 3.5 s | 4.0 s | 0.2 s |
  | 20,000 | 0.17 s | 7.0 s | 8.2 s | 0.3 s |

  So the widget's limit is 5,000 at first, and 20,000 (`MAX_TRANSPOSED_ROWS`) at most.

On the local Docker machine, from the click to the output: melting 100,000 rows with 20 columns 0.3 s (1,910,287 rows; estimate 107 MB, measured peak 68), and the 8 numeric columns of `examples/demo-data.csv.gz` (1,000,000 rows) 0.6 s (8,000,000 rows; estimate 288 MB, peak 203). 1,000,000 rows with 120 columns still fit in 7.7 GB, and 150 are refused. Transposing takes the machine 0.2 s for 20,000 rows.

### Cloud Create Instance

**Cloud Create Instance** (`widgets/owcloudcreateinstance.py`) has the list of columns and the editors of Orange's Create Instance (`VariableItemModel`, `VariableDelegate`), filled with the machine's numbers for all rows: the `basic` statistics, and the `distribution` of the categorical columns for their most frequent value. (`basic` has Feature Statistics' mode, which is missing when more rows have no value than any of them.) Its two outputs are recorded steps (`protocol/recipes/instance.py`): `CreatedInstance`, the row, and `WithInstance`, the table with the row at its end.

- **The row's ID** comes from `new_row_ids`, for the values and the table's rows, so it is the same in both outputs, and Cloud Select by Data Index finds the row.
- **"Source ID"**, the column that says where a row is from, is marked with a label. Orange marks its own with its widget's class, which needs Qt, so ours has a text, and the recipe knows both.
- **Saved values** are plain numbers and texts, with `None` for a missing value: a NaN in a setting would make Orange save a pickle, for which it warns when it opens the workflow.

On the local Docker machine, 1,000,000 rows with 10 columns: 1.4 s until the list is there, and the table with the row is the same as that of Orange's widget.

### Steps that use several cloud tables

A widget with two or more data inputs records its step on the first table, with a recipe that names the other ones: a subclass of `TablesRecipe` (`protocol/recipes/other_tables.py`), made with `other_table(data, "Additional Data")` for each. It is sent with `preprocessed()` or `recorded()` like any other recipe, and its result takes further steps. The recipe holds each table's `CloudRef`, never a client or a secret, so the other tables may have steps of their own, which may use further tables, and the same table may come in twice. In the recipe's `__call__(data)`, `self.tables` are the other tables. It says how much memory it needs (`result_bytes`), because its result is larger than `data`.

**The add-on resolves the other tables, not the machine.** `RemoteTable.resolve` first gets the ID of each table that a step uses, with that table's own `derive` requests, and then asks for the step itself. So:

- **No deadlocks:** `derive` jobs run one at a time, and none needs the result of another one that still waits.
- **One way to replay:** the other tables' steps go through the same requests, cache and checks as those of any table. A table that another widget already derived is used as it is, and one that was dropped is made again.
- **Time and cost** stay with the widget that needed the result, as for the steps of its first table.
- **The cache stays right:** in the request, a *key* stands for each other table, made from its loaded table and its steps (with the keys of the tables that these use). A change of any input upstream changes the key, and with it the key of the result. The table's ID would not do: it changes when the machine drops a table and makes it again.

The job holds the other tables like its input, so they can't be dropped while it waits or runs. Using a result counts as using the tables that it was made from, so the result goes first when the machine makes room. A table made with random values stays, and so does one that was made from it. A table that isn't on this machine any more is refused with the name of the input that it came from (`TableUnavailableError`), and so is local data.

**Orange's Apply Domain** uses it too (`TemplateColumns` in `protocol/recipes/template.py`), though it is Orange's own widget and knows nothing of it. It calls `data.transform(template.domain)`, and `RemoteTable.from_table` looks whether this very domain object belongs to a cloud table that exists here (`_table_with`). A formula that a step learned (`is_learned` in `protocol/formulas.py`) may not be taken from this computer: here it can be incomplete (`LearnedFormula`), and the machine couldn't tell it from one that Orange learned from the placeholder row. So the step names the template's table, and the machine transforms the data to its own domain of it, as Orange would. If the new columns have plain formulas or none, the step is an ordinary `transform`, which needs no template: columns without a formula are missing then, as in Orange. Formula-less columns of a domain that is no cloud table's stay local data, because Orange's widgets fill them in afterwards ("Selected").

Cloud Concatenate, Cloud Merge Data, Cloud Select by Data Index and Cloud Venn Diagram (below) use it. **Cloud Concatenate** (`widgets/owcloudconcatenate.py`, `protocol/recipes/concatenate.py`) has Orange's Concatenate's options, inputs and texts. The recipe finds the result's columns as Orange's widget does, transforms each table to them and stacks the tables with Orange's `Table.concatenate`. What depends only on the columns runs here too, on the inputs' domains: the warnings (renamed columns, different labels), the error for columns that don't match when their names are ignored, and the labels and colors of the result's columns, which the machine doesn't have when they were set in Orange (`Color`). One table without a source column passes through.

On the local Docker machine, `examples/demo-data.csv.gz` (1,000,000 rows, 10 columns) concatenated with itself took 0.2 s, 0.6 s with a source column (0.3 s of it on the machine), and three times that result, 6,000,000 rows, 0.6 to 1 s. The machine needs memory for the result once if the tables have the same columns in the same places, and about twice if they don't, because each table is transformed first; `result_bytes` counts it. It was 2 to 11 % above the measured peak, and half above it for the columns that all tables have, which Orange doesn't always copy.

### Cloud Merge Data and Cloud Select by Data Index

**Cloud Merge Data** (`widgets/owcloudmergedata.py`, `protocol/recipes/merge.py`) has the options, texts and saved settings of Orange's Merge Data, and uses its list of conditions (`ConditionBox`) and its context handler as they are.

- **Matching:** `row_groups` (Cloud Unique's) numbers the values of both tables together, so rows with the same number match, and rows with a missing value have a number of their own. Orange looks the rows up in Python dicts. Categories and texts are compared by their names.
- **A merge never multiplies rows.** As in Orange, it is refused when several rows match one, except several rows of the data with one row of the extra data when columns are appended. These errors, and the warnings for values that repeat but match nothing, have Orange's texts (`PROBLEMS`). So has the warning for renamed columns, which comes back in the table's `messages`, because the result's columns depend on the values: a column that both tables have is left out if its values are the same in all matching rows.
- **Memory:** the machine matches the rows first (`prepare_bytes`: 110 bytes per row of both tables, of which it used 70 to 95), and then knows the result's rows and columns, before it makes any of it. `result_bytes` was 0 to 25 % above the measured peak. Merging 1,000,000 rows with a table of 900 columns is refused after 0.25 s with "The merged table has 1,000,000 rows and 902 columns. …", while the same tables with only 1,000 matching rows are merged.
- **The first choice of columns:** for new tables without saved conditions, Orange chooses the two text columns that have the most values in common. The machine counts them (`shared_values` in `POST /v1/tables/{id}/stats`), and the widget shows the choice (a partial result) before it merges, so an error that follows is about the columns shown.
- **Two differences, on purpose:** with several conditions, Orange's widget puts the values of a row into one NumPy array. A categorical column next to a numeric one turns the numbers into text, and if the other table has a text column there, its numbers stay numbers: no row matches. The text also makes -0 and 0 different. The recipe compares each condition by itself.

**Cloud Select by Data Index** (`widgets/owcloudselectbydataindex.py`, `protocol/recipes/data_index.py`) compares `Table.ids` on the machine. Each output is a step of its own. "Matching Data" is computed at once, because only the rows tell whether to show "Input tables do not share any instances", and the other two when a widget uses them.

#### Row IDs

Orange numbers the rows of every new table (`Table.ids`), and tables made from it keep the numbers. On the machine, all tables live in one process, whose counter never gives a number twice, so:

- **The same IDs:** all tables made from one loaded table by steps (transforms, filters, recipes, selections in the viewers) and by jobs (k-Means, t-SNE, MDS, Hierarchical Clustering, Predictions). A step that repeats rows (a sample with replacement, a table concatenated with itself) repeats their IDs. A table that was dropped and is made again has the same ones, because its steps start from the loaded table. Cloud Concatenate's result has the IDs of all its inputs. Cloud Merge Data's has those of the data, and with "Concatenate tables" also those of the rows below, from the extra data.
- **Other IDs:** every table that is loaded or uploaded, also a second time from the same file. Only Cloud Upload sends the same table once: a second upload of it finds the cloud table that is there, with its IDs.
- **New rows:** a recipe that makes rows (Cloud Group By's and Cloud Pivot Table's, one for each group, Cloud Melt's and Cloud Transpose's, Cloud Create Instance's, Cloud Venn Diagram's by a column) gives them the IDs of `new_row_ids(recipe, data, n_rows)` (`protocol/recipes/new_rows.py`). The machine may make its table again, so they can't be the next free numbers. They follow a number of 63 bits made from the recipe's settings, the IDs of its table and of the other tables that it uses, and the values of up to 50,000 rows of each, evenly spread (Cloud Randomize's table has the IDs of the one it shuffled): the same each time, never those of a loaded row, and other ones for another recipe or table. What a recipe notes while it runs isn't a setting (`messages`, `size_reason`, and attributes that begin with `_`).
- **IDs don't travel** between Orange and the machine: a downloaded table, or an upload of a part of a local table, has new ones. (Orange gives an unpickled table new ones too.)

A new step or job must keep the IDs of the rows it doesn't make: `Table.transform`, slices and Orange's filters do, `Table.from_numpy` needs `ids=`. `test_steps_keep_the_row_ids` and `test_ids_of_new_rows` check it.

On the local Docker machine, `examples/demo-data.csv.gz` (1,000,000 rows) with a key and two text columns more, merged with a table of 1,000 rows by a numeric or a text column: 0.6 s from the click to the output, 0.3 to 0.4 s of it on the machine (Orange's widget takes 0.2 s on the laptop when it has the table). Matching needed 73 MB (estimated: 110) and the result, 1,000,000 rows and 17 columns, 134 MB (184). With itself, by a text column with 1,000,000 values: 1.7 s (Orange 1.1 to 1.7 s). With a part of it (421,015 rows), by row IDs: 0.6 to 0.8 s (Orange 2.7 to 3.3 s). Cloud Select by Data Index with that part: 0.3 s.


### Cloud Venn Diagram

**Cloud Venn Diagram** (`widgets/owcloudvenndiagram.py`, `protocol/recipes/venn.py`, `server/ops/overlaps.py`) compares up to five cloud tables, and draws them with the classes of Orange's Venn Diagram.

- **Counting:** the `overlaps` job numbers the *items* of all tables together (`match_rows`): row IDs, equal rows, or the texts of a column. A region is a number whose bits say which tables have the item. Only the number of items in each region and of rows in each table comes back. The widget keeps the counts for each way of matching, so a click doesn't count again.
- **The outputs** are the recipes `VennRows` and `VennColumns` on the first table. They name the other tables, the way of matching and the regions, never rows, and match the rows with the same function as the job, so an output has as many rows as the diagram says. They are computed at once (`preprocessed()`), because their columns depend on the values: a column that several tables have comes once if its values are the same wherever they share an item. Selected Data goes out before Data is made.
- **Columns** are compared by name here, without the machine. But Orange compares them only for tables with the same rows, so the job by identity runs first.
- **IDs:** by identity and with "Output duplicates", the rows keep theirs. By a column they are new rows (`new_row_ids`), and by equality their IDs are made from their values, so equal rows have the same one in both outputs. Two widgets with the same settings on the same tables make the same rows, with the same IDs.
- **Which rows are the same can't always be known:** tables that were loaded or uploaded separately never share a row ID, though in Orange two tables may come from one. If two such tables have nothing in common by identity, the widget says why and what to do (`_loaded_apart`).
- **Memory:** 85 to 110 bytes per row of all tables for matching (measured: up to 75 by identity, 107 by equality, 92 by a text column with a million values). Then the result's size is known before it is made; the estimate was 1 to 20 % above the measured peak for half a million rows and more.
- **A saved selection** comes back when as many tables have arrived as it was made among. Afterwards it stays while the tables do.

**Different from Orange, on purpose:**

- The tooltips have no texts of the matched column, because only counts leave the machine.
- By identity, Orange's widget puts the values of other rows into columns that differ between the tables, if a table's rows aren't in the order of their IDs (it applies a permutation the wrong way round). Ours has each row's own.
- Orange merges categorical columns with the same name and other lists of values by the values' numbers. We keep two columns, or unite the lists where rows are equal.
- When it compares columns, Orange puts the rows next to each other as they come, also if the tables have them in another order. We go by their IDs.
- By equality, Orange compares a hash of each row. Texts and numbers in metas count in it with their place in memory, so equal rows can differ, and a row whose features have the same values as its targets or metas gets the same hash as others like it, so different rows can be equal. The order of its rows is another one in each session. We compare values, and take the rows in the order in which they come. (Of 500 random sets of small tables, 25 had other counts, and in all 25 ours were those of Python's sets of the rows' values.)
- The warning about renamed columns lists just these. Orange's also lists others, or leaves some out.
- Sparse features work, as numbers. Orange's widget stops with an error.

On the local Docker machine (8 CPUs), three overlapping parts of the 1,000,000 rows of `examples/demo-data.csv.gz` (a sample, a range of rows and the result of Select Rows, 1,699,953 rows together) are compared, with both outputs, in 2.6 s by identity and 4.4 s by equality, and a click takes 2.4 s. Two tables of 1,000,000 and 650,000 rows with nearly as many different texts take 5.1 s, and the columns of two tables of 1,000,000 rows 1.4 s. The time of Orange's widget grows with the square of the rows: three parts of 40,000 rows took it 42 s, and a click 24 s.

### Cloud File and Cloud Data Table

**Cloud File** (`widgets/owcloudfile.py`) loads a CSV or Parquet file (optionally `.gz`) into the machine's memory and outputs a `RemoteTable`. The file is on this computer (uploaded straight to a local machine, or to the provider's storage: the project's storage bucket on Google Cloud, an S3 bucket on AWS, a storage account on Azure; see "Storage bucket and uploads", "S3 storage and uploads" and "Azure Blob storage and uploads"), at an `https://` URL or in the provider's storage, `gs://` on Google Cloud, `s3://` on AWS or `az://<account>/<container>/<path>` on Azure (the machine downloads it; on AWS and Azure through a signed link that it copies to its disk first). The URL check accepts `https://`, `http://` and the schemes of the machine's provider (`storage_schemes`; the URL field's examples come from `storage_examples()`). Before loading, it estimates the memory the file needs from the file's size and its first rows (`data/estimate.py`): rows × columns × 8 bytes, more for text columns with many values, `.gz` assumed 4× compressed, plus 3–5× working memory. If that's more than the machine has, it warns, suggests the smallest size that fits (`client/providers/sizes.py`) among the sizes of the machine's provider, or of the one chosen in the Cloud settings when the machine has none (a local machine), and a boot disk, and loads only after "Load anyway". Estimates for `https://` and `gs://` files are made when Load is clicked. An `https://` download may take as long as it needs; only a connection that sends nothing for 5 minutes fails (`remote_options` in `server/sources.py`: aiohttp, which fsspec uses, otherwise stops every request after 5 minutes). An `https://` CSV file is read as it arrives; an `https://` Parquet file, which is read with many requests, is first copied to the machine's disk with one request (`copy_to_disk`), as is any file the request asks to copy first.

**Several files as one table:** a URL with a numbered pattern, e.g. `…/yellow_tripdata_2025-{01..12}.parquet`, or a list in braces, `…/{north,south}.csv`, names several files with the same columns (`widgets/file_sources.py`: `expand_pattern`, at most `protocol.tables.MAX_FILES`). Cloud File expands it, estimates each file and adds the estimates up (`combine_estimates`), turns each file into a location the machine reads (`machine_location`, so each gets its own signed link on AWS and Azure), and sends the list as `uris` in `POST /v1/tables`, with the pattern's file name as the table's name. A pattern rather than a list of URLs, because it fits in the one URL field and in the workflow's one URL setting, it stays short for many files, and the files of a series (months, parts) are numbered anyway. On the machine, the loader (`server/loader.py`) reads the files one after the other into the same columns, with a reader per format (`server/csv_file.py`, `server/parquet_file.py`): the first file decides the columns; later files' columns are matched by name (or by the same name in other letter case), their types may differ in width or unit, columns missing from a file are missing values in its rows, extra columns are skipped, and either gives one warning per column. `docs/api-v1.md` has the rules and the errors.

Files with Orange's three header rows (names, types, flags: `.tab` files, and CSV files saved by Orange) are read on the machine as Orange's File widget reads them (`server/orange_header.py`, used by the CSV reader in `server/csv_file.py`), and the estimate doesn't count those rows. A CSV file whose first line holds only numbers has no header row, as in Orange: its columns are named `Feature 1`, `Feature 2`, … (HIGGS is such a file). Column roles and types are edited in Orange's own domain editor (renaming is off). Apply loads the file again with the new roles and types as `ColumnSpec` overrides; an uploaded file stays on the machine (or in the bucket), so it isn't uploaded again, and the previous table is deleted first. The workflow saves the source, the column roles and the table's ID; when the workflow opens while the same machine still runs, the table is reused instead of loaded again.

**Cloud Data Table** (`widgets/owclouddatatable.py`) shows a page of rows at a time (`GET /v1/tables/{id}/rows`), with the exact row and column counts. Clicking a column header sorts all rows on the machine. `widgets/rows_view.py` has the page's model and view. The rows selected on all pages go on as cloud tables (see "Selections").

To try them without Orange's canvas (start the machine with "Cloud settings…" first):

```sh
.venv/bin/python -m orangecontrib.cloud.widgets.owcloudfile
```

**Cloud Data Info** (`widgets/owclouddatainfo.py`) shows what the columns, `TableInfo` and the `missing` statistics say of a table, in the words of Orange's Data Info. `TableInfo.origin` and `history` tell the source of the loaded table and all steps since then; the machine notes them when it registers a new table (`JobManager._add_history`), so they stay when the tables in between are dropped. `WIDGET_NAMES` turns the steps' names into the widgets'; a test checks that it has every recipe. Orange's own `Table.get_nan_count_metas` counts the missing texts of several text columns once for each of them, so `server/ops/stats/missing.py` counts the metas itself.

### Cloud Upload and Cloud Download

Both move a whole table between Orange and the machine exactly as it is. Its values go as a file (`protocol/table_file.py`), which `write_table` and `read_table` write and read on both sides with only NumPy and SciPy, because Orange's own Python has no library for Parquet: an `.npz` of the table's arrays, with text as UTF-8 and its lengths, compressed quickly (zlib's level 1, column after column). Orange's own formats don't fit: `.tab` rewrites some values (decimals, infinity) and leaves out sparse data, and a pickle must not lie in the user's cloud storage, since unpickling it runs code. The table's columns, its `Domain`, go through the API as pickles.

**Cloud Upload** (`widgets/owcloudupload.py`, `data/local_table.py`) sends the file the way Cloud File sends a local file. Both widgets have the base class `OWCloudUploadingWidget` (`widgets/uploads.py`): straight to a local machine, else through the provider's `stage_file`, with the question before the storage is created and "Uploaded files…". `POST /v1/tables/file` then starts the job (`server/ops/table_files.py`).

- **Columns** (`protocol/local_columns.py`): Orange matches two columns by name, type and formula (`compute_value`), so the formulas go along, and the cloud table has the local table's own columns. Any add-on can make a formula, so each one is tried first: one that can't be pickled, doesn't equal itself afterwards or takes more than 20 MB stays here, and the machine drops those that it can't read. The widget compares the machine's columns with the local ones and names the ones that match no longer.
- **The table's own `attributes`** go along too, each one pickled for itself, so that one that can't be sent or read doesn't keep the others back. Orange's Transpose keeps the old columns there, with which Cloud Transpose turns the uploaded table back.
- **The same table is sent once:** `LocalTable.key` is a hash of the columns, `attributes` and values (not of the table's name), the same in each run of Orange (`stable_digest`, because plain pickles contain sets, whose order changes), and the machine keeps it in `TableInfo.content_key`. The widget looks for it in `GET /v1/tables` before anything else. The file is named after the values and always has the same bytes, path and time, by which the providers name uploads, so a file that is in the storage already isn't sent again to a new machine.
- **When a workflow opens,** a table that is still on the machine is used, one of up to 100 MB (`AUTOMATIC_BYTES`) is uploaded, and a larger one only if this widget uploaded the same table before (the setting `uploaded_key`), as Cloud File loads its saved file. Everything else waits for the button.
- **What has none of the data is refused:** tables that Orange's widgets made from a cloud table's placeholder row (`is_placeholder` in `data/remote_table.py`).

**Cloud Download** (`widgets/owclouddownload.py`) resolves its input and asks for the table's size first (`TableInfo.memory_bytes`, which estimates text and counts sparse matrices as they are). Up to 100 MB are downloaded at once, more with the button, and more than an eighth of this computer's memory after a question (`gui/downloads.py`, which Cloud Learner and Cloud Test & Score use too). `POST /v1/tables/{id}/file` writes the file on the machine, `CloudClient.download_file` fetches it into a temporary file and continues where it broke off, and the result is an Orange `Table` with the input's columns. It is downloaded again only when `RemoteTable.key`, the columns or the user's click ask for it.

Measured with the local machine (8 CPUs): a table of 1M rows and 10 numeric columns (76 MB, a file of 29 MB) took 1.6 s each way, and with two text columns and a time column more (176 MB, a file of 34 MB) 3.2 s up and 2.6 s down, all values equal afterwards.

### Cloud Save Data

**Cloud Save Data** (`widgets/owcloudsavedata.py`) has the machine write a file, and brings it to storage in the user's cloud account or to this computer. All but the formats is in `OWCloudSavingWidget` (`widgets/saving.py`), which it shares with Cloud Save Distance Matrix, with the work off the GUI thread in `widgets/save_targets.py`. That has the base class of Cloud File and Cloud Upload, for the question before the storage is created and "Uploaded files…".

**Writing** (`POST /v1/tables/{id}/export`, `server/table_writer.py`): some rows at a time become Arrow columns and are written, 16 MB of numbers for text files and 64 MB for Parquet (a row group), so there is never a second copy of the table in memory. Between two parts, the job reports progress, stops if it was cancelled, and checks the disk's free space.

- **The same table again:** `tests/test_exports.py` checks that the loader gives the same columns and rows for each format. `header_rows` (`server/orange_header.py`) makes Orange's header rows and leaves out what a reader would trip over; `columns_metadata` puts the same into a Parquet file's metadata. Numbers have all their digits, where Orange's writer rounds.
- **What is lost** is found while writing and returned as `warnings`: texts that readers take for a missing value, spaces around texts, infinity, years that Orange can't read, weights in Parquet files.

**Sending to storage without giving the machine access:** the machine has no right to write to any storage, and doesn't get one. `ClusterProvider.saving(handle)` gives the provider's `StoragePlaces` (`client/providers/saving.py`), which finds the file at a place and starts a `FileSave`. That makes links with the user's sign-in, each for a part of this one file; the machine sends the parts there with plain `PUT` requests (`POST /v1/downloads/{id}/send`, `server/links.py`, which knows no cloud); and the add-on, again with the user's sign-in, finishes the file.

| | The machine gets | The add-on finishes with |
|---|---|---|
| S3 (`aws_saving.py`) | links for the parts of a multipart upload (15 minutes, or as long as temporary credentials live) | `CompleteMultipartUpload` with `If-Match` or `If-None-Match` |
| Blob Storage (`azure_saving.py`) | links for blocks: a user delegation SAS for this blob, write only, 15 minutes | `Put Block List` with the same conditions |
| Cloud Storage (`gcp_saving.py`) | the address of a resumable upload with `ifGenerationMatch` | the last bytes (at most 256 KiB) |

- **Why the add-on finishes it:** until then nobody sees any of the file, so a save that failed, was cancelled or whose links expired leaves the place as it was. And a link to S3 or Azure that got into wrong hands can't make a file. Google's address could, for this one place and size, until the save ends (a week at most, if the add-on couldn't cancel it).
- **What arrived of an unfinished file** costs storage and shows nowhere, so the add-on drops it (`FileSave.abort`). S3 and Google have a request for that. On Azure, deleting a blob that has only uncommitted blocks drops them, and an ETag that no file has keeps this from deleting a file. A block that the machine had sent when it was told to stop can arrive after that, so the add-on looks again a second later, until nothing came. Blocks next to a file that the save was to replace stay until the file is next written, or a week: Azure can't drop them without changing the file.
- **Large files:** parts of 64 MiB, more when the storage's most parts wouldn't do. The machine gets links for 16 parts at a time. When one is refused, because it expired, the add-on makes new ones for what is missing (`send_file`).
- **Never over another file:** the storage itself checks the condition when the file is finished, so a file that somebody else put there during the save stays (`PlaceChangedError`). The widget replaces a file without a question only if it has the version that the widget saved. Its saves run one after the other (`Saves.turn`): one that is cancelled in the moment when its file appears still notes the file as its own, and the Cancel button does nothing from then on (`Finishing`). After a connection that broke while S3 finished a file, the save knows its own file by a mark in the metadata.
- **Links are secrets:** the protocol's models leave them out of `repr`, the errors name only the storage's code, `keep_out_of_log` drops the messages of other libraries that show one, and `tests/test_saving.py` looks for them in all logs, jobs and messages.
- **S3 refuses headers that weren't signed,** so a part goes there without `Content-MD5` (the connection is TLS); Azure takes and checks it.

**This computer:** the file is downloaded into a folder next to its place and moved there when it is complete. Files over 100 MB ask first (`gui/downloads.py`).

The fakes of the three clouds' storage in the tests take the links over HTTP (`tests/test_saving.py`, and `tests/test_cloud_save_data.py` for the widget). With a real machine, `tests/test_real_saving.py` runs Cloud Upload, Cloud Download and Cloud Save Data on each cloud, with every format, and checks that nothing is left; the checklists ([gcp-checklist.md](gcp-checklist.md), [aws-checklist.md](aws-checklist.md), [azure-checklist.md](azure-checklist.md)) have its commands.

Measured with 1,000,000 rows and 10 columns: the local Docker machine (8 CPUs) wrote `.tab` or CSV (69 MB) in 1.5 s, the same compressed (24 MB) in 5 s and Parquet (21 MB) in 0.8 s to this computer, with at most about 100 MB of memory more than before, and loaded them again in 0.7 to 1.5 s. On Google Cloud, Small (`e2-standard-4`), a save to the bucket took 7 s (text), 17 s (compressed) and 4 to 5 s (Parquet), and loading it again 3 to 8 s. A table of 1,300,000 rows (195 MB, 286 MB as CSV) took 12 s. On AWS (`m7i.xlarge`) and Azure (`Standard_D4s_v6`), a save to the storage took about 5 s (text), 11 s (compressed) and 3 to 4 s (Parquet), loading it again 2 to 5 s, and a CSV file of 231 MB 7 to 9 s.

### Cloud Learner

**Cloud Learner** (`widgets/owcloudlearner.py`) trains any Orange learner (from Orange's learner widgets, with attached preprocessors) on a cloud table. It sends the pickled learner and the table's ID as a `fit` job (`server/ops/learn.py`); the model stays on the machine and goes out as a `CloudModel` (`data/cloud_model.py`: the model's object ID, name, the training data's domain, learner, rows, machine and download size), which only Cloud widgets accept. Training again deletes the replaced model on the machine, as does deleting the widget.

The machine trains in a process forked from the worker, with the worker's table (`server/forked.py`; see Cloud Test & Score below). So **Stop** ends any learner at once, also inside of scikit-learn, which takes no notice of a cancelled job, and a learner that runs out of memory doesn't take the machine's tables with it. The model comes back as a pickle: the training rows of an Orange tree and the table's columns stay references to the table, and the worker maps large arrays into its memory instead of reading them (`_ArraysFile`), so a large model is never there twice. Compared with training in the worker itself, that costs up to a second for a random forest of 210 MB from 1,000,000 rows, and nothing that can be seen for the others.

Learners that use one core by default (Orange's random forests) use all the machine's cores, also inside of another learner (`server/ops/learners.py`): the base learner of Calibrated Learner, the learner that AdaBoost boosts, and Stacking's. The model is the same. **Stacking** cross-validates its learners before it trains them, one fold after the other. The machine does that first, with the folds side by side as in Cloud Test & Score, and then lets Orange's own code run with learners that already know these predictions (`server/ops/stacking.py`). Logistic Regression, Random Forest and Naive Bayes on 100,000 rows with 12 columns took 6 s instead of 14. Logistic Regression on a large table with categories trains on a sparse matrix, on one core (see Cloud Test & Score). Where one of the learners fails on a fold, Orange goes on with arbitrary numbers; the machine stops and says which one failed.

**CN2 Rule Induction**'s classes are stand-ins on the machine (`server/rules.py`), which find the same rules with Orange's own code and pickle as Orange's classes. The user's Orange writes the learner's settings in its language ("urejena" for "ordered"); the stand-ins understand all languages that Orange has. In Orange, each rule keeps a mark for every row, also of the shorter rules that it comes from: 33 MB for 10,000 rows, and about 3 GB for 100,000. The stand-in drops them, which leaves 1 MB for 10,000 rows.

CN2 is slow: it finds one rule after the other, by comparing all rows that are left, on one core, and the number of rules grows with the rows. With its default settings and 12 columns, 1,000 rows took 2 to 3 s, 10,000 rows 1 to 2 minutes, and 100,000 rows take one to two hours by the estimate below (it wasn't run to the end). So the job first tries the learner on a few hundred to a few thousand rows (`server/ops/rule_time.py`, 1 to 6 s, less if it is surely short), and with the param `most_seconds` it answers with the time if that is longer. On tables of five kinds with up to 40,000 rows, and with several settings, the estimate was between half and twice the real time. The widget (`OWCloudTrainingWidget` in `widgets/training.py`, also the base of Cloud Test & Score) shows it when it is over a minute, and over two hours it doesn't start by itself: the user presses **Start**. While it trains, the status says how many rules there are and how many rows they cover.

"Download model" downloads the real Orange model (`GET /v1/objects/{id}`) to the second output, "Model (local)", for Orange's own widgets such as Tree Viewer. The widget shows the model's size first and asks before downloading more than 100 MB: some models contain the training data (k-nearest neighbours, and Orange's trees, which keep the training rows for Tree Viewer's selections). On 1M rows with 4 columns, a random forest of 10 trees is about 425 MB, a tree about 69 MB and k-nearest neighbours about 60 MB.

**What Orange's viewers need.** Some of Orange's viewers read the training data from the model (`Model.instances`, where Orange's learner widgets put it, or `Model.original_data`, which Orange drops when it pickles a model). A model from the machine has a small table in `instances` instead, and only if a viewer reads it (`server/ops/viewer_data.py`). `CloudModel.download` then prepares the model with it (`data/viewer_data.py`):

- **CN2 Rule Viewer** and **Pythagorean Forest** need the columns, so the table has no rows. Pythagorean Tree and Tree Viewer, which can show one tree of the forest, mark selected nodes in the training data at the places of the leaves' numbers, so the add-on gives it a row for each leaf of the largest tree, in which every value is missing. For a numeric target, these viewers compute the mean and the standard deviation of the rows in each node, which only the rows themselves would give: they stop with Orange's error.
- **Nomogram** of a logistic regression needs the smallest and the largest value of each numeric column for its axes, the mean for its marker, the most frequent value of each categorical column, and which classes occur. The machine finds them in all rows (0.1 s for 1M rows with 13 columns) and sends a table with the same ones: a row with the smallest values, one with the largest, and the others with the value that makes the mean right. A skewed column needs more rows for that, up to 1,000; the mean of a more skewed one is off by less than a thousandth of its axis. The model gets about 1 KB larger, and at most 8 MB, with a thousand very skewed columns. Orange can't draw a model whose recipe makes new columns such as principal components, from the machine or not.

### Cloud Test & Score

**Cloud Test & Score** (`widgets/owcloudtestandscore.py`) cross-validates learners (2 to 20 folds, stratified or not) or tests them on a second cloud table (Test Data). It sends the pickled learners and the tables' IDs as an `evaluate` job (`server/ops/evaluate.py`). The folds are the same as in Orange's Test & Score (`CrossValidation(k, stratified, random_state=42)`; not stratified, with a warning, if a class has fewer rows than there are folds), so the scores are the same as Orange's on the same rows, but for Logistic Regression on large tables with categories (see below).

Rows without a target value are left out before the folds are made, from both tables, as in Orange, and the widget says how many. The machine doesn't copy the table without them: `server/ops/folds.py` makes the folds from the target's known values alone, as row numbers of the whole table. So the row indices in the results are those of the cloud table, where Orange's are those of its copy without these rows. A table without any target value is refused, and so is one to train on that has only one, as in Orange.

On the machine, every learner × fold is a part, its own Dask task in the worker that holds the table (`server/ops/parts.py`), so the parts share the table without copying it. On Linux (the machine) the parts run in processes forked from the worker, which share the table copy-on-write (`server/forked.py`). In threads, learners that hold Python's lock while they train, such as Orange's own tree, would run one after the other, and a cancelled job would go on until its parts are done: an SVM on 100,000 rows trained on for more than a minute. On other systems the parts run in threads, for the tests.

Parts run side by side as far as the worker's threads and memory allow. A process's own memory is measured while it runs, so the parts start together, counted at twice the table's size until one of them uses more, and then at that plus 10%. Jobs that run at the same time share the memory: each says how much it counts for its processes (`ForkedParts.counted`), and the others leave that to it (`others_memory` in `server/forked.py`). Without that, two jobs that start together would both plan with all of it, because a process that has just started doesn't use it yet. If the processes together use more than the memory left, the one started last is stopped and runs again later (results don't change). Then no more run at a time than were left, for 20 s, and twice as long after each further stop (`PAUSE_SECONDS`): by then it's known better what the parts need, and as many start as fit. After the system's OOM killer stopped a part, no more run at a time to the job's end, and a part that runs out of memory on its own fails the job with `out_of_memory`. Each part's learner gets the remaining cores (`n_jobs` of scikit-learn learners whose default is one core or all of them, also of those inside of another learner; BLAS and OpenMP are limited the same way, and Scoring Sheet always gets one BLAS thread, because more only make it slower), so the parts don't compete for the CPUs. How many cores that is, is decided when the part starts: once a part used so much memory that they run one at a time, each of the next gets all cores. Cancelling the job stops them at once. A process keeps the memory that it frees for its next arrays (`_reuse_memory` in `server/forked.py`). With the setting of Dask's workers (`MALLOC_TRIM_THRESHOLD_`), each step of a training would get new memory for each array above 128 KB: in three processes side by side, a step of Logistic Regression then took 35 ns a row instead of 24. The widget shows how many parts ran at a time; the job's values `parallel`, `threads_per_part`, `part_memory_bytes`, `processes` and `parts_run_again` say how, and the param `max_parallel` limits the parts at a time (for comparisons).

**Derived tables** that nothing uses take memory that more parts could use, but to make them again can take many minutes (the taxi demo's Feature Constructor took 7 on one core). So they go only if another part really runs because of it: once a part of each learner that runs is done, so that its memory is known, and only if the tables that may go free enough for one more (`_after_making_room` in `server/ops/parts.py`, `drop_idle` in `server/room.py`). They also go while a part that runs alone uses more than there is. The forked processes have the worker's tables too, and a table's memory is free only when all have let go of it, so the zygote forgets the idle derived tables as soon as it starts (`idle_tables`). It keeps those with text columns: to let go of texts it would have to write to each of them, which copies them first. The worker knows what the processes of all jobs have (`held_tables`) and doesn't drop those for a part. On the taxi demo's year on a Medium machine, it depends on the run: after Test & Score each viewer's table was there in 2 s in one, and in another the machine had dropped one, which took 45 s to make again.

**Logistic Regression on large tables** (`server/ops/logistic.py`). scikit-learn's solver, `lbfgs`, needs few steps if the columns are about equally large and not related, and hundreds or thousands otherwise. Orange's data is seldom like that: amounts in different units stand next to each other, and the columns of a category add up to one. Orange's widget allows 10,000 steps. The machine minimizes the same function with the same method (SciPy's L-BFGS), but in other variables: differences from the columns' means, in directions in which the function curves about equally. It takes these from all rows (how much each column varies) and from a sample of 50,000 (how they are related; with more than 2,000 columns, `MOST_RELATED`, only how much they vary). Each target value has units of its own: the penalty is the same for all, so it counts for more beside the data if a value is rare. The rows are added up in blocks side by side, on the cores that the learner has. scikit-learn's own training uses one core for half of the work.

This works for any number of target values, columns of any kind, weights, and with or without a penalty. Only the L1 penalty and Python learners with another solver are trained as in Orange, and so are tables with fewer than a million values (`LARGE_FROM`, rows × columns), with the same result to the last digit. It is tested against Orange's training when that goes on for up to 50,000 steps. On Medium (`n2-standard-16`), 3 million rows, with Orange's stopped after 100 steps:

| Columns | Target values | On the machine | Orange's own training |
|---|---:|---:|---:|
| 30 numbers | 2 | 4.5 s, 9 steps | 12 s, 43 steps |
| 30 numbers | 5 | 7.9 s, 18 steps | 55 s, 81 steps |
| 6 numbers of different sizes | 3 | 2.0 s, 6 steps, AUC 0.701 | 44 s, unfinished, AUC 0.685 |
| 3 categories and 6 numbers | 2 | 9.0 s, 17 steps, AUC 0.821 | 28 s, unfinished, AUC 0.819 |
| 3 categories and 6 numbers | 5 | 11.1 s, 21 steps, AUC 0.811 | 72 s, unfinished, AUC 0.753 |

(The rows with categories are prepared faster since, see below.) Of the taxi demo's year, three folds of 20 million trips side by side took 45 to 50 s each: 7 s to write the rows and about 31 steps of 1 s. scikit-learn's solver took 440 s and 397 steps for one of them, on the same rows without zeros. How rare a target value is hardly matters: with 7 rows of 30,000 that have it, a training took 38 steps, and 1,458 when all values had the same units.

There is one minimum, and Orange's training stops before it, so the results differ from Orange's. On 300,000 trips and with the widget's 10,000 steps, the probabilities differed by 0.0004 on average (at most 0.04), and the AUC by 0.0001. In tests on 18 kinds of tables (30,000 rows), the machine took 4 to 36 steps, and its loss was always the lower one. The difference is large where Orange's stops much too early. With a column of times (seconds since 1970) it ended after 4 steps with an AUC of 0.33, and the machine's training found a model with 0.73.

**Rows without zeros** (`server/ops/sparse_rows.py`). Orange gives scikit-learn a column of zeros and ones for each value of a category: four fifths of the taxi demo's matrix are zeros. If at least half are, the machine writes the other values straight into a sparse matrix, from the table's own columns. On 300,000 rows with a category of 1,000 values that took 0.1 s, against 5.8 s for making Orange's columns first and dropping the zeros. A training then needs about 40 % of the memory of Orange's on the taxi demo, so more folds fit side by side.

**Scores.** Each score of a learner, for the average and each class, takes one core: 3 s for the 24 scores on 1M rows. From 5 million values on (rows × scores), forked processes compute them side by side (`score_results` in `server/ops/evaluate.py`, for Cloud Predictions too), as many as there is memory for, at five times a learner's predictions each.

The taxi demo's year on Medium (`n2-standard-16`), whose learners are Logistic Regression and Random Forest with 3 folds: Test & Score took 404 s, against 1,562 s before these changes, and the three trainings of Logistic Regression 154 s in sum, against 1,079 s. A part of Logistic Regression counts with 11 GB and one of the forest with 27 GB. Up to five parts ran at a time, and parts were stopped for memory three times and ran again.

The taxi demo's two learners with 3 folds (Linux container, 8 cores of an M1; at most 100 iterations): 25.5 s before these changes and 8.0 s after them on 900,000 trips, and 84 s and 19 s on 1.5 million with so little memory (2.8 GB) that not all folds fit side by side.

Measured on Google Cloud, Medium (`n2-standard-16`), 1M rows with 30 numeric columns: 5-fold cross-validation of Orange's tree (unlimited depth) took 120 s with the 5 parts in forked processes, against 560 s one part at a time (`max_parallel` 1), with the same predictions. On 20M rows, Random Forest ran 2 parts at a time (each counted at 23 GB) and took 1,341 s, at a peak of 44 of 63 GiB.

Why it's safe to fork the worker, a process with many threads: the worker forks only once per job, before the job's parts start, a single-threaded "zygote" that forks one child per part. A new thread forks it, which lives as long as the zygote: a copy of a thread that computed with OpenMP before would wait in a child for that thread's pool of threads, which isn't there. So the children can compute with several threads. That thread holds the lock of NumPy's global random numbers while it forks. Each child starts with random numbers of its own, for which it needs the lock, and if another thread of the worker held it at that moment, the child would wait forever. The children write their result to a file, and end without running any of the worker's clean-up. They die with the worker, are the first the system's out-of-memory killer stops (so the worker keeps its tables), and are killed together when the job ends.

The scores table (Orange's own, with its column menu) is computed on the machine on all rows with `Orange.evaluation.scoring`: CA, AUC, F1, Precision, Recall and the others Orange offers for classification, MSE, RMSE, MAE, R² and the others for regression. Scores for each target class are computed in the same job, so changing the target class doesn't run it again. A score that can't be computed stays empty, with Orange's warning when its column shows. A learner that fails is marked "(error)" and left out of the output, as in Orange.

**SciPy and NumPy with OpenBLAS 0.3.28 can crash the worker**, and with it go all tables. These are SciPy 1.15.0 to 1.16.1 and NumPy 2.2.0 to 2.2.5, so `pyproject.toml` excludes them. OpenBLAS has a buffer for each of its threads, and a fork frees them all. It makes them again only for as many threads as are allowed at that moment, and 0.3.28 doesn't check for the others: once more are allowed, the next larger calculation writes to address 0. scikit-learn's k-Means allows one thread while it runs. So with SciPy 1.15.3, Cloud Test & Score beside Cloud k-Means worked, and the next Cloud PCA crashed the worker.

**All threads after each job** (`server/blas_threads.py`). A limit of threads, such as that of k-Means, is for the whole process, and ends by setting what was allowed when it began. For two jobs at the same time, that is one thread for the second, which would last until the machine stops. So the worker allows all threads again as soon as no job runs.

A large result, such as a random forest of gigabytes, is the risk that is left: the worker needs about 2.5 times its size while it reads it (measured: 2.2), and Dask stops a worker that uses 95% of its memory, with all tables. So the worker first makes room for a result of more than 64 MB, reads one at a time, and fails the job with `payload_too_large` if there is no room.

The Evaluation Results (Orange's `Results`, a prediction for every row and learner) are assembled and kept on the machine. With many classes they can be much larger than the data: 5 learners' predictions of a million rows with 10 classes are 456 MB. So each part's predictions go to their place in the result as soon as it is done, and the job refuses at the start if the result and the memory for its scores (up to ten copies of one learner's predictions) don't fit. If the test data hasn't all columns that the learners are trained on, a warning names them. When they're 100 MB or less, they're downloaded right away and go to the output for Orange's ROC Analysis, Confusion Matrix and similar widgets (the data stays on the machine, so `results.data` is a local table with only the target column, which Confusion Matrix needs); larger results wait for "Download results", which shows their size and asks first. On 1M rows two learners' results are about 64 MB.

Downloads of stored objects (results, models) show their progress and can be cancelled. The machine pickles the object once into a file and streams that file (`server/objects.py`). It used to send the pickle as one response body, which broke large downloads over slow connections: uvicorn hands the whole body to the TLS transport at once, closes the connection after its keep-alive timeout (then 5 s) as if it were idle, and asyncio drops what is still unsent after its TLS shutdown timeout (30 s), so the download stopped after about 35 s. The file is served with `Range` support, so a download that breaks off for another reason continues where it stopped instead of starting again (`CloudClient.get_object`).

### Cloud Predictions

**Cloud Predictions** (`widgets/owcloudpredictions.py`) predicts a cloud table (Data) with models (Predictors): cloud models from Cloud Learner, and Orange's own models on this computer, for example from Load Model or a learner widget. It sends the table's and the models' IDs as a `predict` job (`server/ops/predict.py`). Each model predicts every row, on the data without its target, as in Orange's Predictions, in blocks of rows so that memory stays bounded on big tables.

Every model × block is predicted in a process forked from the worker (`in_processes`, as for Cloud Learner), as many at a time as there are cores and memory for. They write into memory that they share with the worker (`shared_array` in `server/ops/parallel.py`), so nothing is copied back. **Stop** ends them at once, also inside of scikit-learn: before, an SVM went on for more than a minute after it. The job makes room for the predictions of all models, the scores and the new table before it starts, and refuses with `payload_too_large` if they don't fit: a prediction and a probability for each class are 8 bytes per row, and 40 more in the new table if the data has a text column.

The output, Predictions, is a new cloud table that stays on the machine: the data plus, for each model, a prediction column and, for a categorical target, a probability column for each class value ("tree (yes)"), added as meta attributes like the output of Orange's Predictions. It shares the data's columns on the machine instead of copying them. View it with Cloud Data Table. Predicting again deletes the replaced table on the machine.

When the data has the target the models predict, the scores table shows their scores on all rows with a known target, computed on the machine with `Orange.evaluation.scoring` as Orange's Predictions computes them (for a target class, the scorers' target, not one against the rest as in Test & Score). Models that predict another target get no scores and a warning; a model that fails is marked "(error)" and left out of the output.

A column that a model was trained on and the data hasn't counts as missing values, which the model fills in as it learned to. Orange does the same without a message; the widget names the columns in a warning. If a column has a formula, the machine looks for what the formula reads (`server/ops/model_columns.py`), because some formulas make a value from missing ones: principal components take them as the averages, and the model would then predict the same for every row. A model for which the data has nothing at all fails, and says so. The model of Feature as Predictor needs only its own column, so only that one can be missing. Without any value in the model's columns, Orange refuses to predict, and so does the machine. It decides that from all rows: a block of rows without values, in a table that has some elsewhere, is predicted.

**Models on this computer** go to the machine first (`widgets/local_models.py`, `data/local_model.py`), and are then an object like a model that was trained there:

- **What is sent.** Orange's learner widgets put their training data into the model (`Model.instances`), an Orange Tree keeps in each node which of its rows are there (`Node.subset`), and each CN2 rule keeps which rows it covers and the rule that it grew from. Only Orange's viewers read these, and they can be thousands of times as large as the rest, so the pickle leaves them out. The user's model isn't changed. Other add-ons' models go as they are.
- **Once.** The model is named by a hash of its contents (`StablePickler`), which is the same each time a saved model is opened. The machine keeps the name with the object (`ObjectInfo.content_key`), and the widget looks for it in `GET /v1/objects` first. So a model isn't sent again for a second widget, or when the workflow is opened again while the machine runs. A machine that restarted hasn't it any more, and gets it again. A model that no Cloud Predictions uses any more is deleted at the next prediction, also one whose upload ended when the user had already connected another. Deleting the widget or closing the workflow deletes no model.
- **Where.** It goes straight to the machine (`POST /v1/uploads`, then the job of `POST /v1/models`), on every cloud: a pickle must not lie in the user's cloud storage, because opening it runs code.
- **Size.** The widget shows each model's size. Models up to 100 MB are sent at once, as Cloud Upload does with tables; larger ones wait for the Upload button, unless this widget sent the same model before.
- **When it doesn't work.** A model that can't be pickled, or that needs a package or class that the machine hasn't (an add-on installed after the machine started), gives an error that says so. A model saved by another version of Orange or scikit-learn can often be opened, but fails when it predicts, and the version isn't in it any more once Orange has opened it. So if a model from this computer fails with an error typical of that (`AttributeError`, `TypeError` or `ImportError`), the widget adds that this may be the reason.

On the local machine (8 CPUs), predicting 1M rows with logistic regression and a random forest of 10 trees took 19 s (the forest 12 s); the output table was about 420 MB, mostly the meta columns, which Orange keeps as Python objects when the data has a text column.

### Cloud Feature as Predictor

**Cloud Feature as Predictor** (`widgets/owcloudfeatureaspredictor.py`) has the options of Orange's Feature as Predictor and makes the same learner, Orange's `ColumnLearner`. Its model comes from a `fit` job, as Cloud Learner's, and stays on the machine as a `CloudModel`. Two things depend on the rows, so the machine finds them:

- **Whether the function is needed.** A numeric column predicts a categorical target as the probability of its second value, which only works with numbers from 0 to 1. For others, the column has to go through a logistic function, and the option is on and can't be changed, as in Orange. The machine's `basic` statistics give the smallest and the largest of all values. The widget asks for them when it makes the model, or, without "Apply Automatically", when the user chooses a column, so that the option is right before Apply. They are kept for the columns of this data.
- **The function's coefficients.** The job's values have them, and the widget shows them, which Orange's only puts in the report.

A numeric column without any value gives an error message. With such a column, Orange's widget stops with an error of scikit-learn's for a categorical target, and gives a model without predictions for a numeric one.

### Cloud Parameter Fitter

**Cloud Parameter Fitter** (`widgets/owcloudparameterfitter.py`) has the options of Orange's Parameter Fitter, and its plot and range preview, Orange's own `FitterPlot` and `RangePreview`. It subclasses `OWCloudTrainingWidget`. The learner says which of its parameters can be fitted (`Learner.fitted_parameters`): in Orange, the number of trees of Random Forest and the number of components of PLS. The widget makes a learner for each value and sends them all in one `validate` job (`server/ops/validate.py`).

- **The scores** are Orange's: AUC, or R² for a numeric target, of the learner trained on all rows and scored on them, and with `CrossValidation(k=7)`, whose seed is 0 (Test & Score's is 42). On five small tables, and with one tree on 1,000,000 rows, they are the same to the last digit as those of Orange's code on the same computer. Between macOS and Linux, some forests differ, because two equally good splits of a tree are decided by rounding.
- **The parts** are those of Test & Score's `evaluate` job (`run_parts`): every value on every fold, and every value on all rows, as many side by side as there are cores and memory for. `Validation`, a subclass of `Run`, gives each part its tables and scores a value as soon as its last part is done. Then the predictions go, so that a thousand values need no more memory for them than a few. The learners are `alike`: what a part of one value used counts for the parts of the others. A subclass can give each learner a table and folds of its own (`table` and `folds`).
- **Scores before the end:** `ctx.found(values)` in a job sends what it has found so far. The add-on gets it with the job's state (`JobInfo.values`) and hands it on: `on_values` in `wait_for_job` and `run_training`. The widget keeps the scores by the parameter and the value, for the present learner and data. So after a change of the values, after Stop, and when a lost connection is back, it computes only what is missing.

Two things differ from Orange's widget. It makes a new learner from the parameters alone, and so leaves out preprocessors that are connected to the learner's widget: `with_value` keeps them. And it scores rows without a target value: with three or more target values, or a numeric target, that is an error, and with two values they count as the first one. The job leaves these rows out before it makes the folds, as Orange's Test & Score does, and the widget says how many they are.

On the local machine (8 CPUs, 7.7 GiB), a random forest with 1 to 10 trees on 1,000,000 rows with 9 columns took 4 min 39 s: 80 parts, 8 at a time, with 7.7 cores busy on average and at most 4.4 GB of memory. The first value was there after 10 s, and Stop ended the work within half a second.

### Cloud Permutation Plot

**Cloud Permutation Plot** (`widgets/owcloudpermutationplot.py`) has the options of Orange's Permutation Plot, and its plot, Orange's own `PermutationPlot`. It subclasses `OWCloudTrainingWidget`. The target is shuffled many times, and the learner is scored on each such table, on the rows that it was trained on and with 7-fold cross-validation. The `permute` job (`server/ops/permute.py`) does it with `Permutations`, a subclass of the `Validation` of Cloud Parameter Fitter that gives each part another table and other folds.

- **The permutations are Orange's.** Its widget sets the seed 0 once and shuffles the target in place, so each permutation starts from the one before. The machine numbers them, and a number gives the same permutation in every job. The widget keeps the points for the present learner and data, and asks for the numbers that it doesn't have. So another number of permutations, Start after Stop and a machine that is back compute only what is missing, and the points are those of a single run. On the same computer they are Orange's to the last digit (Logistic Regression, Naive Bayes, Tree, Random Forest and Linear Regression on five small tables). With a learner that takes numbers from numpy's global random numbers while it trains, such as Random Forest without "Replicable training", Orange's next permutation is another one. Here it stays the same.
- **The tables share everything but the target,** so a permutation costs 8 bytes per row, not a copy of the table. `Shuffles` keeps the order of the rows for every permutation, in at most 256 MB. If that isn't enough, it keeps every second or tenth one, with the state of the random numbers, and a part shuffles on from there. The folds are stratified, so they follow the shuffled target. Each part makes its own.
- **The correlation** on the horizontal axis is Spearman's, over all rows. Shuffling doesn't change the ranks, only their order, so the values are ranked once.
- **How long it takes:** 100 permutations are 808 trainings. The job tells the widget how long all parts take if they take as long as those so far (`expected_seconds` in `JobInfo.values`), and the widget shows it when it is more than a minute. For CN2 Rule Induction, the machine tries the learner first, on a shuffled target, because noise takes more rules.

As in Cloud Parameter Fitter, rows without a target value are left out before the target is shuffled. Orange's Permutation Plot stops with an error, or, if the target has two values, counts them as the first one and draws lines without correlations.

On the local machine (8 CPUs, 7.7 GiB), 100 permutations on 100,000 rows with 9 columns took 59 s with Logistic Regression (7.0 cores busy on average, at most 1.0 GB of memory) and 9 min 44 s with a random forest of 10 trees (7.8 cores, 1.6 GB), 8 parts at a time. The first points were there after 2 and 6 s, and Stop ended the work within half a second. Four permutations on 1,000,000 rows took 14 s (3.3 GB) and 8 min 17 s (5.6 GB).

### Cloud PCA

**Cloud PCA** (`widgets/owcloudpca.py`) has the options, the scree diagram (Orange's `SliderGraph`) and the outputs of Orange's PCA widget. It subclasses `OWCloudViewer`. A `pca` job (`server/ops/pca.py`) finds up to 100 components of all rows once, for new data and when normalizing is turned on or off. Its answer is a `PrincipalComponents` (`protocol/principal_components.py`), a few numbers per column.

The two cloud tables are recorded steps with the recipe `ComponentColumns` (`protocol/recipes/components.py`), which holds the numbers of the chosen components only. So another number of components needs no job, the machine computes the rows' components when a widget needs them, and it can drop and repeat them. The new columns' formulas hold the numbers too: models predict from tables without the columns, and columns with the same numbers are equal, also after a pickle.

**Always exact.** Orange leaves the method to scikit-learn. With more than 125 columns and rows (and 500 of one of them) it takes a randomized one, unless the table has at most 1,000 columns and ten times as many rows. Of 1,000 rows with 200 columns of noise, the 100th component then explained 7.6% too little, and its loadings had nothing to do with the real ones. The machine uses one of these instead:

- **The products of the columns with each other** (`server/ops/cross_products.py`), added up over all rows, some at a time. `moments` gives the counts, means, extremes and products of any columns, also of formulas, with little memory besides the matrix. Use it for whatever needs covariances. A missing value counts as the mean there. `pair_moments` gives the products over the rows that have both values (see "Cloud Correlations").
- If the columns' sizes differ by more than a factor of 1,000, as with a time, the eigenvalues of that matrix lose the digits of the small columns. Then the singular values of its scaled Cholesky root are used: with sizes from 10⁻⁴ to 10⁷, the variances were right to 7·10⁻⁹.
- **The singular values of the table**, if it has fewer rows than columns.
- **Lanczos' method** (ARPACK, as Orange) for a sparse table with more than 2,000 columns, which stays sparse (`feature_values`). Orange's `transform` makes the values dense unless most of the variables are marked as sparse, and those of a `.basket` file aren't. For the same reason the steps that add columns to such a table count its features as dense (`feature_bytes` in `protocol/memory.py`).

On five of Orange's datasets, and tables with missing values, times, constant and empty columns, wide and sparse ones, the shares of the variance were those of Orange's PCA with an exact solver within 10⁻¹⁴, and the loadings and the rows' components within 10⁻¹⁰, but for the direction. Of two equally large loadings, the first one decides the direction, where rounding does in Orange.

**Different from Orange's widget**, besides that: "All" sends all components, where Orange sends tables without any. The number of components can be larger than what the plot shows, where Orange sets it back. A column that has the same number in each row counts for nothing, where in Orange its rounding error is normalized: five columns of 0.1 made up the whole first component. The explained variance isn't rounded down to 99% when it is all. As in Orange, times aren't normalized, and the widget says so.

On 1,000,000 rows with 12 columns (local Docker machine, 8 CPUs), the job takes 0.4 s and the rows' components 0.5 s, with 24 and 31 MB of memory. 100,000 rows with 1,000 columns take 3.5 s, 1,000 rows with 30,000 columns 13 s, and a sparse table of 100,000 × 5,000 with 1% of the values 21 s. The job checks the memory first. The peaks were 37 to 89% of what it checks, on Linux and on the Mac.

Cloud Linear Projection's PCA has the same numbers (`principal_components`). Cloud Preprocess's PCA is Orange's own, as is the one with which Cloud t-SNE prepares its data.

### Cloud Correlations

**Cloud Correlations** (`widgets/owcloudcorrelations.py`) has the options and the outputs of Orange's Correlations. It subclasses `OWCloudViewer`. Each change of an option runs a `correlations` job (`server/ops/correlations.py`), whose answer is a `Correlations` (`protocol/correlations.py`): the pairs of columns, sorted, with their numbers.

The numbers are Orange's: SciPy's `pearsonr` and `spearmanr` for each pair, their p-values and Orange's `FDR`. The columns are prepared as there: constant ones go, and a missing value counts as the column's mean, or each pair is compared on the rows that have values in both columns. The machine finds them in one of these ways:

- **From the products of the columns with each other** (`cross_products.py`), all pairs of Pearson's correlations at once. For pairs with rows of their own, `pair_moments` adds up the numbers of the rows with both values. Where one value is so large that the sums lose the digits of the other rows, or a column is constant in the common rows, it says so, and the pair is compared on its own.
- **From the products of the ranks**, Spearman's of all pairs. Each column is sorted once. The ranks take 4 bytes per value, half of the table's memory.
- **Pair by pair**, Spearman's where values are missing and aren't imputed, because the ranks are then different for each pair. The columns still are sorted only once: the ranks among some of the rows follow from counting the values. Spearman's correlations with one chosen column go this way too.

Whether the mean is equal to one of the values, to the last bit, decides about ties in the ranks. So `_with_mean` adds up the values row after row, as scikit-learn does it for Orange. Of 400 columns with one decimal whose mean is about one of the values, all means were Orange's, and in 253 of them a sum that is added up in another way would have given other ranks.

On five of Orange's datasets and 1,600 random tables (2 to 200 rows, with equal values, times, heavy tails, very large and small numbers, constant columns and up to 70% missing values), both methods with and without imputing gave SciPy's correlations within 10⁻¹², and the p-values within 2·10⁻⁸ (that far only with three rows).

**Different from Orange's widget:** pairs without a correlation have no FDR, and the others keep theirs, where Orange's `FDR` gives none for any pair as soon as one p-value is missing. The filter looks only at the names, not at the numbers. Infinite values give N/A and a message, also if they are to be imputed, where Orange's widget stops with an error. Orange's heuristic for the order of the pairs isn't needed.

**The list** is a model of the answer's arrays (`PairsModel`). Orange's has several items per cell. A million pairs show in 0.1 s and are filtered in 0.1 s, and the Correlations output takes 0.1 s. An answer has at most the 1,000,000 strongest pairs (32 MB), with the FDR among all of them, and the widget says when that isn't all.

All 1,225 pairs of 50 columns with 1,000,000 rows (local Docker machine, 8 CPUs) took the job 1.3 s for Pearson's and 2.6 s for Spearman's correlations, with 9 and 420 MB of memory. Where most columns have missing values that aren't imputed, it was 2.9 and 30 s. SciPy takes 5 to 9 ms for each of these pairs and 120 to 145 ms for Spearman's (on the Mac itself). 499,500 pairs of 1,000 columns with 5,000 rows took 2.4 s, most of it for the p-values, which are slow on ARM Linux. The job checks the memory first: the measured peaks were at most 87% of what it checks. If there isn't enough for all threads, it uses fewer.

### Cloud Correspondence Analysis

**Cloud Correspondence Analysis** (`widgets/owcloudcorrespondenceanalysis.py`) has the options, the map and the output of Orange's Correspondence Analysis. It subclasses `OWCloudViewer`. The machine only counts the rows with each pair of values (the `pair_counts` statistics, `server/ops/stats/pair_counts.py`). The analysis of these counts is small and runs on this computer, off the GUI thread, with Orange's own function (`correspondence` in the widget's module, which needs Qt). So the coordinates are Orange's to the last bits, with their signs.

**The counts** (`ValueCounts`) stay in the widget for all pairs of the columns that were counted last. Fewer columns need nothing from the machine, and for another column it counts only the pairs with it (`columns` are the new ones, `other_columns` all). `contingency` could count a pair per request too, but ten columns have 45 pairs, and a cloud machine is up to a tenth of a second away. Very large requests are cut into up to ten, between which the user can cancel.

**In groups.** `pair_counts` puts columns with few values into groups with up to 256 combinations of values, goes through the rows once for each two groups (`numpy.bincount`), and adds the combinations up for the columns. A million rows with 20 columns of five values take 0.25 s in 28 passes, where pairs of columns would need 210. It reads 262,144 rows at a time, so the memory doesn't grow with the rows.

**Missing values** are left out pair by pair, as in Orange: a row without a value in one column counts in the pairs of the others.

**Different from Orange's widget:** a value that no row has gets no place (missing coordinates, and a message), because it has none: Orange puts it at 0, and at places like 10¹²² on the last axes. The analysis leaves these values out, so there are fewer axes. What rounding leaves of axes that explain nothing (singular values below the number of values times 2·10⁻¹⁶) is set to 0. For a table of counts with a single row, Orange sets its coordinate to 1, and says that the axis explains 100%. When the chosen axes are gone after a change of the columns, the first two show again, where Orange may show one axis twice.

At most 2,000 values can be compared (`MAX_PAIR_VALUES`): the decomposition takes 0.2 s for 1,000 values, 2 s for 2,000 and 8 s for 3,000 (Apple M1), and can't be cancelled.

On 1,000,000 rows (local Docker machine, 8 CPUs), the first map took 0.15 s, ten columns with 38 values 0.4 s, and another axis 0.02 s. The coordinates were Orange's within 2·10⁻¹⁶, with its counts of all the rows. In the container, the machine's own time was 0.07 s for 10 columns of five values, 0.9 s for 50 and 2.5 s for 100, with up to 120 MB of memory (two columns with 1,000 values each). 300 columns with 300,000 rows took the widget 13 s.

### Cloud Outliers

**Cloud Outliers** (`widgets/owcloudoutliers.py`) has the methods and the outputs of Orange's Outliers, and Orange's own editors for their parameters. It subclasses `OWCloudFindingWidget` (`widgets/finding.py`), the base that it shares with Cloud Neighbors: a job finds something for each row and leaves it on the machine for the steps of the outputs, and may take long. An `outliers` job (`server/ops/outliers.py`) finds the outliers, and the three outputs are recorded steps.

**The job leaves which rows are outliers on the machine** (`FoundOutliers` in `protocol/outliers.py`, a byte per row), and the recipes `OutlierRows` and `OutlierColumns` (`protocol/recipes/outliers.py`) name this object by its ID. They don't hold the fitted model, as Orange's columns do. The model of an SVM or Local Outlier Factor contains much of the data, and judging the rows takes it as long as learning. A step that computes that would block the machine's other steps for minutes, for each output and each time a table is made again, and with random numbers the outputs wouldn't fit together. Two things follow:

- The machine can drop the outputs and make them again as long as the object is there. The widget deletes it when other outputs have replaced these (`KeepsFound` in `widgets/finding.py`). Until then both are on the machine. If it has no memory for the new object besides the old one, the widget sends nothing any more, and the run begins again without the old one. A step that needs a deleted object fails with a message that says to find the outliers again.
- The new columns have no formula. Other data transformed to the table's columns has missing values there, as with the clusters of Cloud k-Means.

**The numbers are Orange's.** Orange's learner classes prepare the rows (`preprocess`) and give scikit-learn's parameters: a column for each category, the mean for missing values, and only for the SVM normalized columns. They leave out rows without a target value, so the methods don't learn from these but judge them, and the widget says so. `server/ops/outlier_methods.py` has a class for each method, which learns and judges on all cores:

- **One class SVM:** scikit-learn's fit runs on one core and can't be interrupted, so a forked process does it, which ends when the job is cancelled (`in_processes` in `server/ops/parallel.py`, from the parts of Test & Score). The rows are judged in the worker's threads, some at a time.
- **Covariance Estimator** (`robust_covariance.py`): scikit-learn's `fast_mcd` tries more than 30,000 candidates for 1,000,000 rows, one after the other, in Python. `Search` takes the same random numbers and calls the same functions (`c_step` and `select_candidates`, which are private in scikit-learn), but tries them side by side in processes. The result is the same up to rounding.
- **Local Outlier Factor** (`outlier_factor.py`): nearly all the time goes into finding the nearest rows. Orange has scikit-learn compare all pairs. With more than 10,000 rows, `NeighborSearch` (`server/ops/nearest_rows.py`, see Cloud DBSCAN below) tries that and k-d trees with a few rows, and takes the fastest way. The factors are then computed as in scikit-learn. With fewer rows, scikit-learn's class does all the work. With Cosine, Jaccard and Hamming it keeps all distances that it compares at a time in memory, so its working memory is limited (`few_stored`): 1.5 GB at the most instead of 3.1 GB, for the same factors.
- **Isolation Forest:** the scores of the rows are computed once, for the threshold and to judge, where scikit-learn does it twice.

**Time.** The SVM and Local Outlier Factor grow with the square of the rows, so each method times a small part of its work before it starts (`Method.seconds`). The job refuses work of more than two hours (`MOST_SECONDS` in `server/ops/parallel.py`). The widget sends `most_seconds` (a minute): a job that would take longer finds nothing and only says how long, and the widget shows it with a Stop button and submits the job again without the limit. So usually one job is enough.

On the local Docker machine (8 CPUs), with 1,000,000 rows and 12 columns, Isolation Forest took the job 2.2 s, Covariance Estimator 19 to 71 s, depending on how soon the candidates settle (71 s where scikit-learn takes 197 s), and Local Outlier Factor 2 minutes, with SciPy's k-d tree (13 columns; scikit-learn's took 6 min 17 s with 12). An SVM would take 8 hours. An SVM of 40,000 rows took 56 s. The estimates are rough: the SVM took 1 to 1.1 times as long as expected, the others 0.6 to 1.2 times. The job checks the memory first: the peaks of the whole container were at most 93% of what it checks. Covariance Estimator uses more if there is more, to try more candidates at a time.

**Orange's results that surprise.** Local Outlier Factor finds fewer outliers than the contamination says, with one or two neighbours hardly any. Orange has scikit-learn judge the rows as if they were new ones, so each row is its own nearest neighbour, which scikit-learn's documentation advises against. The threshold comes from the factors without that. The add-on does the same, because other outliers than Orange's would surprise more, and says so in the widget when there are less than half as many as expected. Where several rows are equally near, all pairs and the tree may take different ones: with the way for many rows, 63 to 132 of about 270 outliers differed on rounded data with 4,000 rows. So up to 10,000 rows scikit-learn itself does all the work.

**Comparing with Orange on another computer** shows differences that aren't the job's. Covariance Estimator starts at random, and Orange's widget has no seed for it: on heart_disease (303 rows, 31 outliers), up to 36 rows differed between two seeds in Orange itself. An SVM on data with many equal rows has some of them right on the border, where rounding decides: the job in the container and Orange on the Mac disagreed on 5 of 400 rows. With the same seed on the same computer, the job's outliers were Orange's for all four methods.

**Different from Orange's widget:** contamination is 1 to 50% and the support fraction at most 1, because the methods fail with other values that Orange offers. Orange's message is then "Singular covariance matrix" for any error. Here a table without rows, features, values or target values, infinite values, or sparse data with a method that can't use it are refused with a message that says so. New columns get another name if theirs is taken, where Orange's widget fails. The covariance is turned off for more than 1,500 features, as there, but another chosen method stays chosen, where Orange's switches to Local Outlier Factor.

### Cloud Neighbors

**Cloud Neighbors** (`widgets/owcloudneighbors.py`) has the options, the messages and the output of Orange's Neighbors. Like Cloud Outliers, it subclasses `OWCloudFindingWidget`. A `neighbors` job (`server/ops/neighbors.py`) finds how far each row is from the nearest reference row, and leaves the distances of all rows on the machine (`ReferenceDistances` in `protocol/neighbors.py`, nine bytes per row). The output is a recorded step (`NeighborRows` in `protocol/recipes/neighbors.py`) that picks the nearest rows from them. So another number of neighbors, or the reference rows after them, needs no new job, as Orange's widget keeps its distances. As with the outliers, the distances for another metric replace them, and a step that still needs the old ones then says to compute them again. Before the widget uses them for another step, it asks the machine whether it still has them (`CloudTask.has_object`), and computes them again if not, for example after the worker restarted.

**Both inputs are cloud tables.** Reference is usually a selection or another table on the machine. A table of this computer is refused with a message that names Cloud Upload, as in the other widgets with two inputs, so the widget never uploads anything by itself. Orange recognizes the reference rows in Data by their IDs, and so does the job: rows keep theirs in all tables made from the same loaded table.

**No matrix.** Orange computes the distances of all rows to all reference rows, and then takes each row's smallest one. The job compares some rows with up to 1,024 reference rows at a time, on all cores, and keeps only the smallest distances (`Nearest` in `server/ops/neighbor_distances.py`). A `Measure` for each metric learns from Data what Orange's class learns (means, deviations, medians, shares of the categories, the covariance) and turns the rows into points, whose differences SciPy's `cdist` adds up. Each thread uses the same two arrays for all blocks: with new ones, it took more than twice as long in the container.

**The numbers** are those of `Orange.distance`, prepared as Orange's widget does it: on random tables with and without missing values, the distances differed by at most 3·10⁻¹³, and by 3·10⁻¹¹ for Euclidean without normalizing. That is Orange's rounding: its Euclidean distances come from `x² - 2xy + y²`, which loses small distances between large numbers: two equal rows can be 10⁻⁸ apart, and times less than about 25 seconds apart are at the distance 0. The job subtracts the values from each other.

**Orange's results that the add-on doesn't copy.** They would put the wrong rows first, so the help page names them:

- Where a distance isn't defined, Orange's is 0, so that these rows are the nearest: for Cosine rows with only zeros, for Pearson and Spearman rows with the same value in all features. One such reference row spoils the result for all rows. Here the distance is missing, these rows come last, and the widget says how many there are. If no row has a distance, the job fails with a message.
- With a feature without values, all Jaccard distances are 0 in Orange. Here such a feature doesn't count. With missing values, Orange also multiplies by the other row's value, which only fits 0 and 1.
- Infinite and very large values are refused with the features' names. Orange gives them the distance 0.
- Mahalanobis needs independent features. If some follow from others, Orange stops with an error or gives numbers that are only rounding. The job names them.
- Orange's Euclidean and Manhattan don't normalize sparse tables, without a message, and other metrics fail for them. The job makes some rows at a time dense, so a sparse table has the same distances as any other.

**Orange's results that surprise**, but are followed, with a message in the widget: Mahalanobis, Pearson and Spearman take categories as numbers, and Manhattan (normalized) leaves out features with a median absolute deviation of 0. Rows at the same distance stay in the table's order. In Orange their order comes from the way that NumPy partitions an array.

**Orange 3.40** has fewer metrics and learns from both tables together. The add-on follows 3.41 with each version of Orange, so the test compares only the metric that doesn't learn with 3.40.

**Time.** On the local Docker machine (8 CPUs), with the 1,000,000 rows and 9 features of `examples/demo-data.csv.gz`, the 10 neighbours of 5 reference rows took the widget 0.3 to 0.6 s for each of the metrics, and the output 0.2 s. The rows and the distances were those of Orange's widget on the Mac, but for Hamming, Jaccard and Spearman, where more than ten rows are at the smallest distance. 1,000 reference rows took the job 2 s, 3,000 5 s, and 30,000 45 s where it expected 51 s. The job times a part of its work first and refuses more than two hours, as `outliers` does. For 100,000 reference rows the widget says "about 2 minutes" and for 1,000,000 "about 22 minutes". After Stop, the machine was idle within a few seconds.

**Memory.** The peaks of the whole container during a job were at most 71% of what it checks, for tables with 3,000,000 rows, 1,500 columns, 2,000,000 reference rows or sparse data, and those of the step at most 84%.

### Cloud k-Means

**Cloud k-Means** (`widgets/owcloudkmeans.py`) clusters a cloud table with the options of Orange's k-Means widget: a fixed number of clusters or a range, normalizing, initialization, re-runs and maximum iterations. It sends a `kmeans` job (`server/ops/kmeans.py`), which prepares the data and runs `Orange.clustering.KMeans` exactly as Orange's widget does (same preprocessing, same seed), so the clusters are the same.

Silhouettes are always computed on all rows on the machine, never on a sample:

- up to a row limit (the widget's "Exact silhouette up to" setting, default 100,000): the exact silhouette, the numbers of scikit-learn's `silhouette_samples` that Orange's widget uses. The distances between rows don't depend on k, so the machine computes them once, part by part, for every k in the range;
- above it: the simplified silhouette (each row's distance to its own cluster's centre against the nearest other centre), on all rows. Its numbers differ from the exact silhouette, so the scores table and the output column are named "Simplified silhouette", and the widget says so.

(Orange's own widget computes the exact silhouette up to 5,000 rows; above that its score per k comes from a 5,000-row sample and the silhouette column is empty.)

For a range of k, the scores table shows the mean silhouette per k and selects the best; selecting another k sends that clustering without a new job. The Data output is a cloud table on the machine (the data plus "Cluster" and "Silhouette" meta columns, scaled as in Orange: `arctan(s) / pi + 0.5`); the Centroids output is a small local table, as in Orange. Unlike Orange's, the cluster column has no `compute_value` (Orange's holds the model): after the round trip to the machine it must stay equal to itself, so that steps recorded on the output (Select Columns, Select Rows, ...) replay. Clustering again deletes the replaced tables on the machine.

`protocol/silhouettes.py` has the computation, which Cloud Silhouette Plot shares (see "Silhouettes" below). The exact silhouette grows with the square of the rows: on the local machine (8 CPUs) one pass over 100,000 rows with nine columns takes about 15 s, for all k together.

### Cloud DBSCAN and Cloud Louvain Clustering

**Cloud DBSCAN** (`widgets/owclouddbscan.py`) and **Cloud Louvain Clustering** (`widgets/owcloudlouvainclustering.py`) have the options and the defaults of Orange's widgets. Both find the clusters in two jobs, so they share a base, `OWCloudClusteringWidget` (`widgets/clustering.py`), which is an `OWCloudFindingWidget`:

1. The first job compares the rows, which for DBSCAN takes most of the time, and leaves what it found on the machine: `k_distances` (`server/ops/dbscan.py`) the nearest rows of each row, `neighbor_graph` (`server/ops/louvain.py`) the graph.
2. The second job, `dbscan` or `louvain`, finds the clusters with it and leaves them as `FoundClusters` (`protocol/clusters.py`). The output is a recorded step (`DensityColumns` or `CommunityColumn` in `protocol/recipes/clusters.py`) that names them by their ID.

So another neighborhood distance or another resolution needs only the second job. The widget has the result of the first one as soon as it's there (`on_compared`), also when the user changes something during the second one. If the machine lost it, the rows are compared again.

**The nearest rows** come from `NeighborSearch` (`server/ops/nearest_rows.py`), which Local Outlier Factor uses too. It times all pairs and two k-d trees with a few rows, and takes the fastest. SciPy's tree looks up the rows in the order of its leaves, where the next row needs nearly the same part of the memory, which is three to six times as fast as scikit-learn's tree. scikit-learn compares all pairs by `x² - 2xy + y²`, which between large numbers, such as times, loses the small distances and so finds other rows. The values are centered first.

**DBSCAN.** scikit-learn first collects all rows within the distance of each row. With a large distance, 100,000 rows with 5 columns took it 1.6 GB, and more rows the square of it. `NearRows` (`server/ops/density_clusters.py`) keeps only the `min_samples` + 2 nearest rows of each row. These say for any distance which rows are core rows and to which cluster the rows at the borders belong, and they are the plot. Core rows that are near each other but not among each other's nearest ones are found by looking for the nearest row in the other half of the clusters, and then in halves of the halves. Equal rows count once, with a weight. The clusters, their numbers (by the first core row) and the core rows are those of scikit-learn: over 1,800 random tables, no row differed. Up to `FEW_ROWS` (5,000) rows, scikit-learn does all the work with the calls of Orange's widget. There, rounding decides which of the pairs at exactly the chosen distance count, as on rounded data. For more rows, all of them count.

**The plot** has all rows, where Orange's has the distances of 1,000 random rows to the nearest ones among the same 1,000, which are farther away. The job sends about 3,000 points of the curve (`_curve`), chosen so that neither axis has a gap. As in Orange, the proposed distance is that of the row at 10% of the curve, and the curve isn't of the kth neighbour for k core point neighbors but of the next one. Orange's axis says "k-th" for it. Here it has the number. The spin box shows the distance rounded, but the job gets all digits, as in Orange.

**A saved distance stays.** Orange's widget proposes a distance again when a workflow is opened, and the user's is gone. The setting `eps_is_known` says that the saved one belongs to the workflow's data. New data, or a change of the metric or of normalizing, gets a proposal, also if the workflow is saved before the machine has made one.

**Louvain Clustering.** Orange makes the graph with networkx and finds the communities with python-louvain, both with dictionaries: some 17 KB for each row with 30 neighbours. `server/ops/communities.py` has the graph in arrays and does the same steps, about four times as fast. Each step depends on the ones before, on the random numbers and, between equally good communities, on the last bit. So the connections are in the order of python-louvain's own copy of the graph, and the sums are added up in its order. For the same nearest rows, the clusters are python-louvain's: over 500 random graphs and six datasets with 18 settings, no row differed. Up to `FEW_ROWS` (10,000) rows, Orange's own code prepares and compares them. With more, the principal components are those of Cloud PCA's job, always exact, and `NeighborSearch` finds the nearest rows.

- **A constant feature** can have a tiny deviation left by rounding. Dividing by it makes numbers around 10¹⁶, in which the other features are lost, so it is left out.
- **It can't run on several cores:** the community of each row depends on those of the rows before it. The job runs in one process, which ends when the job is cancelled, and counts its steps in shared memory for the progress bar.
- **The time** grows with n^1.5: a row is looked at about 0.22 · √n times (8 times with 2,000 rows, 103 times with 200,000). `expected_seconds` times one look and multiplies.
- **No Network output:** it would be an object of networkx with some 20 connections for each row, and only the Network add-on's widgets could use it.
- **Another computer** can find other clusters in Orange itself, if many rows are equally near: with iris, Orange on the Mac and Orange in the container disagreed on up to 93 of 150 rows, where the job agreed with Orange in the same container.

**Refused, with a message that says what to do:** what doesn't fit into memory or takes more than two hours, infinite values, fewer than two rows with values, more than 100,000 clusters, sparse tables that should be normalized for DBSCAN (Orange's widget stops with an error), and for Louvain with Cosine rows with only zeros, which have no direction (Orange's fails).

**Time**, on the local Docker machine (8 CPUs), with `examples/demo-data.csv.gz` (13 columns after making one for each category): Cloud DBSCAN takes the widget 70 s for 1,000,000 rows, 2 s for another distance, and 0.2 s for the output. 100,000 rows take 4 s, with Manhattan 10 s, and another distance 0.4 to 6 s. With 60 columns there is no use for a tree: comparing 100,000 rows takes 9 s on the Mac, with Manhattan 65 s. Cloud Louvain Clustering takes 4 s for 10,000 rows, 15 s for 30,000, 2 minutes for 100,000 and 35 minutes for 1,000,000, where the widget said "about 55 minutes"; the graph is 2 minutes of that.

**Memory.** `k_distances` and `neighbor_graph` check what preparing, comparing and the second job need. The second jobs check it again, because other tables may have come in the meantime. For 1,000,000 rows, DBSCAN needed 0.4 GB (1.3 GB checked) and another distance 0.25 GB. The graph needed 1.2 GB and the search for the communities 2.0 GB, and both jobs check 4 GB. The search takes 0.4 to 2.4 kB for each row, most with 10 to 30 neighbors, and 3.9 kB with random numbers in 50 columns.

### Cloud t-SNE

**Cloud t-SNE** (`widgets/owcloudtsne.py`) embeds a cloud table in two dimensions with the options of Orange's t-SNE widget: normalizing, PCA preprocessing and its number of components, initialization (PCA or spectral), distance metric, perplexity, "Preserve global structure" and exaggeration. As in Orange, new data starts the embedding and changed options wait for "Start" (which becomes "Stop" while it runs). It sends a `tsne` job (`server/ops/tsne.py`), which takes the steps of Orange's widget with `Orange.projection.TSNE` and the widget's seed: t-SNE's preprocessing, normalizing, PCA, the nearest neighbours, the initial positions, then 750 iterations in steps of 25, reporting progress (and the KL divergence) after each step. The widget doesn't draw the map: its output, the data plus "t-SNE-x" and "t-SNE-y" meta columns, stays on the machine; view it with Cloud Scatter Plot (choose t-SNE-x and t-SNE-y as the axes). As for Cloud k-Means, the new columns have no `compute_value`, so steps recorded on the output replay. Running again deletes the replaced table on the machine.

openTSNE uses all the worker's threads (Orange's widget uses one). Up to about 1,000 rows openTSNE finds the exact nearest neighbours and the embedding is the same as Orange's on the same platform; above that it uses approximate neighbours, which depend on the number of threads, so the map is an equally good one but not the same numbers. The numbers also differ slightly between macOS and Linux builds of openTSNE (t-SNE magnifies tiny floating-point differences), so compare the cloud machine with Orange on Linux.

Before the job starts, the widget estimates the runtime from the rows, the perplexity and the machine's CPUs (`rough_runtime`) and shows a warning when it's a minute or more. It's rough: about 1.4 ms per row on 8 CPUs at perplexity 30. On the local Docker machine (8 CPUs) 100,000 rows took 147 s: 16 s for the neighbours, 130 s for the iterations.

### Cloud Distances

**Cloud Distances** (`widgets/owclouddistances.py`) computes the distances between the rows or the columns of a cloud table with the options of Orange's Distances widget: its metrics (Euclidean and Manhattan also normalized), and the same settings, so they mean the same. It sends a `distances` job (`server/ops/distances.py`), which checks and fixes the data as Orange's widget does (the same errors and warnings) and calls the same `Orange.distance` metric, so the matrix is Orange's. Orange's widget stops at 20,000 rows; here the limit is the machine's memory. The output is a `CloudDistances` (`data/cloud_distances.py`): a reference to the `DistMatrix` kept on the machine, with its size, metric, axis, source table and, between columns, the column names. Cloud widgets that take distances pass its object ID to their jobs, or ask for parts of it (`/v1/distances/{id}`); Orange's own widgets can't take it. Computing again deletes the replaced matrix on the machine.

A matrix of n rows takes n × n × 8 bytes (50,000 rows: 18.6 GB), and computing it takes more: from 1.2 times that (Manhattan) to 5.1 times (Spearman), measured on Orange's code (`DISTANCE_METRICS` in `protocol/memory.py`). Before the job, the widget compares that, plus copies of the data, with 90% of the machine's free memory (`/v1/info`) and refuses with a message that names the smallest machine size that fits (and tells the size picker in Cloud settings). The job checks again on the machine, against what the worker may still use, so a direct API call can't make the worker run out of memory.

On the local Docker machine (8 CPUs, 7.7 GiB), Euclidean (normalized) distances between 15,000 rows took 9.8 s; 50,000 rows are refused. On Google Cloud's "Medium, high memory" (`n2-highmem-16`: 16 CPUs, 128 GB), 50,000 rows took 51 s (Euclidean, normalized) and 25 s (Manhattan); the matrix keeps 18.6 GB of the machine's memory until it is replaced or deleted.

Cloud Distances, Cloud Distance Transformation and Cloud Distance File share a base, `OWCloudDistancesOutput` (`widgets/distances_output.py`): what they send, and the size that the picker in Cloud settings suggests when one doesn't fit.

### Cloud Distance Transformation

**Cloud Distance Transformation** (`widgets/owclouddistancetransformation.py`) has the options of Orange's widget, with the same settings, and a `transform_distances` job (`server/ops/distance_transform.py`) computes its formulas. They need the least and the largest distance of the whole matrix, so the job goes through all of it up to three times: to find these, to normalize, and to subtract from the largest normalized one. Each time, threads work on blocks of rows of 2 MB, and what they compute stays in one new matrix. The memory for it is checked before, by the widget (`check_transformation_memory`) and by the job. Without a change, the widget sends its input on, runs no job, and never deletes that matrix.

**Different from Orange:** with a missing distance, "max(X) - X" uses the largest of the others, where Orange's `np.max` makes all distances missing. Orange's Hierarchical Clustering and Distance Map crash on negative distances (SciPy makes no tree of them); the jobs `hclust` and `order_distances` refuse them with a message.

On the local Docker machine (8 CPUs, 7.7 GiB), 15,000 rows took 2.1 s for [0, 1] with max(X) - X, 1.4 s for the sigmoid function, and 0.8 s for the others. The peak memory was the new matrix (1.7 GB) and less than 0.1 GB more.

### Cloud Distance File and Cloud Save Distance Matrix

They read and write the files of Orange's Distance File and Save Distance Matrix: `.dst`, a text format, and Excel (`protocol/distance_files.py` has what both sides must know of them).

**Cloud Save Distance Matrix** (`widgets/owcloudsavedistancematrix.py`) is Cloud Save Data with other formats. An `export_distances` job writes the file (`server/distance_writer.py`): threads turn blocks of rows into text with Arrow, which writes the fewest digits that give the same number again. So a saved matrix loads unchanged, bit by bit. A `.dst` file has one triangle only if the other one has exactly the same numbers (Orange allows a small difference, and loses it). Excel's format is written directly, because openpyxl keeps every cell in memory and writes at most 16 digits. What a file can't keep comes back as `warnings`.

**Cloud Distance File** (`widgets/owclouddistancefile.py`) has the choice of the file from Cloud File (`OWCloudReadingWidget` in `widgets/reading.py`) and the output from Cloud Distances. A `load_distances` job reads the file (`server/distance_reader.py`):

- **Files are not trusted:** the first line of a `.dst` file, or the rows and columns of a sheet while they come, say how much memory is needed, and it is checked before it is taken. Lines have a longest length, and whatever the parsers raise for a damaged file (`UNREADABLE`) becomes one message. For a `.dst` file on this computer, the widget reads the first line and refuses a matrix that doesn't fit before it uploads the file.
- **Excel files** are read by `server/excel_sheet.py`, not openpyxl, which makes Python objects of a whole row, a whole text and all styles before anybody can count them: a file of 20 kB can take 1 GB. Here, expat parses the parts while they are unpacked, and only the values of a row stay in memory, and the texts that cells refer to, whose memory is asked for. All else that could grow (the length of a tag, how many cells a row has, elements within each other, names, styles) has a limit that files of programs for sheets don't come near. It is also faster: 1.3 instead of 2 µs for a cell on a Mac.
- **Labels in a sheet** are in the first column or row with a text that isn't a number, or with numbers as text if no other number is text. "inf" is never a sign of labels: Excel has no infinite numbers, so our writer stores them as text. If nothing else is there, the first column has labels when the matrix is square without it.
- **Labels, not a table:** the widgets that take distances use the table of the rows, for labels, selections and outputs. The job makes a small one, `items`: a row for each item with the meta column `label`, as Orange does, or a column for each and no rows. Without labels, it has rows without columns. Cloud Distance Matrix, Cloud Distance Map, Cloud Hierarchical Clustering, Cloud MDS and Cloud Distance Transformation all work with these; Cloud Silhouette Plot says that it needs a categorical column.
- **What was loaded** is in the workflow as plain values, so the matrix is used again when the workflow opens while the same machine runs. Loading again deletes the last matrix and its table first.

**Different from Orange:** a file that ends too early is refused, where Orange fills the rest with zeros. Missing distances become 0 as in Orange, but the widget says how many. Orange's Save Distance Matrix writes a symmetric matrix without labels to Excel with an empty first row, and its Distance File then can't read it; this reader can, and says how it took the sheet. A `.dst` file without labels of which a row begins with an empty cell (only the triangle above the diagonal) is refused, because Orange leaves the cell out, and the row's distances move by a column. Orange finds out the encoding of a text file from its beginning, so the writer puts UTF-8's mark there when a label isn't ASCII.

On the local Docker machine (8 CPUs, 7.7 GiB), the distances between 15,000 labelled rows (1.7 GB) were on this computer as a `.dst` file (2.0 GB) after 24 s, with at most 0.3 GB of memory more than the matrix. Loading that file took 24 s, 9 s of them in the job, and at the peak little more than the matrix. 8,000 rows took 21 s to save as an Excel file (658 MB) and more than 4 minutes to load with openpyxl, 3 µs for a cell, and twice the matrix's memory. The reader that took its place needs 60% of that time (measured on a Mac with 2,000 rows).

### Cloud Hierarchical Clustering

**Cloud Hierarchical Clustering** (`widgets/owcloudhierarchicalclustering.py`) clusters the distances that Cloud Distances keeps on the machine, with the options of Orange's Hierarchical Clustering widget: the linkage (single, average, weighted, complete or Ward) and a cut, by the number of top clusters ("Top N") or by a share of the tree's height ("Height ratio"). Orange's manual selection in the dendrogram isn't offered. It sends an `hclust` job (`server/ops/hclust.py`), which does what Orange's widget does: SciPy's `linkage` on the matrix's upper triangle, Orange's tree (`tree_from_linkage`) and its cuts (`top_clusters`, or the clusters below the height), with the clusters numbered C1, C2, ... in the dendrogram's order. So the clusters are Orange's, and the same as SciPy's `fcluster` with `maxclust` or `distance`.

Between rows, the output is a cloud table: the table the distances were computed from, with a "Cluster" meta column that, as for Cloud k-Means, has no `compute_value`, so steps recorded on it replay. (Orange's widget outputs the matrix's own copy of the data, in which Distances may have moved categorical columns to the metas and imputed missing values.) Between columns, the output is a small local table with each column's name and cluster. The widget draws the top of the dendrogram (its top 50 clusters, or as many as the cut has, up to 200) with the cut's clusters coloured, and lists the clusters' sizes. The machine keeps the linkage (a small object), so changing only the cut doesn't compute it again; running again deletes the replaced table, and new distances or another linkage delete the old linkage.

The linkage needs the matrix's upper triangle, n (n - 1) / 2 × 8 bytes (half the matrix: 9.3 GB for 50,000 rows), and SciPy works on a copy of it except for single linkage (measured: 1.13 times the triangle at the peak, 0.13 for single). The job checks 2.2 times the triangle (1.2 for single) against what the worker may still use, besides the matrix itself, and refuses with a clear message before computing.

On Google Cloud's "Medium, high memory" (`n2-highmem-16`: 16 CPUs, 128 GB), with the Euclidean (normalized) distances between 50,000 rows (56 s) on the machine, SciPy's linkage took 174-182 s for Ward, average, complete and weighted linkage and 26 s for single linkage (SciPy computes every linkage on one CPU); each job took about 50 s more, mostly to check the matrix and copy its upper triangle. Cutting again with the kept linkage took 2 s.

### Cloud Distance Matrix and Cloud Distance Map

These two show the matrix that Cloud Distances keeps on the machine. Their base, `OWCloudDistancesViewer` (`widgets/distances_viewer.py`), takes the `CloudDistances` and offers the labels, and `server/ops/distance_cells.py` answers their two questions (`protocol/distances.py`): what to know of all distances, such as the largest one for the colours, and a part of the matrix, or averages of blocks of it. A 20,000 × 20,000 matrix has 3 GB, and a page of it that fills the screen some 50 kB.

**Cloud Distance Matrix** (`widgets/owclouddistancematrix.py`) shows the distances as Orange's widget does: its numbers, colours, labels and symmetric selection.

- **The view** (`widgets/distance_matrix_view.py`) is Orange's `DistMatrixView` with a model that has the size of the whole matrix and only the page that arrived last. When the user stops scrolling, it asks for what is on the screen and half as much again on each side. `PageLoader` does this on a thread of its own, so it doesn't stop the job of a selection. A cell that hasn't arrived is empty.
- **Any matrix** can be shown, also one with infinite or missing distances or one that isn't symmetric (`SHOWS_ANY`). `MatrixInfo` has the least and the largest of the finite distances, for the colours, and says whether others are infinite.
- **The selected items** go on as a smaller `CloudDistances`, which a `select_distances` job copies on the machine (`server/ops/distance_items.py`), after checking the memory. If all are selected, the output is the input. The copy that a new selection replaces is deleted at the next run. A saved selection is copied after the matrix is shown, so if the machine has no memory for it, the user can select fewer. Between columns, the copy keeps only their names, not the table's rows. "Selected Data" is a recipe and needs no job.

**Cloud Distance Map** (`widgets/owclouddistancemap.py`, with its picture in `widgets/distance_map.py`) draws the matrix as an image.

- **Every distance counts.** Up to 1,000 rows (`MOST_DRAWN`) each cell is a distance. Of more, the machine puts them into at most 1,000 blocks of the same size, except the last one, and each cell is the sum of all distances between two blocks divided by their number. The colours and their thresholds belong to what is drawn: from 0, or the least average if it is negative, to the largest one. In Orange they always start at 0, so all negative distances look the same. The widget says this, how many distances a cell stands for and the largest distance. When the map has more cells than the widget has pixels, `MapImage` averages them once more, so that each pixel shows the average of what is under it. Qt's smooth scaling only mixes neighbours and leaves out whole rows and columns when a cell is under half a pixel.
- **The order** comes from an `order_distances` job: average linkage, as in Orange, with the linkage of Cloud Hierarchical Clustering and its check of the memory. The widget checks first with `check_linkage_memory`, which names the smallest machine that fits the matrix and the linkage. SciPy's order of the leaves (`leaves_list`) is that of Orange's tree. The order stays on the machine, for each choice of sorting, until other distances arrive.
- **Ordered leaves** are for up to 2,000 items (`MAX_ORDERED_LEAVES`), as in Orange, because nothing can stop SciPy's `optimal_leaf_ordering`: on ten groups of points it took 8 s for 1,000 rows, 35 s for 2,000 and 6 minutes for 4,000. For more, the choice is off, and a map that was set to it shows Clustering with a message.
- **The tree** has the 1,000 highest merges (`TreeTop`), which the machine sends as lines to draw.
- **The selection** is a rectangle of cells, kept as the positions of its rows and columns in the order of the map. So the selected rows are the recipe `RowsAtOrder`: at most two ranges and the ID of the order. The machine puts the order in the ID's place (`with_objects`). When the order is gone, the recipe refuses with a message instead of taking other rows. Saved selections come back when the order's digest is the same.

**Different from Orange:** the selected rows and features are those of the original cloud table, not of the table that the distances were computed from, whose missing values are imputed and whose categorical columns Distances may have moved to the metas. Between columns, Orange's Distance Map marks the rows with the numbers of the selected columns in "Data"; here "Data" is then empty.

On the local Docker machine (8 CPUs, 7.7 GiB), with the distances between 10,000 rows (3.3 s) on the machine, Cloud Distance Matrix opens in 0.6 s, a page of it takes 0.06 s, and the distances between 5,000 selected rows 0.6 s. Cloud Distance Map takes 0.3 s (cells of 10 × 10 distances), and sorted by clustering 5.2 s.

### Cloud MDS

**Cloud MDS** (`widgets/owcloudmds.py`) places a cloud table's rows, or the items of the distances that Cloud Distances keeps on the machine, in two dimensions, with the options of Orange's MDS widget: the initial positions (PCA, which is Torgerson's classical MDS, or random) and the maximum number of iterations (the setting `max_iter`, default 300). It sends an `mds` job (`server/ops/mds.py`), which does what Orange's widget does: from a table, Euclidean distances after `Orange.projection.MDS`'s preprocessors (continuize, impute); then `Orange.projection.MDS` (scikit-learn's SMACOF) in steps of 25 iterations (the widget's default refresh rate), each starting from the last positions, until the maximum number of iterations or until the stress stops improving by the widget's rule. So the positions are those of Orange's widget (the tests compare them, and Kruskal's stress, on 600 rows). The steps give the progress and the chances to stop. Random positions are seeded (Orange's are not). Orange's widget always starts new data from PCA and re-initializes with its PCA, Randomize and Jitter buttons; Cloud MDS uses the chosen initialization for each run and has no Jitter or Resume, since it doesn't draw the map.

The output is a cloud table: the data (with distances, the table they were computed from) plus "mds-x" and "mds-y" meta columns without `compute_value`, so steps recorded on it replay; view it with Cloud Scatter Plot. With both inputs, the distances are embedded and the table must have as many rows. Between columns, the output is a small local table of the column names ("labels") and their positions, as in Orange. As in Orange, new inputs start the optimization and changed options wait for Start; before a run that may take more than a minute (`rough_runtime`: max iterations × n² × 6.5 ns, whatever the number of CPUs: SMACOF works mostly on one CPU) the widget warns.

SMACOF works with about 5.5 matrices of n × n × 8 bytes besides the distances (measured peak). The job checks 6 such matrices (7 and copies of the data when it computes the distances from a table; `mds_memory_bytes` in `protocol/memory.py`) against what the worker may still use and refuses with a clear message before computing; the widget checks the machine's free memory first and names a machine size that fits. 20,000 rows need about 18 GB (21 GB from a table), more than the local Docker machine has.

On Google Cloud's "Medium, high memory" (`n2-highmem-16`: 16 CPUs, 128 GB), MDS of 20,000 rows from a cloud table took 569 s (distances 7 s, PCA initialization 3 s, 12 steps of SMACOF 554 s; Kruskal stress 0.22), and from Cloud Distances' Euclidean (normalized) matrix with random initial positions 786 s (stress 0.33). The steps ran to the maximum of 300 iterations by the widget's rule (each stops early by scikit-learn's own), and SMACOF works mostly on one CPU, so a bigger machine doesn't make it faster.

### Cloud Manifold Learning

**Cloud Manifold Learning** (`widgets/owcloudmanifoldlearning.py`) has the five methods and the output of Orange's Manifold Learning, and Orange's own editors for their parameters. Like Cloud Outliers, it subclasses `OWCloudFindingWidget`: a `manifold` job (`server/ops/manifold.py`) places the rows and leaves the places on the machine, 8 bytes for each row and component, and the output is a recorded step (`EmbeddingColumns` in `protocol/recipes/embedding.py`) that names them. New columns without a formula, deleting the places when others replace them and the message when they are gone work as there. The output is that of Orange 3.41: all columns of the table, and C0, C1, … among the metas.

**The numbers are Orange's,** but Orange runs scikit-learn mostly on one core, with 1.4 (Locally Linear Embedding) to 6 (MDS) matrices of all rows. The job has a class for each method (`server/ops/manifold_methods.py` and `graph_embeddings.py`), which needs one such matrix at most and uses all cores:

- **t-SNE** is Orange's own class (openTSNE), with the two calls of `optimize` that its `fit` makes. In steps of 25 iterations, as Cloud t-SNE has them, the momentum starts again each time, which gives another embedding. So openTSNE's callback reports the progress and stops the job.
- **MDS** (`smacof.py`): scikit-learn's SMACOF, with the same rule for the end. It needs only the sums over each row's distances, so each iteration computes the distances block by block. The blocks are numbered, not listed, because a list for a table of millions of rows, which is only timed and refused, would take gigabytes. It keeps them only for more than 30 columns, where that is faster, if they take less than half of the free memory. Positions and numbers of iterations are those of scikit-learn to 10⁻¹². Cloud MDS still runs scikit-learn's, with six matrices.
- **Isomap:** SciPy's `dijkstra` holds Python's lock, so processes find the shortest paths and write them into one matrix that they share. It has 32 bits for each number with more than 10,000 rows. The eigenvectors come from products with this matrix, centered while it is multiplied.
- **Locally Linear Embedding** (`local_weights.py`): the small matrix of each row, many at a time, is added to one large matrix, whose smallest eigenvectors are needed. scikit-learn divides it into sparse triangles, which runs on one core and saves little: with five or more columns, a fifth to two thirds of the numbers in them aren't 0. So `Triangle` (`eigenvectors.py`) does a Cholesky decomposition in place, on all cores. With two or three columns, sparse triangles would take less memory; the job doesn't use them.
- **Spectral Embedding** connects each row with its nearest tenth of all rows. The job keeps only which rows these are, 4 bytes for each in both directions, and finds the largest eigenvectors from products with them, without a decomposition. The RBF kernel needs a full matrix and `Triangle`.

**Memory.** `embedding_memory_bytes` (`protocol/memory.py`) has the bytes for each pair of rows: 8 for Locally Linear Embedding and the RBF kernel, 4 for Isomap (8 for up to 10,000 rows), about 1 for the nearest neighbors (4 for up to 10,000 rows, where scikit-learn also keeps their distances), none for MDS, and for t-SNE 1,500 bytes and 210 for each unit of the perplexity per row. The widget compares it with the machine's free memory before the job, as Cloud Distances does (`check_embedding_memory` in `data/cloud_distances.py`), and names the smallest machine that fits. The job checks again. There is more for the data, the search for near rows and the blocks of `Triangle`. The measured peaks of the whole container (17 runs, 9,000 to 1,000,000 rows) were at most 93% of what it checks. MDS isn't part of that when it keeps the distances: with 20,000 rows of 300 columns it took 1.7 GB, because there was room.

**Time.** On the local Docker machine (8 CPUs, 7.7 GiB), with rows of `examples/demo-data.csv.gz` (14 columns after making one for each category):

| | 20,000 rows | more rows |
| --- | --- | --- |
| t-SNE | | 100,000: 94 s |
| MDS, from PCA | 18 s | 100,000: 456 s |
| MDS, from random positions | 99 s | |
| Isomap | 25 s | 35,000: 67 s |
| Locally Linear Embedding | 98 s | |
| Spectral Embedding, nearest neighbors | 16 s | 60,000: 104 s |
| Spectral Embedding, RBF kernel | 97 s | |

Each method times a part of its work first, for the widget's message and for the limit of two hours. 1,000,000 rows are refused for all methods on this machine: MDS would take about 14 hours, and the others need between 7.7 GB (t-SNE) and 7,468 GB. t-SNE of 1,000,000 rows fits with a smaller perplexity: with 10, and 250 iterations, it took 285 s and 2.6 GB.

**Where Orange fails or gives something of little use,** and what the job does instead:

- **Groups without a connection.** With few neighbors, some rows aren't connected with the others. Isomap then connects each two groups where they are nearest, as scikit-learn does, without a matrix of all rows. More than 1,000 groups are refused. For Locally Linear and Spectral Embedding, some components only tell the groups apart. Orange warns only for Spectral Embedding; the widget does for all three (`groups`).
- **Embeddings that aren't determined.** If several rows are equal, or the neighbors are too few, the smallest eigenvalues of Locally Linear Embedding are all 0, and any mixture of their vectors fits. scikit-learn then stops with "Factor is exactly singular" or gives one by chance. The job gives one and says that it isn't the only one (`undetermined`).
- **Rows that are no neighbor of another row** aren't in the plane of any row with Hessian eigenmap and LTSA (Orange's "Local"), so nothing says where they are. This alone makes scikit-learn stop: with 1,500 random rows of eight columns and 12 neighbors, 21 rows were like that. Their places are missing here, and the widget says how many (`not_placed`).
- **Hessian eigenmap is LTSA.** scikit-learn's Hessian eigenmap gives exactly the matrix that its LTSA gives, because the QR decomposition in it returns the whole space. The job does the same, so both have the same embedding, as in Orange.
- **t-SNE** with Chebyshev or Jaccard distances fails for 1,000 rows or more, because openTSNE's approximate search doesn't have them, and with three components for 10,000 or more. For these metrics, the job finds the nearest rows with `NeighborSearch`, whose time it can tell and which can be stopped, and for three components it uses the Barnes-Hut algorithm. More than three components are refused: openTSNE warns that they can crash, and then the machine would lose its tables.
- **Random starts** have a seed here. Orange's widget has none, so each run of its t-SNE and of its MDS from random positions gives another embedding.
- A table in which all rows are equal, too few rows, and too many or too few neighbors are refused with a message that says so.

**Compared with Orange's widget:** with six of Orange's datasets (iris, heart_disease, housing, zoo, brown-selected, titanic), two and three components and nine settings, the widget with the Docker machine gave the numbers of Orange's widget on the Mac to 10⁻⁸ or better wherever it said nothing about the result, but for two cases that rounding decides. In titanic, where many rows are equally near, Spectral Embedding connects others on another computer. And Modified Locally Linear Embedding compares each row with the median of all rows, which can be one of several rows with the same value (zoo: 4%). With 1,000 rows or more, t-SNE's result depends on the number of threads and on rounding, as Cloud t-SNE's does. The tests compare the ways for more than 10,000 rows with Orange's on 1,500 rows.

### Cloud Self-Organizing Map

**Cloud Self-Organizing Map** (`widgets/owcloudselforganizingmap.py`) has the options, the drawing and the outputs of Orange's Self-Organizing Map. It is a viewer whose job leaves something on the machine, so it subclasses `OWCloudSelectionViewer` and the mixin `KeepsFound` (`widgets/finding.py`), which the widgets like Cloud Outliers have too. Three things are apart, so that only what needs a new map trains one:

- **The map.** A `som` job (`server/ops/som.py`) trains it and leaves the cell of each row and its distance on the machine, 10 bytes per row (`TrainedMap` in `protocol/self_organizing_map.py`). Its answer has the number of rows in each cell. New data trains a map at once; changed parameters wait for Start, as in Orange. Stop leaves no map, where Orange's widget keeps the unfinished one.
- **The colours.** A `som_colors` job counts the rows of each cell with each value of a column (`CellColors`), or in the bins that Orange makes for a numeric one, from all rows in the map. That takes 0.1 s for a million rows. The pie charts, the size of the circles and the selection need no job. A column that is chosen while the map is trained is counted afterwards.
- **The outputs** are recorded steps (`MapRows` in `protocol/recipes/map_cells.py`) that have the selected cells with their groups and name the map by its ID, as Cloud Outliers' do. Without "Send Automatically", they stay when another map is drawn, so the map that they name stays on the machine too, until "Send Selection".

`widgets/map_view.py` draws the map with Orange's own view, circles and pie charts (`SomView`, `ColoredCircle` and `PieChart` in `owsom.py`), one for each cell, never for a row: 5,000 cells take 0.1 s.

**Two algorithms.** Orange's algorithm looks at one row after the other and moves the map a little for each, 200 times for all rows. That can't be shared among cores, and takes 13 to 16 ns for each row and cell with eight columns: about 4.5 hours for a million rows in the 71 × 71 cells that Orange proposes for them. So the job uses Orange's own class only for less work than `ORANGE_WORK`, which takes up to half a minute (13,000 rows of eight columns with Orange's number of cells). Its map is then Orange's, with the same numbers. More work gets Kohonen's **batch algorithm** (`server/ops/batch_som.py`), and the widget says so. It uses all rows in each of 30 passes: it finds the nearest cell of every row, and then each cell stands for the mean of all rows, weighted by a Gaussian of the distance on the map. The Gaussian's width goes from half of the map to 0.3 cells, that of Orange's last iteration.

- **Finding the nearest cells** is nearly all of the work. Up to 12 columns, a k-d tree of the cells does it, and for more, products of single precision; sparse rows are multiplied as they are.
- **The first passes use fewer cells,** as far apart as the Gaussian is wide, because cells next to each other stand for nearly the same then. That needs less than half of the time and gives as good a map. There are always two cells or more in each direction: with one, all others in this direction would stand for the same and stay so.
- **The start** is Orange's choice: values in the plane of the first two principal components, or random rows. Like Orange's, "Random initialization" takes other ones after each press of Start. Its seed is saved, so an opened workflow has the same map again.

**As good as Orange's:** with four kinds of made-up data (10,000 and 20,000 rows, both grids and both starts), the rows' mean squared distance from their cells was 3 to 8% lower than with Orange's algorithm, except for very skewed columns (0.0005 against 0.0003, where all values are between 0 and 1). The two cells nearest to a row weren't neighbors on the map for 20 to 60% of the rows, against 80 to 99% with Orange's, and distances on the map agreed better with those in the data: Orange's begins with a small neighborhood, so its maps have many separate patches. 10,000 rows took 0.1 s instead of 7 to 13 s. For small tables (housing, iris) the distances were mostly higher with maps of about 100 cells, by up to 55%, one more reason to use Orange's algorithm for them.

**Memory and time.** The job checks its memory first (`training_bytes`, and `copied_bytes` before it copies a sparse table; the measured peaks of 13 shapes, dense and sparse, were at most 72% of that), and times a small part of the batch algorithm for the widget's message about long runs and the limit of two hours. On the local Docker machine (8 CPUs, 7.7 GiB):

| | cells | time |
| --- | --- | --- |
| 1,000,000 rows, 8 columns | 71 × 71 | 31 s |
| the same | 100 × 100 | 38 s |
| 1,000,000 rows, 20 columns | 71 × 71 | 111 s |
| 3,000,000 rows, 3 columns | 94 × 94 | 39 s |
| 200,000 rows, 50 columns | 100 × 100 | 56 s |
| 20,000 rows, 2,000 columns | 27 × 27 | 19 s |
| 20,000 sparse rows, 5,000 columns | 27 × 27 | 9 s |
| 100,000 sparse rows, 100 columns | 100 × 100 | 24 s |

The selected cells' 74,717 of the million rows were there after 0.3 s, and Stop ended the computation within about a second.

**Different from Orange,** besides the batch algorithm:

- **Sparse tables** always get the batch algorithm. Orange's functions for them compare the rows with wrong values: in a test, only a third of the rows were in the nearest cell.
- **`som_cell`** names the cell in `som_row` and `som_col`. In a hexagonal map of Orange's, it names the next cell for some rows (60 of housing's 506).
- **Cells without a value** of the column that colours the map are gray. Orange gives them the colour of the first value.
- **Names:** if the table has a column `som_row`, the new one is `som_row (1)`. Orange makes a second column with the same name.
- **The legend** names every range of a numeric or time column. Orange's leaves one out if there are two ranges, or for up to five different times, and its widget stops with an error for two different times.
- **A long legend** takes at most a quarter of the view, and says how many names are left out. Orange's can cover the map.
- **The arrow keys** move the selected cell also in maps that aren't square.

"Initialize with PCA" is Orange's for small tables, which isn't what it says: it takes rows instead of columns from the matrix of the components, and those for the smallest variances. What it takes also depends on the computer's numerical library. So this start gives other maps on the machine than in Orange on another computer (housing on a Mac), while "Replicable random" gives the same everywhere. The training hides the difference: the maps are as good. The batch algorithm uses the first two components.

**Compared with Orange's widget:** for iris, heart_disease, housing and brown-selected, both grids and "Replicable random", the widget with the Docker machine gave the tables of Orange's widget on the Mac, with a selection in two groups: every cell was the same, and the distances to 10⁻¹⁵ (but for `som_cell`, see above). With PCA, iris and heart_disease did too.

### Cloud viewers

**Cloud Feature Statistics**, **Cloud Distributions**, **Cloud Box Plot**, **Cloud Violin Plot**, **Cloud Line Plot**, **Cloud Mosaic Display**, **Cloud Sieve Diagram**, **Cloud Scatter Plot**, **Cloud Linear Projection**, **Cloud Radviz**, **Cloud FreeViz** and **Cloud Silhouette Plot** (`widgets/owcloud*.py`) show a cloud table with numbers that the machine computes on all its rows (`POST /v1/tables/{id}/stats`, `server/ops/stats/`, a module per kind), never from the placeholder row. Each kind of statistics computes what Orange's own widget computes, the same way: `basic` (Feature Statistics: missing, min, max, mean, median, mode, dispersion), `distribution` (Distributions: counts per value or per bin, with the binnings Orange's widget offers, split by a categorical column, and the fitted curves), `quantiles` (Box Plot and Line Plot: count, extremes, mean, variance and midpoint quartiles per group), `density` (Violin Plot: a density curve and a box per group, and the values of a small table), `anova` (by which Violin Plot orders its columns), `histogram2d` (a scatter plot's density, or a projection's), `contingency` (Mosaic Display and Sieve Diagram: the rows with each combination of the values of up to five columns, numeric ones in Orange's bins, with a place for missing values), `pair_counts` (Correspondence Analysis: the rows with each pair of values of any number of categorical columns), `values` (a column's values and the rows with each, for Cloud Categories and Cloud Create Class) and `regions` (the rows in the rectangles selected on a density). Columns are indices into the Orange domain. The worker keeps the last 64 answers per table and request.

They subclass `OWCloudViewer` (`widgets/viewer.py`), which has the Data input and the choices of columns: `add_column_choice` and `add_group_choice` (a categorical column that splits or colours the view, at first the target) add a combo box for a setting. For new data, the base class clears the view (`clear_view`), shows the error for local data, lets the viewer choose its first columns (`choose_columns`), restores the user's choice for the same columns, and calls `replot` and `refresh`. A viewer's `refresh` asks for its statistics, and its `replot` draws the last `result`: `fetch_stats({name: StatsRequest}, on_done, rows_up_to=0)` resolves the table in the worker thread, asks for the statistics and gives a `ViewerResult` (`info`, `stats`, and `rows` when the table has at most `rows_up_to` rows) to `on_done`. Until then `up_to_date` is false, because the view still shows the earlier choices; `redraw` is `replot` for options that only change the drawing. A viewer that shows something else than statistics, such as a table that a recipe makes, gets its result with `fetch(work, on_done)` (Cloud Pivot Table). `refuse_groups` shows an error for a column with too many values to split by. Use it for every column that colours a plot too: Orange's legend takes 7 s for 2,000 values. The status line starts with "From all N rows."

The choices of columns are saved per domain, as Orange's `DomainContextHandler` does, but without those for which the table has no column to offer (`ColumnsContextHandler`). Else the empty choice of a table without numeric columns would come back for the next table that has some. A viewer with a choice of columns that `add_column_choice` doesn't know, such as the lists of the projections, names it in `nothing_to_choose`.

`widgets/plots.py` has what the viewers' plots share: the empty plots (`MousePlot`, which reports clicks and drags, and `SelectionGraph`, with the view box and the Select, Pan and Zoom buttons of Orange's Scatter Plot, and its variants `BarGraph` and `LineGraph`, where the user selects as in Orange's Bar Plot and Line Plot), the colours of a column's values and their legend, the labels of an axis (`set_labels`, and `LabelAxis`, which leaves out those that would overlap until the user zooms in), and drawing all rows over two numeric columns, as points up to `MAX_POINTS` (20,000) rows (`draw_points`) or as the density of the machine's `histogram2d` (`draw_density`).

- **Cloud Feature Statistics** uses Orange's own Feature Statistics model and view: the model sets up its columns from the placeholder, and the machine's numbers replace its arrays. So sorting and the "Statistics" output are Orange's; "Reduced Data" sends the selected columns as a recorded step.
- **Cloud Distributions** draws the bars for the chosen bin width (the slider offers Orange's binnings, computed from all rows), split by a categorical column, stacked, as probabilities or cumulative, and the fitted curve (normal, beta, gamma, Rayleigh, Pareto, exponential or kernel density) fitted on the machine. Its "Histogram Data" output has the form of Orange's.
- **Cloud Box Plot** draws one box per group for a numeric column, or the counts per group for a categorical one, and writes Orange's test (Student's t, ANOVA or χ²), computed from those numbers.
- **Cloud Violin Plot** draws the density curves and boxes of `density`, scaled as Orange scales them, from the statistics alone, so only another column or kernel asks the machine again. Orange adds up a kernel for each row at each of the 1,000 points of a curve (24 s for a million rows). `density.py` does that for a table of at most `MAX_POINTS` rows, whose values also come along for the dots and lines, and for groups of at most 5,000. The values of larger groups are binned first, 2,000 bins to where the kernel ends (200 per bandwidth for the normal one, 2,000 for the others), and each bin counts at the mean of its values. In 446 random mixtures of 5,001 to 100,000 values (normal, skewed, heavy tails, repeated values, constants, at different scales and offsets), the curves differed from Orange's by at most 4·10⁻⁵ of their height; the most that is possible is 5·10⁻⁴. The dots and lines end at the drawn outline, a straight line between two points of the curve; Orange computes the curve at each value again. For a group without rows, or with only one value, Orange also makes room at the value 0, and makes every place at least 1 wide, where the curves of times are 10⁻⁷ wide; this widget doesn't. It refuses a column with more than 1,000 values as subgroups.
- **Cloud Line Plot** draws the mean, the range and the standard deviation per group of up to 200 numeric features from `quantiles`, and with "Lines" a line for each row of a table with at most `MAX_POINTS` rows, which it fetches with just these columns. As in Orange, the range goes from the lowest to the highest value (the tooltip of Orange's widget says 10th to 90th percentile, which its code doesn't compute), and the deviation is the population's, so `sqrt((n − 1) / n)` times Group By's. Thick lines are drawn without smoothing, and points without a line to a neighbour are left out of the curves: Qt needs most of a minute for 20,000 smooth thick lines, and crashed on a path with many single points.
- **Cloud Bar Plot** draws a bar for each row, as Orange's Bar Plot, and so fetches the whole table, whose other columns are in the bars' tooltips. Above `MAX_POINTS` rows it draws nothing and its error names Cloud Group By: it never draws a sample or means of its own. Orange's widget draws the first 200 rows of a larger table without a message. Bars narrower than 4 pixels have outlines in their own colour, because Orange's white ones would cover them.
- **Cloud Mosaic Display** and **Cloud Sieve Diagram** draw a rectangle for each combination of values, from `contingency`. `widgets/cells.py` has their base class `OWCloudCellViewer`: the counts, the limit of `MAX_CELLS` (20,000) combinations, which take 0.6 s to draw, the selection of cells and the names of values, cut off or left out where Orange's lie on top of each other. `widgets/mosaic.py` divides the mosaic's square, and `protocol/contingency.py` has the χ² numbers of both sides (the machine's scores and the sieve). Numeric columns get the bins of Orange's `EqualFreq` with 4 bins, found on all rows, and the machine sends their limits: a selected cell is a filter with the same limits, lower end included, so its rows are the counted ones. In Cloud Mosaic Display, colours always belong to the value (Orange mixes them up for a column whose values are numbers in no order), rows without a value in the colouring column are a gray part of a cell (Orange gives their space to the last value), and the names of the third and fourth column are next to the part with the most room.
- **Cloud Heat Map** draws Orange's own heat map (`HeatmapGridWidget`) of what a `heat_map` job computes in one answer. See "Heat maps".
- **Cloud Scatter Plot** draws every point when the table has at most 20,000 rows (fetched whole with `GET /rows`), and otherwise the density on a grid (`histogram2d`, 100×100 by default); with a colour column, each cell takes the colour of its most common value, and gray if none of its rows has one. The Features input chooses the axes, such as the pair that is selected in Cloud Correlations. `TwoInputFeatures` in `widgets/viewer.py` does that here and in Cloud Sieve Diagram.
- **Cloud Linear Projection**, **Cloud Radviz** and **Cloud FreeViz** draw every point or the density in the same way, over coordinates that a projection gives. See "Projections".

On 1,000,000 rows (in-process machine and the local Docker machine) each viewer's first answer took under a second: Feature Statistics 0.9 s, Distributions 0.1–0.2 s, Box Plot 0.1 s, Violin Plot 0.2 s, Line Plot 0.4 s (8 features in 4 groups), Mosaic Display and Sieve Diagram 0.2 s (four columns coloured by a fifth: 0.3 s), Scatter Plot 0.2–0.3 s. A line over Cloud Line Plot selects among the million rows in 0.3 to 1.4 s, more for more rows. Of 20,000 rows, Cloud Bar Plot's bars take 0.2 s and Cloud Line Plot's lines 0.4 s (1.1 s with 200 features). Fitting a beta curve to 1M rows takes about 10 s (gamma 4 s, the others under 0.5 s), so stats requests wait up to 10 minutes.

#### Rankings of plots

"Find Informative Mosaics", "Score Combinations" and "Suggest Features" are Orange's own dialogs (`VizRankDialog` and its subclasses, which can be subclassed), with the scores from `score_plots` jobs. `widgets/vizrank.py` has what a new one needs: `JobRanking`, a mixin before Orange's dialog class, and `RankingViewer`, one for the viewer. A dialog gives the job's params (`job_params`), and `server/ops/plot_scores.py` has a class for each kind of plot (`PLOTS`, subclasses of `PlotScores` in `server/ops/combinations.py`) that goes through the combinations in the order of Orange's dialog and scores them.

- **Job after job:** Orange scores in a loop on a thread. Here that thread runs jobs of 1, 2, 4 and then 8 seconds, each from the first combination without a score on, and passes their scores to the dialog. So the ranking grows while the machine works, and Pause (or closing the dialog, new data, a lost connection) cancels the running job and loses only its scores. A job that reads the columns for longer also scores for longer (`READING_SHARE`), so that reading them again doesn't take most of the time.
- **Scores** of mosaics and sieves are Orange's p-values, to the last bits; equal ones are listed in Orange's order. On large tables many are 0 in Orange. `log10_tail` gives their logarithms instead, which are negative, so they come first and in the right order. In 30 random tables (7,440 combinations, with missing values, constant, equal and empty columns), all rankings were Orange's.
- **Order of the columns:** with a column that colours the mosaics, Orange orders the others with ReliefF, and so does the first job. That takes 7 s for a million rows and nine columns (17 s in Docker), can't be stopped, and two at once take nine times as long as one. So they run one after the other, and the worker remembers the orders: after Pause and Continue, the new job uses the one that the cancelled job began.
- **Projections** (`server/ops/projection_scores.py`) get Orange's scores too, from the nearest neighbours of all rows in the plot. Orange's dialog also uses all rows, and nothing here looks at fewer: a sample would give other scores and another best combination. Only ReliefF, which decides the order, compares the neighbours of 100 rows, as in Orange, and finds these among all rows. On tables with and without missing values, 3 and 4 columns and all placements, the scores were Orange's to the last bit (but for the rows that Orange's Radviz puts nowhere, see "Projections"). On a million rows (local Docker machine), the first score comes after 19 s, about 15 of them for the order, and then one every 3.5 to 6 s (on the Mac itself 1.2 to 1.6 s).
- **Many rows at one place:** columns with few different values put many rows at the same place in the plot. All of them are equally near, and which ones scikit-learn takes as the neighbours decides the score. It looks at every one of them for each row, so a combination of three columns with two values took 2.6 s for 100,000 rows, 39 s for 400,000 and would take some 4 minutes for a million. But what its search finds follows only from a row's place. So `projection_scores.py` searches once for each different place, and takes the row itself out of its neighbours as scikit-learn does. The scores of 4,800 combinations of 144 random tables (equal rows, few values, rounded values or none of it, also with missing values, but without rows that Orange's Radviz puts nowhere) were Orange's to the last bit, and a million rows at eight places take 0.4 to 0.8 s (on the Mac). Between parts of the search, a job looks whether it was cancelled, and stops within a second.
- **Without a score:** LDA fails for some combinations, for example with a constant column or one column for each category, and Radviz' cross-validation needs a class with three rows. Orange's ranking then stops. Here the job gives such a combination no score and says why (`NotScored`, and `failed` in the result), and the others are scored. The dialog says how many have none and for which reason, when the ranking is paused or done.
- **Limits:** the dialog lists the best `MAX_LISTED` (10,000) combinations, because each row of Orange's list costs 0.05 ms or more whenever it changes. Combinations with more than `MAX_CELLS` cells get no score.

On the 1,000,000 rows and ten columns of `examples/demo-data.csv.gz` (local Docker machine), all 45 pairs take 1 s, the 375 mosaics of up to four columns by residuals 2 s, and the 255 coloured by the target 19 s, 17 of them for the order.

#### Heat maps

The `heat_map` job (`server/ops/heat_map.py`) computes everything that Cloud Heat Map draws, a `HeatMap` (`protocol/heat_map.py`): the values, the groups of rows and columns, their trees and the annotations. `widgets/heat_map.py` draws it with Orange's `HeatmapGridWidget`, and what only changes the look (colours, legends, averages, labels of the columns) needs no job. The pictures and outputs were Orange's in 160 random combinations of options on six tables, with missing values, empty categories and merged rows.

- **Merged rows:** a table with more than `MAX_POINTS` rows or `MAX_VALUES` (5,000,000) values is always merged by k-means, from all rows. `server/ops/row_merging.py` does what Orange's widget does with "Merge by k-means" (missing values as averages, the best of five k-means++ runs with a fixed seed), but fits run by run, and each run in parts of some iterations, so that the job shows its progress and can be cancelled within seconds. The worker remembers the merged rows, and after a cancelled job also which runs were finished: another option costs no new k-means. As in Orange, merged rows aren't split, and both trees come from the clusters' centres.
- **The same clusters again:** the averages are summed in the order of Orange's imputation, because where rows are equally far from two centres, the last bit of an average led to other clusters than Orange's. Even so, scikit-learn's threads add up in no fixed order: 1 of 36 tables and numbers of clusters (whole numbers in 200 clusters) gave two different results in 40 fits. So nothing fits k-means a second time to find rows again.
- **Selections:** a selection of clusters is the filter `InClusters` (`protocol/recipes/row_clusters.py`), with the clusters' centres and the averages: a few numbers, so the step holds them itself. A row belongs to the nearest centre, and the machine counts the rows of each drawn row in the same way, so a selection has exactly the rows that the widget shows. `RowsInOrder` gives them in the order in which they are drawn, as Orange does. The workflow's selection comes back if the table has as many rows, and with merged rows if the clusters have the same sizes.
- **Orange's limits** for clustering hold for each picture: up to 25,000 rows or columns, and the optimal order of the leaves up to 1,000. Split rows and columns make at most `MAX_PARTS` (1,000) parts, which take 1.6 s to draw, and a column that colours the rows has at most `MAX_GROUPS` values, because Orange's legend takes 2 s for 1,000 values and 32 s for 5,000.
- **Different from Orange:** any categorical column can split or colour the rows (Orange offers only the target and metas). With clustered columns, a column without values is left out, and the widget says so (Orange then draws other columns under the names). Hidden features aren't drawn with merged rows either. The text of a cluster has the right number of rows that aren't shown (Orange counts the last one shown too).

On the 1,000,000 rows and eight numeric columns of `examples/demo-data.csv.gz` (local Docker machine, 8 CPUs), the first picture with 50 clusters takes 70 to 80 s, nearly all of it for the five k-means runs (this data has no clusters, so most runs go on to the 300th iteration). With 500 clusters it takes 11 minutes. 100,000 random rows with 200 columns take 76 s. A cancelled job ends within 2 s. Each further option takes 0.3 s, and a selection of six clusters (116,584 rows) is in Cloud Feature Statistics after 0.5 s. K-means needs 24 bytes per value and 170 per row, which the job checks first. Drawing 20,000 rows takes 0.2 to 0.5 s, and 2.5 s with a tree over all of them. Clustering 17,000 rows takes 18 s, and 20,000 need 6.7 GB.

#### Projections

A projection is a few numbers per column, a `Projection` (`protocol/projections.py`): the anchor's place, the scaling and what stands for a missing value. The machine finds them on all rows with Orange's own classes (the `project` job, `server/ops/project.py`), and PCA as for Cloud PCA, and both sides compute the coordinates from them. So the points of a small table and moved anchors need no job, the machine counts a density (`histogram2d` with `projection`), and the steps hold numbers instead of a model.

- **The widgets** subclass `OWCloudProjectionWidget` (`widgets/projections.py`), which finds, draws, colours and selects, and gives the outputs. Each one adds its columns, its options and how to find its projection. `ChosenColumns` in the same module is the list of columns and the ranking of Cloud Linear Projection and Cloud Radviz. `OWCloudPointsViewer` (`widgets/point_selection.py`) has the selection that they share with Cloud Scatter Plot.
- **Orange's graphs:** `widgets/projection_graph.py` has Orange's own graphs, which draw the anchors, the circle, the legend and the points. For a density they get no points, and the picture lies under the anchors.
- **Color regions:** Orange colours the area between the points from at most 1,000 of them, because its function takes seconds for more and stops the window meanwhile. `widgets/color_regions.py` calls the same function for all points, in the background and in several threads, for tiles of the picture: each pixel depends only on the points, so the picture is, bit for bit, the one that Orange's function gives for all points. 20,000 points take 0.9 s (8 CPUs). The picture of earlier points or colours goes at once, and the new one appears when it is ready.
- **Outputs:** `ProjectedColumns` (`protocol/recipes/projected.py`) adds the coordinates, with Orange's `ComputeValueProjector`, so a model that was trained on them predicts from tables without them. A rectangle on a density is the filter `InProjection` with the numbers of the projection that it was drawn on. So its rows stay selected when an anchor moves or FreeViz goes on.
- **The same as Orange's** on six of Orange's datasets, whole and with 5% missing values: LDA, PCA, Radviz and up to 10 iterations of FreeViz differed by at most 5·10⁻¹⁵, but for the direction of an axis.
- **Different from Orange:** only the chosen columns have to be usable, and sparse ones are read as numbers; Orange's widgets refuse a table with any sparse column. LDA, and FreeViz with a numeric target, leave out the rows without a target, where Orange stops with an error or doesn't move the anchors. "Suggest features" of Radviz also works on a table with a constant column. In Radviz, a row whose scaled values are all 0 is in the centre: Orange divides by 0 there without setting a result, and the row is wherever its memory says.

**FreeViz** runs Orange's `FreeViz.freeviz` one iteration at a time, in jobs of 0.5 to 4 seconds, and the widget draws the density after each. "Stop" cancels the running job and keeps the last one's anchors. Orange computes the force between each two rows and refuses more than 10,000 rows. `PairForces` (`server/ops/pair_forces.py`) replaces that part. Up to `EVERY_PAIR` (10,000) rows it adds up each pair too, in several threads. The gradients were Orange's within 10⁻¹¹. Of more rows, it computes the pairs of near rows, and the forces between far groups from series over all their rows (the fast multipole method). Nothing is sampled, but it isn't exact to the last digit, and the widget and its help page say so:

- With 30,000 rows (2 to 40 classes or a numeric target; normal, heavy-tailed and repeated values), the gradients differed from the exact ones by at most 1.5·10⁻⁵ of the largest, and with gravity by at most 3.5·10⁻⁴.
- Whole optimizations of 3,000 rows in both ways ended at the same anchors within 2·10⁻⁶. With gravity they differed by up to 0.05. Orange's method then ends in a cycle, and the last bits decide where it stops: with each pair, a change of the data by 10⁻¹² moved the end by up to 0.015.
- With 1,000,000 rows, the forces on 1,500 of them, added up over each pair, differed by at most 1.1·10⁻⁵ of the largest.

An iteration of 100,000 rows takes 0.67 s, one of 1,000,000 about 6 s (12 s with gravity; local Docker machine, 8 CPUs). 100,000 rows of `examples/demo-data.csv.gz` came to rest after 561 iterations in 6 minutes. The million didn't in an hour: after 622 iterations an anchor still moved by 0.009 in ten iterations (rest is 0.0001), and this only halved in about 340 iterations. At that rate the end is some 2,000 iterations, or 4 hours, away. This is an estimate; no run of a million rows was taken to its end.

**Outliers** make it slower, but take no more memory. All groups of the tree have as many rows, so a group with a row far out is large and near most other groups: 30 values of 10,000 among a million rows from a normal distribution make four times as many pairs of near groups, and an iteration takes 13 instead of 6 s (30 instead of 13 s with gravity, and a minute with rows from a Cauchy distribution). Each thread goes through the pairs depth first and has a fixed number of them at a time, so with every kind of data that was tried, a million rows took at most 0.65 GB on Linux and 1 GB on the Mac, of the 1.3 GB that the job checks for the forces before it starts. The results are the same bits with any number of threads. An iteration that is cancelled stops within a second.

An array of more than 128 KB costs a Linux worker new memory each time (`MALLOC_TRIM_THRESHOLD_`, which Dask sets), a third of the time of an iteration. So the near pairs reuse their arrays. Products of matrices are computed in parts of at most 2¹⁸ multiplications, because OpenBLAS starts threads of its own for larger ones, and these wait for ours.

On 1,000,000 rows (local Docker machine, 8 CPUs), Cloud Linear Projection shows its first plot after 0.5 s, PCA of six columns after 1.1 s, and Cloud Radviz its first one after 1.0 s and after an anchor was moved 0.5 s. A rectangle is counted in 0.4 s. A job for 5 columns takes 0.3 s, for 40 columns 1.4 s.

#### Silhouettes

**Cloud Silhouette Plot** (`widgets/owcloudsilhouetteplot.py`) adds the silhouettes to the table as a step, the recipe `SilhouetteColumn` (`protocol/recipes/silhouette.py`), and draws that column. `protocol/silhouettes.py` computes them, also for Cloud k-Means, always from all rows. The numbers are those of scikit-learn's `silhouette_samples` with the distances of `Orange.distance`, also between missing values. How long that takes depends on the distance:

- **Manhattan** and **Cosine** are exact for any number of rows, because the sum of a row's distances to a cluster doesn't need the distance to each of its rows. A Manhattan distance adds up over the columns, and in one column the sums for all rows follow from the sorted values and their running totals. The cosine distance is half the squared distance between the rows scaled to length 1, and squared distances to a cluster add up from the distance to its mean.
- **Euclidean** distances have no such sum, so each two rows are compared, part by part in all threads. The parts reuse their memory: getting new memory for each took about half of the time on Linux. Up to `EXACT_ROWS` (100,000, a setting of the widget) the silhouettes are exact.
- Above that, Euclidean silhouettes are **simplified**: from the distances to the clusters' centres instead of those to their rows. The centre is the mean of the cluster's rows, the point with the smallest sum of squared Euclidean distances to them. Orange's Euclidean distances are distances between points also where values are categorical or missing: the values of a categorical column are the corners of a simplex, and a missing value is the column's mean, with a direction of its own as long as the standard deviation. So the mean has the average of each number and the share of each category, and the test computes the same numbers from Orange's distance matrix alone (the squared distance to the mean of some rows is the mean squared distance to them, less half the mean squared distance between them). Without categories and missing values, this is exactly Cloud k-Means's simplified silhouette.
- The column's name says which of the two it has, `Silhouette (…)` or `Simplified silhouette (…)`, and so do the plot, the average and a message.
- **Distances of Cloud Distances** are the other thing that the Data input takes, as Orange's widget takes a matrix. The step names the matrix by its object ID, and `derive` puts the matrix in its place (`with_objects`). The table with the silhouettes can't be made again without the matrix, so it stays in memory (`repeatable = False`).

A table with at most `MAX_POINTS` rows gets Orange's own `SilhouettePlot`, a bar for each row (20,000 bars take about half a second to draw). A larger one gets the outline of these bars (`ProfilePlot` in `widgets/silhouette.py`), from the machine's `distribution` in 400 bins of 0.005 from -1 to 1 (`thresholds`), so it is exact at the bins' edges. A selection there is a range of bins in a cluster, and goes on as Orange's filters for the cluster and the range, without the upper edge. So it has exactly the rows that were counted.

**Different from Orange:** features with infinite values are refused (Orange's silhouettes are then 0 or meaningless, without a message), and so are features without any value (Orange's are 0 for all rows). Where there are no silhouettes, the column has missing values (Orange's has `None`). For columns whose values are far from 0 but close to each other, such as times within a minute, the Euclidean distances are more exact than Orange's, which lose these differences to rounding. The same holds for Cosine: with values around 10⁹ that differ by about 1, silhouettes computed with 50 digits differed by at most 2·10⁻⁷ from the widget's, and by up to 1.5 from Orange's. As in Orange, a sparse table's categorical columns count as numbers, and its rows with only zeros are at a cosine distance of 1 from all others.

On the 1,000,000 rows, eight numeric columns and a categorical one of `examples/demo-data.csv.gz` (local Docker machine, 8 CPUs), after Cloud k-Means with four clusters, the plot is there after 1.4 s with Euclidean (simplified; 0.5 s on the machine), 1.5 s with Cosine and 3.1 s with Manhattan distances. A selection of 131,182 rows takes 0.1 s. Exact Euclidean silhouettes of 100,000 of the rows take 15 s, those of 20,000 rows 0.7 s, and a cancelled computation stops within a second. With 100 clusters, the silhouettes of a million rows with eight columns take 1 s (simplified), 2 s (Cosine) and 41 s (Manhattan).

#### Selections

What the user selects in Cloud Data Table, Cloud Distributions, Cloud Box Plot, Cloud Violin Plot, Cloud Line Plot, Cloud Bar Plot, Cloud Mosaic Display, Cloud Sieve Diagram, Cloud Heat Map, Cloud Scatter Plot, Cloud Linear Projection, Cloud Radviz, Cloud FreeViz, Cloud Silhouette Plot, Cloud Self-Organizing Map, Cloud Venn Diagram, Cloud Distance Matrix or Cloud Distance Map goes on as cloud tables, as from Orange's widgets: "Selected Data", and "Data", all rows with Orange's column "Selected". (Cloud Pivot Table has only the first, as "Filtered Data".) `widgets/selection.py` has what these widgets share, and new viewers use it too.

- **The outputs are recipes** (`protocol/recipes/selection.py`): `SelectedRows` keeps the rows of a list of *marks* `(group, filter)`, applied in order (group 0 takes rows out), and `AnnotatedRows` adds columns made from marks. What a plot shows as a region (a bar, a box, a cell, a rectangle, a range of a violin's values or of a cluster's silhouettes) is one of Orange's own filters on the columns shown. Rows picked one by one (in the table, the points of a small scatter plot, or bars) are `RowsAt`: ranges of positions in the table that the widget showed, in its own order or sorted by a column, so "all rows" of a million is one range. `RowsAtOrder` does the same in the order of a clustering that stays on the machine (Cloud Distance Map). In Cloud Line Plot the user draws lines, and `Crossing` keeps these with the features under them: the machine finds the rows whose own lines they cross, with the arithmetic of Orange's widget, also in tables whose lines can't be drawn. The machine applies them to all rows, and gets the same rows when it computes the table again.
- **Nothing waits for the machine** (except in Cloud Venn Diagram, see there): the recipes know their result's domain, so `recorded()` (`data/remote_table.py`) makes the output at once, and the machine computes it when a widget after it needs it. `SelectionOutputs` sends an output only if it changed, because every widget after it would compute again.
- **A widget with a selection** subclasses `OWCloudSelectionViewer`, saves the selection as plain values and gives `selected_table()` and `annotated_table()`. A widget with other outputs than these gives them in `output_tables()`. `BarSelection`, `clicked`, `group_change`, `set_change` and `RowSelection` say what clicks, drags and the modifier keys do to a selection, as in Orange's widgets.
- **Saved selections** come back when the same data arrives: with the context of the chosen columns in Cloud Distributions, Cloud Box Plot, Cloud Violin Plot, Cloud Mosaic Display and Cloud Sieve Diagram, over the same features in Cloud Line Plot, and in the first table with as many rows (and the columns that the selection needs) in Cloud Data Table, Cloud Bar Plot, Cloud Scatter Plot, the projections and Cloud Silhouette Plot. In Cloud Distance Matrix and Cloud Distance Map they come back for distances between as many rows or columns, in the map also in the same order. In Cloud Self-Organizing Map they come back for a map of as many rows with the same cells and the same start.
- **Sorted tables:** rows that were selected in one order can't be named in another one without the data. So `RowSelection` keeps a layer per order, and Cloud Data Table asks the machine which rows of a page are selected (from the "Data" table) when the order has changed since.

Three things differ from Orange, where its widgets give wrong rows: in Cloud Distributions' "Data", a row without a value has no "Bin" (Orange's code is outside the column's values), in Cloud Box Plot the box of the rows without a group selects just these (Orange's selects the value's rows in all groups), and in Cloud Violin Plot without subgroups, a second range with Shift replaces the first one (Orange's draws only the second, but keeps the rows of both).

A selection that a widget uses is a derived table on the machine. When they fill its memory, those unused longest go (see "Cloud tables"). Cloud Feature Statistics shows a selection of 900,000 of the 1,000,000 rows of `examples/demo-data.csv.gz` in 2 s on the local machine, about as long as it needs for the whole table.

## Demo workflow

`examples/local-demo.ows` shows the whole stack on the local machine:

- Cloud File → Cloud Test & Score ← Random Forest and Logistic Regression → ROC Analysis: 5-fold cross-validation of both learners on all rows, on the machine; the Evaluation Results come back for Orange's own ROC Analysis.
- Cloud File → Cloud Learner ← Logistic Regression → Cloud Predictions → Cloud Data Table: the model is trained and kept on the machine, predicts every row there, and Cloud Data Table shows pages of the predictions.

Its data isn't in the repository. Make it first; it's a synthetic table of 1,000,000 rows (eight numeric columns `x1`–`x8`, a categorical `group` and the target `outcome`), about 24 MB gzipped, written next to the workflow as `examples/demo-data.csv.gz` (git-ignored):

```sh
.venv/bin/python scripts/make-demo-data.py              # --rows and --out change the size and place
scripts/run-orange.sh examples/local-demo.ows
```

Then click "Cloud settings…" in any Cloud widget and start the local machine. Cloud File loads the file as soon as the machine is connected (a relative path in Cloud File is relative to the workflow's folder), and everything after it runs by itself. The workflow saves only the file's path and its column roles (`outcome` is the target), no connection settings.

On the local machine (8 CPUs, 7.7 GiB), with the machine already running, the whole workflow takes a little over a minute: Cloud File uploads and loads the file in about 4 s, Cloud Test & Score cross-validates both learners in about 45 s (AUC about 0.83 for the random forest and 0.77 for logistic regression), Cloud Learner trains in about 1 s and Cloud Predictions predicts and scores all rows in about 4 s. The Evaluation Results of two learners on 1M rows are about 64 MB, below the 100 MB that needs a confirmed download, so ROC Analysis gets them without asking.

`tests/test_demo.py` checks the workflow file and runs the same operations through the API on a small table.

On Google Cloud, with a Small machine (`e2-standard-4`, 4 vCPUs) in `us-central1`, the workflow takes about two and a half minutes after the machine is connected (Cloud Test & Score about 1 min 40 s), and starting the machine takes 75–90 s. [gcp-checklist.md](gcp-checklist.md) has the manual test steps on Google Cloud, and `TestRealDemo` in `tests/test_demo.py` (with `ORANGE3_CLOUD_GCP_VM_TESTS=1`) runs the workflow there, waits for the idle shutdown and checks that nothing is left.

On AWS, with a Small machine (`m7i.xlarge`, 4 vCPUs) in `us-east-1`, starting the machine takes about a minute, and the workflow about two minutes after the machine is connected: Cloud Test & Score computes for about a minute, and its 64 MB of evaluation results download in 20–40 s on a connection that reads `us-east-1` at 2–3 MB/s. Orange's canvas updates one widget at a time, so Cloud Learner waits for that download. In one run of three the download took 2.5 minutes instead, as once on Google Cloud; it didn't happen again. [aws-checklist.md](aws-checklist.md) has the manual test steps on AWS, and `TestRealAwsDemo` in `tests/test_demo.py` (with `ORANGE3_CLOUD_AWS_VM_TESTS=1`) runs the workflow there and waits for the idle shutdown, then checks that a machine stopped while Orange was closed stays `stopped` until Orange opens again and deletes it, and that nothing is left.

On Azure, with a Small machine (`Standard_D4s_v6`, 4 vCPUs) in `eastus`, starting the machine takes about a minute and a half (cloud-init installs Docker first), and the workflow a little over two minutes after the machine is connected: Cloud File uploads the file to the storage account and loads it in under 30 s, Cloud Test & Score computes for about a minute, and its evaluation results download in under a minute. After the idle timeout the machine deallocates its own VM, and the session notices within a minute and deletes it. [azure-checklist.md](azure-checklist.md) has the manual test steps on Azure, and `TestRealAzureDemo` in `tests/test_demo.py` (with `ORANGE3_CLOUD_AZURE_VM_TESTS=1`) runs the workflow there, waits for the idle shutdown, checks that the VM deallocated itself before the session deleted it, and that nothing of the machine is left; `test_real_machine_deallocates_itself` in `tests/test_azure_provider.py` checks a machine that stops while Orange is closed.

`examples/higgs-demo.ows` is the larger demo: Cloud File makes the machine download the HIGGS dataset (11 million rows, a 2.6 GB `.csv.gz`) from its URL, and Cloud Test & Score cross-validates Random Forest and Logistic Regression on all rows. It needs a cloud machine (Medium or larger); [demo-higgs.md](demo-higgs.md) has the steps and the timings against a laptop, and `TestRealHiggs` in `tests/test_demo.py` (with `ORANGE3_CLOUD_GCP_HIGGS=1`) runs it on Google Cloud in about 22 minutes.

`examples/taxi-demo.ows` is the demo on data most people know: every yellow taxi trip in New York City in 2025 (48.7 million), which Cloud File reads from the TLC's twelve monthly Parquet files with one URL pattern. Orange's own Feature Constructor, Select Rows and Select Columns change the data in four branches, and Cloud Distributions, Cloud Scatter Plot, Cloud Box Plot, Cloud k-Means and Cloud Test & Score look at it and model it. `examples/taxi-demo-january.ows`, for a Small machine, is the same workflow with January's file as Cloud File's URL, and the workflow's column settings kept for it (Cloud File keeps them only for the URL they were made for); `test_january_workflow_is_the_same_on_one_month` checks that their widgets, links and settings are the same apart from that, so change both together. [demo-taxi.md](demo-taxi.md) has the steps, the timings against a laptop and screenshots; `TestTaxiWorkflow` in `tests/test_taxi_demo.py` runs the workflow on two months of made-up trips on the in-process machine, and `TestRealTaxi` (with `ORANGE3_CLOUD_TAXI=gcp`, `aws` or `azure`) runs it on a cloud machine: the whole year on a Medium machine on Google Cloud, January on a Small machine on AWS and Azure.

`examples/taxi-flat-fare.ows` is the demo of the widgets for samples, groups and selections, on the same trips: Cloud Data Sampler, Cloud Scatter Plot, whose selected line at $70 becomes the target of a tree in Cloud Learner, Cloud Group By and Cloud Pivot Table. It has no Feature Constructor, so it opens without a security warning. Its selection is a rectangle in the settings of Cloud Scatter Plot, which takes it only for a table of 100,000 rows, the size of the sample. Tree Viewer saves the columns of the model that it shows, which cause a security warning: remove the link to it before you save the workflow, and connect it again. `tests/test_taxi_flat_fare.py` checks the file, runs the workflow on made-up trips, and with `ORANGE3_CLOUD_TAXI=gcp` on the whole year on Google Cloud (`TestRealFlatFare`, about four minutes; `ORANGE3_CLOUD_TAXI_MACHINE=e2-standard-4` for a Small machine). [demo-taxi.md](demo-taxi.md#a-second-look-what-is-the-line-at-70) has what it shows.

## Run the API server directly

The server that runs on the cloud machine can also run straight from `.venv`, which is handy for trying the API:

```sh
export ORANGE3_CLOUD_TOKEN=$(openssl rand -hex 32)
.venv/bin/python -m orangecontrib.cloud.server --port 8443
curl -H "Authorization: Bearer $ORANGE3_CLOUD_TOKEN" http://127.0.0.1:8443/v1/info
```

The token comes from the `ORANGE3_CLOUD_TOKEN` environment variable, or from `--token`, which other users of the computer can see in the process list. `--tls-cert cert.pem --tls-key key.pem` serves HTTPS. Jobs run on a local Dask cluster that the server starts: one worker process with a thread per CPU and a memory limit of the machine's memory minus a small reserve; `--worker-threads 2 --worker-memory 2GB` makes it smaller. `POST /v1/shutdown` stops the server, and so do the idle timeout and the maximum lifetime (`--idle-timeout`, `--max-lifetime`, in seconds; `0` turns them off). Run `python -m orangecontrib.cloud.server --help` for all options.

## Tests

The tests are a few smoke tests in `tests/`. The style check is [Ruff](https://docs.astral.sh/ruff/), and [Import Linter](https://import-linter.readthedocs.io/) checks which modules may import which (the architecture rules in [AGENTS.md](../AGENTS.md)). Both are configured in `pyproject.toml` and installed with the `dev` extra, like pytest. From the repository root:

```sh
.venv/bin/ruff check .
.venv/bin/ruff format --check .     # .venv/bin/ruff format . fixes it
.venv/bin/lint-imports
QT_QPA_PLATFORM=offscreen .venv/bin/pytest
```

Ruff also checks the size of functions (complexity at most 12, at most 6 arguments) and that errors aren't swallowed. A broad `except Exception` is allowed only at a boundary that reports the error (the job runner, API handlers, widget callbacks), marked `# noqa: BLE001 - <why>`. The import contracts name their few exceptions (`ignore_imports`), each with its reason.

`QT_QPA_PLATFORM=offscreen` lets the tests that create Orange widgets run without opening windows. On macOS you can leave it out.

The test files share nothing (random ports, private settings and state folders), so they can run in parallel, each file in one process. `pytest -n 4 --dist loadfile` takes less than half the time. CI does the same with a process per CPU.

Slow tests, such as loading a table of a million rows and checking its memory use, are marked `slow` and skipped by default (CI skips them too). Run them with:

```sh
.venv/bin/pytest -m slow -s
```

CI (`.github/workflows/ci.yml`) runs the same checks on Ubuntu on every pull request and every push to a branch, with Python 3.11 and Orange 3.40.0, the oldest versions the add-on supports, so code that needs newer ones fails there. Two kinds of push don't start it, because the same checks run anyway: those to Dependabot's branches (their pull requests run them) and version tags (the release workflow runs them). To reproduce CI locally, use a throwaway venv outside the repository:

```sh
uv venv --python 3.11 /tmp/venv311
VIRTUAL_ENV=/tmp/venv311 uv pip install orange3==3.40.0 PyQt6 -e ".[dev,server]"
/tmp/venv311/bin/ruff check . && /tmp/venv311/bin/ruff format --check . && /tmp/venv311/bin/lint-imports && QT_QPA_PLATFORM=offscreen /tmp/venv311/bin/pytest
```

Qt on Ubuntu also needs a few system libraries even when it runs offscreen: `libegl1`, `libgl1`, `libxkbcommon0`, `libfontconfig1` and `libdbus-1-3`.

A daily check (`.github/workflows/daily.yml`, or by hand with `gh workflow run daily.yml`) runs the tests with the newest Orange release, and the newest versions of the packages it needs, on the newest Python it has wheels for. It tests `main` and the add-on's latest release, which is what users have:

- **Only the release fails:** `main` has the fix already, so publish a release.
- **Both fail:** the add-on needs a fix first.

The check installs everything anew, without the cache of packages that CI uses. Packages without a wheel for the newest Python are built in the run, and openTSNE builds itself for the CPU it is built on (`-march=native`): on a runner with an older CPU, a build from the cache crashes with an illegal instruction (`SIGILL`).

Failed tests get a second try. `scripts/daily-check.py` reports what still fails in an issue "Breaks with Orange X.Y": it opens the issue or, if it is open, comments on it, but only with failures that the issue doesn't list yet. The issue is assigned to the repository's owner, so GitHub notifies them of it and of each comment, by e-mail if their [notification settings](https://github.com/settings/notifications) say so. A scheduled run fails only when it reports something (or can't look up the versions to test), so a known problem doesn't fail it every day; the failed test job is marked in every run, and a run started by hand fails whenever a test does. Keep the issue open until the problem is fixed and released: once it's closed, the next failure opens a new one.

Some of the add-on's code follows Orange's own code, because Orange's widgets can't be subclassed or need Qt: the Cloud widgets made from Orange's (Cloud Discretize, Cloud Categories, Cloud Create Class, Cloud Rank, Cloud Purge Domain, Cloud Concatenate, Cloud Data Sampler, Cloud Randomize, Cloud Unique, Cloud Group By, Cloud Pivot Table, Cloud Impute, Cloud Melt, Cloud Transpose, Cloud Aggregate Columns, Cloud Split, Cloud Merge Data, Cloud Select by Data Index, Cloud Create Instance, Cloud Data Info, Cloud Save Data, Cloud Venn Diagram, Cloud PCA, Cloud Correlations, Cloud Correspondence Analysis, Cloud Outliers, Cloud Neighbors, Cloud DBSCAN, Cloud Louvain Clustering, Cloud Manifold Learning, Cloud Self-Organizing Map, Cloud Parameter Fitter, Cloud Permutation Plot), the viewers' selections, their dialogs that rank plots, Cloud Heat Map, the projections, Cloud Silhouette Plot and the distances of its silhouettes, Cloud Distance Matrix and Cloud Distance Map, the header rows of saved files, the recipes in `protocol/recipes/`, the `rank`, `score_plots`, `heat_map`, `project`, `pca`, `correlations`, `outliers`, `neighbors`, `manifold`, `som`, `som_colors`, `evaluate`, `validate` and `permute` jobs and the machine's stand-ins for classes of Orange's widget modules. `tests/test_orange_copies.py` names the Orange functions and classes each copy follows, with a fingerprint of their source in the Orange version the copies follow (3.41; older versions aren't compared). When a newer Orange changes one, the test fails in the daily check and names the copy: update it, then record the new fingerprints with `python tests/test_orange_copies.py`. Dependabot (`.github/dependabot.yml`) proposes updates to the GitHub Actions, the Python dependencies and the machine image's base every week.

## Baseline benchmark

`scripts/baseline.py` measures where Orange on one computer reaches its limits. It generates synthetic CSV files (30 numeric columns and a class) of 1, 5 and 20 million rows in a temporary folder, and runs two operations with Orange's own library on each: loading the file the way the File widget does, and Random Forest with 5-fold cross-validation. Each operation runs in a child process, which records its time and peak memory and is stopped after 30 minutes or when memory runs out. An operation that fails at one size isn't tried at bigger sizes, and the generated files are deleted at the end.

```sh
.venv/bin/python scripts/baseline.py --out results.json
.venv/bin/python scripts/baseline.py --sizes 10k --timeout 60   # quick check
```

Run `scripts/baseline.py --help` for all options. The 20-million-row file needs about 5 GB of free disk space.

`--backend cloud` runs the same operations on a cloud machine through the add-on. The script starts the machine at the first operation and deletes it at the end. `load` loads the file with the machine's loader, and `rf_cv` evaluates the same learner on the loaded table with an `evaluate` job, whose folds run in parallel. The cloud files have plain CSV headers, only the column names, and the class column is set when loading. The time is the job's run time on the machine. The peak memory is the most memory in use on the whole machine during the job, sampled from `GET /v1/info`. The cost is the run time multiplied by the machine's hourly price. On Google Cloud the files go to the project's bucket first. With `--data-dir`, the generated files are kept, so a second run reuses them and their uploads. `--delete-uploads` deletes the uploads at the end.

```sh
# Google Cloud: the project and zone from the environment, else from the Cloud settings
ORANGE3_CLOUD_GCP_PROJECT=... ORANGE3_CLOUD_GCP_ZONE=... .venv/bin/python scripts/baseline.py \
    --backend cloud --provider gcp --machine-type n2-standard-16 --data-dir ~/baseline-data
.venv/bin/python scripts/baseline.py --backend cloud --provider local --sizes 20k   # local Docker
```
