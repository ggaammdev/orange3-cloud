# Google Cloud checklist

Manual steps to check the whole add-on on a real Google Cloud project: setup, a machine, the demo workflow, the idle shutdown and the cleanup. Run them before a release, and after changes to the Google Cloud provider, the machine image or the bootstrap.

Use a project meant for testing, with billing enabled. The Small machine (`e2-standard-4`, about $0.15 an hour in `us-central1`) is enough, and one pass costs a few cents.

Steps 1–3 and 5 are also automated, without the windows: `TestRealDemo` in `tests/test_demo.py` opens the workflow as Orange's canvas does, starts a Small machine from the Cloud settings dialog with a 3-minute idle timeout, waits for every widget, then waits for the machine to stop by itself and checks that no VM, disk or firewall rule is left. It takes about 9 minutes:

```sh
set -a; source .orange3-cloud-dev.env; set +a
ORANGE3_CLOUD_GCP_VM_TESTS=1 .venv/bin/pytest tests/test_demo.py -k test_demo_on_gcp -s
```

Step 4 is automated too: `TestRealGoogleSaving` in `tests/test_real_saving.py` starts a Small machine, sends a table of about 200 MB up with Cloud Upload and back with Cloud Download, and compares the two exactly. Cloud Save Data then saves a small table with every column type and the demo's 1,000,000 rows in each format, compressed and not, in the add-on's storage and in another folder; Cloud File loads each file again, and every value is compared. It also replaces, refuses and cancels a save. In the end it checks that nothing of the machine and none of its files are left (about 11 minutes):

```sh
ORANGE3_CLOUD_GCP_VM_TESTS=1 .venv/bin/pytest tests/test_real_saving.py -k RealGoogleSaving -s
```

The taxi demos are automated in the same way: `TestRealFlatFare` in `tests/test_taxi_flat_fare.py` runs `examples/taxi-flat-fare.ows` on a year of trips (about 4 minutes on a Medium machine, about $0.04; also on a Small one, with `ORANGE3_CLOUD_TAXI_MACHINE=e2-standard-4`), and `TestRealTaxi` in `tests/test_taxi_demo.py` runs `examples/taxi-demo.ows` (about 40 minutes, $0.45 to $0.60). `ORANGE3_CLOUD_TAXI_SCREENSHOTS=<folder>` saves pictures of the widgets:

```sh
ORANGE3_CLOUD_TAXI=gcp .venv/bin/pytest tests/test_taxi_flat_fare.py -k on_cloud -s
```

## Before you start

- Orange with the add-on from a source checkout (`scripts/dev-setup.sh`), and the `gcloud` tool.
- A development version uses the private development image `:dev` in the project's Artifact Registry (see "Development images" in [dev.md](dev.md)). Make sure the image of the commit you test has been pushed, or set `ORANGE3_CLOUD_GCP_IMAGE` to a `:dev-<sha>` tag.
- The demo data: `.venv/bin/python scripts/make-demo-data.py` writes `examples/demo-data.csv.gz` (1,000,000 rows, about 24 MB).
- Keep these commands at hand to see what is in the project (put your project in `PROJECT`):

  ```sh
  gcloud compute instances list --project=$PROJECT --filter=labels.orange3-cloud=true
  gcloud compute disks list --project=$PROJECT --filter=labels.orange3-cloud=true
  gcloud compute firewall-rules list --project=$PROJECT --filter=name=orange3-cloud-https
  ```

  All three should list nothing before you start.

## 1. Setup

1. `scripts/run-orange.sh examples/local-demo.ows`. The widgets say they aren't connected to a cloud machine.
2. Click "Cloud settings…" in any Cloud widget and choose **Google Cloud**.
   - [ ] The page shows the `gcloud` tool and your account. Without a sign-in, "Sign in with Google" opens Google's page in the browser and the account appears afterwards. While it waits, "Cancel sign-in" stops it ("Sign-in cancelled.").
   - [ ] Project, region and zone list your projects and the project's zones. Choose the test project.
   - [ ] "Machine size" lists the sizes the zone offers, each with an hourly price. Choose **Small (testing)**.
   - [ ] The setup check passes (one line). On a project that isn't ready, it lists exactly what's missing, with links.
3. Set "Stop when idle for" to **5 min**.

## 2. Start

1. Click **Start**.
   - [ ] The dialog shows the machine's progress: creating the firewall rule, creating the machine, downloading the machine image, installing Python and your packages, starting the server.
   - [ ] It connects in about one and a half minutes. "Price" shows about $0.15/h, and "Stops in" counts down the idle time.
2. In the Google Cloud console or with `gcloud`:
   - [ ] one VM `orange3-cloud-<id>`, `e2-standard-4`, labels `orange3-cloud=true` and `orange3-cloud-session=<id>`, network tag `orange3-cloud`,
   - [ ] the firewall rule `orange3-cloud-https` allows only TCP 8443 and only from your public IP address (`/32`).

## 3. The demo workflow

Cloud File starts as soon as the machine is connected, and the rest of the workflow follows by itself.

- [ ] **Cloud File:** the first time, it asks before creating the project's storage bucket. It uploads the file to the bucket (with progress) and loads 1,000,000 rows on the machine. Loading the workflow again doesn't upload the file again.
- [ ] **Cloud Test & Score:** 5-fold cross-validation of Random Forest and Logistic Regression on all rows. AUC about 0.83 and 0.77. The status line says how long it took and what it cost ("Cost about $… at $0.15/h.").
- [ ] **ROC Analysis** (Orange's own widget) draws both curves.
- [ ] **Cloud Learner** trains Logistic Regression on the machine, and **Cloud Predictions** predicts all rows.
- [ ] **Cloud Data Table** shows 1,000,000 rows with the predictions; paging works.
- [ ] No widget shows an error. "Cost so far" in the dialog has grown, with the jobs' share in brackets.

## 4. Upload, download and save

With the machine from step 2 still running. The test in the introduction does all of this with every format and larger tables.

1. Connect Orange's **Datasets** (Heart Disease) to **Cloud Upload**, that to **Cloud Download**, and that to a **Data Table**.
   - [ ] Cloud Upload sends the table to the project's bucket ("Uploaded to gs://…"), and Data Table shows the same rows and columns as a Data Table connected to Datasets.
2. Connect a **Cloud Save Data** to the Cloud File of the demo and click **Save**.
   - [ ] The widget says "Saved to gs://…/uploads/saved/demo-data.tab", with the size and the time. In a new Cloud File, this address loads 1,000,000 rows with the same columns.
   - [ ] The same with CSV and Parquet, with "Compress (.gz)", and with "Another place in Google Cloud storage", such as `gs://<bucket>/checklist/`.
   - [ ] With "This computer", Orange's File widget opens the file.
3. Click **Save** again, then **Save** in a second Cloud Save Data with the same name and format.
   - [ ] The first widget replaces its own file without a question. The second one asks; after "No", it says "The file wasn't saved." and the file has the time of before.
4. Type another file name, click **Save**, and click **Cancel** while the status line says "Sending the file".
   - [ ] The widget says "The file wasn't saved." There is no file with this name.

## 5. Idle shutdown

Leave the workflow alone. Don't click anything in the Cloud widgets.

- [ ] Within about two minutes after the idle timeout has passed since the last job, the dialog says "The machine stopped: idle for longer than the idle timeout." and the widgets say they aren't connected.
- [ ] The three `gcloud` commands above list nothing: the add-on deleted the stopped VM, its disk and the firewall rule.

If Orange was closed when the machine stopped, the VM is stopped but not deleted. Opening Orange again finds it stopped and deletes it; "Delete them…" in the dialog does the same for any machine left behind.

## 6. Stop

1. Start the machine again and wait until Cloud File has loaded.
2. Close Orange and open it again with the workflow.
   - [ ] It reconnects to the same machine, and the widgets work without starting a new one.
3. Click **Stop**.
   - [ ] The dialog says the machine is stopped within about a minute, and records its cost.
   - [ ] The three `gcloud` commands list nothing.

## 7. Clean up

- [ ] In Cloud File, "Uploaded files…" lists the demo file, the uploaded table and the saved files; delete them, and those in the `checklist` folder in the cloud's console. The bucket stays, empty, for next time (an empty bucket costs nothing).
- [ ] The three `gcloud` commands list nothing.

## What to expect

Measured on a Small machine in `us-central1`, with the demo's 1,000,000 rows:

| Step | Time |
|---|---|
| Start to connected | 75–90 s: creating the firewall rule and the VM ~20 s, booting ~20 s, downloading the machine image ~13 s, installing Python and the packages ~16 s |
| Cloud File (upload and load) | about 15 s, plus the upload on your connection |
| Cloud Test & Score | about 1 min 40 s (both learners, 5 folds, all rows) |
| Cloud Learner and Cloud Predictions | about 2 s and 7 s |
| Whole workflow after connecting | about 2.5 min |
| Cloud Upload and Cloud Download, 800,000 rows (207 MB in memory) | about 25 s up, depending on your connection, and 15 s down |
| Cloud Save Data, 1,000,000 rows to storage | 6–9 s as text, 14 s compressed, 4–6 s as Parquet; Cloud File loads it again in 3–7 s |
| Cloud Save Data, a CSV file of 231 MB | 13 s |
| Idle shutdown noticed | 1.5–2.5 min after the idle timeout |
| Stop | about 1 min |
| Cost of one pass | about $0.02 |
