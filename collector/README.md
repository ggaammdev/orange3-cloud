# The usage statistics' collector

A small web service that takes orange3-cloud's anonymous usage statistics and adds them to two BigQuery tables. It is run by the add-on's developer, and users of the add-on don't need it.

**No released version of the add-on sends anything to it yet.**

## What it takes

`POST /v1/usage` takes one JSON message of at most 16 kB. There are two kinds, defined in [`orangecontrib/cloud/protocol/usage.py`](../orangecontrib/cloud/protocol/usage.py), the file that the add-on uses too:

- `day`: that the add-on was used on a day, whether for the first time this week, this month or ever, with the versions of the add-on, Orange, Python and the operating system.
- `summary`: what one Orange session used: which Cloud widgets, clouds and machine sizes, the size of the largest table as a range, how machines stopped, and the error codes that came.

There is no ID in them, and nothing that connects two messages. The collector refuses unknown fields, and names that don't fit a strict pattern, so that no file name, path or other text gets in.

| Answer | Meaning |
|---|---|
| 204 | stored |
| 413 | larger than 16 kB |
| 422 | not one of the two messages |
| 429 | 50,000 messages were stored today (UTC) |
| 503 | BigQuery didn't take it |

The count of the day is kept in memory, so it starts again when Cloud Run restarts the service. `GET /health` answers if the service runs.

## What it keeps

- The fields of the message and the date in UTC, without the time, for 365 days.
- No IP address. The app never reads it and writes no access log. Cloud Run's own request logs, which hold it, are excluded in Cloud Logging before the service is deployed for the first time.
- BigQuery itself can tell when a row was added for the next 48 hours, the shortest time it can be set to.

Its service account may only add rows. It can't read or delete them.

Anyone can send made-up messages, because the address is public and a key in public code would be no secret. The limits (one instance, 50,000 messages a day, a spending cap on Cloud Run) keep that cheap.

## Set up and deploy

```sh
collector/setup.sh
```

The script needs Docker, `gcloud` and the statistics project in `.orange3-cloud-dev.env`. It creates what is missing, builds the image for `linux/amd64`, pushes it to the project's private registry and deploys it. It is safe to run again, and running it again is how a change is deployed. With `--no-deploy` it only sets up the project.

To close the collector at once:

```sh
gcloud run services update usage-collector --ingress internal
```

After a change of `requirements.in`, or to update the packages, write the pinned versions again and deploy:

```sh
uv pip compile collector/requirements.in -o collector/requirements.txt --upgrade --generate-hashes \
    --python-version 3.13 --python-platform x86_64-unknown-linux-gnu \
    --custom-compile-command "uv pip compile (see README.md)"
```

## Change the messages

1. Change `protocol/usage.py` and the table's `schema-*.json`. BigQuery can add columns to a table, but not remove or rename them. Messages of released versions must still be accepted.
2. Run `pytest tests/test_usage_collector.py`. It also checks that the tables have the messages' fields.
3. Deploy the collector, and only then release an add-on that sends the new field: the collector refuses fields it doesn't know.
