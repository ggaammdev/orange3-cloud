"""Adds rows to the tables of the BigQuery dataset ``usage``.

It uses BigQuery's streaming inserts (``tabledata.insertAll``), which need the
permissions to add rows (``bigquery.tables.updateData``) and to see the tables'
columns (``bigquery.tables.get``), but none to read, change or delete rows.
"""

from __future__ import annotations

from typing import Any

import google.auth
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import AuthorizedSession
from requests import RequestException, Response

__all__ = ["DATASET", "BigQueryTables", "WriteError"]

DATASET = "usage"
SCOPE = "https://www.googleapis.com/auth/bigquery.insertdata"
#: Seconds for BigQuery's answer, less than Cloud Run gives a request (setup.sh).
TIMEOUT = 8


class WriteError(Exception):
    """A row wasn't written. The message says why, without the row's values."""


def error_reason(response: Response) -> str:
    """BigQuery's code for an error, e.g. ``accessDenied``. Its message isn't used:
    it can repeat values of the row."""
    try:
        return response.json()["error"]["errors"][0]["reason"]
    except (ValueError, LookupError, TypeError):
        return "no reason given"


class BigQueryTables:
    """The tables of the project that the collector runs in."""

    def __init__(self) -> None:
        credentials, project = google.auth.default(scopes=[SCOPE])
        self._session = AuthorizedSession(credentials)
        self._url = (
            f"https://bigquery.googleapis.com/bigquery/v2/projects/{project}/datasets/{DATASET}"
        )

    def write(self, table: str, row: dict[str, Any]) -> None:
        """Add ``row`` to ``table``. No second try: it could count a message twice."""
        try:
            response = self._session.post(
                f"{self._url}/tables/{table}/insertAll",
                json={"rows": [{"json": row}]},
                timeout=TIMEOUT,
            )
        except (RequestException, GoogleAuthError) as exc:
            raise WriteError(type(exc).__name__) from exc
        if response.status_code != 200:
            raise WriteError(f"BigQuery answered {response.status_code} ({error_reason(response)})")
        # A row that doesn't fit the table is reported in a successful answer.
        refused = response.json().get("insertErrors")
        if refused:
            reasons = {error.get("reason", "unknown") for error in refused[0].get("errors", [])}
            raise WriteError(f"BigQuery refused the row: {', '.join(sorted(reasons))}")
