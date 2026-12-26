"""What a Cloud widget's jobs leave on the machine: models, distance matrices, tables with new
columns and the like. They take its memory until they are deleted.

A widget whose jobs leave something that is only for itself and its outputs says what it uses of
it, in :meth:`~orangecontrib.cloud.widgets.base.OWCloudBaseWidget.still_used`. The base class
does the rest, with a :class:`LeftOnMachine`:

* **It knows of everything** as soon as the job is done
  (:meth:`~orangecontrib.cloud.widgets.task.CloudTask.wait_for_job`), so also of what a run left
  whose result the widget never got, because the user changed something at that moment or the
  connection broke. Only models of this computer aren't in it: other widgets find them by
  their content, and :func:`~orangecontrib.cloud.widgets.local_models.send_models` deletes them.
* **The next run** deletes what isn't used any more before it does anything else, so that the
  machine has the memory for it.
* **The end of a run** deletes what its result has replaced, in the background.
* **Deleting the widget** deletes all of it, in the background, but for what a workflow uses
  again when it is opened
  (:meth:`~orangecontrib.cloud.widgets.base.OWCloudBaseWidget.kept_when_deleted`).

What couldn't be deleted, for example because the connection was lost, stays known.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.client.errors import (
    CloudConnectionError,
    CloudError,
    CloudNotFoundError,
)
from orangecontrib.cloud.protocol.jobs import JobResult

__all__ = ["LeftOnMachine"]

log = logging.getLogger(__name__)


class LeftOnMachine:
    """The tables and objects that a widget's jobs left on machines (see the module's
    documentation). Any thread may use it."""

    def __init__(self) -> None:
        #: By their IDs: the machine, and whether it is a table.
        self._known: dict[str, tuple[str | None, bool]] = {}

    def add(self, machine_id: str | None, result: JobResult) -> None:
        """A job has left its ``result`` on the machine."""
        for info in result.tables.values():
            self._known[info.id] = machine_id, True
        for info in result.objects.values():
            if info.content_key is None:
                self._known[info.id] = machine_id, False

    def unused(self, machine_id: str | None, used: Collection[str]) -> list[str]:
        """The IDs of what is on the machine, without the ``used`` ones."""
        known = list(self._known.items())  # a run may be adding to it
        return [i for i, (machine, _) in known if machine == machine_id and i not in used]

    def delete(self, client: CloudClient, ids: Iterable[str], quick: bool = False) -> None:
        """Delete these on the machine of ``client``, as far as that works. An unknown ID is
        that of an object. ``quick``: don't wait long for the machine."""
        for stored_id in ids:
            _, is_table = self._known.get(stored_id, (None, False))
            try:
                (client.delete_table if is_table else client.delete_object)(stored_id, quick)
            except CloudNotFoundError as exc:
                log.debug("It is gone already: %s", exc)
            except CloudConnectionError as exc:
                log.info("Something unused is still on the machine: %s", exc)
                return
            except CloudError as exc:
                log.info("Something unused is still on the machine: %s", exc)
                continue
            self._known.pop(stored_id, None)
