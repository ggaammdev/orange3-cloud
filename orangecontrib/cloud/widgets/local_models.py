"""Models from this computer that a Cloud widget sends to the machine, such as one from Orange's
Load Model on Cloud Predictions' input.

:func:`send_models` runs in the worker thread, with what :class:`ModelsRequest` collected in the
GUI thread. The machine keeps a model under a name made from its contents
(:mod:`~orangecontrib.cloud.data.local_model`), so a model that is there isn't sent again. One
that isn't is sent at once if it is small, or if this widget sent it before; otherwise the user
decides (:class:`NotUploaded`), after seeing how large it is. A model goes straight to the
machine, on each cloud, and never to the user's cloud storage.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from orangecontrib.cloud.client.errors import CloudCancelled
from orangecontrib.cloud.data.estimate import format_bytes
from orangecontrib.cloud.data.local_model import LocalModel, model_name, prepare
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import LoadModelRequest
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["AUTOMATIC_BYTES", "ModelsRequest", "ModelsSent", "NotUploaded", "send_models"]

#: Models up to this size are sent without asking, as Cloud Upload does with tables.
AUTOMATIC_BYTES = 100 * 1024**2
#: The share of the progress bar for sending models, if any has to be sent, and the share of
#: that for the upload; the rest is the machine reading them.
SENDING, UPLOADING = 0.5, 0.9


@dataclass
class ModelsRequest:
    """What sending a widget's models needs."""

    #: The user pressed Upload.
    clicked: bool = False
    #: The keys of the models that this widget sent before.
    sent_before: frozenset[str] = frozenset()
    #: What is known of the models already, by their ``id()``.
    prepared: dict[int, LocalModel] = field(default_factory=dict)
    #: The models of earlier runs on this machine: their keys and object IDs. It is the
    #: widget's own, and each model that is sent is there at once: so the widget knows it
    #: also if the run is cut off.
    on_machine: dict[str, str] = field(default_factory=dict)
    #: The keys of the models that other widgets use.
    others: frozenset[str] = frozenset()

    def may_send(self, model: LocalModel) -> bool:
        """Whether to send a model that isn't on the machine."""
        small = model.size_bytes <= AUTOMATIC_BYTES
        return self.clicked or small or model.key in self.sent_before


@dataclass
class ModelsSent:
    """The models are on the machine."""

    prepared: dict[int, LocalModel]
    on_machine: dict[str, str]  #: their keys and object IDs
    #: Where the rest of the task begins on its progress bar.
    progress: float

    def object_id(self, model: Any) -> str:
        """The ID on the machine of a model from this computer."""
        return self.on_machine[self.prepared[id(model)].key]


@dataclass
class NotUploaded:
    """These models aren't on the machine, and the user decides whether to send them."""

    prepared: dict[int, LocalModel]
    models: list[LocalModel]


def _stopping(task: CloudTask) -> Callable[[], None]:
    def check() -> None:
        if task.is_cancelled():
            raise CloudCancelled(ErrorCode.CANCELLED, "The upload was cancelled.")

    return check


def send_models(
    task: CloudTask, models: Iterable[Any], request: ModelsRequest
) -> ModelsSent | NotUploaded:
    """In the worker thread: find the Orange ``models`` on the machine, or send them there. The
    widget gets a list of those that are being sent as a partial result."""
    check = _stopping(task)
    prepared = {}
    for model in models:
        known = request.prepared.get(id(model))
        if known is None:
            task.set_status(f"Reading the model '{model_name(model)}'")
            known = prepare(model, check)
        prepared[id(model)] = known
    if not prepared:
        _free_unused(task, request, {})
        return ModelsSent({}, {}, 0.0)
    wanted = {model.key: model for model in prepared.values()}
    stored = {info.content_key: info.id for info in task.client.list_objects()}
    on_machine = {key: stored[key] for key in wanted if key in stored}
    missing = [model for key, model in wanted.items() if key not in on_machine]
    if not all(map(request.may_send, missing)):
        return NotUploaded(prepared, missing)
    _free_unused(task, request, wanted)  # first, to make room
    if missing:
        task.send_partial(missing)
    total, done = sum(model.size_bytes for model in missing) or 1, 0
    for model in missing:
        low, high = (SENDING * sent / total for sent in (done, done + model.size_bytes))
        on_machine[model.key] = request.on_machine[model.key] = _send(task, model, low, high)
        done += model.size_bytes
    return ModelsSent(prepared, on_machine, SENDING if missing else 0.0)


def _free_unused(task: CloudTask, request: ModelsRequest, wanted: Iterable[str]) -> None:
    """Delete the models of earlier runs that no widget needs any more."""
    unused = request.on_machine.keys() - request.others.union(wanted)
    task.free([request.on_machine.pop(key) for key in unused])


def _send(task: CloudTask, model: LocalModel, low: float, high: float) -> str:
    """Send a model, and return its ID on the machine. That moves the progress bar from
    ``low`` to ``high``."""
    check, middle = _stopping(task), low + UPLOADING * (high - low)

    def on_progress(sent: int, total: int | None) -> None:
        check()
        task.set_progress(low + (middle - low) * (sent / total if total else 0.0))

    size = format_bytes(model.size_bytes)
    task.set_status(f"Uploading the model '{model.name}' ({size}) to the machine")
    with model.file(check) as file:
        upload = task.client.upload(file, "model.pickle", on_progress)
    request = LoadModelRequest(upload_id=upload.id, name=model.name, content_key=model.key)
    job = task.client.load_model(request)
    return task.wait_for_job(job, progress_range=(middle, high)).objects["model"].id
