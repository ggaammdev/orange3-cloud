"""Models from the add-on's computer: ``POST /v1/models`` starts a ``load_model`` job.

Cloud Predictions sends a model that is on the user's computer, such as one from Orange's Load
Model, as a file with its pickle, straight to the machine. (It never goes to the user's cloud
storage: reading a pickle runs code.) The job reads the file and keeps the model as an object
like those of ``fit``, with the request's ``content_key``. The file goes when the job ends, also
if it was cancelled before it ran.
"""

from __future__ import annotations

import functools
import os
import shutil
from typing import Any

from fastapi import APIRouter, Request

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobInfo, JobKind, LoadModelRequest, ObjectKind
from orangecontrib.cloud.protocol.pickles import Unavailable, load
from orangecontrib.cloud.server.forked import READING_COPIES
from orangecontrib.cloud.server.jobs import get_jobs
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.tables import upload_path
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["TOO_LARGE_MESSAGE", "load_model_operation", "router"]

TOO_LARGE_MESSAGE = (
    "The model '{name}' needs about {needed:.1f} GB of memory, but the machine has {free:.1f} GB "
    "free. Choose a larger machine size in Cloud settings."
)
MISSING_MESSAGE = (
    "The machine can't read the model '{name}', because it hasn't something that the model "
    "needs: {reason}. The machine gets the packages of this Orange when it starts: if you "
    "installed an add-on since then, start the machine again."
)
UNREADABLE_MESSAGE = "The machine can't read the model '{name}': {reason}"
WIDGET_MESSAGE = (
    "The model '{name}' is a '{kind}', which only Orange's own widgets on your computer can use."
)
NOT_A_MODEL_MESSAGE = "'{name}' isn't an Orange model."


def _unpickled(path: str, name: str) -> Any:
    """The model in the file at ``path``."""
    from Orange.base import Model

    try:
        with open(path, "rb") as file:
            model = load(file)
    except MemoryError:
        raise
    except (ImportError, AttributeError) as exc:
        message = MISSING_MESSAGE.format(name=name, reason=exc)
        raise OperationError(ErrorCode.BAD_REQUEST, message) from exc
    except Exception as exc:  # noqa: BLE001 - reported: a pickle runs the code of any class
        message = UNREADABLE_MESSAGE.format(name=name, reason=f"{type(exc).__name__}: {exc}")
        raise OperationError(ErrorCode.BAD_REQUEST, message) from exc
    if isinstance(model, Unavailable):
        message = WIDGET_MESSAGE.format(name=name, kind=model.orange_class)
        raise OperationError(ErrorCode.BAD_REQUEST, message)
    if not isinstance(model, Model):
        raise OperationError(ErrorCode.BAD_REQUEST, NOT_A_MODEL_MESSAGE.format(name=name))
    return model


@operation(JobKind.LOAD_MODEL, public=False)
def load_model_operation(ctx: JobContext) -> dict[str, Any]:
    """Keep the model in the file ``params["path"]`` as the object ``model``. Params: ``path``,
    ``name``, ``content_key``."""
    path, name = ctx.params["path"], ctx.params["name"]
    size = os.path.getsize(path)
    needed = int(READING_COPIES * size)
    budget = make_room(ctx, needed)
    if needed > budget:
        message = TOO_LARGE_MESSAGE.format(name=name, needed=needed / 1e9, free=budget / 1e9)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
    ctx.progress(0.1, f"Reading the model '{name}'")
    ctx.check_cancelled()
    model = _unpickled(path, name)
    description = f"{name}, from the add-on's computer"
    info = ctx.add_object("model", model, ObjectKind.MODEL, description, size)
    info.content_key = ctx.params["content_key"]
    return {"model_type": info.type}


router = APIRouter()


@router.post("/models", status_code=202, response_model=JobInfo)
def load_model(body: LoadModelRequest, request: Request) -> JobInfo:
    """Start a job that keeps an uploaded model on the machine."""
    manager = get_jobs(request)
    path = str(upload_path(request, body.upload_id))
    params = {"path": path, "name": body.name, "content_key": body.content_key}
    folder = os.path.dirname(path)  # the upload's own
    delete = functools.partial(shutil.rmtree, folder, ignore_errors=True)
    return manager.submit(JobKind.LOAD_MODEL.value, params=params, at_end=delete)
