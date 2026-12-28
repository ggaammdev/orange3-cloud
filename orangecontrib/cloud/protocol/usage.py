"""The anonymous usage statistics: the two messages that the add-on may send to
their collector (``collector/`` in the repository), and nothing else.

* ``day``: at most one a day per installation. Its marks (first use this week,
  first use this month, new installation) are worked out on the user's computer,
  so adding them up counts users without an ID.
* ``summary``: one per Orange session with Cloud widgets, what was used.

Nothing in a message refers to a person, a computer or another message. The
collector refuses what doesn't fit these models: unknown fields, and names
outside their patterns, which leave no room for free text.

The collector's image has this one file of the add-on, so it imports only
pydantic. **To add a field:** deploy the collector with it before releasing an
add-on that sends it, and keep accepting the messages of released add-ons.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

__all__ = [
    "FORMAT",
    "USAGE_MESSAGE",
    "USAGE_PATH",
    "DayMessage",
    "ErrorCount",
    "MachineSize",
    "StopCount",
    "SummaryMessage",
    "TableRows",
]

#: The format number of the messages below. It changes with incompatible changes.
FORMAT = 1

#: Where the collector takes messages (``POST``, one JSON message).
USAGE_PATH = "/v1/usage"

# The patterns use [0-9], because \d also matches the digits of other scripts.
#: The add-on's version, e.g. ``1.3.0``, ``1.3.0rc1`` or ``1.3.0.dev0``.
AddonVersion = Annotated[
    str, Field(pattern=r"^[0-9]{1,3}(\.[0-9]{1,3}){2}(rc[0-9]{1,2})?(\.dev[0-9]{1,3})?$")
]
#: Orange's version without its build, e.g. ``3.41.0``.
OrangeVersion = Annotated[str, Field(pattern=r"^[0-9]{1,3}(\.[0-9]{1,3}){1,2}$")]
#: Python's minor version, e.g. ``3.12``.
PythonVersion = Annotated[str, Field(pattern=r"^3\.[0-9]{1,2}$")]
#: The class of a Cloud widget, e.g. ``OWCloudFile``.
WidgetClass = Annotated[str, Field(pattern=r"^OWCloud[A-Za-z0-9]{1,40}$")]
#: A machine size as its cloud writes it (``n2-standard-16``, ``m7i.4xlarge``,
#: ``Standard_D16s_v6``), ``local``, or ``other`` for one that isn't in the
#: add-on's lists.
SizeName = Annotated[
    str,
    Field(
        pattern=r"^(local|other"
        r"|[a-z][a-z0-9]{1,4}-(standard|highmem|highcpu)-[0-9]{1,3}"
        r"|[a-z][a-z0-9]{1,7}\.[0-9]{0,3}x?large"
        r"|Standard_[A-Z]{1,2}[0-9]{1,3}[a-z]{0,4}_v[0-9]{1,2})$"
    ),
]
#: One of the codes of :class:`~orangecontrib.cloud.protocol.errors.ErrorCode`.
ErrorCodeName = Annotated[str, Field(pattern=r"^[a-z]{1,20}(_[a-z]{1,20}){0,3}$")]
Count = Annotated[int, Field(ge=1, le=1_000_000)]

#: The rows of a table as a range: the lower bound belongs to it, the upper doesn't.
TableRows = Literal["under_100k", "100k_to_1m", "1m_to_10m", "10m_to_100m", "100m_or_more"]


#: Refuses unknown fields and values of another type (``"1"`` for ``1``).
_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True)


class DayMessage(BaseModel):
    """The first use on a day: whom to count, and with which versions."""

    model_config = _STRICT

    kind: Literal["day"]
    format: Literal[1]
    test: bool  #: sent while developing or testing, so left out of the reports
    new_installation: bool  #: the first message of this installation
    first_this_week: bool  #: weeks start on Monday (ISO), in UTC like the date
    first_this_month: bool
    addon_version: AddonVersion
    orange_version: OrangeVersion
    python_version: PythonVersion
    os: Literal["macos", "windows", "linux", "other"]
    #: The operating system's major version, e.g. 26 for macOS 26.1. ``None``: unknown.
    os_version: Annotated[int, Field(ge=0, le=9999)] | None


class MachineSize(BaseModel):
    """A cloud (its provider's id) and a machine size that were used."""

    model_config = _STRICT

    cloud: Literal["local", "gcp", "aws", "azure"]
    size: SizeName


class StopCount(BaseModel):
    """How often machines stopped in one way."""

    model_config = _STRICT

    #: ``user``: with Stop. ``idle`` and ``lifetime``: by itself, after its idle
    #: timeout or maximum lifetime. ``left_running``: it ran when Orange quit.
    how: Literal["user", "idle", "lifetime", "left_running", "other"]
    count: Count


class ErrorCount(BaseModel):
    """How often an error of the API came."""

    model_config = _STRICT

    code: ErrorCodeName
    count: Count


class SummaryMessage(BaseModel):
    """What one Orange session used of the Cloud widgets."""

    model_config = _STRICT

    kind: Literal["summary"]
    format: Literal[1]
    test: bool  #: as in :class:`DayMessage`
    addon_version: AddonVersion
    #: The Cloud widgets that showed a result, each once, in alphabetical order.
    widgets: Annotated[list[WidgetClass], Field(max_length=200)]
    machines: Annotated[list[MachineSize], Field(max_length=50)]  #: each once
    largest_table: TableRows | None  #: ``None``: no table
    stops: Annotated[list[StopCount], Field(max_length=5)]
    errors: Annotated[list[ErrorCount], Field(max_length=50)]


#: Checks and reads a message of either kind.
USAGE_MESSAGE: TypeAdapter[DayMessage | SummaryMessage] = TypeAdapter(
    Annotated[DayMessage | SummaryMessage, Field(discriminator="kind")]
)
