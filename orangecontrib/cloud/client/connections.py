"""The requests of a client and the connections that they use, to end them when it closes.

Closing a socket doesn't wake a thread that waits for data from it: the thread goes on
waiting until its request's time limit. That is a minute in which a widget, which has one
thread for its work, can't begin anything else. So the client shuts its connections down,
which wakes the threads, and closes the sockets once no thread uses them any more.
"""

from __future__ import annotations

import contextlib
import socket
import threading
import weakref
from collections.abc import Iterator, Mapping
from typing import Any

import httpx

__all__ = ["ClientClosedError", "OpenConnections"]

#: What httpcore says when it has opened a connection, and when TLS has begun on it (which
#: makes another socket object).
_OPENED = ("connection.connect_tcp.complete", "connection.start_tls.complete")

#: Seconds to wait for the requests to end. They do at once, unless one is still connecting.
END_TIMEOUT = 2.0


class ClientClosedError(httpx.ConnectError):
    """A request after the client was closed."""


class OpenConnections:
    """The requests and the open sockets of one ``httpx.Client``. Each request runs within
    :meth:`request` and has :meth:`trace` as its extension ``trace``."""

    def __init__(self) -> None:
        self._sockets: weakref.WeakSet[socket.socket] = weakref.WeakSet()
        self._changed = threading.Condition()
        self._n_requests = 0
        #: Whether :meth:`end` was called: there are no more requests.
        self.ended = False

    @contextlib.contextmanager
    def request(self) -> Iterator[None]:
        """Around a request, from any thread, until its answer has been read."""
        with self._changed:
            if self.ended:
                raise ClientClosedError("The client was closed")
            self._n_requests += 1
        try:
            yield
        finally:
            with self._changed:
                self._n_requests -= 1
                self._changed.notify_all()

    def trace(self, event: str, info: Mapping[str, Any]) -> None:
        """Called by httpcore for each step of a request."""
        if event not in _OPENED:
            return
        opened = info["return_value"].get_extra_info("socket")
        with self._changed:
            self._sockets.add(opened)
            ended = self.ended
        if ended:  # while it was being opened
            _shut_down(opened)

    def end(self) -> None:
        """End all requests: those that wait for an answer fail at once. Returns when they
        have ended, so that their sockets can be closed."""
        with self._changed:
            self.ended = True
            opened = list(self._sockets)
        for each in opened:
            _shut_down(each)
        with self._changed:
            self._changed.wait_for(lambda: self._n_requests == 0, END_TIMEOUT)


def _shut_down(opened: socket.socket) -> None:
    with contextlib.suppress(OSError):  # it is closed already
        # Not SSLSocket's own method, which also takes the TLS state from the waiting thread.
        socket.socket.shutdown(opened, socket.SHUT_RDWR)
