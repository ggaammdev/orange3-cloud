"""The regions between a plot's points in the colours of the points around them, "Show color
regions" of Orange's projections: from **all** points that are drawn.

Orange computes them from at most 1,000 of the points, because its function takes seconds
for more, and holds Python's lock meanwhile, so that nothing else happens in the window.
:func:`density_image` calls the same function without the lock and for tiles of the image,
in several threads: each pixel depends on the points only, so the image is the one that
Orange's ``compute_density`` gives for all points. With 20,000 points, the most that are
drawn, it takes under a second on 8 cores.

:class:`ColorRegions` does that in the background for a graph and hands it the last image
that it asked for.
"""

from __future__ import annotations

import ctypes
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np
from AnyQt.QtCore import QObject, QRectF
from AnyQt.QtCore import pyqtSignal as Signal
from Orange.widgets.utils import _grid_density

from orangecontrib.cloud.gui.relay import receiver

__all__ = ["ColorRegions", "Regions", "density_image"]

#: The width and height of a tile, in pixels: that many threads can work at once, and that
#: soon they stop when the image isn't wanted any more.
TILE = 64

# Orange's own way to load it (``ctypes.pydll``) keeps Python's lock during the calls. The
# function is plain C++: it uses nothing of Python, only the arrays that it gets.
_compute_density = ctypes.CDLL(_grid_density.__file__).compute_density
_compute_density.restype = None
_compute_density.argtypes = [
    ctypes.c_int,
    np.ctypeslib.ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),
    ctypes.c_int,
    np.ctypeslib.ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(ctypes.c_double, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(ctypes.c_int, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(ctypes.c_int, flags="C_CONTIGUOUS"),
]


@dataclass(frozen=True, eq=False)
class Regions:
    """What an image is made of: the points and their colours, and the part of the plot."""

    x: np.ndarray
    y: np.ndarray
    rgb: np.ndarray
    #: The low and high ends of x and of y.
    view: tuple[tuple[float, float], tuple[float, float]]
    #: The width and height of the image, in pixels.
    resolution: int

    def same_points(self, other: Regions) -> bool:
        """Whether the points and their colours are the same."""
        return all(
            np.array_equal(getattr(self, name), getattr(other, name)) for name in ("x", "y", "rgb")
        )

    def same_view(self, other: Regions) -> bool:
        """Whether the part of the plot is the same."""
        return (self.view, self.resolution) == (other.view, other.resolution)

    @property
    def rectangle(self) -> QRectF:
        """Where the image goes in the plot: the middles of its outer pixels are on the
        edges of the view, as in Orange."""
        (x0, x1), (y0, y1) = self.view
        width, height = (x1 - x0) / (self.resolution - 1), (y1 - y0) / (self.resolution - 1)
        return QRectF(x0 - width / 2, y0 - height / 2, x1 - x0 + width, y1 - y0 + height)


def _tiles(resolution: int) -> Iterator[tuple[int, int, int]]:
    """The first pixels, in x and y, and the size of each tile. All are squares (Orange's
    function makes no others), so the last ones may overlap those before."""
    size = min(TILE, resolution)
    starts = sorted({min(start, resolution - size) for start in range(0, resolution, size)})
    for x, y in product(starts, starts):
        yield x, y, size


def density_image(
    regions: Regions, is_cancelled: Callable[[], bool] = lambda: False
) -> np.ndarray | None:
    """The image (x first, RGBA) that Orange's ``class_density_image`` would draw if it took
    all points; ``None`` if it was cancelled."""
    (x0, x1), (y0, y1) = regions.view
    x = np.ascontiguousarray((regions.x - x0) / (x1 - x0), dtype=np.float64)
    y = np.ascontiguousarray((regions.y - y0) / (y1 - y0), dtype=np.float64)
    rgb = np.ascontiguousarray(regions.rgb, dtype=np.int32)
    pixels = np.linspace(0, 1, regions.resolution)
    image = np.zeros((regions.resolution, regions.resolution, 4), dtype=np.ubyte)

    def paint(tile: tuple[int, int, int]) -> None:
        if is_cancelled():
            return
        i, j, size = tile
        part = np.zeros((size, size, 4), dtype=np.int32)
        _compute_density(
            size, pixels[i : i + size].copy(), pixels[j : j + size].copy(), len(x), x, y, rgb, part
        )
        image[i : i + size, j : j + size] = np.swapaxes(part, 0, 1)

    with ThreadPoolExecutor(os.cpu_count() or 1, "color-regions") as threads:
        list(threads.map(paint, _tiles(regions.resolution)))  # raises what they raise
    return None if is_cancelled() else image


class ColorRegions(QObject):
    """Computes the images for a graph in the background, one at a time."""

    #: The last image that was asked for, with its :class:`Regions`.
    ready = Signal(object, object)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._thread: ThreadPoolExecutor | None = ThreadPoolExecutor(1, "color-regions-image")
        self._cancelled = threading.Event()
        #: What the image on its way is made of (``None``: there is none).
        self.asked: Regions | None = None

    def ask(self, regions: Regions) -> None:
        """Compute the image of ``regions``, instead of the one on its way."""
        self.cancel()
        if self._thread is None:
            return
        self.asked, self._cancelled = regions, threading.Event()
        future = self._thread.submit(density_image, regions, self._cancelled.is_set)
        done = receiver(self, partial(ColorRegions._computed, regions=regions))
        future.add_done_callback(done)

    def cancel(self) -> None:
        """Forget the image on its way."""
        self.asked = None
        self._cancelled.set()

    def shut_down(self) -> None:
        """No more images: the graph goes. Doesn't wait for the threads."""
        self.cancel()
        if self._thread is not None:
            self._thread.shutdown(wait=False)
            self._thread = None

    def _computed(self, future: Future[np.ndarray | None], regions: Regions) -> None:
        if self.asked is regions:
            self.asked = None
            self.ready.emit(regions, future.result())
