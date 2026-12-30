"""Where new widgets go on the canvas: from left to right in the direction of the data, in free
space near what they are linked to, with no link behind a widget, nothing on top of another, and
few links that cross. Widgets that are there already stay where they are.

Nothing here needs Qt. The sizes are those of Orange's canvas: how large a widget is with its
name, and how a link curves (:func:`_curves`, as Orange's ``LinkItem`` draws it).

:func:`arrange` first puts the widgets into columns, each to the right of what it gets data
from, and then moves one widget at a time to the place that costs least (:meth:`_Board.cost`),
until nothing gets better. What isn't linked to the canvas goes below everything.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np

__all__ = ["Box", "arrange"]

#: The distance between two columns, and between two rows, in pixels.
COLUMN, ROW = 150.0, 120.0
#: Where the first widget goes on an empty canvas.
START = (120.0, 100.0)
#: The room around the middle of a widget that it takes with its name: left, top, right, bottom.
ROOM = np.array([-58.0, -36.0, 58.0, 68.0])
#: And where its name is, if it is short.
NAME = np.array([-38.0, 26.0, 38.0, 60.0])
#: From the middle of a widget to where its links begin and end.
ANCHOR = 33.0
#: How far a link leaves a widget straight before it bends, at most.
BEND = 60.0
#: The points on a link that are looked at, from 0 to 1.
STEPS = np.linspace(0.06, 0.94, 17)

#: What it costs: a link behind a widget, one across the name of a widget at its end, two links
#: that cross, and one that is longer than it needs to be by a column or by a row.
BEHIND, ACROSS, CROSSING, LONG, STEEP = 60.0, 6.0, 5.0, 1.6, 1.0
#: What a link costs that has less than a column, for each column that is missing, and what it
#: costs more for each that is missing to half a one: it bends back there.
CLOSE, BACKWARD = 5.0, 25.0
#: What a link costs more for each row after the second.
FAR = 4.0
#: How often each widget is tried anew, at most, and by how much a place has to be better.
ROUNDS, ENOUGH = 8, 1e-6
#: How often a few widgets are placed anew in another order, which can end in better places. For
#: many widgets it is less often: this is divided by their number.
TRIES = 20


class Box(NamedTuple):
    """A rectangle on the canvas that is taken."""

    left: float
    top: float
    right: float
    bottom: float


Point = tuple[float, float]


def arrange(
    new: Sequence[Hashable],
    links: Iterable[tuple[Hashable, Hashable]],
    places: Mapping[Hashable, Point],
    taken: Mapping[Hashable, Box],
) -> dict[Hashable, Point]:
    """The places of the ``new`` widgets. ``links`` are all links, each from one widget to
    another. ``places`` has the middle of each widget that is there, and ``taken`` its box, and
    those of anything else on the canvas."""
    links = list(dict.fromkeys(links))
    places, taken, found = dict(places), dict(taken), {}
    for group in _groups(new, links):
        members = set(group)
        inner = [link for link in links if members & set(link)]
        if any(not set(link) <= members for link in inner):
            spots = _Board(group, links, places, taken).solve()
        else:
            spots = _below(_Board(group, inner, {}, {}).solve(), taken)
        found.update(spots)
        places.update(spots)
        taken.update({key: Box(*(np.array([x, y, x, y]) + ROOM)) for key, (x, y) in spots.items()})
    return found


def _groups(new: Sequence[Hashable], links: Iterable[tuple[Hashable, Hashable]]) -> list[list]:
    """The new widgets that are linked to each other, in the order in which they come."""
    group_of = {key: {key} for key in new}
    for source, sink in links:
        if source in group_of and sink in group_of and group_of[source] is not group_of[sink]:
            group_of[source] |= group_of[sink]
            for key in group_of[sink]:
                group_of[key] = group_of[source]
    groups, seen = [], set()
    for key in new:
        if key not in seen:
            seen |= group_of[key]
            groups.append([other for other in new if other in group_of[key]])
    return groups


def _below(spots: Mapping[Hashable, Point], taken: Mapping[Hashable, Box]) -> dict:
    """``spots``, moved below everything that is on the canvas, or to its start."""
    left, top = np.min(list(spots.values()), axis=0)
    to_x, to_y = START
    if taken:
        to_x = min(box.left for box in taken.values()) - ROOM[0]
        to_y = max(box.bottom for box in taken.values()) - ROOM[1] + 30.0
    return {key: (float(x - left + to_x), float(y - top + to_y)) for key, (x, y) in spots.items()}


def _curves(sources: np.ndarray, sinks: np.ndarray) -> np.ndarray:
    """Points on the links between ``sources`` and ``sinks`` (their middles; the last axis is x
    and y), with an axis for the points before the last."""
    start, end = sources + [ANCHOR, 0.0], sinks - [ANCHOR, 0.0]
    bend = np.minimum(np.linalg.norm(end - start, axis=-1, keepdims=True) / 2, BEND) * [1.0, 0.0]
    t = STEPS[:, None]
    points = [p[..., None, :] for p in (start, start + bend, end - bend, end)]
    weights = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3)
    return sum(weight * point for weight, point in zip(weights, points, strict=True))


class _Board:
    """The canvas with the widgets of one group, whose places it looks for. All places are
    arrays whose last axis is x and y, and the first axis is for places to compare."""

    def __init__(
        self,
        new: Sequence[Hashable],
        links: Sequence[tuple[Hashable, Hashable]],
        places: Mapping[Hashable, Point],
        taken: Mapping[Hashable, Box],
    ):
        self.new = list(new)
        there = list(places)
        number = {key: n for n, key in enumerate([*self.new, *there])}
        ends = [(number[a], number[b]) for a, b in links if a in number and b in number]
        #: Each link's two ends, by their numbers.
        self.links = np.array(ends, dtype=int).reshape(-1, 2)
        self.there = np.array([places[key] for key in there], dtype=float).reshape(-1, 2)
        #: The boxes that are taken, and which widget each belongs to (-1: none).
        self.boxes = np.array(list(taken.values()), dtype=float).reshape(-1, 4)
        self.box_of = np.array([number.get(key, -1) for key in taken], dtype=int)
        self.movable = self._movable()

    def solve(self) -> dict[Hashable, Point]:
        """The best places that it finds."""
        chance = np.random.default_rng(0)  # the same places every time
        best, cost = self._cheapest([self._improved(spots) for spots in self._starts()])
        for _ in range(TRIES // len(self.new)):
            again, its_cost = self._cheapest([self._improved(self._start(), chance)])
            if its_cost < cost:
                best, cost = again, its_cost
        return {key: (float(x), float(y)) for key, (x, y) in zip(self.new, best, strict=True)}

    def _cheapest(self, found: list[np.ndarray]) -> tuple[np.ndarray, float]:
        """The best of the places that were ``found``, and its cost."""
        costs = self.cost(np.array(found), np.arange(len(self.new)))
        return found[int(np.argmin(costs))], float(costs.min())

    def _improved(self, spots: np.ndarray, chance: np.random.Generator | None = None) -> np.ndarray:
        """``spots`` after all moves that make them better, in the order of the widgets or in one
        by ``chance``."""
        movable = list(self.movable)
        for _ in range(ROUNDS):
            is_better = False
            if chance is not None:
                chance.shuffle(movable)
            for moved in movable:
                cost = self.cost(spots[None], moved)[0] - ENOUGH
                candidates = self._candidates(spots, moved, cost)
                if not len(candidates):
                    continue
                costs = self.cost(candidates, moved)
                if costs.min() < cost:
                    spots, is_better = candidates[np.argmin(costs)], True
            if not is_better:
                break
        return spots

    # ------------------------------------------------------------------
    # Where to look

    def _starts(self) -> list[np.ndarray]:
        """Where to begin: near what they are linked to, and above and below all that is there,
        in case it is in the way."""
        near = self._start()
        if not len(self.there):
            return [near]
        above = self.there[:, 1].min() - ROW - near[:, 1].max()
        below = self.there[:, 1].max() + ROW - near[:, 1].min()
        return [near, near + [0.0, above], near + [0.0, below]]

    def _start(self) -> np.ndarray:
        """Each widget a column to the right of the last one that it gets data from, and one
        that gets none to the left of the first that it sends some to."""
        n = len(self.new)
        origin = self._origin()
        columns: dict[int, float] = {
            n + i: float(x) for i, x in enumerate((self.there[:, 0] - origin[0]) / COLUMN)
        }
        order = self._in_order()
        for i in order:
            before = [columns[a] for a, b in self.links if b == i and a in columns]
            columns[i] = max(before) + 1 if before else 0.0
        for i in reversed(order):
            after = [columns[b] for a, b in self.links if a == i]
            if after and not any(b == i for _, b in self.links):
                columns[i] = min(after) - 1
        spots = np.zeros((n, 2))
        rows = {n + i: float(y) for i, y in enumerate((self.there[:, 1] - origin[1]) / ROW)}
        for i in sorted(order, key=lambda i: columns[i]):
            linked = [rows[a] for a, b in self.links if b == i and a in rows]
            linked = linked or [rows[b] for a, b in self.links if a == i and b in rows]
            wanted = float(np.mean(linked)) if linked else 0.0
            place = origin + [columns[i] * COLUMN, 0.0]
            others = [j for j in order if j in rows]
            for step in range(4 * n + 4 * len(self.boxes) + 4):  # the nearest free row
                row = wanted + (step + 1) // 2 * (0.5 if step % 2 else -0.5)
                spots[i] = place + [0.0, row * ROW]
                if self._is_free(spots[i][None], spots[others])[0]:
                    break
            rows[i] = row
        return spots

    def _origin(self) -> np.ndarray:
        """The new widgets stand in line with the first one on the canvas that they are linked
        to."""
        n = len(self.new)
        linked = [end for link in self.links for end in link if end >= n]
        return self.there[linked[0] - n] if linked else np.zeros(2)

    def _in_order(self) -> list[int]:
        """The new widgets, each after those that it gets data from."""
        order: list[int] = []
        waiting = list(range(len(self.new)))
        while waiting:
            ready = [
                i for i in waiting if not any(b == i and a in waiting for a, b in self.links)
            ] or waiting[:1]  # never a loop: the workflow has none
            order += ready
            waiting = [i for i in waiting if i not in ready]
        return order

    def _movable(self) -> list[np.ndarray]:
        """What moves together: each widget alone, each with all that follow from it, the parts
        that only one link holds together, and all. What was there before never moves."""
        n = len(self.new)
        links = [(a, b) for a, b in self.links.tolist() if a < n or b < n]
        together: list[set[int] | None] = [{i} for i in range(n)]
        together += [self._linked_to(i, links, both_ways=False) for i in range(n)]
        for number, link in enumerate(links):
            rest = links[:number] + links[number + 1 :]
            for end, other in (link, link[::-1]):
                part = self._linked_to(end, rest) if end < n else None
                together.append(part if part is not None and other not in part else None)
        if len(self.there):
            together.append(set(range(n)))
        movable = {frozenset(part): None for part in together if part is not None}
        return [np.array(sorted(part)) for part in movable if len(part) < n or len(self.there)]

    def _linked_to(
        self, start: int, links: Sequence[tuple[int, int]], both_ways: bool = True
    ) -> set[int] | None:
        """The new widgets that ``links`` lead to from ``start``, which is one of them, or
        ``None`` if they lead to one that was there before."""
        reached, queue = {start}, [start]
        while queue:
            last = queue.pop()
            nexts = {b for a, b in links if a == last}
            if both_ways:
                nexts |= {a for a, b in links if b == last}
            if any(i >= len(self.new) for i in nexts):
                return None
            queue += nexts - reached
            reached |= nexts
        return reached

    def _candidates(self, spots: np.ndarray, moved: np.ndarray, cost: float) -> np.ndarray:
        """The places to compare when ``moved`` move: by up to two columns and all rows. Most
        are too far away to cost less than ``cost``, whatever the rest says: they are left out."""
        reach = int(np.ptp(np.concatenate([spots, self.there])[:, 1]) // ROW) + 3
        steps = np.arange(-reach, reach + 0.5, 0.5)
        columns = np.arange(-2.0, 2.5, 0.5 if len(self.there) else 1.0)
        shifts = np.array([(c * COLUMN, r * ROW) for c in columns for r in steps])
        candidates = np.repeat(spots[None], len(shifts), axis=0)
        candidates[:, moved] += shifts[:, None]
        candidates = candidates[self._length(candidates, moved) < cost]
        rest = np.setdiff1d(np.arange(len(spots)), moved)
        free = np.ones(len(candidates), dtype=bool)
        for i in moved:
            free &= self._is_free(candidates[:, i], spots[rest])
        candidates = candidates[free]
        if len(moved) == 1 and len(rest):  # or it changes places with another one
            swapped = np.repeat(spots[None], len(rest), axis=0)
            swapped[:, moved[0]] = spots[rest]
            swapped[np.arange(len(rest)), rest] = spots[moved[0]]
            swapped = swapped[self._length(swapped, moved) < cost]
            candidates = np.concatenate([candidates, swapped])
        return candidates

    def _is_free(self, middles: np.ndarray, others: np.ndarray) -> np.ndarray:
        """Whether a widget has room at each of ``middles``, with the new ones at ``others``."""
        boxes = np.concatenate([self.boxes, np.concatenate([others, others], axis=1) + ROOM])
        mine = np.concatenate([middles, middles], axis=1) + ROOM
        overlap = (mine[:, None, :2] < boxes[None, :, 2:]) & (
            mine[:, None, 2:] > boxes[None, :, :2]
        )
        return ~overlap.all(axis=2).any(axis=1)

    # ------------------------------------------------------------------
    # What it costs

    def cost(self, spots: np.ndarray, moved: np.ndarray) -> np.ndarray:
        """How bad each of ``spots`` is, as far as it depends on where the ``moved`` widgets
        are; the axis before the last is for the new widgets."""
        is_mine = np.isin(self.links, moved).any(axis=1)
        mine, rest = self.links[is_mine], self.links[~is_mine]
        # The rest is where it is in each of the spots.
        ends, others = self._ends(spots, mine), self._ends(spots[:1], rest)
        boxes = np.concatenate([spots, spots], axis=2) + ROOM
        fixed = np.broadcast_to(self.boxes, (len(spots), *self.boxes.shape))
        owners = np.concatenate([np.arange(len(self.new)), self.box_of])
        behind = _count_behind(mine, ends, np.concatenate([boxes, fixed], axis=1), owners)
        behind += _count_behind(rest, others, boxes[:, moved], moved)
        own = np.concatenate([ends, ends], axis=3) + NAME
        across = _inside(_curves(ends[:, :, 0], ends[:, :, 1])[:, :, None], own).sum(axis=(1, 2))
        crossings = _count_crossings(mine, ends, rest, others)
        return self._length(spots, moved) + BEHIND * behind + ACROSS * across + CROSSING * crossings

    def _ends(self, spots: np.ndarray, links: np.ndarray) -> np.ndarray:
        """The middles of the widgets at both ends of each of ``links``; the axis before the
        last is for the two ends."""
        there = np.broadcast_to(self.there, (len(spots), *self.there.shape))
        return np.concatenate([spots, there], axis=1)[:, links]

    def _length(self, spots: np.ndarray, moved: np.ndarray) -> np.ndarray:
        """The part of the cost that comes from how the links go."""
        links = self.links[np.isin(self.links, moved).any(axis=1)]
        ends = self._ends(spots, links)
        columns, rows = np.moveaxis((ends[:, :, 1] - ends[:, :, 0]) / [COLUMN, ROW], -1, 0)
        length = (
            CLOSE * np.clip(1 - columns, 0, None)
            + BACKWARD * np.clip(0.5 - columns, 0, None)
            + LONG * np.clip(columns - 1, 0, None)
            + STEEP * np.abs(rows)
            + FAR * np.clip(np.abs(rows) - 2, 0, None)
        ).sum(axis=1)
        # In doubt, widgets are high up and at the left.
        return length + 0.001 * (spots[:, moved] @ [0.3 / COLUMN, 1.0 / ROW]).sum(axis=1)


def _count_behind(
    links: np.ndarray, ends: np.ndarray, boxes: np.ndarray, owners: np.ndarray
) -> np.ndarray:
    """How many times one of ``links`` runs through one of ``boxes`` that isn't at its end.
    ``owners`` are the widgets of the boxes."""
    curves = _curves(ends[:, :, 0], ends[:, :, 1])
    is_end = (links[:, None, :] == owners[None, :, None]).any(axis=2)
    return (_inside(curves[:, :, None], boxes[:, None]) & ~is_end).sum(axis=(1, 2))


def _count_crossings(
    mine: np.ndarray, ends: np.ndarray, rest: np.ndarray, others: np.ndarray
) -> np.ndarray:
    """How many pairs of links cross, as if they were straight: ``mine`` with each other and
    with the ``rest``."""
    others = np.broadcast_to(others, (len(ends), *others.shape[1:]))
    links, places = np.concatenate([mine, rest]), np.concatenate([ends, others], axis=1)
    start, end = places[:, :, 0] + [ANCHOR, 0.0], places[:, :, 1] - [ANCHOR, 0.0]
    first, second = np.triu_indices(len(mine), 1, len(links))
    counts = ~(links[first][:, :, None] == links[second][:, None, :]).any(axis=(1, 2))
    first, second = first[counts], second[counts]
    a, b, c, d = start[:, first], end[:, first], start[:, second], end[:, second]
    crossing = (_side(a, b, c) * _side(a, b, d) < 0) & (_side(c, d, a) * _side(c, d, b) < 0)
    return crossing.sum(axis=1)


def _inside(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Whether any of the points (the axis before the last) is in the box."""
    x, y = points[..., 0], points[..., 1]
    left, top, right, bottom = np.moveaxis(boxes[..., None, :], -1, 0)
    return ((x > left) & (x < right) & (y > top) & (y < bottom)).any(axis=-1)


def _side(a: np.ndarray, b: np.ndarray, point: np.ndarray) -> np.ndarray:
    """On which side of the line from ``a`` to ``b`` each point is, by its sign."""
    along, to = b - a, point - a
    return along[..., 0] * to[..., 1] - along[..., 1] * to[..., 0]
