"""Communities among a table's rows, as Orange's Louvain Clustering finds them with networkx
and python-louvain, for many rows and in less time and memory.

Orange connects each row with its ``k`` nearest rows. The weight of a connection is the share
of the nearest rows that two rows have in common, among all nearest rows of the two (the
Jaccard index). Louvain's method then moves one row after the other, in a random order, to
the community that it is connected with the most, until nothing changes. The communities
become the nodes of a new graph, and so on, until that doesn't help any more.

networkx keeps a dictionary for each connection, some 15 KB for a row with 30 neighbours. Here
the graph is in arrays (:class:`Graph`), and the method does the same steps with plain
numbers (:class:`_Level`), more than three times as fast.

**The communities are Orange's** for the same nearest rows and seed. Each step depends on the
ones before, on the random numbers and, where two communities are equally good, on rounding.
So the connections of a node are in the order that they have in python-louvain's graph, and
everything is added up in python-louvain's order.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import numpy as np
from scipy.sparse import csr_matrix

from orangecontrib.cloud.server.ops.parallel import Report, in_threads

__all__ = [
    "Graph",
    "communities",
    "connected",
    "expected_seconds",
    "expected_visits",
    "graph_bytes",
    "search_bytes",
]

#: python-louvain's: less than this is no improvement.
LEAST_IMPROVEMENT = 1e-7
#: How many marks each core keeps at a time, and how many of a node's connections.
MARKS_AT_ONCE, CONNECTIONS_AT_ONCE = 2**25, 2**16
#: After how many nodes a level says how far it is.
NODES_AT_ONCE = 1000
#: How many times each node is looked at, for each root of the number of nodes, and how long
#: that takes compared with adding up its connections (measured).
VISITS, SUMS_PER_VISIT = 0.22, 1.6
#: How many nodes are timed.
TRIAL_NODES = 2000
#: What a node is connected with, if that is only its own community.
AT_HOME = ()


class Graph(NamedTuple):
    """Nodes, each connected with others and usually with itself. The connections of the
    node ``i`` are at the places from ``starts[i]`` to ``starts[i + 1]``."""

    starts: np.ndarray
    others: np.ndarray
    #: The number of each connection's weight in ``weights``.
    kinds: np.ndarray | None
    weights: np.ndarray

    def weights_at(self, places: slice) -> np.ndarray:
        """The weights of some connections."""
        return self.weights[places if self.kinds is None else self.kinds[places]]


def connected(near: np.ndarray, threads: int, report: Report) -> Graph:
    """The graph that Orange makes of the rows whose nearest rows are ``near``."""
    n_rows, k = near.shape
    # Orange goes through each row's nearest ones as a set of numbers has them.
    order = np.empty_like(near)
    step = max(1, CONNECTIONS_AT_ONCE // k)
    for part in _parts(n_rows, step):
        report(0, 1)
        order[part] = [list(set(rows)) for rows in near[part].tolist()]
    # When each connection was added, the last one first: the larger number is the one to keep.
    when = np.arange(n_rows * k, 0, -1)
    starts = np.arange(0, n_rows * k + 1, k)
    added = csr_matrix((when, order.ravel(), starts), shape=(n_rows, n_rows))
    added.has_sorted_indices = False
    turned = added.T.tocsr()
    parts = _parts(n_rows, max(1, min(step, MARKS_AT_ONCE // n_rows)))
    found: list[Any] = [None] * len(parts)

    def connect(i: int) -> None:
        part = parts[i]
        both = added[part].maximum(turned[part])
        rows = np.repeat(np.arange(both.shape[0]), np.diff(both.indptr))
        # python-louvain copies the graph, which puts the rows before a row first.
        before = both.indices < part.start + rows
        places = np.where(before, both.indices, n_rows + len(when) - both.data)
        others = both.indices[np.lexsort((places, rows))]
        is_near = np.zeros((both.shape[0], n_rows), dtype=bool)
        is_near[np.arange(both.shape[0])[:, None], near[part]] = True
        common = np.empty(len(others), dtype=np.uint8)
        for some in _parts(len(others), max(1, CONNECTIONS_AT_ONCE // k)):
            common[some] = is_near[rows[some], near[others[some]].T].sum(axis=0)
        found[i] = np.diff(both.indptr), others, common

    in_threads(connect, range(len(parts)), threads, report)
    counts, others, common = (np.concatenate(arrays) for arrays in zip(*found, strict=True))
    shared = np.arange(k + 1)
    return Graph(np.append(0, np.cumsum(counts)), others, common, shared / (2 * k - shared))


def _parts(n: int, step: int) -> list[slice]:
    return [slice(start, min(start + step, n)) for start in range(0, n, step)]


def _summed(graph: Graph, nodes: Iterable[int]) -> tuple[list[float], list[float]]:
    """How much some nodes are connected in all, and how much with themselves."""
    sums, loops = [], []
    for node in nodes:
        places = slice(graph.starts[node], graph.starts[node + 1])
        others, weights = graph.others[places].tolist(), graph.weights_at(places).tolist()
        loop = weights[others.index(node)] if node in others else 0.0
        loops.append(loop)
        sums.append(float(sum(weights) + loop))
    return sums, loops


def expected_visits(graph: Graph) -> float:
    """How many times Louvain's method looks at a node, about."""
    n_nodes = len(graph.starts) - 1
    return n_nodes * max(5.0, VISITS * n_nodes**0.5)


def expected_seconds(graph: Graph) -> float:
    """How long it takes to find the communities, about."""
    n_nodes = len(graph.starts) - 1
    nodes = np.linspace(0, n_nodes - 1, min(n_nodes, TRIAL_NODES)).astype(int).tolist()
    started = time.perf_counter()
    _summed(graph, nodes)
    of_node = (time.perf_counter() - started) / len(nodes)
    return SUMS_PER_VISIT * of_node * expected_visits(graph)


def graph_bytes(n_rows: int, k: int) -> int:
    """The memory for making the graph (measured)."""
    return 50 * n_rows * k + 2**28


def search_bytes(n_rows: int) -> int:
    """The memory for finding the communities, at most: the ones that each node is connected
    with (measured: 700 to 2,400 bytes for each, and 3,900 for random numbers in 50
    columns)."""
    return 4000 * n_rows


class _Level:
    """The nodes of a graph, each in a community of its own at first. The names in
    python-louvain's ``Status`` are in brackets."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self.starts = graph.starts.tolist()
        n_nodes = len(self.starts) - 1
        #: How much each node is connected in all (``gdegrees``), and with itself (``loops``).
        self.sums, self.loops = _summed(graph, range(n_nodes))
        self.total = sum(self.sums) / 2
        #: The community of each node (``node2com``), how much the nodes of each are connected
        #: (``degrees``), and with each other (``internals``).
        self.community = list(range(n_nodes))
        self.connected, self.inside = self.sums.copy(), self.loops.copy()
        #: The communities that each node is connected with, and how much: ``None`` if one of
        #: the others moved since then, and :data:`AT_HOME` if it is only its own.
        self.near: list[Any] = [None] * n_nodes

    def modularity(self, resolution: float) -> float:
        """How much better the communities are than random ones."""
        used = np.unique(self.community)
        inside, connected = np.array(self.inside)[used], np.array(self.connected)[used]
        shares = connected / (2.0 * self.total)
        return float((inside * resolution / self.total - shares**2).sum())

    def move(self, resolution: float, random: Any, passed: Callable[[int], None]) -> float:
        """Move nodes to better communities, one after the other, until that doesn't help any
        more. Returns the modularity. ``passed(n)`` is called after each ``n`` nodes."""
        after, before = self.modularity(resolution), -np.inf
        moved = True
        while moved and after - before >= LEAST_IMPROVEMENT:
            order = list(range(len(self.community)))
            random.shuffle(order)
            moved = False
            for start in range(0, len(order), NODES_AT_ONCE):
                some = order[start : start + NODES_AT_ONCE]
                moved |= self._move(some, resolution, random.shuffle)
                passed(len(some))
            before, after = after, self.modularity(resolution)
        return after

    def _move(self, nodes: list[int], resolution: float, shuffle: Callable[[list], None]) -> bool:
        """Move the ``nodes``, if another community is better. Whether one was."""
        sums, loops, near = self.sums, self.loops, self.near
        community, connected, inside = self.community, self.connected, self.inside
        twice, moved = self.total * 2.0, False
        for node in nodes:
            old, own = community[node], sums[node]
            connected[old] -= own
            found = near[node]
            if found is None:
                found = near[node] = self._near(node)
            if found is AT_HOME:  # there is nowhere to go
                connected[old] += own
                continue
            share, loop, weights = own / twice, loops[node], dict(found)
            here = weights.get(old, 0.0)
            cost = -here + resolution * connected[old] * share
            inside[old] = inside[old] - here - loop
            best, most = old, 0
            choices = found.copy()
            shuffle(choices)
            for number, weight in choices:
                gain = cost + weight - resolution * connected[number] * share
                if gain > most:
                    best, most = number, gain
            community[node] = best
            connected[best] += own
            inside[best] = inside[best] + (weights.get(best, 0.0) + loop)
            if best != old:
                moved = True
                for other in self._others(node):
                    near[other] = None
                near[node] = AT_HOME if weights.keys() == {best} else found
        return moved

    def _others(self, node: int) -> list[int]:
        return self.graph.others[self.starts[node] : self.starts[node + 1]].tolist()

    def _near(self, node: int) -> Any:
        """How much a node is connected with each community."""
        places, community = slice(self.starts[node], self.starts[node + 1]), self.community
        others, weights = self.graph.others[places].tolist(), self.graph.weights_at(places)
        near: dict[int, float] = {}
        for other, weight in zip(others, weights.tolist(), strict=True):
            if other != node:
                number = community[other]
                if number in near:
                    near[number] += weight
                else:
                    near[number] = weight
        return AT_HOME if near.keys() <= {community[node]} else list(near.items())

    def names(self) -> list[int]:
        """The communities of the nodes with the numbers from 0, as python-louvain numbers
        them: those that are too large get the free ones."""
        found = set(self.community)
        wanted = set(range(len(found)))
        new = dict(zip(found - wanted, wanted - found, strict=True))
        return [new.get(number, number) for number in self.community]


def _of_communities(graph: Graph, names: np.ndarray) -> tuple[Graph, np.ndarray]:
    """The graph whose nodes are the communities ``names`` of a graph's nodes, and the name of
    each new node."""
    found, first, places = np.unique(names, return_index=True, return_inverse=True)
    order = np.argsort(first)  # new nodes in the order in which the old ones have them
    n_nodes = len(found)
    node_of = np.argsort(order)[places]
    counts = np.diff(graph.starts)

    def connections(part: slice) -> tuple[np.ndarray, np.ndarray]:
        """Those of some old nodes, each once, from the node that comes first: the two new
        nodes as one number, and the weights."""
        rows = np.repeat(np.arange(part.start, part.stop), counts[part])
        places = slice(graph.starts[part.start], graph.starts[part.stop])
        once = graph.others[places] >= rows
        one, other = node_of[rows[once]], node_of[graph.others[places][once]]
        low, high = np.minimum(one, other), np.maximum(one, other)
        return low * n_nodes + high, graph.weights_at(places)[once]

    parts = _parts(len(names), max(1, CONNECTIONS_AT_ONCE * len(names) // len(graph.others)))
    seen, before, n_before = [], [], 0
    for part in parts:
        pairs, _ = connections(part)
        new, first = np.unique(pairs, return_index=True)
        seen.append(new)
        before.append(first + n_before)
        n_before += len(pairs)
    pairs, places = np.unique(np.concatenate(seen), return_inverse=True)
    when, sums = np.full(len(pairs), n_before), np.zeros(len(pairs))
    np.minimum.at(when, places, np.concatenate(before))
    for part in parts:
        some, weights = connections(part)
        np.add.at(sums, np.searchsorted(pairs, some), weights)

    low, high = np.divmod(pairs, n_nodes)
    apart = low != high
    rows, others = np.append(low, high[apart]), np.append(high, low[apart])
    places = np.lexsort((np.append(when, when[apart]), rows))
    starts = np.append(0, np.cumsum(np.bincount(rows, minlength=n_nodes)))
    weights = np.append(sums, sums[apart])[places]
    return Graph(starts, others[places], None, weights), found[order]


def communities(
    graph: Graph, resolution: float, seed: int, passed: Callable[[int], None]
) -> np.ndarray:
    """The number of each node's community, from 0 for the largest one, as Orange numbers
    them."""
    random = np.random.RandomState(seed)
    level = _Level(graph)
    best = level.move(resolution, random, passed)
    names = np.array(level.names())
    while True:
        graph, nodes = _of_communities(graph, np.array(level.names()))
        level = _Level(graph)
        found = level.move(resolution, random, passed)
        if found - best < LEAST_IMPROVEMENT:
            break
        best = found
        new = np.empty(len(nodes), dtype=np.int64)
        new[nodes] = level.names()
        names = new[names]
    # Orange: by the number of their rows.
    ranks = np.empty(names.max() + 1, dtype=np.int32)
    ranks[np.argsort(np.bincount(names))[::-1]] = np.arange(len(ranks))
    return ranks[names]
