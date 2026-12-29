"""Right answers for path data, ID mappings, path files and the lifting of orders.

A walk is a sequence of node IDs in which nodes may repeat; a walk of n nodes has n - 1 edges.
Edges are given as pairs of node indices. Nothing here follows the algorithm of pathpyG.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any, Sequence

from .zoo import GraphSpec

########################################################################################
# Path data and path files
########################################################################################


def walk_lengths(walks: Sequence[tuple]) -> dict[str, Any]:
    """Return the number of walks and the edges and nodes of each. Origin: formula.

    A walk of n nodes has n - 1 edges. A walk without nodes has no edges (not -1).
    """
    return {
        "walks": len(walks),
        "edges": [max(len(walk) - 1, 0) for walk in walks],
        "nodes": [len(walk) for walk in walks],
    }


def walk_edges(walks: Sequence[tuple]) -> list[tuple]:
    """Return the edges as pairs of occurrences (number of the walk, position in it). Origin: brute force.

    Every edge joins neighbouring positions of one walk; no edge joins two walks.
    """
    return [
        ((number, position), (number, position + 1))
        for number, walk in enumerate(walks)
        for position in range(len(walk) - 1)
    ]


def parse_path_text(text: str, weight: bool = True, sep: str = ",") -> tuple[list[tuple], list[float]]:
    """Return the walks and the weights in the text of an n-gram file. Origin: split of each line.

    One walk per line; with `weight` the last field is its weight, otherwise the weight is 1. The
    IDs are returned as they are written in the file, as text; whether the ID 10 should become a
    number is undecided. A blank line is skipped; to refuse it is undecided as well, and the tests
    accept both. Quoted fields are not supported.
    """
    rows = [line.split(sep) for line in text.split("\n") if line]
    if weight:
        return [tuple(row[:-1]) for row in rows], [float(row[-1]) for row in rows]
    return [tuple(row) for row in rows], [1.0] * len(rows)


########################################################################################
# Lifting the order of a graph
########################################################################################


def index_edges(spec: GraphSpec, ordered: bool) -> list[tuple[int, int]]:
    """Return the edges of a zoo entry as pairs of node indices. Origin: the edge list.

    An undirected edge gives one pair per direction and an undirected self-loop one pair. The pairs
    are sorted if `ordered`; otherwise they keep the order of the zoo entry.
    """
    index = {node: position for position, node in enumerate(spec.nodes)}
    pairs = []
    for source, target in spec.edges:
        pairs.append((index[source], index[target]))
        if not spec.directed and source != target:
            pairs.append((index[target], index[source]))
    return sorted(pairs) if ordered else pairs


def line_graph(edges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the sorted edges of the directed line graph. Origin: brute force over all pairs of edges.

    Node i of the line graph is the i-th edge, in the order given. Edge i leads to edge j if i ends
    where j starts. A self-loop therefore follows itself, and parallel edges are separate nodes.
    """
    return [
        (i, j)
        for (i, (_, middle)), (j, (start, _)) in itertools.product(enumerate(edges), repeat=2)
        if middle == start
    ]


def combine(source: float, target: float, aggr: str) -> float:
    """Return the value of an edge from the values of its two nodes. Origin: formula of the documentation."""
    formulas = {
        "src": source,
        "dst": target,
        "max": max(source, target),
        "mul": source * target,
        "add": source + target,
    }
    return formulas[aggr]


def _edge_walks(edges: Sequence[tuple[int, int]], length: int) -> list[tuple[int, ...]]:
    """Return all walks of `length` edges as tuples of edge positions, by trying every combination."""
    return [
        walk
        for walk in itertools.product(range(len(edges)), repeat=length)
        if all(edges[i][1] == edges[j][0] for i, j in zip(walk, walk[1:]))
    ]


def _lifted_weight(values: Sequence[float], aggr: str) -> float:
    """Return the weight of an edge of order k from the weights of the k first-order edges it covers.

    Lifting k - 1 times combines neighbours again and again, as in Pascal's triangle: the i-th value
    enters binomial(k - 1, i) times into the sum ("add") or the product ("mul").
    """
    steps = len(values) - 1
    if aggr == "add":
        return sum(math.comb(steps, i) * value for i, value in enumerate(values))
    if aggr == "mul":
        return math.prod(value ** math.comb(steps, i) for i, value in enumerate(values))
    return {"src": values[0], "dst": values[-1], "max": max(values)}[aggr]


def higher_order_graph(
    edges: Sequence[tuple[int, int]], num_nodes: int, order: int, weights: Sequence[float] | None, aggr: str
) -> dict[str, Any]:
    """Return the graph of the given order before equal nodes are merged. Origin: brute force.

    The nodes of order k are all walks of k nodes. An edge is a walk of k + 1 nodes and leads from
    its first k nodes to its last k nodes. Walks over different parallel edges count separately.
    The weight of an edge follows `_lifted_weight`; it is None if `weights` is None.
    """

    def visited(walk: tuple[int, ...]) -> tuple[int, ...]:
        return (edges[walk[0]][0], *(edges[position][1] for position in walk))

    if order == 1:
        nodes = [(node,) for node in range(num_nodes)]
    else:
        nodes = [visited(walk) for walk in _edge_walks(edges, order - 1)]
    lifted = []
    for walk in _edge_walks(edges, order):
        weight = None if weights is None else _lifted_weight([weights[position] for position in walk], aggr)
        lifted.append((visited(walk)[:-1], visited(walk)[1:], weight))
    return {"nodes": sorted(nodes), "edges": sorted(lifted)}


def merged_graph(graph: dict[str, Any], aggr: str) -> dict[str, Any]:
    """Merge equal nodes and equal edges of `higher_order_graph`. Origin: brute force.

    The weights of equal edges are reduced with `aggr` ("sum", "mean", "min" or "max"); an edge
    without a weight counts as 1.
    """
    groups = defaultdict(list)
    for source, target, weight in graph["edges"]:
        groups[source, target].append(1.0 if weight is None else weight)
    reduce = {"sum": math.fsum, "mean": lambda x: math.fsum(x) / len(x), "min": min, "max": max}[aggr]
    return {"nodes": sorted(set(graph["nodes"])), "edges": {edge: reduce(values) for edge, values in groups.items()}}
