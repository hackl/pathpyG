"""Degree statistics and clustering of static graphs, without pathpyG.

Every function that takes a `mode` accepts "in", "out" and "total". The total degree of a node in
a directed graph is the sum of its in-degree and its out-degree. An undirected graph has one
degree per node and ignores the mode.

Degrees count every parallel edge, and a self-loop of an undirected graph once (the convention
pathpyG has today, see `oracle_degrees.py`). Clustering and triads refer to the simple graph.

Some definitions are not decided yet. The oracle then has an argument that selects one reading,
the constants below list the readings, and the tests accept each of them.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from typing import Any

import networkx as nx

from . import oracle_degrees
from .zoo import GraphSpec

#: Which edge `exclude_backlink` leaves out of the degree of a neighbour j of node i (not decided).
#: "edge back": one edge from j to i, if there is one.
#: "edge of arrival": the edge from i to j, with both ends if it is a self-loop.
#: "end of arrival": only the end of that edge at which one arrives (the excess degree). This
#: differs from "edge of arrival" only for a self-loop of a directed graph.
BACKLINK_READINGS = ("edge back", "edge of arrival", "end of arrival")

#: What the mean neighbour degree averages over (not decided). The readings agree on a simple graph.
#: "every edge": the documented formula, a neighbour counts once per parallel edge, over m or 2m.
#: "simple graph": the same on the graph without self-loops and with parallel edges merged.
#: "every neighbour": as "every edge", but over the number of neighbours that were added up. This
#: differs from 2m by the number of self-loops of an undirected graph.
COUNTING_READINGS = ("every edge", "simple graph", "every neighbour")

#: Which neighbours count for the clustering of a directed graph (not decided).
#: "any orientation": predecessors and successors (Fagiolo 2007, networkx).
#: "successors": successors only, which is what pathpyG does today without documenting it.
CLUSTERING_READINGS = ("any orientation", "successors")


def edge_ends(spec: GraphSpec) -> list[tuple[Any, Any]]:
    """Return the pairs (node, neighbour), one per edge and per direction in which it can be followed.

    Directed: every edge as (source, target), so the neighbours are the successors. Undirected:
    every edge in both directions, and a self-loop once. Parallel edges are kept. By definition.
    """
    pairs = list(spec.edges)
    if not spec.directed:
        pairs += [(target, source) for source, target in spec.edges if source != target]
    return pairs


########################################################################################
# Degree statistics
########################################################################################


def degree_sequence(spec: GraphSpec, mode: str) -> dict[Any, int]:
    """Count the edges at every node. Origin: brute force over the edge list."""
    if mode == "total" and spec.directed:
        ins, outs = oracle_degrees.degrees(spec, "in"), oracle_degrees.degrees(spec, "out")
        return {node: ins[node] + outs[node] for node in spec.nodes}
    return oracle_degrees.degrees(spec, mode)


def degree_distribution(spec: GraphSpec, mode: str) -> list[float]:
    """Return P(d), the number of nodes with degree d over the number of nodes, for d = 0, ..., d_max.

    Isolated nodes count, with degree 0. Origin: brute force.
    """
    counts = Counter(degree_sequence(spec, mode).values())
    return [counts[d] / len(spec.nodes) for d in range(max(counts) + 1)]


def degree_raw_moment(spec: GraphSpec, k: int, mode: str) -> float:
    """Return the mean of d^k over all nodes, which equals the sum of d^k P(d). Origin: formula."""
    degrees = degree_sequence(spec, mode).values()
    return float(Fraction(sum(d**k for d in degrees), len(degrees)))


def degree_central_moment(spec: GraphSpec, k: int, mode: str) -> float:
    """Return the mean of (d - mean degree)^k over all nodes, divided by n and not by n - 1. Origin: formula."""
    degrees = degree_sequence(spec, mode).values()
    mean = Fraction(sum(degrees), len(degrees))
    return float(sum((d - mean) ** k for d in degrees) / len(degrees))


def mean_degree(spec: GraphSpec, mode: str) -> float:
    """Return the mean degree from the number of edges. Origin: formula.

    Every edge adds 1 to the sum of the in-degrees and 1 to the sum of the out-degrees. An
    undirected edge adds 2 to the sum of the degrees, but a self-loop adds only 1.
    """
    if spec.directed:
        total = len(spec.edges) * (2 if mode == "total" else 1)
    else:
        total = sum(1 if source == target else 2 for source, target in spec.edges)
    return total / len(spec.nodes)


def degree_generating_function(spec: GraphSpec, x: float, mode: str) -> float:
    """Return the mean of x^d over all nodes, which equals the sum of P(d) x^d, with 0^0 = 1. Origin: formula."""
    degrees = degree_sequence(spec, mode).values()
    return math.fsum(x**d for d in degrees) / len(degrees)


def degree_assortativity(spec: GraphSpec, mode: str, both_ways: bool = False) -> float:
    """Return the Pearson correlation of the degrees at the two ends of an edge.

    Directed: the correlation over the edges between the degree of the source and the degree of
    the target, both in the given mode. For "in" and "out" this is networkx'
    `degree_assortativity_coefficient(G, x=mode, y=mode)`. Undirected: every edge counts in both
    directions, which gives Equation 10.27 in Newman's "Networks", the formula pathpyG documents.

    With `both_ways`, the direction of the edges is ignored and every directed edge counts in both
    directions too. For the mode "total" it is not decided which of the two is meant.

    NaN if the degrees at one end do not vary (for example in a regular graph) or if there is no
    edge, because the correlation is 0 / 0 there; networkx returns NaN for a regular graph.
    Origin: formula, in integer arithmetic up to the last step.
    """
    degrees = degree_sequence(spec, mode)
    pairs = [(degrees[node], degrees[neighbor]) for node, neighbor in edge_ends(spec)]
    if both_ways and spec.directed:
        pairs += [(y, x) for x, y in pairs]
    count = len(pairs)
    sum_x, sum_y = sum(x for x, _ in pairs), sum(y for _, y in pairs)
    covariance = count * sum(x * y for x, y in pairs) - sum_x * sum_y
    variance_x = count * sum(x * x for x, _ in pairs) - sum_x**2
    variance_y = count * sum(y * y for _, y in pairs) - sum_y**2
    if variance_x == 0 or variance_y == 0:
        return math.nan
    return covariance / math.sqrt(variance_x * variance_y)


def _simplified(spec: GraphSpec) -> GraphSpec:
    """Return the graph without self-loops and with parallel edges merged."""
    kept = {(edge if spec.directed else frozenset(edge)): edge for edge in spec.edges if edge[0] != edge[1]}
    return replace(spec, edges=tuple(kept.values()))


def _ends_at(spec: GraphSpec, edge: tuple[Any, Any], node: Any, mode: str) -> int:
    """Return how much one edge adds to the degree of a node."""
    source, target = edge
    if not spec.directed:
        return int(node in edge)
    return int(mode in ("in", "total") and target == node) + int(mode in ("out", "total") and source == node)


def mean_neighbor_degree(
    spec: GraphSpec, mode: str, backlink: str | None = None, counting: str = "every edge"
) -> float:
    """Return the sum of the degrees of all neighbours of all nodes, over m (directed) or 2m (undirected).

    This is the formula pathpyG documents. The neighbours of a node in a directed graph are its
    successors. `counting` is one of the `COUNTING_READINGS`.

    `backlink` is one of the `BACKLINK_READINGS` and says which edge is left out of the degree of
    a neighbour; None leaves out nothing. In an undirected graph all readings leave out the edge
    between the node and its neighbour. In a directed graph the readings differ: along the edge
    (i, j) the reading "edge back" lowers the out-degree of j if (j, i) is an edge, and "edge of
    arrival" lowers the in-degree of j.

    NaN if there is no edge, because the mean is 0 / 0 there. Origin: brute force.
    """
    if counting == "simple graph":
        spec = _simplified(spec)
    if not spec.edges:
        return math.nan
    degrees = degree_sequence(spec, mode)
    edges = set(spec.edges)
    ends = edge_ends(spec)
    total = 0
    for node, neighbor in ends:
        total += degrees[neighbor]
        if backlink is None:
            continue
        if not spec.directed or backlink == "edge of arrival":
            total -= _ends_at(spec, (node, neighbor), neighbor, mode)
        elif backlink == "edge back":
            total -= _ends_at(spec, (neighbor, node), neighbor, mode) if (neighbor, node) in edges else 0
        else:
            total -= int(mode in ("in", "total"))
    if spec.directed or counting == "every neighbour":
        return total / len(ends)
    return total / (2 * len(spec.edges))


########################################################################################
# Clustering
########################################################################################


def _simple_graph(spec: GraphSpec) -> nx.Graph | nx.DiGraph:
    """Return the networkx graph without self-loops and with parallel edges merged."""
    graph = nx.DiGraph() if spec.directed else nx.Graph()
    graph.add_nodes_from(spec.nodes)
    graph.add_edges_from((source, target) for source, target in spec.edges if source != target)
    return graph


def local_clustering(spec: GraphSpec, neighbors: str = "any orientation") -> dict[Any, float]:
    """Return the local clustering coefficient of every node of the simple graph.

    Undirected: the number of edges between the k neighbours of a node over k (k - 1) / 2.
    Directed, "any orientation": Fagiolo's coefficient (2007), the number of directed triangles
    through the node in any orientation over 2 (k_total (k_total - 1) - 2 k_reciprocal).
    Directed, "successors": the number of edges between the k successors over k (k - 1).
    0 if the denominator is 0. Origin: networkx, and brute force for "successors".
    """
    if spec.directed and neighbors == "successors":
        triads = closed_triads(spec, neighbors)
        degrees = dict(_simple_graph(spec).out_degree())
        return {v: len(triads[v]) / (k * (k - 1)) if k > 1 else 0.0 for v, k in degrees.items()}
    return nx.clustering(_simple_graph(spec))


def average_clustering(spec: GraphSpec, neighbors: str = "any orientation") -> float:
    """Return the mean of the local clustering coefficients over all nodes.

    Nodes with fewer than two neighbours count as 0. Origin: formula.
    """
    return math.fsum(local_clustering(spec, neighbors).values()) / len(spec.nodes)


def closed_triads(spec: GraphSpec, neighbors: str = "any orientation") -> dict[Any, list[list[Any]]]:
    """Return, for every node v, the edges (x, y) between two neighbours x and y of v.

    The three nodes differ, so a self-loop belongs to no triad. Undirected: each edge is listed as
    (x, y) and as (y, x). Directed: `neighbors` is one of the `CLUSTERING_READINGS`. Sorted pairs.
    Origin: brute force over all pairs of nodes.
    """
    edges = set(edge_ends(spec))
    linked = edges if neighbors == "successors" else edges | {(y, x) for x, y in edges}
    return {
        v: sorted(
            [x, y]
            for x, y in itertools.permutations(spec.nodes, 2)
            if v not in (x, y) and {(v, x), (v, y)} <= linked and (x, y) in edges
        )
        for v in spec.nodes
    }
