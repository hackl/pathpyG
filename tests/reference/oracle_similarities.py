"""Node similarities of the zoo graphs from set arithmetic, networkx and sums over walks.

Every function returns a dictionary keyed by pairs of nodes. The neighbours N(v) of a node are the
targets of its edges, as a set: parallel edges give one neighbour, a self-loop makes a node its own
neighbour, and in a directed graph only the successors count, as in pathpyG today.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import networkx as nx
import numpy as np

from .zoo import GraphSpec

Pair = tuple[Any, Any]


def all_pairs(spec: GraphSpec) -> list[Pair]:
    """Return all ordered pairs of nodes, each node paired with itself included."""
    return [(v, w) for v in spec.nodes for w in spec.nodes]


def neighbours(spec: GraphSpec) -> dict[Any, set[Any]]:
    """Return the set of neighbours (directed: successors) of every node. Origin: brute force."""
    result: dict[Any, set[Any]] = {node: set() for node in spec.nodes}
    for source, target in spec.edges:
        result[source].add(target)
        if not spec.directed:
            result[target].add(source)
    return result


def adjacency(spec: GraphSpec) -> np.ndarray:
    """Return the adjacency matrix, rows are sources. Origin: brute force.

    Every parallel edge adds 1. An undirected self-loop adds 1 to the diagonal, the convention
    pathpyG has today; many textbooks, *Networks* by Newman among them, use 2.
    """
    index = {node: position for position, node in enumerate(spec.nodes)}
    matrix = np.zeros((len(spec.nodes), len(spec.nodes)))
    for source, target in spec.edges:
        matrix[index[source], index[target]] += 1
        if not spec.directed and source != target:
            matrix[index[target], index[source]] += 1
    return matrix


def spectral_radius(spec: GraphSpec) -> float:
    """Return the largest absolute eigenvalue of the adjacency matrix. Origin: numpy.

    It is exactly 0 if there is no closed walk (networkx decides that), where a numerical
    eigenvalue could be a tiny number instead.
    """
    graph = nx.DiGraph([edge for u, v in spec.edges for edge in ((u, v), *(() if spec.directed else ((v, u),)))])
    if nx.is_directed_acyclic_graph(graph):
        return 0.0
    return float(np.abs(np.linalg.eigvals(adjacency(spec))).max())


########################################################################################
# Pairs for which a definition holds as written
########################################################################################


def pairs_with_neighbours(spec: GraphSpec) -> list[Pair]:
    """Return the pairs in which both nodes have a neighbour (no division by zero in overlap and cosine)."""
    adjacent = neighbours(spec)
    return [(v, w) for v, w in all_pairs(spec) if adjacent[v] and adjacent[w]]


def pairs_without_any_neighbour(spec: GraphSpec) -> list[Pair]:
    """Return the pairs in which neither node has a neighbour."""
    adjacent = neighbours(spec)
    return [(v, w) for v, w in all_pairs(spec) if not adjacent[v] and not adjacent[w]]


def pairs_without_degree_one_neighbour(spec: GraphSpec) -> list[Pair]:
    """Return the pairs without a common neighbour u for which |N(u)| = 1."""
    adjacent = neighbours(spec)
    return [(v, w) for v, w in all_pairs(spec) if all(len(adjacent[u]) != 1 for u in adjacent[v] & adjacent[w])]


def pairs_with_degree_one_neighbour(spec: GraphSpec) -> list[Pair]:
    """Return the pairs with a common neighbour u for which |N(u)| = 1, so that log |N(u)| = 0."""
    adjacent = neighbours(spec)
    return [(v, w) for v, w in all_pairs(spec) if any(len(adjacent[u]) == 1 for u in adjacent[v] & adjacent[w])]


def pairs_with_edges(spec: GraphSpec) -> list[Pair]:
    """Return the pairs in which both nodes have an edge, incoming or outgoing."""
    touched = {node for edge in spec.edges for node in edge}
    return [(v, w) for v, w in all_pairs(spec) if v in touched and w in touched]


########################################################################################
# Measures on paths and neighbour sets
########################################################################################


def inverse_path_length(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return 1 / d(v, w) with the number of edges d(v, w) on a shortest path from v to w.

    Infinity for d = 0, as pathpyG documents, and 0 if w cannot be reached from v.
    Origin: distances from networkx on the simple graph.
    """
    graph = nx.DiGraph() if spec.directed else nx.Graph()
    graph.add_nodes_from(spec.nodes)
    graph.add_edges_from(spec.edges)
    distance = dict(nx.all_pairs_shortest_path_length(graph))
    return {(v, w): math.inf if v == w else 1 / distance[v].get(w, math.inf) for v, w in pairs}


def common_neighbors(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, int]:
    """Return |N(v) & N(w)|. Origin: set arithmetic."""
    adjacent = neighbours(spec)
    return {(v, w): len(adjacent[v] & adjacent[w]) for v, w in pairs}


def overlap(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return |N(v) & N(w)| / min(|N(v)|, |N(w)|). Origin: set arithmetic.

    Needs pairs in which both nodes have a neighbour; the definition is 0 / 0 for the others.
    """
    adjacent = neighbours(spec)
    return {(v, w): len(adjacent[v] & adjacent[w]) / min(len(adjacent[v]), len(adjacent[w])) for v, w in pairs}


def jaccard(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return |N(v) & N(w)| / |N(v) | N(w)|. Origin: set arithmetic.

    For two nodes without neighbours the definition is 0 / 0. The value is 1 (equal sets), the
    convention pathpyG has today; networkx returns 0. Which one is right is not decided.
    """
    adjacent = neighbours(spec)
    result = {}
    for v, w in pairs:
        union = adjacent[v] | adjacent[w]
        result[v, w] = len(adjacent[v] & adjacent[w]) / len(union) if union else 1.0
    return result


def adamic_adar(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the sum of 1 / log |N(u)| over the common neighbours u of v and w. Origin: set arithmetic.

    The logarithm is the natural one and |N(u)| counts distinct neighbours. A common neighbour with
    |N(u)| = 1 would divide by log 1 = 0. It adds 0 here, which is one of several possible choices
    and not decided. With |N(u)| = 0, possible in a directed graph, it adds the limit 1 / log 0 = 0.
    """
    adjacent = neighbours(spec)
    return {
        (v, w): math.fsum(1 / math.log(len(adjacent[u])) for u in adjacent[v] & adjacent[w] if len(adjacent[u]) > 1)
        for v, w in pairs
    }


def networkx_link_prediction(spec: GraphSpec, measure: str) -> dict[Pair, float]:
    """Return a measure for all pairs of different nodes of a simple undirected graph that have neighbours.

    `measure` is "jaccard_coefficient" or "adamic_adar_index". Origin: networkx.
    """
    graph = nx.Graph(spec.edges)
    pairs = [(v, w) for v, w in pairs_with_neighbours(spec) if v != w]
    return {(v, w): value for v, w, value in getattr(nx, measure)(graph, pairs)}


########################################################################################
# Measures on the adjacency matrix
########################################################################################


def _keyed(spec: GraphSpec, matrix: np.ndarray, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the entries of a matrix for the given pairs of nodes."""
    index = {node: position for position, node in enumerate(spec.nodes)}
    return {(v, w): float(matrix[index[v], index[w]]) for v, w in pairs}


def _walk_sum(spec: GraphSpec, beta: float) -> np.ndarray:
    """Return B + B^2 + B^3 + ... for B = beta A and beta > 0, added term by term.

    An entry is infinite if its series diverges. No term is negative, so the series for v and w
    diverges exactly if a walk from v to w can pass a strongly connected component in which B has a
    spectral radius of 1 or more. The other entries do not depend on the nodes of such components.
    """
    matrix = beta * adjacency(spec)
    graph = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
    divergent = np.zeros(matrix.shape, dtype=bool)
    for component in nx.strongly_connected_components(graph):
        nodes = sorted(component)
        if np.abs(np.linalg.eigvals(matrix[np.ix_(nodes, nodes)])).max() >= 1:
            before = sorted(component | nx.ancestors(graph, nodes[0]))
            after = sorted(component | nx.descendants(graph, nodes[0]))
            divergent[np.ix_(before, after)] = True
    # The diagonal marks the nodes of such components. No walk between any other pair visits them.
    keep = np.diag(np.where(np.diag(divergent), 0.0, 1.0))
    matrix = keep @ matrix @ keep
    total, term = np.zeros_like(matrix), matrix
    while np.abs(term).max(initial=0.0) > 1e-18:
        total, term = total + term, term @ matrix
    return np.where(divergent, np.inf, total)


def without_parallel_edges(spec: GraphSpec) -> GraphSpec:
    """Return the graph with one edge for every group of parallel edges. Origin: brute force."""
    edges = {(edge if spec.directed else frozenset(edge)): edge for edge in spec.edges}
    return GraphSpec(spec.name, spec.nodes, tuple(edges.values()), spec.directed)


def cosine(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the cosine of the angle between the rows of v and w in the adjacency matrix. Origin: formula.

    The rows count parallel edges, because pathpyG defines the measure with the adjacency matrix.
    That similarities on the adjacency matrix (also Katz and Leicht-Holme-Newman) count them and do
    not use the simple graph is not decided. Needs pairs in which both nodes have a neighbour: a row
    of zeros has no angle (0 / 0).
    """
    rows = dict(zip(spec.nodes, adjacency(spec).tolist()))
    return {
        (v, w): math.fsum(a * b for a, b in zip(rows[v], rows[w])) / (math.hypot(*rows[v]) * math.hypot(*rows[w]))
        for v, w in pairs
    }


def katz(spec: GraphSpec, pairs: Iterable[Pair], beta: float) -> dict[Pair, float]:
    """Return the sum of beta^l (A^l)[v, w] over the walk lengths l = 1, 2, ... Origin: the series, term by term.

    The empty walk (l = 0) does not count, as pathpyG documents. Infinity if the series for the pair
    diverges, which happens only for beta >= 1 / spectral radius.
    """
    return _keyed(spec, _walk_sum(spec, beta), pairs)


def leicht_holme_newman(
    spec: GraphSpec, pairs: Iterable[Pair], alpha: float, out_and_in: bool = False
) -> dict[Pair, float]:
    """Return 2 m r / (k_v k_w) times the sum of (alpha / r)^l (A^l)[v, w] over l = 0, 1, 2, ...

    This is the formula pathpyG documents, with the inverse matrix written as a series: m is the
    number of edges, r the spectral radius and k the degree. An undirected self-loop adds 1 to the
    degree. Directed: k is in-degree plus out-degree, as in pathpyG today, or, with `out_and_in`, the
    out-degree of v and the in-degree of w; the paper treats undirected graphs only, and the choice
    is not decided. Pairs with k = 0 are left out. Infinity if the series for the pair diverges,
    which happens only for alpha >= 1. Needs r > 0. Origin: formula, with r from numpy.
    """
    matrix = adjacency(spec)
    radius = spectral_radius(spec)
    out_degree, in_degree = matrix.sum(axis=1), matrix.sum(axis=0)
    if spec.directed and not out_and_in:
        out_degree = in_degree = out_degree + in_degree
    products = _keyed(spec, np.outer(out_degree, in_degree), pairs)
    walks = _keyed(spec, np.eye(len(matrix)) + _walk_sum(spec, alpha / radius), pairs)
    return {pair: 2 * len(spec.edges) * radius * walks[pair] / k for pair, k in products.items() if k}
