"""Right answers for the Graph class, the connected components and the shortest paths.

An "entry" below is one item of the edge list that a graph shows: a directed edge is one entry, an
undirected edge is two, one in each direction, and an undirected self-loop is one.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Any, Sequence

import networkx as nx
import numpy as np

from .zoo import GraphSpec

########################################################################################
# Input values
########################################################################################


def edge_values(spec: GraphSpec) -> list[float]:
    """Return one value per edge: 1, 2, 4, 8, ... Every sum of them shows which edges it contains."""
    return [float(2**position) for position in range(len(spec.edges))]


def node_values(spec: GraphSpec) -> list[float]:
    """Return one value per node: 1, 2, 3, ... in index order."""
    return [float(position + 1) for position in range(len(spec.nodes))]


########################################################################################
# Structure
########################################################################################


def valued_entries(spec: GraphSpec, values: Sequence[float]) -> list[tuple[Any, Any, float]]:
    """Return the sorted entries as (source, target, value of the edge). Origin: brute force."""
    entries = []
    for (source, target), value in zip(spec.edges, values, strict=True):
        entries.append((source, target, value))
        if not spec.directed and source != target:
            entries.append((target, source, value))
    return sorted(entries)


def entries(spec: GraphSpec) -> list[tuple[Any, Any]]:
    """Return the sorted entries as (source, target). Origin: brute force.

    That an undirected edge is listed in both directions is the convention pathpyG has today.
    """
    return [(source, target) for source, target, _ in valued_entries(spec, edge_values(spec))]


def counts(spec: GraphSpec) -> dict[str, Any]:
    """Return n, m, directedness and whether there is a self-loop. Origin: the zoo entry.

    m counts every parallel edge, and an undirected edge once, as `Graph.m` documents.
    """
    return {
        "n": len(spec.nodes),
        "m": len(spec.edges),
        "directed": spec.directed,
        "self_loops": any(source == target for source, target in spec.edges),
    }


def is_edge(spec: GraphSpec) -> dict[Any, dict[Any, bool]]:
    """Return for every ordered pair of nodes whether there is an edge. Origin: networkx."""
    graph = _simple_graph(spec)
    return {u: {v: graph.has_edge(u, v) for v in spec.nodes} for u in spec.nodes}


def successors(spec: GraphSpec) -> dict[Any, list]:
    """Return the sorted targets of the entries that start at each node. Origin: brute force.

    A successor appears once per parallel edge. This is the convention pathpyG has today; networkx
    lists every neighbour once.
    """
    return {node: [target for source, target in entries(spec) if source == node] for node in spec.nodes}


def predecessors(spec: GraphSpec) -> dict[Any, list]:
    """Return the sorted sources of the entries that end at each node, once per parallel edge. Origin: brute force."""
    return {node: [source for source, target in entries(spec) if target == node] for node in spec.nodes}


def neighbour_indices(spec: GraphSpec) -> dict[str, dict[Any, list[int]]]:
    """Return the sorted node indices of the successors and predecessors of every node. Origin: brute force."""
    index = spec.nodes.index
    return {
        "successors": {node: sorted(map(index, found)) for node, found in successors(spec).items()},
        "predecessors": {node: sorted(map(index, found)) for node, found in predecessors(spec).items()},
    }


########################################################################################
# Degrees and matrices
########################################################################################


def _keyed(spec: GraphSpec, matrix: np.ndarray) -> dict[Any, dict[Any, float]]:
    """Return a matrix in index order as {row node: {column node: value}}."""
    return {u: {v: float(matrix[i, j]) for j, v in enumerate(spec.nodes)} for i, u in enumerate(spec.nodes)}


def _adjacency_array(spec: GraphSpec, values: Sequence[float] | None) -> np.ndarray:
    """Return the matrix whose entry (u, v) is the sum of the values of all edges from u to v."""
    matrix = np.zeros((len(spec.nodes), len(spec.nodes)))
    for source, target, value in valued_entries(spec, values or [1.0] * len(spec.edges)):
        matrix[spec.nodes.index(source), spec.nodes.index(target)] += value
    return matrix


def adjacency(spec: GraphSpec, values: Sequence[float] | None = None) -> dict[Any, dict[Any, float]]:
    """Return the adjacency matrix A. Origin: brute force; equal to networkx.to_numpy_array on the zoo.

    A[u][v] is the number of edges from u to v, or the sum of their values. Every parallel edge
    counts. An undirected self-loop counts once, as in pathpyG today and in networkx.
    """
    return _keyed(spec, _adjacency_array(spec, values))


def weighted_degrees(spec: GraphSpec, values: Sequence[float], mode: str) -> dict[Any, float]:
    """Return the sum of the edge values at each node. Origin: row and column sums of the adjacency matrix.

    `mode="out"` is the row sum, `mode="in"` the column sum. In an undirected graph both are equal.
    NOT DECIDED: an undirected self-loop adds 1 to the degree here, which is what pathpyG returns
    today and what the row sum gives; networkx adds 2.
    """
    sums = _adjacency_array(spec, values).sum(axis=1 if mode == "out" else 0)
    return {node: float(total) for node, total in zip(spec.nodes, sums)}


def laplacian(
    spec: GraphSpec,
    normalization: str | None,
    values: Sequence[float] | None = None,
    sink_diagonal: float = 1.0,
) -> dict[Any, dict[Any, float]]:
    """Return the Laplacian matrix. Origin: the formulas in the documentation of PyG's `get_laplacian`.

    None: L = D - A. "sym": L = I - D^(-1/2) A D^(-1/2). "rw": L = I - D^(-1) A. D holds the row sums
    of A, which are the out-degrees of a directed graph. The matrix has one row for every node.

    NOT DECIDED: two conventions that the formulas leave open. The defaults are what PyG and pathpyG
    do today, so in these two cases the values are recorded behaviour and not an independent answer:
    - Self-loops are removed from A first. This changes "sym" and "rw", but not D - A. networkx keeps
      them.
    - `sink_diagonal` is the diagonal entry of a node without outgoing edges in "sym" and "rw". PyG
      has 1 (1/0 counts as 0), networkx has 0.
    Where neither case occurs, the values are equal to networkx.laplacian_matrix and
    networkx.normalized_laplacian_matrix.
    """
    matrix = _adjacency_array(spec, values)
    np.fill_diagonal(matrix, 0.0)
    degree = matrix.sum(axis=1)
    if normalization is None:
        return _keyed(spec, np.diag(degree) - matrix)
    inverse = np.array([1.0 / d if d > 0 else 0.0 for d in degree])
    if normalization == "sym":
        scaled = np.sqrt(inverse)[:, None] * matrix * np.sqrt(inverse)[None, :]
    else:
        scaled = inverse[:, None] * matrix
    return _keyed(spec, np.diag([1.0 if d > 0 else sink_diagonal for d in degree]) - scaled)


def transition_probabilities(spec: GraphSpec, values: Sequence[float] | None = None) -> list[tuple[Any, Any, float]]:
    """Return (source, target, probability) for every entry, sorted. Origin: brute force.

    A random walker at the source chooses among the entries that start there with a probability
    proportional to their value (1 without values). Parallel edges are separate choices.
    """
    listed = valued_entries(spec, values or [1.0] * len(spec.edges))
    total = {node: sum(value for source, _, value in listed if source == node) for node in spec.nodes}
    return sorted((source, target, value / total[source]) for source, target, value in listed)


########################################################################################
# Operations that return a new graph
########################################################################################

_REDUCTIONS = {
    "sum": sum,
    "mean": lambda values: sum(values) / len(values),
    "mul": math.prod,
    "min": min,
    "max": max,
}


def sum_structure(first: GraphSpec, second: GraphSpec) -> dict[str, list]:
    """Return the nodes and entries of the sum of two graphs. Origin: brute force.

    The sum has the union of the node IDs and all edges of both graphs, as `Graph.__add__` documents.
    An edge that occurs in both graphs occurs twice in the sum.
    """
    return {
        "nodes": sorted(set(first.nodes) | set(second.nodes)),
        "edges": sorted(entries(first) + entries(second)),
    }


def sum_kind(first: GraphSpec, second: GraphSpec) -> dict[str, Any]:
    """Return directedness and m of the sum of two graphs of the same kind. Origin: the zoo entries."""
    assert first.directed == second.directed
    return {"directed": first.directed, "m": len(first.edges) + len(second.edges)}


def sum_of_different_kinds(first: GraphSpec, second: GraphSpec) -> dict[str, Any]:
    """Return nodes, entries, directedness and m of the sum of a directed and an undirected graph.

    An undirected sum would invent the opposite direction of a directed edge. The sum is therefore
    directed, and an undirected edge counts as two directed ones. Origin: brute force.
    """
    assert first.directed != second.directed
    structure = sum_structure(first, second)
    return {**structure, "directed": True, "m": len(structure["edges"])}


def sum_values(
    first: tuple[GraphSpec, Sequence[float], Sequence[float]],
    second: tuple[GraphSpec, Sequence[float], Sequence[float]],
    reduce: str,
) -> dict[str, Any]:
    """Return the attributes of the sum of two graphs, each given as (zoo entry, edge values, node values).

    Every edge keeps its value. A node that is in both graphs gets the sum, mean, product, minimum
    or maximum of its two values, a node in one graph keeps its value. Origin: brute force.
    """
    found: dict[Any, list[float]] = {}
    for spec, _, values in (first, second):
        for node, value in zip(spec.nodes, values, strict=True):
            found.setdefault(node, []).append(value)
    return {
        "nodes": {node: _REDUCTIONS[reduce](values) for node, values in found.items()},
        "edges": sorted(valued_entries(*first[:2]) + valued_entries(*second[:2])),
    }


def undirected_structures(spec: GraphSpec) -> list[dict[str, Any]]:
    """Return every accepted (nodes, entries, directedness and m) of the undirected version. Origin: brute force.

    Every edge exists in both directions, and two reciprocal edges become one edge.
    NOT DECIDED: whether parallel edges become one edge as well, which pathpyG does today without
    documenting it, or stay parallel. With parallel edges both outcomes are returned.
    """
    pairs = {(u, v) for edge in spec.edges for u, v in (edge, edge[::-1])}
    m = len({frozenset(pair) for pair in pairs})
    accepted = [{"nodes": sorted(spec.nodes), "edges": sorted(pairs), "directed": False, "m": m}]
    if spec.has_parallel_edges:
        kept = GraphSpec(spec.name, spec.nodes, spec.edges, False)
        accepted.append({"nodes": sorted(spec.nodes), "edges": entries(kept), "directed": False, "m": len(kept.edges)})
    return accepted


def merges_when_undirected(spec: GraphSpec) -> bool:
    """Return whether the undirected version of a directed graph has to merge or repeat an edge."""
    return len({frozenset(edge) for edge in spec.edges}) < len(spec.edges)


def undirected_values(
    spec: GraphSpec, edge_values: Sequence[float], node_values: Sequence[float]
) -> dict[str, dict[str, Any]]:
    """Return the attributes of the undirected version of a directed graph for every accepted rule.

    A node keeps its value. NOT DECIDED: the value of an undirected edge that stands for several
    directed ones. It can be the sum, mean, product, minimum or maximum of their values, or parallel
    edges stay separate and keep their values ("kept"). Origin: brute force.
    """
    found: dict[tuple, list[float]] = {}
    for (source, target), value in zip(spec.edges, edge_values, strict=True):
        for pair in {(source, target), (target, source)}:
            found.setdefault(pair, []).append(value)
    rules = {
        rule: sorted((source, target, float(reduce(values))) for (source, target), values in found.items())
        for rule, reduce in _REDUCTIONS.items()
    }
    if spec.has_parallel_edges:
        rules["kept"] = valued_entries(GraphSpec(spec.name, spec.nodes, spec.edges, False), edge_values)
    nodes = dict(zip(spec.nodes, node_values, strict=True))
    return {rule: {"nodes": nodes, "edges": edges} for rule, edges in rules.items()}


def merged_edges(spec: GraphSpec) -> dict[str, list]:
    """Return the nodes and (source, target, number of parallel edges) without repetition. Origin: brute force."""
    number = Counter(entries(spec))
    return {
        "nodes": sorted(spec.nodes),
        "edges": sorted((source, target, count) for (source, target), count in number.items()),
    }


########################################################################################
# Attributes
########################################################################################


def edge_attribute(spec: GraphSpec, values: Sequence[float], source: Any, target: Any) -> list[float]:
    """Return the sorted values of all edges from source to target. Origin: brute force."""
    return [value for u, v, value in valued_entries(spec, values) if (u, v) == (source, target)]


def edge_attribute_after_assignment(
    spec: GraphSpec, values: Sequence[float], source: Any, target: Any, value: float
) -> list[tuple[Any, Any, float]]:
    """Return all entries after the edge between source and target got a new value. Origin: brute force.

    In an undirected graph (u, v) and (v, u) are the same edge, so both entries change. All parallel
    edges between the two nodes change.
    """
    changed = {(source, target)} if spec.directed else {(source, target), (target, source)}
    return sorted((u, v, value if (u, v) in changed else old) for u, v, old in valued_entries(spec, values))


########################################################################################
# Connected components
########################################################################################


def _simple_graph(spec: GraphSpec) -> nx.Graph:
    """Return the networkx graph in which parallel edges are merged."""
    graph = nx.DiGraph() if spec.directed else nx.Graph()
    graph.add_nodes_from(spec.nodes)
    graph.add_edges_from(spec.edges)
    return graph


def components(spec: GraphSpec, connection: str) -> list[list]:
    """Return the connected components as a sorted list of sorted node lists. Origin: networkx.

    `connection` is "weak" or "strong"; in an undirected graph both mean the same.
    """
    graph = _simple_graph(spec)
    if not spec.directed:
        found = nx.connected_components(graph)
    elif connection == "weak":
        found = nx.weakly_connected_components(graph)
    else:
        found = nx.strongly_connected_components(graph)
    return sorted(sorted(nodes) for nodes in found)


def largest_components(spec: GraphSpec, connection: str) -> list[list]:
    """Return every component that has the maximum number of nodes. Origin: networkx.

    There can be several, and no documentation says which one is "the" largest component.
    """
    found = components(spec, connection)
    return [nodes for nodes in found if len(nodes) == max(map(len, found))]


def induced_subgraph(spec: GraphSpec, nodes: Sequence[Any]) -> dict[str, Any]:
    """Return nodes, entries, directedness and m of the subgraph with the given nodes. Origin: brute force."""
    inside = tuple(edge for edge in spec.edges if set(edge) <= set(nodes))
    part = GraphSpec(spec.name, tuple(nodes), inside, spec.directed)
    return {"nodes": sorted(nodes), "edges": entries(part), "directed": spec.directed, "m": len(inside)}


def induced_values(
    spec: GraphSpec, nodes: Sequence[Any], edge_values: Sequence[float], node_values: Sequence[float]
) -> dict[str, Any]:
    """Return the attributes of the nodes and edges of the subgraph with the given nodes. Origin: brute force."""
    return {
        "nodes": {node: value for node, value in zip(spec.nodes, node_values, strict=True) if node in nodes},
        "edges": [entry for entry in valued_entries(spec, edge_values) if {entry[0], entry[1]} <= set(nodes)],
    }


########################################################################################
# Shortest paths
########################################################################################


def distances(spec: GraphSpec) -> dict[Any, dict[Any, float]]:
    """Return the number of edges on a shortest path for every ordered pair of nodes. Origin: networkx.

    The distance is 0 from a node to itself and infinite if there is no path. Edge values are ignored.
    """
    found = dict(nx.all_pairs_shortest_path_length(_simple_graph(spec)))
    return {u: {v: float(found[u].get(v, math.inf)) for v in spec.nodes} for u in spec.nodes}


def last_steps(spec: GraphSpec) -> dict[Any, dict[Any, set]]:
    """Return for every ordered pair the nodes that come directly before the target on a shortest path.

    Origin: networkx, which enumerates all shortest paths. The set is empty from a node to itself and
    if there is no path.
    """
    graph = _simple_graph(spec)
    result: dict[Any, dict[Any, set]] = {u: {v: set() for v in spec.nodes} for u in spec.nodes}
    for source, target in itertools.permutations(spec.nodes, 2):
        if nx.has_path(graph, source, target):
            result[source][target] = {path[-2] for path in nx.all_shortest_paths(graph, source, target)}
    return result


def is_connected(spec: GraphSpec) -> bool:
    """Return whether every node can be reached from every other one. Origin: networkx."""
    return len(components(spec, "strong")) == 1


def diameter(spec: GraphSpec) -> float:
    """Return the largest distance between two nodes. Origin: the distances from networkx.

    NOT DECIDED: the value if some node cannot be reached from another one. It is infinite here, which
    is what pathpyG returns today; networkx raises an error. The rule should be the same as for the
    average path length. A graph without nodes has no diameter.
    """
    return max(distance for row in distances(spec).values() for distance in row.values())


def average_path_lengths(spec: GraphSpec) -> list[float]:
    """Return every accepted mean distance over the ordered pairs of different nodes.

    Origin: networkx.average_shortest_path_length if every node reaches every other one; it gives 0
    for one node. NOT DECIDED: the value for other graphs, where networkx raises an error. Accepted are
    the mean over the pairs that have a path and the mean in a largest strongly connected component.
    Infinity, which pathpyG returns today, is listed as an error and not accepted. Without any pair
    that has a path in a graph of two or more nodes the first mean is not defined.
    """
    graph = _simple_graph(spec)
    if is_connected(spec):
        return [float(nx.average_shortest_path_length(graph))]
    table = distances(spec)
    finite = [table[u][v] for u, v in itertools.permutations(spec.nodes, 2) if math.isfinite(table[u][v])]
    inside = [nx.average_shortest_path_length(graph.subgraph(part)) for part in largest_components(spec, "strong")]
    return [sum(finite) / len(finite), *map(float, inside)]
