"""Static centralities and the Weisfeiler-Leman test for the zoo graphs.

Unless a function says otherwise, parallel edges are merged: the values are those of the simple
graph (a self-loop is kept). The functions for degrees and for measures built on the adjacency
matrix have the option `counted`, with which every parallel edge counts. Nothing is taken from pathpyG.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx
import numpy as np
import scipy.linalg

from .zoo import GraphSpec


def simple_graph(spec: GraphSpec) -> nx.Graph:
    """Return the networkx graph (`DiGraph` if directed) with all nodes in index order, parallel edges merged."""
    graph = nx.DiGraph() if spec.directed else nx.Graph()
    graph.add_nodes_from(spec.nodes)
    graph.add_edges_from(spec.edges)
    return graph


def counted_graph(spec: GraphSpec) -> nx.MultiGraph:
    """Return the networkx multigraph (`MultiDiGraph` if directed) with all nodes and every parallel edge."""
    graph = nx.MultiDiGraph() if spec.directed else nx.MultiGraph()
    graph.add_nodes_from(spec.nodes)
    graph.add_edges_from(spec.edges)
    return graph


def _graph(spec: GraphSpec, counted: bool) -> nx.Graph:
    return counted_graph(spec) if counted else simple_graph(spec)


########################################################################################
# Betweenness centrality
########################################################################################


def betweenness(spec: GraphSpec) -> dict[Any, float]:
    """Return the betweenness of every node. Origin: networkx.

    Definition: the sum over all pairs (s, t) of the share of shortest paths from s to t that pass
    v, with s, t and v distinct. Pairs are ordered if the graph is directed and unordered if it is
    undirected. Not normalised, endpoints are not counted.
    """
    return nx.betweenness_centrality(simple_graph(spec), normalized=False, endpoints=False)


def betweenness_by_enumeration(spec: GraphSpec, sources: Iterable[Any] | None = None) -> dict[Any, float]:
    """Return the betweenness for paths that start at `sources` (default: all). Origin: brute force.

    Same definition as `betweenness`, but every shortest path of every ordered pair is listed. In an
    undirected graph every pair is found from both ends, so the sum is halved.
    """
    graph = simple_graph(spec)
    result = {node: 0.0 for node in spec.nodes}
    for source in spec.nodes if sources is None else sources:
        for target in nx.descendants(graph, source) - {source}:
            paths = list(nx.all_shortest_paths(graph, source, target))
            for path in paths:
                for node in path[1:-1]:
                    result[node] += 1 / len(paths)
    return {node: value if spec.directed else value / 2 for node, value in result.items()}


def betweenness_subset(spec: GraphSpec, sources: Sequence[Any], targets: Sequence[Any]) -> dict[Any, float]:
    """Return the betweenness for paths from `sources` to `targets`. Origin: networkx.

    Not normalised. networkx halves the values of an undirected graph, also when a pair is
    counted from one end only.
    """
    return nx.betweenness_centrality_subset(simple_graph(spec), sources, targets, normalized=False)


def edge_betweenness(spec: GraphSpec) -> dict[tuple[Any, Any], float]:
    """Return the edge betweenness keyed by (source, target), sorted if undirected. Origin: networkx.

    Normalised, the default of networkx: divided by n(n-1), or by n(n-1)/2 if undirected.
    """
    values = nx.edge_betweenness_centrality(simple_graph(spec))
    return {edge if spec.directed else tuple(sorted(edge)): value for edge, value in values.items()}


########################################################################################
# Centralities that pathpyG forwards to networkx
########################################################################################


def closeness(spec: GraphSpec, lengths: Mapping[tuple[Any, Any], float] | None = None) -> dict[Any, float]:
    """Return the closeness of every node. Origin: networkx.

    Definition: (r / D) * (r / (n - 1)), where r is the number of other nodes that reach v and D
    the sum of their distances to v (incoming distances if directed); 0 if no node reaches v.
    With `lengths`, a distance is the sum of the edge lengths along the path.
    """
    graph = simple_graph(spec)
    if lengths is None:
        return nx.closeness_centrality(graph)
    nx.set_edge_attributes(graph, dict(lengths), "length")
    return nx.closeness_centrality(graph, distance="length")


def harmonic(spec: GraphSpec) -> dict[Any, float]:
    """Return the sum of 1 / d(u, v) over all other nodes u, not normalised. Origin: networkx."""
    return nx.harmonic_centrality(simple_graph(spec))


def degree(
    spec: GraphSpec, mode: str = "total", counted: bool = False, undirected_loop_once: bool = False
) -> dict[Any, float]:
    """Return the degree divided by n - 1; `mode` is "total", "in" or "out". Origin: networkx.

    The total degree of a directed graph is the in-degree plus the out-degree. The only node of a
    graph has the value 1. A self-loop adds 2 to the total degree; with `undirected_loop_once` it
    adds 1 if the graph is undirected (by hand: 1 / (n - 1) less for every self-loop of the node).
    """
    functions = {"total": nx.degree_centrality, "in": nx.in_degree_centrality, "out": nx.out_degree_centrality}
    graph = _graph(spec, counted)
    values = functions[mode](graph)
    if undirected_loop_once and not spec.directed:
        for node, _ in nx.selfloop_edges(graph):
            values[node] -= 1 / (len(spec.nodes) - 1)
    return values


def katz(spec: GraphSpec, alpha: float, counted: bool = False) -> dict[Any, float]:
    """Return the solution of x = alpha * A^T x + 1, scaled to Euclidean length 1. Origin: formula (numpy)."""
    adjacency = nx.to_numpy_array(_graph(spec, counted), nodelist=list(spec.nodes))
    size = len(spec.nodes)
    values = np.linalg.solve(np.eye(size) - alpha * adjacency.T, np.ones(size))
    return dict(zip(spec.nodes, (values / np.linalg.norm(values)).tolist()))


def has_unique_eigenvector_centrality(spec: GraphSpec) -> bool:
    """Whether the graph is (strongly) connected and has an edge, so that Perron-Frobenius applies."""
    graph = simple_graph(spec)
    if not spec.edges:
        return False
    return nx.is_strongly_connected(graph) if spec.directed else nx.is_connected(graph)


def eigenvector(spec: GraphSpec, counted: bool = False) -> dict[Any, float]:
    """Return the positive eigenvector of A^T for the largest eigenvalue, length 1. Origin: formula (numpy)."""
    adjacency = nx.to_numpy_array(_graph(spec, counted), nodelist=list(spec.nodes))
    eigenvalues, vectors = np.linalg.eig(adjacency.T)
    values = np.abs(vectors[:, np.argmax(eigenvalues.real)].real)
    return dict(zip(spec.nodes, (values / np.linalg.norm(values)).tolist()))


def laplacian(spec: GraphSpec, counted: bool = False) -> dict[Any, float]:
    """Return the relative drop of the Laplacian energy when a node is removed. Origin: networkx.

    The energy is the sum of the squared entries of L = D - A. Undirected graphs only.
    """
    return nx.laplacian_centrality(_graph(spec, counted))


def subgraph(spec: GraphSpec, counted: bool = False) -> dict[Any, float]:
    """Return the diagonal of the matrix exponential of A. Undirected graphs only. Origin: formula (scipy)."""
    adjacency = nx.to_numpy_array(_graph(spec, counted), nodelist=list(spec.nodes))
    return dict(zip(spec.nodes, np.diag(scipy.linalg.expm(adjacency)).tolist()))


def global_reaching(spec: GraphSpec) -> float:
    """Return the mean distance of the local reaching centralities from their maximum. Origin: networkx.

    The sum of the differences is divided by n - 1. In an undirected graph the local reaching
    centrality of v is the sum of 1 / d(v, u) over all other nodes u, divided by n - 1.
    """
    return nx.global_reaching_centrality(simple_graph(spec))


########################################################################################
# Helpers of the centrality module
########################################################################################


def keyed_by_id(spec: GraphSpec, by_index: Mapping[int, float]) -> dict[Any, float]:
    """Return the dictionary with every index replaced by the ID at that position. Origin: the zoo entry."""
    return {spec.nodes[index]: value for index, value in by_index.items()}


def path_node_traversals(nodes: Iterable[Any], paths: Iterable[tuple]) -> dict[Any, int]:
    """Count how often each node occurs in the paths, repeated visits included. Origin: brute force.

    A node that no path visits has the value 0.
    """
    counts = Counter(node for path in paths for node in path)
    return {node: counts[node] for node in nodes}


def share_of_visits(nodes: Iterable[Any], paths: Sequence[tuple]) -> dict[Any, float]:
    """Return the share of all node visits that fall on each node. Origin: brute force."""
    counts = path_node_traversals(nodes, paths)
    return {node: count / sum(counts.values()) for node, count in counts.items()}


def share_of_paths(nodes: Iterable[Any], paths: Sequence[tuple]) -> dict[Any, float]:
    """Return the share of the paths that pass each node at least once. Origin: brute force."""
    return {node: sum(node in path for path in paths) / len(paths) for node in nodes}


########################################################################################
# Weisfeiler-Leman test
########################################################################################


def weisfeiler_leman(
    first: GraphSpec,
    second: GraphSpec,
    first_features: Mapping[Any, Any] | None = None,
    second_features: Mapping[Any, Any] | None = None,
    predecessors: bool = False,
    merged: bool = False,
) -> tuple[bool, list[int]]:
    """Return the verdict and the stable colours of all nodes, first graph first. Origin: own colour refinement.

    All nodes start with the same colour, or with their feature. In each round the new colour of a
    node is its old colour together with the multiset of the colours of its neighbours. After as
    many rounds as there are nodes the partition cannot change any more. The verdict is True if
    both graphs then hold every colour equally often. Colours are numbered by first appearance.

    In a directed graph the neighbours are the successors; with `predecessors`, the multiset of the
    colours of the predecessors counts as well, separately. A parallel edge repeats the neighbour,
    unless `merged` is set. An undirected self-loop makes a node its own neighbour once.
    """
    neighbours: dict[tuple[int, Any], list[tuple[int, Any]]] = {}
    incoming: dict[tuple[int, Any], list[tuple[int, Any]]] = {}
    colours: dict[tuple[int, Any], Any] = {}
    for side, (spec, features) in enumerate(((first, first_features), (second, second_features))):
        for node in spec.nodes:
            neighbours[side, node] = []
            incoming[side, node] = []
            colours[side, node] = 0 if features is None else features[node]
        for source, target in simple_graph(spec).edges if merged else spec.edges:
            neighbours[side, source].append((side, target))
            if not spec.directed and source != target:
                neighbours[side, target].append((side, source))
            elif spec.directed and predecessors:
                incoming[side, target].append((side, source))

    colours = _numbered(colours)
    for _ in range(len(colours)):
        colours = _numbered(
            {
                node: (
                    colours[node],
                    tuple(sorted(colours[other] for other in neighbours[node])),
                    tuple(sorted(colours[other] for other in incoming[node])),
                )
                for node in colours
            }
        )
    counts = [Counter(colour for (owner, _), colour in colours.items() if owner == side) for side in (0, 1)]
    return counts[0] == counts[1], list(colours.values())


def _numbered(labels: Mapping[Any, Any]) -> dict[Any, int]:
    """Replace every label by the position of its first appearance among the distinct labels."""
    numbers: dict[Any, int] = {}
    return {key: numbers.setdefault(label, len(numbers)) for key, label in labels.items()}


def partition(colours: Iterable[Any]) -> list[int]:
    """Number the colours by first appearance, so that two colourings are equal if their classes are."""
    return list(_numbered(dict(enumerate(colours))).values())
