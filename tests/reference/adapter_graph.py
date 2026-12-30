"""Calls to pathpyG for the tests of the Graph class, the components and the shortest paths.

Every function takes a zoo entry or plain values and returns plain Python values. Edges are returned
as sorted lists, because the order in which pathpyG stores them is not part of the result.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import torch
from torch_geometric import EdgeIndex
from torch_geometric.data import Data

import pathpyG as pp
from pathpyG.algorithms.components import connected_components, largest_connected_component
from pathpyG.algorithms.shortest_paths import avg_path_length, diameter, shortest_paths_dijkstra

from .adapter import build_graph, build_temporal_graph, per_node, plain
from .zoo import GraphSpec, TemporalSpec

########################################################################################
# Building graphs
########################################################################################


def _both_directions(spec: GraphSpec, items: Iterable[Any]) -> list[tuple[Any, Any, Any]]:
    """Return (source, target, item) for every edge as pathpyG expects it: undirected edges in both directions."""
    rows = []
    for (source, target), item in zip(spec.edges, items, strict=True):
        rows.append((source, target, item))
        if not spec.directed and source != target:
            rows.append((target, source, item))
    return rows


def _edge_pairs(spec: GraphSpec) -> list[tuple[Any, Any]]:
    """Return the edges of a zoo entry as pathpyG expects them: undirected edges in both directions."""
    return [(source, target) for source, target, _ in _both_directions(spec, spec.edges)]


def _index_tensor(spec: GraphSpec) -> torch.Tensor:
    """Return the edges of a zoo entry as a plain tensor of node indices with two rows."""
    index = {node: position for position, node in enumerate(spec.nodes)}
    pairs = [(index[source], index[target]) for source, target in _edge_pairs(spec)]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()


def _build_with_values(
    spec: GraphSpec, edge_values: Sequence[float], node_values: Sequence[float] | None = None
) -> pp.Graph:
    """Return the graph with the edge attribute `edge_weight` and, if given, the node attribute `node_x`.

    `edge_values` holds one value per edge of the zoo entry. The two directions of an undirected
    edge get the same value.
    """
    num_nodes = len(spec.nodes)
    data = Data(
        edge_index=EdgeIndex(_index_tensor(spec), sparse_size=(num_nodes, num_nodes), is_undirected=not spec.directed),
        num_nodes=num_nodes,
        edge_weight=torch.tensor([value for *_, value in _both_directions(spec, edge_values)], dtype=torch.float),
    )
    if node_values is not None:
        data["node_x"] = torch.tensor(node_values, dtype=torch.float)
    return pp.Graph(data, mapping=pp.IndexMap(list(spec.nodes)))


########################################################################################
# Reading graphs
########################################################################################


def _graph_structure(graph: pp.Graph) -> dict[str, list]:
    """Return the sorted node IDs and the sorted edges; an undirected edge appears in both directions."""
    return {"nodes": sorted(plain(graph.nodes)), "edges": sorted(plain(graph.edges))}


def _graph_kind(graph: pp.Graph) -> dict[str, Any]:
    """Return whether the graph is directed and its number of edges."""
    assert graph.is_directed() != graph.is_undirected()
    return {"directed": graph.is_directed(), "m": graph.m}


def _valued_edges(graph: pp.Graph) -> list[list]:
    """Return the sorted list of [source, target, edge_weight]."""
    edges, values = plain(graph.edges), plain(graph["edge_weight"])
    return sorted([*edge, value] for edge, value in zip(edges, values, strict=True))


def _graph_values(graph: pp.Graph) -> dict[str, Any]:
    """Return the node attribute by node ID and the edges with their attribute."""
    return {
        "nodes": dict(zip(plain(graph.nodes), plain(graph["node_x"]), strict=True)),
        "edges": _valued_edges(graph),
    }


def _keyed_matrix(spec: GraphSpec, matrix: Any) -> dict[Any, dict[Any, float]]:
    """Return a sparse matrix as {row node: {column node: value}}; its shape must be (n, n)."""
    return per_node(spec, [per_node(spec, row) for row in matrix.toarray()])


def graph_nodes(spec: GraphSpec) -> list:
    """Return the node IDs in index order."""
    return plain(build_graph(spec).nodes)


def graph_edges(spec: GraphSpec) -> list:
    """Return the sorted edges; an undirected edge appears in both directions."""
    return sorted(plain(build_graph(spec).edges))


def graph_counts(spec: GraphSpec) -> dict[str, Any]:
    """Return the number of nodes and edges, and whether the graph is directed and has self-loops."""
    graph = build_graph(spec)
    return {"n": graph.n, **_graph_kind(graph), "self_loops": graph.has_self_loops()}


def graph_is_edge(spec: GraphSpec) -> dict[Any, dict[Any, bool]]:
    """Return for every ordered pair of nodes whether there is an edge."""
    graph = build_graph(spec)
    return {u: {v: bool(graph.is_edge(u, v)) for v in spec.nodes} for u in spec.nodes}


def graph_successors(spec: GraphSpec) -> dict[Any, list]:
    """Return the sorted successors of every node."""
    graph = build_graph(spec)
    return {node: sorted(plain(graph.successors(node))) for node in spec.nodes}


def graph_predecessors(spec: GraphSpec) -> dict[Any, list]:
    """Return the sorted predecessors of every node."""
    graph = build_graph(spec)
    return {node: sorted(plain(graph.predecessors(node))) for node in spec.nodes}


def graph_neighbour_indices(spec: GraphSpec) -> dict[str, dict[Any, list[int]]]:
    """Return the sorted node indices of the successors and predecessors of every node, looked up by node index."""
    graph = build_graph(spec)
    return {
        "successors": {node: sorted(plain(graph.get_successors(i))) for i, node in enumerate(spec.nodes)},
        "predecessors": {node: sorted(plain(graph.get_predecessors(i))) for i, node in enumerate(spec.nodes)},
    }


def graph_neighbours_of_missing_index(spec: GraphSpec) -> list[tuple[int, bool] | None]:
    """Look up the successors and the predecessors of the first node index that does not exist.

    Return for both the number of neighbours and whether they can be used as indices, or None if the
    lookup is refused with an IndexError.
    """
    graph = build_graph(spec)
    results: list[tuple[int, bool] | None] = []
    for lookup in (graph.get_successors, graph.get_predecessors):
        try:
            found = lookup(len(spec.nodes))
        except IndexError:
            results.append(None)
        else:
            results.append((len(found), not found.is_floating_point()))
    return results


########################################################################################
# Constructors
########################################################################################


def edge_list_graph(spec: GraphSpec, with_ids: bool) -> dict[str, Any]:
    """Return node IDs in index order, edges, directedness and m of the graph built from the list of edges.

    With `with_ids` the node IDs are passed as a mapping, otherwise pathpyG takes them from the edges.
    """
    mapping = pp.IndexMap(list(spec.nodes)) if with_ids else None
    graph = pp.Graph.from_edge_list(_edge_pairs(spec), is_undirected=not spec.directed, mapping=mapping)
    return {"nodes": plain(graph.nodes), "edges": _graph_structure(graph)["edges"], **_graph_kind(graph)}


def edge_generator_graph(spec: GraphSpec) -> dict[str, list]:
    """Return nodes and edges of the graph built from a generator of edges."""
    return _graph_structure(pp.Graph.from_edge_list(edge for edge in _edge_pairs(spec)))


def edge_index_graph(spec: GraphSpec, with_ids: bool) -> dict[str, list]:
    """Return nodes and edges of the graph built from an index tensor.

    With `with_ids` only the node IDs are passed, otherwise only the number of nodes; the nodes and
    edges are then integer indices.
    """
    if with_ids:
        graph = pp.Graph.from_edge_index(_index_tensor(spec), mapping=pp.IndexMap(list(spec.nodes)))
    else:
        graph = pp.Graph.from_edge_index(_index_tensor(spec), num_nodes=len(spec.nodes))
    return _graph_structure(graph)


def caller_edges_after_construction(spec: GraphSpec, edge_values: Sequence[float]) -> list:
    """Return [source, target, value] in the order of the caller's own data after a graph was built from it."""
    data = Data(edge_index=_index_tensor(spec), num_nodes=len(spec.nodes), edge_weight=torch.tensor(edge_values))
    pp.Graph(data)
    rows = zip(*plain(data.edge_index), plain(data.edge_weight), strict=True)
    return [[spec.nodes[u], spec.nodes[v], value] for u, v, value in rows]


def unprefixed_edge_values(spec: GraphSpec, edge_values: Sequence[float]) -> list[list] | None:
    """Return the sorted [source, target, value] for edge values whose name does not start with "edge_".

    Return None if pathpyG refuses such a name with a ValueError.
    """
    values = torch.tensor([value for *_, value in _both_directions(spec, edge_values)], dtype=torch.float)
    data = Data(edge_index=_index_tensor(spec), num_nodes=len(spec.nodes), w=values)
    try:
        graph = pp.Graph(data, mapping=pp.IndexMap(list(spec.nodes)))
    except ValueError:
        return None
    return sorted([*edge, value] for edge, value in zip(plain(graph.edges), plain(graph["w"]), strict=True))


########################################################################################
# Degrees and matrices
########################################################################################


def weighted_degrees(spec: GraphSpec, edge_values: Sequence[float], mode: str) -> dict[Any, float]:
    """Return the sum of the edge values at every node; `mode` is "in" or "out"."""
    return per_node(spec, _build_with_values(spec, edge_values).degrees(mode=mode, edge_attr="edge_weight"))


def degree_tensor(spec: GraphSpec, mode: str) -> dict[Any, int]:
    """Return the degrees that pathpyG gives as a tensor in index order."""
    return per_node(spec, build_graph(spec).degrees(mode=mode, return_tensor=True))


def degree_properties(spec: GraphSpec) -> dict[str, dict[Any, int]]:
    """Return the degrees from the two properties of the graph."""
    graph = build_graph(spec)
    return {"in": per_node(spec, graph.in_degrees), "out": per_node(spec, graph.out_degrees)}


def adjacency_matrix(spec: GraphSpec, edge_values: Sequence[float] | None = None) -> dict[Any, dict[Any, float]]:
    """Return the adjacency matrix, weighted if `edge_values` is given."""
    if edge_values is None:
        return _keyed_matrix(spec, build_graph(spec).sparse_adj_matrix())
    return _keyed_matrix(spec, _build_with_values(spec, edge_values).sparse_adj_matrix(edge_attr="edge_weight"))


def laplacian_matrix(
    spec: GraphSpec, normalization: str | None, edge_values: Sequence[float] | None = None
) -> dict[Any, dict[Any, float]]:
    """Return the Laplacian matrix, weighted if `edge_values` is given."""
    if edge_values is None:
        return _keyed_matrix(spec, build_graph(spec).laplacian(normalization=normalization))
    graph = _build_with_values(spec, edge_values)
    return _keyed_matrix(spec, graph.laplacian(normalization=normalization, edge_attr="edge_weight"))


def edge_transition_probabilities(spec: GraphSpec, edge_values: Sequence[float] | None = None) -> list[list]:
    """Return the sorted list of [source, target, transition probability] with one entry per stored edge."""
    if edge_values is None:
        graph = build_graph(spec)
        probabilities = graph.transition_probabilities()
    else:
        graph = _build_with_values(spec, edge_values)
        probabilities = graph.transition_probabilities(edge_attr="edge_weight")
    return sorted([*edge, p] for edge, p in zip(plain(graph.edges), plain(probabilities), strict=True))


########################################################################################
# Operations that return a new graph
########################################################################################


def sum_structure(first: GraphSpec, second: GraphSpec) -> dict[str, list]:
    """Return the nodes and edges of the sum of two graphs."""
    return _graph_structure(build_graph(first) + build_graph(second))


def sum_kind(first: GraphSpec, second: GraphSpec) -> dict[str, Any]:
    """Return directedness and number of edges of the sum of two graphs."""
    return _graph_kind(build_graph(first) + build_graph(second))


def sum_of_different_kinds(first: GraphSpec, second: GraphSpec) -> dict[str, Any] | None:
    """Return nodes, edges, directedness and m of the sum of two graphs, or None if the sum is refused."""
    graphs = build_graph(first), build_graph(second)
    try:
        graph = graphs[0] + graphs[1]
    except (TypeError, ValueError):
        return None
    return {**_graph_structure(graph), **_graph_kind(graph)}


def sum_values(
    first: tuple[GraphSpec, Sequence[float], Sequence[float]],
    second: tuple[GraphSpec, Sequence[float], Sequence[float]],
    reduce: str,
) -> dict[str, Any]:
    """Return the node and edge attributes of the sum of two graphs.

    Each graph is given as (zoo entry, edge values, node values).
    """
    return _graph_values(_build_with_values(*first).__add__(_build_with_values(*second), reduce=reduce))


def sum_one_sided(
    first: GraphSpec, edge_values: Sequence[float], node_values: Sequence[float], second: GraphSpec, swap: bool
) -> dict[str, Any] | None:
    """Return structure and attributes of the sum if only the first graph has attributes, or None if that is refused.

    With `swap` the graph without attributes is the left operand. A sum that dropped the attributes
    raises a KeyError.
    """
    left, right = _build_with_values(first, edge_values, node_values), build_graph(second)
    if swap:
        left, right = right, left
    try:
        graph = left + right
    except ValueError:
        return None
    return {"structure": _graph_structure(graph), "values": _graph_values(graph)}


def sum_without_ids(first: list[tuple[int, int]], second: list[tuple[int, int]]) -> dict[str, list]:
    """Return the nodes and edges of the sum of two graphs that have node indices only."""
    graphs = [pp.Graph.from_edge_index(torch.tensor(edges).T.contiguous()) for edges in (first, second)]
    return _graph_structure(graphs[0] + graphs[1])


def undirected_graph_structure(spec: GraphSpec) -> dict[str, Any]:
    """Return nodes, edges, directedness and m after the conversion to an undirected graph."""
    graph = build_graph(spec).to_undirected()
    return {**_graph_structure(graph), **_graph_kind(graph)}


def undirected_graph_values(
    spec: GraphSpec, edge_values: Sequence[float], node_values: Sequence[float]
) -> dict[str, Any] | None:
    """Return the node and edge attributes after the conversion to an undirected graph, or None if it is refused."""
    graph = _build_with_values(spec, edge_values, node_values)
    try:
        undirected = graph.to_undirected()
    except ValueError:
        return None
    return _graph_values(undirected)


def merged_edges(spec: GraphSpec) -> dict[str, list]:
    """Return the nodes and the sorted [source, target, count] after parallel edges were merged and counted."""
    graph = build_graph(spec).to_weighted_graph()
    return {"nodes": sorted(plain(graph.nodes)), "edges": _valued_edges(graph)}


def merged_directedness(spec: GraphSpec) -> bool:
    """Return whether the graph is directed after parallel edges were merged and counted."""
    return build_graph(spec).to_weighted_graph().is_directed()


########################################################################################
# Attributes
########################################################################################


def attribute_names(spec: GraphSpec, edge_values: Sequence[float], node_values: Sequence[float]) -> dict[str, list]:
    """Return the names of node and edge attributes of a graph built with `node_x` and `edge_weight`."""
    graph = _build_with_values(spec, edge_values, node_values)
    return {"nodes": graph.node_attrs(), "edges": graph.edge_attrs()}


def all_attribute_values(spec: GraphSpec, edge_values: Sequence[float], node_values: Sequence[float]) -> dict[str, Any]:
    """Return the complete node and edge attributes of a graph that was built with them."""
    return _graph_values(_build_with_values(spec, edge_values, node_values))


def node_attribute_lookup(spec: GraphSpec, node_values: Sequence[float]) -> dict[Any, float]:
    """Return the attribute of every node, looked up one node at a time."""
    graph = _build_with_values(spec, [0.0] * len(spec.edges), node_values)
    return {node: plain(graph["node_x", node]) for node in spec.nodes}


def node_attribute_assignment(
    spec: GraphSpec, node_values: Sequence[float], node: Any, value: float
) -> dict[Any, float]:
    """Return the attribute of every node after the value of one node was assigned."""
    graph = _build_with_values(spec, [0.0] * len(spec.edges), node_values)
    graph["node_x", node] = value
    return per_node(spec, graph["node_x"])


def edge_attribute_lookup(spec: GraphSpec, edge_values: Sequence[float], source: Any, target: Any) -> list | None:
    """Return the sorted attribute values found for one pair of nodes, or None if the lookup is refused.

    A pair without an edge raises a KeyError, which is not caught here.
    """
    graph = _build_with_values(spec, edge_values)
    try:
        value = graph["edge_weight", source, target]
    except ValueError:
        return None
    return sorted(plain(value.reshape(-1)))


def edge_attribute_assignment(
    spec: GraphSpec, edge_values: Sequence[float], source: Any, target: Any, value: float
) -> list[list] | None:
    """Return all edges with their value after the value of one pair was assigned, or None if that is refused."""
    graph = _build_with_values(spec, edge_values)
    try:
        graph["edge_weight", source, target] = value
    except ValueError:
        return None
    return _valued_edges(graph)


def assign_new_node_attribute(spec: GraphSpec, node_values: Sequence[float]) -> dict[Any, float]:
    """Return a node attribute that was assigned as a whole; a wrong length raises a ValueError."""
    graph = build_graph(spec)
    graph["node_new"] = torch.tensor(node_values)
    return per_node(spec, graph["node_new"])


def assign_new_edge_attribute(spec: GraphSpec, values: Sequence[float]) -> list[float]:
    """Return an edge attribute that was assigned as a whole; a wrong length raises a ValueError.

    `values` holds one value per entry of the list of edges, so two for an undirected edge.
    """
    graph = build_graph(spec)
    graph["edge_new"] = torch.tensor(values)
    return plain(graph["edge_new"])


def assign_times_of_wrong_length(spec: TemporalSpec) -> None:
    """Assign one time stamp too few to a temporal graph; should raise a ValueError."""
    build_temporal_graph(spec)["edge_time"] = torch.tensor([time for *_, time in spec.events[1:]])


def read_graph_attribute(spec: GraphSpec, *key: Any) -> Any:
    """Return one attribute of a graph that has none; raises a KeyError."""
    return plain(build_graph(spec)[key if len(key) > 1 else key[0]])


def assign_to_missing_attribute(spec: GraphSpec, *key: Any) -> None:
    """Assign a value to one node or edge for an attribute that does not exist; raises a KeyError."""
    build_graph(spec)[key] = 1.0


########################################################################################
# Connected components
########################################################################################


def component_partition(spec: GraphSpec, connection: str) -> dict[str, Any]:
    """Return the number of components and the components as a sorted list of sorted node lists."""
    count, labels = connected_components(build_graph(spec), connection=connection)
    members: dict[int, list] = {}
    for node, label in per_node(spec, labels).items():
        members.setdefault(label, []).append(node)
    return {"count": plain(count), "components": sorted(sorted(nodes) for nodes in members.values())}


def largest_component_structure(spec: GraphSpec, connection: str) -> dict[str, Any]:
    """Return nodes, edges, directedness and m of the largest connected component."""
    graph = largest_connected_component(build_graph(spec), connection=connection)
    return {**_graph_structure(graph), **_graph_kind(graph)}


def largest_component_values(
    spec: GraphSpec, edge_values: Sequence[float], node_values: Sequence[float]
) -> dict[str, Any]:
    """Return the node and edge attributes of the largest weakly connected component."""
    return _graph_values(largest_connected_component(_build_with_values(spec, edge_values, node_values)))


def largest_component_events(spec: TemporalSpec) -> list | None:
    """Return the sorted events of the largest component of a temporal graph, or None if that is refused."""
    try:
        graph = largest_connected_component(build_temporal_graph(spec))
    except (TypeError, ValueError):
        return None
    return sorted(plain(graph.temporal_edges))


########################################################################################
# Shortest paths
########################################################################################


def distance_matrix(spec: GraphSpec) -> dict[Any, dict[Any, float]]:
    """Return the distance between every ordered pair of nodes; infinity if there is no path."""
    distances, _ = shortest_paths_dijkstra(build_graph(spec))
    return per_node(spec, [per_node(spec, row) for row in distances])


def predecessor_matrix(spec: GraphSpec) -> dict[Any, dict[Any, Any]]:
    """Return for every ordered pair the last node before the target on a shortest path, or None."""
    _, predecessors = shortest_paths_dijkstra(build_graph(spec))
    rows = [[spec.nodes[index] if index >= 0 else None for index in row] for row in plain(predecessors)]
    return per_node(spec, [per_node(spec, row) for row in rows])


def graph_diameter(spec: GraphSpec) -> float:
    """Return the diameter of the graph."""
    return plain(diameter(build_graph(spec)))


def average_path_length(spec: GraphSpec) -> float | None:
    """Return the average length of the shortest paths, or None if it is refused with a ValueError."""
    graph = build_graph(spec)
    try:
        return plain(avg_path_length(graph))
    except ValueError:
        return None
