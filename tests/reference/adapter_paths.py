"""Calls of pathpyG for the reference tests of path data, ID mappings and the lifting of orders.

Every function takes plain values and returns plain values. Edges are pairs of node indices and
higher-order nodes are tuples of node indices, because `lift_order.py` works at that level.
"""

from __future__ import annotations

import io
from typing import Any, Sequence

import numpy as np
import torch

import pathpyG as pp
from pathpyG.algorithms import lift_order

from .adapter import plain

########################################################################################
# Path data
########################################################################################


def build_path_data(
    nodes: Sequence[Any] | None, walks: Sequence[tuple], weights: Sequence[float] | None, route: str
) -> pp.PathData:
    """Return the path data with the given walks, stored in one of the ways pathpyG offers.

    `nodes` are the IDs in index order, or None to use no mapping. `weights=None` leaves the weights
    to pathpyG. `route` is "append_walk" (one call per walk), "append_walks" (one call), "both"
    (append_walks for the first half, append_walk for the rest), "from_walks" (indices of all walks
    in one flat tensor) or "from_walks_table" (indices as a table, for walks of equal length).
    """
    mapping = None if nodes is None else pp.IndexMap(list(nodes))
    if route.startswith("from_walks"):
        index = None if nodes is None else {node: position for position, node in enumerate(nodes)}
        rows = [[node if index is None else index[node] for node in walk] for walk in walks]
        weight_tensor = None if weights is None else torch.tensor(weights, dtype=torch.float64)
        if route == "from_walks_table":
            table = torch.tensor(rows, dtype=torch.long)
            return pp.PathData.from_walks(table, weights=weight_tensor, mapping=mapping)
        return pp.PathData.from_walks(
            torch.tensor([node for row in rows for node in row], dtype=torch.long),
            weights=weight_tensor,
            num_nodes_per_walk=torch.tensor([len(row) for row in rows], dtype=torch.long),
            mapping=mapping,
        )

    paths = pp.PathData(mapping)
    at_once = {"append_walk": 0, "append_walks": len(walks), "both": (len(walks) + 1) // 2}[route]
    if route == "append_walks":
        paths.append_walks(walks, weights)
    elif at_once:
        paths.append_walks(walks[:at_once], weights[:at_once])
    for position in range(at_once, len(walks)):
        if weights is None:
            paths.append_walk(walks[position])
        else:
            paths.append_walk(walks[position], weight=weights[position])
    return paths


def path_walks(paths: pp.PathData) -> list[tuple]:
    """Return every stored walk as a tuple of node IDs, in the order in which they were added."""
    return [tuple(plain(paths.get_walk(position))) for position in range(paths.num_paths)]


def path_weights(paths: pp.PathData) -> list[float]:
    """Return the weight of every stored walk."""
    return plain(paths.data.dag_weight)


def path_lengths(paths: pp.PathData) -> dict[str, Any]:
    """Return the number of walks, and the number of edges and nodes of every walk."""
    return {
        "walks": paths.num_paths,
        "edges": plain(paths.data.dag_num_edges),
        "nodes": plain(paths.data.dag_num_nodes),
    }


def path_edges(paths: pp.PathData) -> list[tuple]:
    """Return the stored edges, sorted, as pairs of node occurrences (number of the walk, position in it)."""
    occurrences = [
        (walk, position)
        for walk, num_nodes in enumerate(plain(paths.data.dag_num_nodes))
        for position in range(num_nodes)
    ]
    return sorted((occurrences[source], occurrences[target]) for source, target in plain(paths.data.edge_index.T))


def path_mapped_nodes(nodes: Sequence[Any] | None, indices: Sequence[int]) -> list[Any]:
    """Return the IDs that `map_node_seq` gives for node indices."""
    return build_path_data(nodes, [], None, "append_walk").map_node_seq(list(indices))


def store_unmatched_node_counts() -> None:
    """Pass five nodes to `from_walks`, but node counts for only four of them."""
    pp.PathData.from_walks(torch.tensor([0, 1, 2, 3, 4]), num_nodes_per_walk=torch.tensor([2, 2]))


def store_flat_walks_without_node_counts() -> None:
    """Pass one flat tensor to `from_walks` without saying where each walk ends."""
    pp.PathData.from_walks(torch.tensor([0, 1, 2, 3]))


########################################################################################
# Path files
########################################################################################


def read_path_file(source: Any, **options: Any) -> pp.PathData:
    """Return the path data read from an n-gram file; `source` is a path or a text buffer."""
    return pp.io.read_csv_path_data(source, **options)


def read_path_text(text: str, **options: Any) -> pp.PathData:
    """Return the path data read from the content of an n-gram file."""
    return read_path_file(io.StringIO(text), **options)


def path_node_ids(paths: pp.PathData) -> list[Any]:
    """Return the node IDs in the mapping of the path data, in index order."""
    return plain(paths.mapping.node_ids)


########################################################################################
# ID mapping
########################################################################################


def build_index_map(ids: Any, added: Sequence[Any] = (), added_one_by_one: Sequence[Any] = ()) -> pp.IndexMap:
    """Return the mapping of `ids`, to which more IDs are added in one call and then one by one."""
    mapping = pp.IndexMap(ids)
    if added:
        mapping.add_ids(list(added))
    for node in added_one_by_one:
        mapping.add_id(node)
    return mapping


def id_array(ids: Sequence[Any]) -> np.ndarray:
    """Return IDs as a numpy array; tuple IDs become the rows of a table."""
    return np.array(ids)


def _as_id(value: Any) -> Any:
    """Return an ID as a plain value, a tuple ID as a tuple."""
    value = plain(value)
    return tuple(value) if isinstance(value, list) else value


def index_map_size(mapping: pp.IndexMap) -> dict[str, Any]:
    """Return the number of IDs and whether they are tuples."""
    return {"ids": mapping.num_ids(), "tuples": mapping.has_tuple_ids}


def index_map_has_ids(ids: Sequence[Any] | None) -> bool:
    """Return whether a mapping made from `ids`, or from nothing, says that it has IDs."""
    return pp.IndexMap(ids).has_ids


def index_map_index_of_each(mapping: pp.IndexMap, ids: Sequence[Any]) -> dict[Any, int]:
    """Return the index of every ID, looked up one by one."""
    return {node: mapping.to_idx(node) for node in ids}


def index_map_id_of_each(mapping: pp.IndexMap, num_ids: int) -> list[Any]:
    """Return the ID of every index, looked up one by one."""
    return [_as_id(mapping.to_id(position)) for position in range(num_ids)]


def index_map_indices(mapping: pp.IndexMap, ids: Any) -> Any:
    """Return the indices of a nested list of IDs, looked up in one call."""
    return plain(mapping.to_idxs(ids))


def index_map_ids(mapping: pp.IndexMap, indices: Sequence[int]) -> list[Any]:
    """Return the IDs of a list of indices, looked up in one call."""
    return [_as_id(node) for node in mapping.to_ids(list(indices))]


def index_map_empty_lookup_is_integer(ids: Sequence[Any] | None) -> bool:
    """Return whether the indices of an empty list of IDs can serve as indices."""
    return not pp.IndexMap(ids).to_idxs([]).is_floating_point()


########################################################################################
# Lifting the order of a graph
########################################################################################


def _edge_tensor(edges: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Return pairs of indices as an edge index."""
    return torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()


def _weight_tensor(weights: Sequence[float] | None) -> torch.Tensor | None:
    """Return weights in double precision, so that rounding does not hide an error."""
    return None if weights is None else torch.tensor(weights, dtype=torch.float64)


def _pairs(edge_index: torch.Tensor) -> list[tuple[int, int]]:
    """Return an edge index as pairs of indices."""
    return [tuple(pair) for pair in plain(edge_index.T)]


def lifted_edges(edges: Sequence[tuple[int, int]], num_nodes: int | None) -> list[tuple[int, int]]:
    """Return the sorted edges of the line graph; its node i is the i-th edge of `edges`."""
    return sorted(_pairs(lift_order.lift_order_edge_index(_edge_tensor(edges), num_nodes)))


def lifted_weighted_edges(
    edges: Sequence[tuple[int, int]], weights: Sequence[float], num_nodes: int | None, aggr: str
) -> list[tuple[int, int, float]]:
    """Return the sorted edges of the line graph with their weights."""
    index, weight = lift_order.lift_order_edge_index_weighted(
        _edge_tensor(edges), _weight_tensor(weights), num_nodes, aggr
    )
    return sorted((*pair, value) for pair, value in zip(_pairs(index), plain(weight), strict=True))


def edge_values_from_nodes(edges: Sequence[tuple[int, int]], node_values: Sequence[float], aggr: str) -> list[float]:
    """Return one value per edge, computed from the values of its two nodes."""
    return plain(lift_order.aggregate_node_attributes(_edge_tensor(edges), _weight_tensor(node_values), aggr))


def extended_node_sequences(edges: Sequence[tuple[int, int]], sequences: Sequence[tuple]) -> list[tuple]:
    """Return the node sequence of every edge: the one of its source and the last node of its target."""
    extended = lift_order.lift_node_sequence(_edge_tensor(edges), torch.tensor(sequences, dtype=torch.long))
    return [tuple(row) for row in plain(extended)]


def _lift(edges: Sequence[tuple[int, int]], num_nodes: int, order: int, weights: Sequence[float] | None, aggr: str):
    """Return edge index, node sequences and weights after `order - 1` steps from the first order."""
    index, weight = _edge_tensor(edges), _weight_tensor(weights)
    sequences = torch.arange(num_nodes).reshape(-1, 1)
    for _ in range(order - 1):
        index, sequences, weight = lift_order.lift_order_step(index, sequences, weight, aggr)
    return index, sequences, weight


def higher_order_graph_of_order(
    edges: Sequence[tuple[int, int]], num_nodes: int, order: int, weights: Sequence[float] | None, aggr: str
) -> dict[str, Any]:
    """Return the graph of the given order before equal nodes are merged.

    "nodes" are the sorted node sequences and "edges" the sorted triples (sequence of the source,
    sequence of the target, weight); the weight is None if no weights were given.
    """
    index, sequences, weight = _lift(edges, num_nodes, order, weights, aggr)
    rows = [tuple(row) for row in plain(sequences)]
    values = [None] * index.size(1) if weight is None else plain(weight)
    return {
        "nodes": sorted(rows),
        "edges": sorted((rows[u], rows[v], value) for (u, v), value in zip(_pairs(index), values, strict=True)),
    }


def _aggregated(data: Any) -> dict[str, Any]:
    """Return the nodes and the weight of every edge of an aggregated graph; an edge must occur once."""
    rows = [tuple(row) for row in plain(data.node_sequence)]
    assert data.num_nodes == len(rows), f"num_nodes is {data.num_nodes}, but there are {len(rows)} node sequences"
    pairs = [(rows[u], rows[v]) for u, v in _pairs(data.edge_index)]
    assert len(set(pairs)) == len(pairs), "an edge occurs more than once"
    return {"nodes": sorted(rows), "edges": dict(zip(pairs, plain(data.edge_weight), strict=True))}


def merged_higher_order_graph(
    edges: Sequence[tuple[int, int]], num_nodes: int, order: int, weights: Sequence[float] | None, aggr: str
) -> dict[str, Any]:
    """Return the graph of the given order after equal nodes and edges are merged with `aggr`.

    The weights are lifted with "src". "edges" maps (source sequence, target sequence) to the weight.
    """
    index, sequences, weight = _lift(edges, num_nodes, order, weights, "src")
    return _aggregated(
        lift_order.aggregate_edge_index(index, sequences, weight, min_num_nodes=num_nodes, aggr=aggr)
    )


def merged_occurrences(
    edges: Sequence[tuple[int, int]],
    sequences: Sequence[tuple],
    weights: Sequence[float] | None = None,
    min_num_nodes: int | None = None,
    aggr: str = "sum",
) -> dict[str, Any]:
    """Return the graph in which all occurrences with the same node sequence are one node."""
    sequence_tensor = torch.tensor(sequences, dtype=torch.long).reshape(len(sequences), -1)
    return _aggregated(
        lift_order.aggregate_edge_index(
            _edge_tensor(edges), sequence_tensor, _weight_tensor(weights), min_num_nodes=min_num_nodes, aggr=aggr
        )
    )


def merged_edge_attribute(
    edges: Sequence[tuple[int, int]], sequences: Sequence[tuple], attribute: Sequence[float], aggr: str
) -> dict[tuple, float]:
    """Return a further edge attribute after merging, keyed by (source sequence, target sequence)."""
    data = lift_order.aggregate_edge_index(
        _edge_tensor(edges), torch.tensor(sequences), edge_attrs={"extra": _weight_tensor(attribute)}, aggr=aggr
    )
    return dict(zip(_aggregated(data)["edges"], plain(data["extra"]), strict=True))
