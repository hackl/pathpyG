"""The shared part of the adapter: the modules of the reference tests that call pathpyG.

Every adapter function takes a zoo entry or plain values and returns plain Python values: numbers,
lists, and dictionaries keyed by node ID. This module builds pathpyG objects from zoo entries and
turns results into plain values; the `adapter_<area>.py` modules hold the functions of one area
each. When the interface of pathpyG changes, the adapter modules change and nothing else in this
folder does.
"""

from __future__ import annotations

from typing import Any

import torch
from torch_geometric import EdgeIndex
from torch_geometric.data import Data

import pathpyG as pp

from .zoo import GraphSpec, TemporalSpec

########################################################################################
# Building pathpyG objects from zoo entries
########################################################################################


def build_graph(spec: GraphSpec) -> pp.Graph:
    """Return the pathpyG graph of a static zoo entry.

    An undirected edge is stored in both directions and an undirected self-loop once. Parallel
    edges are kept.
    """
    index = {node: position for position, node in enumerate(spec.nodes)}
    rows = []
    for source, target in spec.edges:
        rows.append((index[source], index[target]))
        if not spec.directed and source != target:
            rows.append((index[target], index[source]))
    num_nodes = len(spec.nodes)
    edge_index = EdgeIndex(
        torch.tensor(rows, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        sparse_size=(num_nodes, num_nodes),
        is_undirected=not spec.directed,
    )
    return pp.Graph(Data(edge_index=edge_index, num_nodes=num_nodes), mapping=pp.IndexMap(list(spec.nodes)))


def build_temporal_graph(spec: TemporalSpec) -> pp.TemporalGraph:
    """Return the pathpyG temporal graph of a temporal zoo entry.

    An undirected contact is stored as one event in each direction.
    """
    events = []
    for source, target, time in spec.events:
        events.append((source, target, time))
        if not spec.directed and source != target:
            events.append((target, source, time))
    return pp.TemporalGraph.from_edge_list(
        events, is_undirected=not spec.directed, mapping=pp.IndexMap(list(spec.nodes))
    )


########################################################################################
# Turning pathpyG results into plain values
########################################################################################


def plain(value: Any) -> Any:
    """Turn tensors, arrays and numpy scalars into Python numbers and lists, recursively."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):  # numpy arrays and numpy scalars
        return value.tolist()
    if isinstance(value, dict):
        # a tuple is a legitimate key (the ID of a higher-order node) and must stay hashable
        return {tuple(plain(key)) if isinstance(key, tuple) else plain(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def per_node(spec: GraphSpec | TemporalSpec, values: Any) -> dict[Any, Any]:
    """Return a result with one value per node as a dictionary keyed by node ID.

    Accepts a dictionary keyed by node ID, or a tensor, array or list in index order.
    """
    values = plain(values)
    if isinstance(values, dict):
        return values
    assert len(values) == len(spec.nodes), f"{len(values)} values for {len(spec.nodes)} nodes"
    return dict(zip(spec.nodes, values))


########################################################################################
# Degrees
########################################################################################


def degrees(spec: GraphSpec, mode: str) -> dict[Any, int]:
    """Return the degree of every node; `mode` is "in" or "out"."""
    return per_node(spec, build_graph(spec).degrees(mode=mode))
