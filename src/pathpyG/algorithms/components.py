"""Algorithms to calculate connected components."""

from collections import Counter
from typing import (
    Any,
    Tuple,
)

import numpy as _np
import torch
from scipy.sparse.csgraph import connected_components as _cc
from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.typing import TensorFrame
from torch_geometric.utils import subgraph

from pathpyG.core.base_graph import _take
from pathpyG.core.graph import Graph, _refuse_temporal_graph
from pathpyG.core.index_map import IndexMap


def connected_components(graph: Graph, connection="weak") -> Tuple[int, _np.ndarray]:
    """Compute the connected components of a graph.

    Args:
        graph (Graph): The input graph.
        connection (str, optional): Type of connection to consider. 
            Options are "weak" or "strong". Defaults to "weak".
    
    Returns:
        Tuple[int, np.ndarray]: A tuple containing the number of connected components and
            an array with component labels for each node.
    """
    _refuse_temporal_graph(graph, "connected_components")
    m = graph.sparse_adj_matrix()
    n, labels = _cc(m, directed=graph.is_directed(), connection=connection, return_labels=True)
    return n, labels


def _has_value_per_node(value: Any, n: int) -> bool:
    """Check if a node attribute holds one value for each of the n nodes, and not a value for the whole graph."""
    if isinstance(value, (torch.Tensor, _np.ndarray)):
        return value.shape[:1] == (n,)
    # other kinds of tuples, such as a named tuple, are a single value
    return (type(value) in (list, tuple) or isinstance(value, TensorFrame)) and len(value) == n


def largest_connected_component(graph: Graph, connection="weak") -> Graph:
    """Extract the largest connected component from a graph.

    The component has all edges between its nodes, and its nodes and edges keep their attributes, i.e. those whose
    names start with `node_` or `edge_` and that have one value per node or per edge. The largest component can be
    a single node without edges.

    Args:
        graph (Graph): The input graph.
        connection (str, optional): Type of connection to consider. 
            Options are "weak" or "strong". Defaults to "weak".
    
    Returns:
        Graph: A new graph instance containing only the largest connected component.
    """
    _refuse_temporal_graph(graph, "largest_connected_component")
    m = graph.sparse_adj_matrix()
    _, labels = _cc(m, directed=graph.is_directed(), connection=connection, return_labels=True)

    # find largest component C
    ctr = Counter(labels.tolist())
    x, _ = ctr.most_common(1)[0]
    nodes = _np.flatnonzero(labels == x)
    ids = graph.mapping.to_ids(nodes)
    if not graph.mapping.has_tuple_ids:
        # order the nodes by their IDs, as `Graph.from_edge_list` does, and numeric strings by their value
        is_numeric = _np.issubdtype(ids.dtype, _np.str_) and _np.char.isdecimal(ids).all()
        order = _np.argsort(ids.astype(int) if is_numeric else ids, kind="stable")
        nodes, ids = nodes[order], ids[order]

    # create graph only consisting of nodes in C
    node_idx = torch.as_tensor(nodes, dtype=torch.long, device=graph.device)
    edge_index, _, edge_mask = subgraph(
        node_idx, graph.data.edge_index.as_tensor().long(), relabel_nodes=True, num_nodes=graph.n, return_edge_mask=True
    )
    n = len(nodes)
    # The edges are sorted here and not by the constructor, which could take the rows of a value with one column per edge
    # for the edges, if there are as many of them in the component.
    edge_index = EdgeIndex(edge_index, sparse_size=(n, n), is_undirected=graph.is_undirected())
    edge_index, sorted_idx = edge_index.sort_by("row")
    edge_idx = edge_mask.nonzero().ravel()[sorted_idx]
    data = Data(edge_index=edge_index, num_nodes=n)
    for node_attr in graph.node_attrs():
        if _has_value_per_node(graph.data[node_attr], graph.n):
            data[node_attr] = _take(graph.data[node_attr], node_idx)
    known_dims = {}
    for edge_attr in graph.edge_attrs():
        dim = graph._edge_dim(edge_attr)
        # `edge_label_index` holds node indices of the original graph, also if it has one pair per edge
        if dim is not None and edge_attr != "edge_label_index":
            data[edge_attr] = _take(graph.data[edge_attr], edge_idx, dim)
            if dim != 0:
                known_dims[edge_attr] = (data[edge_attr], dim)
    # a list of tuples tells the mapping that the IDs are tuples
    mapping = IndexMap(list(map(tuple, ids.tolist())) if graph.mapping.has_tuple_ids else ids)
    component = Graph(data, mapping=mapping)
    # the shape of a value that was cut to the edges of the component need not tell this dimension
    component._known_edge_dims = known_dims
    return component
