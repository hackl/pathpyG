"""Calls to pathpyG for the De Bruijn graph neural network and its inputs."""

from __future__ import annotations

from typing import Any

import torch

import pathpyG as pp
from pathpyG.core.higher_order_graph import HigherOrderGraph
from pathpyG.nn.dbgnn import DBGNN

from .adapter import build_graph, build_temporal_graph, per_node, plain
from .oracle_dbgnn import WalksSpec
from .zoo import GraphSpec, TemporalSpec


def _build_dbgnn_model(spec: WalksSpec | TemporalSpec, max_order: int, delta: float | None) -> pp.MultiOrderModel:
    """Return the multi-order model of the walks or of the temporal graph."""
    if isinstance(spec, TemporalSpec):
        return pp.MultiOrderModel.from_temporal_graph(build_temporal_graph(spec), delta=delta, max_order=max_order)
    paths = pp.PathData(pp.IndexMap(list(spec.nodes)))
    for walk, weight in spec.walks:
        paths.append_walk(walk, weight=weight)
    return pp.MultiOrderModel.from_path_data(paths, max_order=max_order)


def _layer_paths(layer: HigherOrderGraph) -> list[list[Any]]:
    """Return the nodes of a layer in index order, each as a list of first-order node IDs."""
    return [plain(node) if isinstance(node, tuple) else [plain(node)] for node in layer.nodes]


def _pairs(edge_index: torch.Tensor) -> list[list[int]]:
    """Return an edge index as a list of [source index, target index]."""
    return plain(torch.as_tensor(edge_index).T)


def dbgnn_inputs(
    spec: WalksSpec | TemporalSpec,
    order: int,
    delta: float | None,
    mapping: str = "last",
    model_order: int | None = None,
) -> dict[str, Any]:
    """Return what the network reads apart from the features: node lists, edges as index pairs and weights.

    `model_order` is the highest order of the fitted model, by default `order`.
    """
    model = _build_dbgnn_model(spec, order if model_order is None else model_order, delta)
    data = model.to_dbgnn_data(max_order=order, mapping=mapping)
    return {
        "nodes": plain(model.layers[1].nodes),
        "edges": _pairs(data.edge_index),
        "weights": plain(data.edge_weights),
        "higher_order_nodes": _layer_paths(model.layers[order]),
        "higher_order_edges": _pairs(data.edge_index_higher_order),
        "higher_order_weights": plain(data.edge_weights_higher_order),
        "bipartite_edges": _pairs(data.bipartite_edge_index),
    }


def default_features(spec: WalksSpec | TemporalSpec, order: int, delta: float | None) -> tuple[list, list]:
    """Return the features of the nodes and of the paths that pathpyG supplies if the user gives none."""
    data = _build_dbgnn_model(spec, order, delta).to_dbgnn_data(max_order=order)
    return plain(data.x), plain(data.x_h)


def supplied_features_and_labels(
    spec: WalksSpec | TemporalSpec, order: int, delta: float | None, features: list[list[float]], labels: list[int]
) -> tuple[list, list]:
    """Give the first-order nodes features and labels and return those that reach the network's input."""
    model = _build_dbgnn_model(spec, order, delta)
    model.layers[1].data.x = torch.tensor(features)
    model.layers[1].data.y = torch.tensor(labels)
    data = model.to_dbgnn_data(max_order=order)
    return plain(data.x), plain(data.y)


def layer_bipartite_edges(
    spec: WalksSpec | TemporalSpec, order: int, delta: float | None, mapping: str
) -> list[tuple[tuple, Any]]:
    """Return the pairs (path, first-order node) that connect one layer with the first order."""
    model = _build_dbgnn_model(spec, max(order, 1), delta)
    paths = _layer_paths(model.layers[order])
    pairs = _pairs(model.layers[order].bipartite_edge_index(model.layers[1], mapping=mapping))
    return [(tuple(paths[path]), spec.nodes[node]) for path, node in pairs]


def static_bipartite_edges(spec: GraphSpec, mapping: str) -> list[tuple[tuple, Any]]:
    """Return the pairs (path, first-order node) for a static graph taken as a De Bruijn graph of order 1."""
    layer = HigherOrderGraph.from_graph(build_graph(spec))
    paths = _layer_paths(layer)
    return [
        (tuple(paths[path]), spec.nodes[node]) for path, node in _pairs(layer.bipartite_edge_index(mapping=mapping))
    ]


def dbgnn_parameter_shapes(
    num_nodes: int, num_higher_order_nodes: int, hidden_dims: list[int], num_classes: int
) -> list[list[int]]:
    """Return the shapes of the parameter tensors in the order in which `dbgnn_output` fills them."""
    model = DBGNN(num_classes, (num_nodes, num_higher_order_nodes), hidden_dims)
    return [list(parameter.shape) for _, parameter in model.named_parameters()]


def _network_with_data(
    spec: WalksSpec | TemporalSpec,
    order: int,
    delta: float | None,
    mapping: str,
    hidden_dims: list[int],
    num_classes: int,
    parameters: list[Any],
    higher_order_nodes: list[tuple],
    dropout: float,
) -> tuple[DBGNN, Any]:
    """Return the network with the given parameters, in training mode, and its input.

    `parameters` holds one nested list per parameter tensor. The one-hot features of the paths are
    numbered in the order of `higher_order_nodes`, whatever the index order of pathpyG is. Everything is
    in double precision.
    """
    multi_order_model = _build_dbgnn_model(spec, order, delta)
    data = multi_order_model.to_dbgnn_data(max_order=order, mapping=mapping)
    number = {tuple(path): index for index, path in enumerate(higher_order_nodes)}
    paths = [tuple(path) for path in _layer_paths(multi_order_model.layers[order])]
    data.x = torch.eye(len(spec.nodes), dtype=torch.float64)
    data.x_h = torch.eye(len(number), dtype=torch.float64)[[number[path] for path in paths]]
    data.edge_weights = data.edge_weights.double()
    data.edge_weights_higher_order = data.edge_weights_higher_order.double()

    network = DBGNN(num_classes, (len(spec.nodes), len(number)), hidden_dims, p_dropout=dropout).double()
    with torch.no_grad():
        network(data)  # without paths of this order, a tensor gets its shape (width, 0) only in the first call
        for (_, parameter), value in zip(network.named_parameters(), parameters, strict=True):
            parameter.copy_(torch.tensor(value, dtype=torch.float64).reshape(parameter.shape))
    return network, data


def dbgnn_output(
    spec: WalksSpec | TemporalSpec,
    order: int,
    delta: float | None,
    mapping: str,
    hidden_dims: list[int],
    num_classes: int,
    parameters: list[Any],
    higher_order_nodes: list[tuple],
    training_dropout: float | None = None,
) -> dict[Any, list[float]]:
    """Return the output of the network, one list per node; see `_network_with_data` for the arguments.

    By default the network is in evaluation mode and is built with dropout, which evaluation mode has to
    switch off. With `training_dropout` it is in training mode and drops with this probability.
    """
    dropout = 0.4 if training_dropout is None else training_dropout
    network, data = _network_with_data(
        spec, order, delta, mapping, hidden_dims, num_classes, parameters, higher_order_nodes, dropout
    )
    network.train(training_dropout is not None)
    with torch.no_grad():
        return per_node(spec, network(data))


def dbgnn_gradients(
    spec: WalksSpec | TemporalSpec,
    order: int,
    delta: float | None,
    mapping: str,
    hidden_dims: list[int],
    num_classes: int,
    parameters: list[Any],
    higher_order_nodes: list[tuple],
    loss_weights: list[list[float]],
) -> list[Any]:
    """Return the gradient of sum(loss_weights * output) for every parameter tensor, without dropout."""
    network, data = _network_with_data(
        spec, order, delta, mapping, hidden_dims, num_classes, parameters, higher_order_nodes, dropout=0.0
    )
    (network(data) * torch.tensor(loss_weights, dtype=torch.float64)).sum().backward()
    return [plain(parameter.grad) for _, parameter in network.named_parameters()]
