"""Calls pathpyG for the higher-order and multi-order models and returns plain Python values.

A `spec` is a `TemporalSpec` or any object with `nodes` (the node IDs in index order) and `walks`
(pairs of a tuple of node IDs and a weight). A layer is returned as a dictionary with "nodes", the
sorted paths, and "edges", the weight of every path that is an edge; see `oracle_models.py`.

`options` are the arguments of `_build_model`: `max_order`, and for temporal graphs `delta`,
`walk_length` and `route`.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch

import pathpyG as pp

from .adapter import build_graph, build_temporal_graph, plain
from .zoo import GraphSpec, TemporalSpec

########################################################################################
# Building models
########################################################################################


def _build_path_data(spec: Any) -> pp.PathData:
    """Return the walks as path data."""
    paths = pp.PathData(pp.IndexMap(list(spec.nodes)))
    if spec.walks:
        paths.append_walks([list(walk) for walk, _ in spec.walks], [weight for _, weight in spec.walks])
    return paths


def _temporal_model(
    graph: pp.TemporalGraph, max_order: int, delta: float, walk_length: int | None, cached: bool, route: str
) -> pp.MultiOrderModel:
    """Return the model of a temporal graph.

    `route` is "temporal_graph", "precomputed" (the same with the event graph passed along) or
    "event_graph".
    """
    if route == "event_graph":
        event_graph = pp.EventGraph.from_temporal_graph(graph, delta=delta)
        return pp.MultiOrderModel.from_event_graph(
            event_graph, max_order=max_order, walk_length=walk_length, cached=cached
        )
    precomputed = pp.EventGraph.build_edge_index(graph, delta) if route == "precomputed" else None
    return pp.MultiOrderModel.from_temporal_graph(
        graph, delta=delta, max_order=max_order, walk_length=walk_length, cached=cached, event_graph=precomputed
    )


def _build_model(
    spec: Any,
    max_order: int,
    delta: float = 1,
    walk_length: int | None = None,
    cached: bool = True,
    route: str = "temporal_graph",
) -> pp.MultiOrderModel:
    """Return the multi-order model of observed walks or of a temporal graph."""
    if isinstance(spec, TemporalSpec):
        return _temporal_model(build_temporal_graph(spec), max_order, delta, walk_length, cached, route)
    return pp.MultiOrderModel.from_path_data(_build_path_data(spec), max_order=max_order, cached=cached)


########################################################################################
# Turning layers into plain values
########################################################################################


def _node_paths(layer: pp.HigherOrderGraph) -> list[tuple]:
    """Return the path of every node of a layer in index order, always as a tuple."""
    return [(node,) if layer.order == 1 else tuple(node) for node in plain(layer.nodes)]


def _edge_paths(layer: pp.HigherOrderGraph) -> list[tuple]:
    """Return the path of every edge of a layer in the order of the edge attributes."""
    if layer.order == 0:
        emitted = plain(layer.data.edge_first_order_node)
        return [(node,) for node in plain(layer.first_order_mapping.to_ids(emitted))] if emitted else []
    nodes = _node_paths(layer)
    paths = []
    for source, target in zip(*plain(layer.data.edge_index.as_tensor())):
        assert nodes[source][1:] == nodes[target][:-1], f"{nodes[source]} and {nodes[target]} do not overlap"
        paths.append(nodes[source] + nodes[target][-1:])
    return paths


def _by_edge_path(layer: pp.HigherOrderGraph, values: torch.Tensor) -> dict[tuple, float]:
    """Return one value per edge as a dictionary keyed by path; two edges with one path are an error."""
    paths, values = _edge_paths(layer), plain(values)
    assert len(paths) == len(set(paths)) == len(values) == layer.m, "an edge is missing or occurs twice"
    return dict(zip(paths, values))


def _plain_layer(layer: pp.HigherOrderGraph) -> dict[str, Any]:
    """Return nodes and weighted edges of a layer, and the number of distinct walks if it has one."""
    assert len(layer.nodes) == layer.n
    result = {
        "nodes": sorted(_node_paths(layer), key=repr),
        "edges": _by_edge_path(layer, layer.data.edge_weight),
    }
    if "edge_num_walks" in layer.data:
        result["distinct_walks"] = _by_edge_path(layer, layer.data.edge_num_walks)
    return result


def _plain_graph(graph: pp.Graph) -> dict[str, Any]:
    """Return a weighted first-order graph in the form of a layer of order 1."""
    edges = [tuple(edge) for edge in plain(graph.edges)]
    assert len(edges) == len(set(edges)), "an edge occurs twice"
    return {
        "nodes": sorted(((node,) for node in plain(graph.nodes)), key=repr),
        "edges": dict(zip(edges, plain(graph.data.edge_weight))),
    }


def _plain_pairs(layer: pp.HigherOrderGraph, first_order_ids: list, edge_index: torch.Tensor) -> list[list]:
    """Return a bipartite edge index as sorted pairs (path, first-order node ID)."""
    paths = _node_paths(layer)
    return sorted(([paths[path], first_order_ids[node]] for path, node in zip(*plain(edge_index))), key=repr)


########################################################################################
# Layers
########################################################################################


def model_layers(spec: Any, **options: Any) -> dict[int, dict[str, Any]]:
    """Return every layer of the multi-order model, keyed by order."""
    return {order: _plain_layer(layer) for order, layer in _build_model(spec, **options).layers.items()}


def model_num_observations(spec: Any, **options: Any) -> float:
    """Return the total weight of the observations the model is built from."""
    return plain(_build_model(spec, **options).num_observations)


def _shuffled_temporal_graph(spec: TemporalSpec, seed: int) -> pp.TemporalGraph:
    """Return the temporal graph after a random permutation of its time stamps."""
    graph = build_temporal_graph(spec)
    torch.manual_seed(seed)
    graph.shuffle_time()
    return graph


def shuffled_events(spec: TemporalSpec, seed: int) -> list[tuple]:
    """Return the events (source, target, time) after a random permutation of the time stamps."""
    return [tuple(event) for event in plain(_shuffled_temporal_graph(spec, seed).temporal_edges)]


def model_layers_after_shuffle(
    spec: TemporalSpec, seed: int, delta: float, max_order: int, walk_length: int, route: str
) -> dict[int, dict[str, Any]]:
    """Return the layers of the model that is built after the permutation `shuffled_events` returns."""
    model = _temporal_model(_shuffled_temporal_graph(spec, seed), max_order, delta, walk_length, True, route)
    return {order: _plain_layer(layer) for order, layer in model.layers.items()}


def single_layer(spec: Any, order: int, delta: float = 1, route: str = "temporal_graph") -> dict[str, Any]:
    """Return one higher-order graph that is built without a multi-order model."""
    if not isinstance(spec, TemporalSpec):
        return _plain_layer(pp.HigherOrderGraph.from_path_data(_build_path_data(spec), order=order))
    graph = build_temporal_graph(spec)
    if route == "event_graph":
        event_graph = pp.EventGraph.from_temporal_graph(graph, delta=delta)
        return _plain_layer(pp.HigherOrderGraph.from_event_graph(event_graph, order=order))
    return _plain_layer(pp.HigherOrderGraph.from_temporal_graph(graph, order=order, delta=delta))


def _attach_weights(graph: pp.Graph, keys: list[tuple], weighted: list[tuple[tuple, float]]) -> None:
    """Store the weights as the edge attribute "edge_strength", matched by the key of each edge."""
    remaining = defaultdict(list)
    for key, weight in weighted:
        remaining[key].append(weight)
    graph.data.edge_strength = torch.tensor([remaining[key].pop() for key in keys], dtype=torch.float64)
    assert not any(remaining.values())


def _weighted_temporal_graph(events: Sequence[tuple], nodes: Sequence, weights: Sequence[float]) -> pp.TemporalGraph:
    """Return the temporal graph of directed events with one weight per event."""
    graph = build_temporal_graph(TemporalSpec("weighted", tuple(nodes), tuple(events), True))
    _attach_weights(graph, [tuple(event) for event in plain(graph.temporal_edges)], list(zip(events, weights)))
    return graph


def layer_of_weighted_events(
    nodes: Sequence, events: Sequence[tuple], weights: Sequence[float], order: int, delta: float
) -> dict[str, Any]:
    """Return a higher-order graph of a temporal graph whose events have weights."""
    graph = _weighted_temporal_graph(events, nodes, weights)
    return _plain_layer(
        pp.HigherOrderGraph.from_temporal_graph(graph, order=order, delta=delta, weight="edge_strength")
    )


def model_layers_of_weighted_events(
    nodes: Sequence, events: Sequence[tuple], weights: Sequence[float], max_order: int, delta: float
) -> dict[int, dict[str, Any]]:
    """Return the layers of the multi-order model of a temporal graph whose events have weights."""
    graph = _weighted_temporal_graph(events, nodes, weights)
    model = pp.MultiOrderModel.from_temporal_graph(graph, delta=delta, max_order=max_order, weight="edge_strength")
    return {order: _plain_layer(layer) for order, layer in model.layers.items()}


def layer_of_static_graph(spec: GraphSpec, weights: Sequence[float] | None = None) -> dict[str, Any]:
    """Return the higher-order graph of order 1 of a static graph, optionally with one weight per edge."""
    graph = build_graph(spec)
    if weights is None:
        return _plain_layer(pp.HigherOrderGraph.from_graph(graph))
    weighted = []
    for (source, target), weight in zip(spec.edges, weights):
        weighted.append(((source, target), weight))
        if not spec.directed and source != target:
            weighted.append(((target, source), weight))
    _attach_weights(graph, [tuple(edge) for edge in plain(graph.edges)], weighted)
    return _plain_layer(pp.HigherOrderGraph.from_graph(graph, weight="edge_strength"))


def layer_of_node_weights(nodes: Sequence, weights: Sequence[float]) -> dict[str, Any]:
    """Return the higher-order graph of order 0 with the given visitation weights."""
    return _plain_layer(
        pp.HigherOrderGraph.from_node_weights(
            torch.tensor(weights, dtype=torch.float64), first_order_mapping=pp.IndexMap(list(nodes))
        )
    )


def sum_of_layers(spec: Any, other: Any, order: int) -> dict[str, Any]:
    """Return the sum of the higher-order graphs of two sets of walks."""
    first = pp.HigherOrderGraph.from_path_data(_build_path_data(spec), order=order)
    second = pp.HigherOrderGraph.from_path_data(_build_path_data(other), order=order)
    return _plain_layer(first + second)


def sum_of_temporal_layers(spec: TemporalSpec, other: TemporalSpec, order: int, reduce: str, **options: Any) -> dict:
    """Return the sum of one layer of the models of two temporal graphs.

    `reduce` says how the numbers of distinct walks of an edge that both layers have are combined.
    """
    first, second = (_build_model(each, **options).layers[order] for each in (spec, other))
    return _plain_layer(first.__add__(second, reduce=reduce))


def layer_paths_by_index(spec: Any, order: int, **options: Any) -> list[tuple]:
    """Return the path of every node of a layer, looked up one index at a time, sorted."""
    layer = _build_model(spec, max_order=order, **options).layers[order]
    paths = [plain(layer.node_id(index)) for index in range(layer.n)]
    return sorted(((path,) if order == 1 else path for path in paths), key=repr)


def layer_transition_probabilities(spec: Any, order: int, weighted: bool, **options: Any) -> dict[tuple, float]:
    """Return the transition probability of every edge of a layer."""
    layer = _build_model(spec, max_order=order, **options).layers[order]
    return _by_edge_path(layer, layer.transition_probabilities(edge_attr="edge_weight" if weighted else None))


def layer_first_order_projection(spec: Any, order: int, mode: str, **options: Any) -> dict[str, Any]:
    """Return a layer projected onto the last or the first node of each path."""
    return _plain_graph(_build_model(spec, max_order=order, **options).layers[order].to_first_order(mode=mode))


def layer_bipartite_pairs(spec: Any, order: int, mode: str, **options: Any) -> list[list]:
    """Return the pairs of a path and its last node, its first node, or both."""
    layer = _build_model(spec, max_order=order, **options).layers[order]
    return _plain_pairs(layer, list(spec.nodes), layer.bipartite_edge_index(mapping=mode))


def neural_network_input(spec: Any, order: int, mode: str, **options: Any) -> dict[str, Any]:
    """Return the input of the De Bruijn graph neural network: both graphs, their pairs and features."""
    model = _build_model(spec, max_order=max(order, 1), **options)
    data = model.to_dbgnn_data(max_order=order, mapping=mode)
    first, highest = model.layers[1], model.layers[order]
    assert torch.equal(data.edge_index.as_tensor(), first.data.edge_index.as_tensor())
    assert torch.equal(data.edge_index_higher_order.as_tensor(), highest.data.edge_index.as_tensor())
    return {
        "edges": _by_edge_path(first, data.edge_weights),
        "higher_order_edges": _by_edge_path(highest, data.edge_weights_higher_order),
        "pairs": _plain_pairs(highest, plain(first.nodes), data.bipartite_edge_index),
        "features": plain(data.x),
        "higher_order_features": plain(data.x_h),
    }


########################################################################################
# Statistics
########################################################################################


def _constraint(constraint: GraphSpec | None) -> pp.Graph | None:
    """Return the graph that says which transitions are possible, or None."""
    return None if constraint is None else build_graph(constraint)


def model_log_likelihoods(spec: Any, max_order: int, **options: Any) -> list[float]:
    """Return the log-likelihood for every order from 0 to `max_order`."""
    model = _build_model(spec, max_order=max_order, **options)
    return [plain(model.log_likelihood(max_order=order)) for order in range(max_order + 1)]


def model_log_likelihoods_of_other_data(spec: Any, other: Any, max_order: int) -> list[float]:
    """Return the log-likelihood of the walks in `other` under the model of the walks in `spec`."""
    model, data = _build_model(spec, max_order=max_order), _build_model(other, max_order=max_order)
    return [plain(model.log_likelihood(max_order=order, data=data)) for order in range(max_order + 1)]


def model_log_likelihoods_of_other_walk_length(
    spec: TemporalSpec, options: dict[str, Any], other_options: dict[str, Any]
) -> list[float]:
    """Return the log-likelihood of the walks one setting observes under the model of another setting."""
    model, data = _build_model(spec, **options), _build_model(spec, **other_options)
    orders = range(min(options["max_order"], other_options["max_order"]) + 1)
    return [plain(model.log_likelihood(max_order=order, data=data)) for order in orders]


def model_default_degrees_of_freedom(spec: Any, max_order: int, **options: Any) -> int:
    """Return the number of free parameters if no order and no convention is given."""
    return plain(_build_model(spec, max_order=max_order, **options).degrees_of_freedom())


def model_degrees_of_freedom(
    spec: Any, max_order: int, per_history: bool, constraint: GraphSpec | None = None, **options: Any
) -> list[int]:
    """Return the number of free parameters for every order from 0 to `max_order`."""
    model = _build_model(spec, max_order=max_order, **options)
    return [
        plain(
            model.degrees_of_freedom(
                max_order=order,
                normalization_constraints="per_history" if per_history else "per_first_order_node",
                constraint_graph=_constraint(constraint),
            )
        )
        for order in range(max_order + 1)
    ]


def model_log_evidences(
    spec: Any, max_order: int, prior: float, constraint: GraphSpec | None = None, **options: Any
) -> list[float]:
    """Return the log evidence for every order from 0 to `max_order`."""
    model = _build_model(spec, max_order=max_order, **options)
    return [
        plain(model.log_evidence(order, dirichlet_prior=prior, constraint_graph=_constraint(constraint)))
        for order in range(max_order + 1)
    ]


def model_log_bayes_factor(
    spec: Any, null_order: int, order: int, prior: float, constraint: GraphSpec | None = None, **options: Any
) -> float:
    """Return the log Bayes factor of two orders."""
    model = _build_model(spec, max_order=order, **options)
    return plain(model.bayes_factor(null_order, order, dirichlet_prior=prior, constraint_graph=_constraint(constraint)))


def model_likelihood_ratio_test(
    spec: Any,
    null_order: int,
    order: int,
    threshold: float = 0.01,
    per_history: bool = True,
    constraint: GraphSpec | None = None,
    **options: Any,
) -> list:
    """Return whether the lower order is rejected, and the p-value."""
    model = _build_model(spec, max_order=order, **options)
    rejected, p_value = model.likelihood_ratio_test(
        null_max_order=null_order,
        max_order=order,
        significance_threshold=threshold,
        normalization_constraints="per_history" if per_history else "per_first_order_node",
        constraint_graph=_constraint(constraint),
    )
    return [rejected, plain(p_value)]


def model_selected_order(
    spec: Any, max_order: int, method: str, arguments: dict[str, Any] | None = None, **options: Any
) -> int:
    """Return the estimated order. `method` is "likelihood_ratio" or "bayesian".

    `arguments` may hold `highest_order` (the highest order that is considered), `rule`,
    `threshold`, `per_history`, `prior`, `min_log_factor` and `constraint`; what is missing is left to the default of pathpyG.
    """
    names = {
        "highest_order": "max_order",
        "rule": "order_selection",
        "threshold": "significance_threshold",
        "prior": "dirichlet_prior",
        "min_log_factor": "log_bayes_factor_threshold",
    }
    arguments = dict(arguments or {})
    given: dict[str, Any] = {}
    if "constraint" in arguments:
        given["constraint_graph"] = _constraint(arguments.pop("constraint"))
    if "per_history" in arguments:
        per_history = arguments.pop("per_history")
        given["normalization_constraints"] = "per_history" if per_history else "per_first_order_node"
    given.update({names[name]: value for name, value in arguments.items()})
    return plain(_build_model(spec, max_order=max_order, **options).estimate_order(method=method, **given))


########################################################################################
# Data files
########################################################################################


def model_results_of_file(path: Path, max_order: int, delta: float | None, header: bool) -> dict[str, Any]:
    """Return layers and statistics of the model of a `.tedges` or, if `delta` is None, `.ngram` file."""
    if delta is None:
        paths = pp.io.read_csv_path_data(str(path), weight=True, sep=",")
        model = pp.MultiOrderModel.from_path_data(paths, max_order=max_order)
    else:
        graph = pp.io.read_csv_temporal_graph(str(path), header=header)
        model = pp.MultiOrderModel.from_temporal_graph(graph, delta=delta, max_order=max_order)
    orders = range(max_order + 1)
    return {
        "graph per order": {order: _plain_layer(model.layers[order]) for order in orders},
        "total weight of the observations": plain(model.num_observations),
        "likelihood (log)": [plain(model.log_likelihood(order)) for order in orders],
        "evidence (log)": [plain(model.log_evidence(order)) for order in orders],
        "free parameters": [plain(model.degrees_of_freedom(order)) for order in orders],
        "free parameters, normalized per first node": [
            plain(model.degrees_of_freedom(order, normalization_constraints="per_first_order_node")) for order in orders
        ],
        "selected order": {
            method.replace("_", " "): plain(model.estimate_order(method=method))
            for method in ("likelihood_ratio", "bayesian")
        },
    }
