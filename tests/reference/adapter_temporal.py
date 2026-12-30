"""Calls into pathpyG for temporal graphs, event graphs and time-respecting paths.

Every function takes a zoo entry or plain values and returns plain Python values. Events are tuples
(source, target, time) with node IDs. Where the order of events or walks carries no meaning, the
result is sorted. A `seed` means that the time stamps are shuffled first.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

import torch
from torch_geometric.data import Data

import pathpyG as pp
from pathpyG.algorithms.centrality import temporal_betweenness_centrality, temporal_closeness_centrality
from pathpyG.algorithms.temporal import (
    extract_causal_paths,
    extract_time_respecting_walks,
    temporal_shortest_paths,
    walk_counts,
)
from pathpyG.algorithms.temporal_generative_models import higher_order_block_walks, temporal_clusters

from .adapter import build_temporal_graph, per_node, plain
from .zoo import TemporalSpec

########################################################################################
# Building and reading temporal graphs
########################################################################################


def _temporal_graph(spec: TemporalSpec, seed: int | None = None) -> pp.TemporalGraph:
    """Return the temporal graph of a zoo entry, with shuffled time stamps if a seed is given."""
    graph = build_temporal_graph(spec)
    if seed is not None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            graph.shuffle_time()
    return graph


def _by_time(events: list) -> list[tuple]:
    """Sort events by (time, source, target)."""
    return sorted((tuple(event) for event in events), key=lambda event: (event[2], event[0], event[1]))


def _set_values(graph: pp.TemporalGraph, event_values: Mapping, node_values: Mapping) -> None:
    """Store one number per event as `edge_x` and one number per node as `node_x`."""
    graph.data["edge_x"] = torch.tensor([event_values[event] for event in graph.temporal_edges], dtype=torch.float64)
    graph.data["node_x"] = torch.tensor([node_values[node] for node in graph.nodes], dtype=torch.float64)


def _values(graph: pp.TemporalGraph) -> dict[str, Any]:
    """Return `edge_x` as a sorted list of (event, value) and `node_x` as a dictionary."""
    return {
        "events": sorted(zip(graph.temporal_edges, plain(graph["edge_x"]))),
        "nodes": dict(zip(graph.nodes, plain(graph["node_x"]))),
    }


def _plain_data(spec: TemporalSpec) -> Data:
    """Return a PyG data object with the events of a directed zoo entry in the order in which they are listed."""
    index = {node: position for position, node in enumerate(spec.nodes)}
    rows = [(index[source], index[target]) for source, target, _ in spec.events]
    times = [time for _, _, time in spec.events]
    return Data(
        edge_index=torch.tensor(rows, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        edge_time=torch.tensor(times, dtype=torch.float64 if any(isinstance(time, float) for time in times) else torch.long),
        num_nodes=len(spec.nodes),
    )


def temporal_events(spec: TemporalSpec, seed: int | None = None) -> list[tuple]:
    """Return the events in the order in which pathpyG lists them."""
    return _temporal_graph(spec, seed).temporal_edges


def temporal_events_from_data(spec: TemporalSpec) -> list[tuple]:
    """Return the events of a temporal graph that is constructed from a PyG data object."""
    return pp.TemporalGraph(_plain_data(spec), mapping=pp.IndexMap(list(spec.nodes))).temporal_edges


def temporal_events_from_generator(spec: TemporalSpec) -> list[tuple]:
    """Return the events of a temporal graph that is constructed from a generator of events."""
    return pp.TemporalGraph.from_edge_list(event for event in spec.events).temporal_edges


def temporal_nodes_without_mapping(spec: TemporalSpec) -> list:
    """Return the nodes, in index order, that pathpyG finds in a list of events."""
    return plain(pp.TemporalGraph.from_edge_list(list(spec.events)).nodes)


def data_before_and_after_construction(spec: TemporalSpec) -> tuple[dict, dict]:
    """Return the content of a data object before and after a temporal graph is constructed from it."""
    data = _plain_data(spec)
    before = {"edge_index": plain(data.edge_index), "time": plain(data.edge_time)}
    pp.TemporalGraph(data, mapping=pp.IndexMap(list(spec.nodes)))
    return before, {"edge_index": plain(data.edge_index), "time": plain(data.edge_time)}


def _number_of_contacts(graph: pp.TemporalGraph) -> int:
    """Return the number of events, or of contacts in an undirected graph, which stores one in both directions."""
    if graph.is_directed():
        return graph.num_events
    self_loops = sum(source == target for source, target, _ in graph.temporal_edges)
    pairs, rest = divmod(graph.num_events - self_loops, 2)
    assert rest == 0, "an event of an undirected graph has no opposite direction"
    return pairs + self_loops


def temporal_size(spec: TemporalSpec, seed: int | None = None) -> dict[str, int]:
    """Return the number of nodes and of edges."""
    graph = _temporal_graph(spec, seed)
    return {"n": graph.n, "m": _number_of_contacts(graph)}


def temporal_time_range(spec: TemporalSpec, seed: int | None = None) -> list[float]:
    """Return the time of the first and of the last event."""
    graph = _temporal_graph(spec, seed)
    return [graph.start_time, graph.end_time]


def temporal_summary_numbers(spec: TemporalSpec) -> list[int]:
    """Return the numbers of nodes, of different edges and of events from the printed summary."""
    text = str(_temporal_graph(spec))
    return [int(re.search(rf"(\d+) {word}", text).group(1)) for word in ("nodes", "unique edges", "events")]


def temporal_degrees(spec: TemporalSpec, mode: str) -> dict[Any, int]:
    """Return the number of events that end ("in") or start ("out") at each node."""
    return per_node(spec, _temporal_graph(spec).to_time_aggregated_graph().degrees(mode=mode, edge_attr="edge_count"))


def temporal_neighbours(spec: TemporalSpec) -> dict[Any, dict[str, list]]:
    """Return the different successors and predecessors of each node in the time-aggregated graph, sorted."""
    graph = _temporal_graph(spec).to_time_aggregated_graph()
    return {
        node: {
            "successors": sorted(set(graph.successors(node))),
            "predecessors": sorted(set(graph.predecessors(node))),
        }
        for node in spec.nodes
    }


def device_of_graph_attribute_after_move(spec: TemporalSpec, device: str) -> str:
    """Return the device of a graph-level tensor after the temporal graph is moved to `device`."""
    graph = _temporal_graph(spec)
    graph["label"] = torch.tensor([1.0])
    return str(graph.to(torch.device(device))["label"].device)


########################################################################################
# Attributes of events and nodes
########################################################################################


def event_values_by_time_stamp(spec: TemporalSpec, event_values: Mapping) -> dict[tuple, float]:
    """Store one number per event through the graph and read each back with `graph[name, v, w, t]`."""
    graph = _temporal_graph(spec)
    graph["edge_x"] = torch.tensor([event_values[event] for event in graph.temporal_edges], dtype=torch.float64)
    return {event: plain(graph[("edge_x", *event)]) for event in graph.temporal_edges}


def edge_values_by_time_stamp_after_shuffle(spec: TemporalSpec, seed: int) -> tuple[dict, dict]:
    """Return one number per node pair, and the numbers read with the new time stamps after a shuffle.

    Needs a zoo entry in which no two events connect the same nodes. The attribute is read once before
    the shuffle, so that a stored index of the old time stamps would show.
    """
    graph = _temporal_graph(spec)
    stored = {(v, w): float(number) for number, (v, w, _) in enumerate(graph.temporal_edges)}
    graph["edge_x"] = torch.tensor(list(stored.values()), dtype=torch.float64)
    plain(graph[("edge_x", *graph.temporal_edges[0])])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        graph.shuffle_time()
    return stored, {(v, w): plain(graph["edge_x", v, w, t]) for v, w, t in graph.temporal_edges}


def event_values_after_update(spec: TemporalSpec, event_values: Mapping, event: tuple, value: float) -> dict:
    """Store one number per event, change that of one event with `graph[name, v, w, t] = value`, return all."""
    graph = _temporal_graph(spec)
    graph["edge_x"] = torch.tensor([event_values[each] for each in graph.temporal_edges], dtype=torch.float64)
    graph[("edge_x", *event)] = value
    return dict(zip(graph.temporal_edges, plain(graph["edge_x"])))


def window_values(spec: TemporalSpec, event_values: Mapping, node_values: Mapping, start: float, end: float) -> dict:
    """Return the attributes of the events and nodes in a time window."""
    graph = _temporal_graph(spec)
    _set_values(graph, event_values, node_values)
    return _values(graph.get_window(start, end))


def undirected_values(spec: TemporalSpec, event_values: Mapping, node_values: Mapping) -> dict:
    """Return the attributes of the events and nodes after the conversion to an undirected temporal graph."""
    graph = _temporal_graph(spec)
    _set_values(graph, event_values, node_values)
    return _values(graph.to_undirected())


def event_values_set_after_to_undirected(spec: TemporalSpec, event_values: Mapping) -> dict[tuple, float]:
    """Store one number per event through the graph after `to_undirected()`, and return the stored numbers."""
    graph = _temporal_graph(spec).to_undirected()
    graph["edge_x"] = torch.tensor([event_values[event] for event in graph.temporal_edges], dtype=torch.float64)
    return dict(zip(graph.temporal_edges, plain(graph["edge_x"])))


def aggregated_node_values(spec: TemporalSpec, node_values: Mapping) -> dict:
    """Return the attribute of the nodes after the conversion to a time-aggregated graph."""
    graph = _temporal_graph(spec)
    graph["node_x"] = torch.tensor([node_values[node] for node in graph.nodes], dtype=torch.float64)
    static = graph.to_time_aggregated_graph()
    return dict(zip(static.nodes, plain(static["node_x"])))


def event_graph_values(spec: TemporalSpec, event_values: Mapping, delta: float) -> dict[tuple, float]:
    """Return the attribute of each event as a node of the event graph."""
    graph = _temporal_graph(spec)
    graph.data["edge_x"] = torch.tensor([event_values[event] for event in graph.temporal_edges], dtype=torch.float64)
    event_graph = pp.EventGraph.from_temporal_graph(graph, delta=delta)
    return dict(zip(_events_of(event_graph), plain(event_graph["node_x"])))


########################################################################################
# Windows, sums and conversions
########################################################################################


def temporal_window(spec: TemporalSpec, start: float, end: float) -> dict[str, Any]:
    """Return the nodes and events of a time window."""
    window = _temporal_graph(spec).get_window(start, end)
    return {"n": window.n, "nodes": window.nodes, "events": _by_time(window.temporal_edges)}


def temporal_batch(spec: TemporalSpec, first: int, last: int, seed: int | None = None) -> dict[str, Any]:
    """Return the nodes and events of the batch from event number `first` up to, not including, `last`."""
    batch = _temporal_graph(spec, seed).get_batch(first, last)
    return {"n": batch.n, "nodes": batch.nodes, "events": _by_time(batch.temporal_edges)}


def undirected_events(spec: TemporalSpec) -> dict[str, Any]:
    """Return the nodes and events after the conversion to an undirected temporal graph."""
    graph = _temporal_graph(spec).to_undirected()
    return {"n": graph.n, "nodes": graph.nodes, "events": _by_time(graph.temporal_edges)}


def temporal_sum(first: TemporalSpec, second: TemporalSpec) -> dict[str, list]:
    """Return the nodes and events of the sum of two temporal graphs."""
    result = _temporal_graph(first) + _temporal_graph(second)
    return {"nodes": plain(result.nodes), "events": _by_time(result.temporal_edges)}


def sum_is_temporal(spec: TemporalSpec) -> bool:
    """Whether the sum of two temporal graphs is a temporal graph."""
    graph = _temporal_graph(spec)
    return isinstance(graph + graph, pp.TemporalGraph)


def static_graph_edges(spec: TemporalSpec, window: tuple | None = None) -> dict[str, list]:
    """Return the nodes and the edges of a static graph that is built from the events, with one edge per event."""
    graph = _temporal_graph(spec) if window is None else _temporal_graph(spec).get_window(*window)
    static = pp.Graph(Data(edge_index=graph.data.edge_index, num_nodes=graph.n), mapping=graph.mapping)
    return {"nodes": static.nodes, "edges": sorted(static.edges)}


def _weighted_edges(static: pp.Graph, weight: str) -> dict[str, Any]:
    """Return the nodes and the value of the attribute `weight` of each edge of a static graph."""
    edges = [tuple(edge) for edge in static.edges]
    assert len(set(edges)) == len(edges), "a weighted static graph has parallel edges"
    return {"nodes": static.nodes, "edges": dict(zip(edges, plain(static[weight])))}


def weighted_static_graph_edges(
    spec: TemporalSpec, window: tuple | None = None, seed: int | None = None
) -> dict[str, Any]:
    """Return the nodes and the number of events of each edge of the time-aggregated graph."""
    graph = _temporal_graph(spec, seed)
    if window is not None:
        graph = graph.get_window(*window)
    return _weighted_edges(graph.to_time_aggregated_graph(), "edge_count")


def direction_after(spec: TemporalSpec, operation: str) -> dict[str, Any]:
    """Return whether the result of an operation on a temporal graph is undirected, and its number of edges."""
    graph = _temporal_graph(spec)
    if operation == "get_window":
        result = graph.get_window(graph.start_time, graph.end_time + 1)
    elif operation == "to_static_graph":
        result = graph.to_static_graph()
    elif operation == "to_time_aggregated_graph":
        result = graph.to_time_aggregated_graph()
    elif operation == "sum":
        result = graph + graph
    elif operation == "to_undirected":
        result = graph.to_undirected()
    else:
        raise ValueError(operation)
    number = _number_of_contacts(result) if isinstance(result, pp.TemporalGraph) else result.m
    return {"undirected": result.is_undirected(), "m": number}


def rolling_window_graphs(spec: TemporalSpec, size: float, step: float, weighted: bool) -> list[dict[str, Any]]:
    """Return each time window with the nodes and edges of its static graph."""
    rolling = pp.algorithms.RollingTimeWindow(
        _temporal_graph(spec), size, step_size=step, return_window=True, weighted=weighted
    )
    result = []
    for static, window in rolling:
        edges = {"nodes": static.nodes, "edges": sorted(static.edges)}
        content = _weighted_edges(static, "edge_weight") if weighted else edges
        result.append({"window": list(window), **content})
    return result


def rolling_window_edges_twice(spec: TemporalSpec, size: float, step: float) -> list[list[list]]:
    """Return the edges of every window, without asking for the windows, for two iterations over one object."""
    rolling = pp.algorithms.RollingTimeWindow(_temporal_graph(spec), size, step_size=step)
    return [[sorted(static.edges) for static in rolling] for _ in range(2)]


########################################################################################
# Event graph
########################################################################################


def _events_of(event_graph: pp.EventGraph) -> list[tuple]:
    """Return the event behind each node of an event graph, in index order."""
    to_id = event_graph.first_order_mapping.to_id
    return [
        (plain(to_id(source)), plain(to_id(target)), event_graph.event_time(position))
        for position, (source, target) in enumerate(plain(event_graph.data.node_sequence))
    ]


def _describe(event_graph: pp.EventGraph) -> dict[str, Any]:
    """Return the content of an event graph; `gaps` maps each pair of events to its time difference."""
    events = _events_of(event_graph)
    gaps = {(events[first], events[second]): gap for (first, second), gap in event_graph.edge_delta_map().items()}
    return {
        "events": _by_time(events),
        "number_of_events": event_graph.num_events,
        "number_of_nodes": event_graph.n_first_order,
        "time_range": [event_graph.start_time, event_graph.end_time],
        "number_of_pairs": event_graph.m,
        "gaps": gaps,
    }


def event_graph_pairs(spec: TemporalSpec, delta: float, seed: int | None = None) -> list[tuple]:
    """Return the pairs of events that `EventGraph.build_edge_index` connects, sorted."""
    graph = _temporal_graph(spec, seed)
    events = graph.temporal_edges
    pairs = plain(pp.EventGraph.build_edge_index(graph, delta=delta).T)
    return sorted((events[first], events[second]) for first, second in pairs)


def event_graph_pair_order(spec: TemporalSpec, delta: float, seed: int | None = None) -> list[tuple]:
    """Return (time of the first event, its index, index of the second event) for each pair, in stored order."""
    graph = _temporal_graph(spec, seed)
    times = plain(graph.data.edge_time)
    pairs = plain(pp.EventGraph.build_edge_index(graph, delta=delta).T)
    return [(times[first], first, second) for first, second in pairs]


def event_graph_content(spec: TemporalSpec, delta: float, seed: int | None = None) -> dict[str, Any]:
    """Return the content of the event graph of a temporal graph."""
    return _describe(pp.EventGraph.from_temporal_graph(_temporal_graph(spec, seed), delta=delta))


def _event_of_label(label: str) -> tuple[str, str, int]:
    """Turn the node ID "a->b@1" of an event graph into the event ("a", "b", 1)."""
    source, target, time = re.fullmatch(r"(.+)->(.+)@(.+)", label).groups()
    return source, target, int(time)


def event_graph_labels(spec: TemporalSpec, delta: float) -> list[tuple[tuple, tuple]]:
    """Return the edges of the event graph as pairs of the events that its node IDs name.

    Needs a zoo entry with strings as node IDs and integers as time stamps.
    """
    event_graph = pp.EventGraph.from_temporal_graph(_temporal_graph(spec), delta=delta)
    return [(_event_of_label(first), _event_of_label(second)) for first, second in event_graph.edges]


def reduced_event_graph_content(spec: TemporalSpec, delta: float, decrement: float) -> dict[str, Any]:
    """Return the content of an event graph whose `delta` is reduced afterwards."""
    return _describe(pp.EventGraph.from_temporal_graph(_temporal_graph(spec), delta=delta).reduce_delta(decrement))


def temporal_graph_of_event_graph(spec: TemporalSpec, reduced: bool) -> dict[str, Any]:
    """Return the temporal graph that an event graph gives back, stored (or rebuilt, if `reduced`)."""
    event_graph = pp.EventGraph.from_temporal_graph(_temporal_graph(spec), delta=2)
    graph = (event_graph.reduce_delta(1) if reduced else event_graph).to_temporal_graph()
    return {"n": graph.n, "nodes": graph.nodes, "events": _by_time(graph.temporal_edges)}


def event_order_in_event_graph(spec: TemporalSpec, seed: int) -> tuple[list, list]:
    """Return the events behind the nodes of an event graph and those of its temporal graph, in index order."""
    event_graph = pp.EventGraph.from_temporal_graph(_temporal_graph(spec, seed), delta=1)
    return _events_of(event_graph), event_graph.to_temporal_graph().temporal_edges


########################################################################################
# Walks and models
########################################################################################


def _walks_with_weight(paths: pp.PathData) -> list[tuple[tuple, float]]:
    """Return the node sequence and weight of each walk, sorted."""
    weights = plain(paths.data.dag_weight) if paths.num_paths else []
    return sorted((paths.get_walk(position), weights[position]) for position in range(paths.num_paths))


def time_respecting_walks(spec: TemporalSpec, delta: float, length: int, seed: int | None = None) -> list[tuple]:
    """Return the walks with exactly `length` events and their weights, sorted."""
    return _walks_with_weight(extract_time_respecting_walks(_temporal_graph(spec, seed), delta=delta, length=length))


def causal_paths(
    spec: TemporalSpec, delta: float, max_length: int | None = None, seed: int | None = None
) -> list[tuple]:
    """Return the maximal time-respecting paths and their weights, sorted."""
    return _walks_with_weight(extract_causal_paths(_temporal_graph(spec, seed), delta=delta, max_length=max_length))


def walks_after_writing_time(spec: TemporalSpec, times: list, delta: float, length: int) -> tuple[list, list]:
    """Return the events after `graph["edge_time"] = times`, and the walks extracted from that graph."""
    graph = _temporal_graph(spec)
    graph["edge_time"] = torch.tensor(times)
    return graph.temporal_edges, _walks_with_weight(extract_time_respecting_walks(graph, delta=delta, length=length))


def event_walk_counts(
    spec: TemporalSpec, delta: float, max_length: int, reverse: bool, seed: int | None = None
) -> list[tuple]:
    """Return for each event the number of walks with 0, 1, ... `max_length` further events, sorted."""
    graph = _temporal_graph(spec, seed)
    events = graph.temporal_edges
    counts = walk_counts(
        pp.EventGraph.build_edge_index(graph, delta=delta),
        num_events=len(events),
        max_length=max_length,
        reverse=reverse,
    )
    return sorted(zip(events, plain(counts.T)))


def temporal_second_order_edges(spec: TemporalSpec, delta: float, seed: int | None = None) -> dict[tuple, float]:
    """Return the weights of the second-order edges of the multi-order model of a temporal graph."""
    model = pp.MultiOrderModel.from_temporal_graph(_temporal_graph(spec, seed), delta=delta, max_order=2)
    layer = model.layers[2]
    return dict(zip(layer.edges, plain(layer["edge_weight"])))


########################################################################################
# Shortest paths and centralities
########################################################################################


def _shortest_path_arguments(spec: TemporalSpec, delta: float, seed: int | None, from_event_graph: bool) -> tuple:
    """Return the arguments of `temporal_shortest_paths` for a temporal graph or its event graph."""
    graph = _temporal_graph(spec, seed)
    return (None, delta, pp.EventGraph.from_temporal_graph(graph, delta=delta)) if from_event_graph else (graph, delta)


def temporal_distances(
    spec: TemporalSpec, delta: float, seed: int | None = None, from_event_graph: bool = False
) -> dict[Any, dict[Any, float]]:
    """Return the distance from each node to each node."""
    distances, _ = temporal_shortest_paths(*_shortest_path_arguments(spec, delta, seed, from_event_graph))
    return per_node(spec, [per_node(spec, row) for row in distances])


def temporal_predecessors(
    spec: TemporalSpec, delta: float, seed: int | None = None, from_event_graph: bool = False
) -> dict[Any, dict[Any, Any]]:
    """Return the node before each target on a shortest path from each source, or None without a path."""
    _, predecessors = temporal_shortest_paths(*_shortest_path_arguments(spec, delta, seed, from_event_graph))
    rows = [[None if index == -1 else spec.nodes[index] for index in row] for row in plain(predecessors)]
    return per_node(spec, [per_node(spec, row) for row in rows])


def temporal_distances_with_wrong_arguments(spec: TemporalSpec, both: bool) -> None:
    """Call `temporal_shortest_paths` with both a temporal graph and an event graph, or with neither."""
    graph = _temporal_graph(spec)
    if both:
        temporal_shortest_paths(graph, 1, pp.EventGraph.from_temporal_graph(graph, delta=1))
    else:
        temporal_shortest_paths(None, 1)


def temporal_closeness(spec: TemporalSpec, delta: float, seed: int | None = None) -> dict[Any, float]:
    """Return the sum of the inverse distances to each node.

    pathpyG multiplies this sum by n - 1. That normalisation is not decided; if it changes, the factor
    changes here.
    """
    values = per_node(spec, temporal_closeness_centrality(_temporal_graph(spec, seed), delta=delta))
    factor = max(len(spec.nodes) - 1, 1)
    return {node: value / factor for node, value in values.items()}


def temporal_betweenness(spec: TemporalSpec, delta: float, seed: int | None = None) -> dict[Any, float]:
    """Return the temporal betweenness of each node, looked up in the result node by node."""
    result = temporal_betweenness_centrality(_temporal_graph(spec, seed), delta=delta)
    return {node: float(result[node]) for node in spec.nodes}


def nodes_with_temporal_betweenness(spec: TemporalSpec, delta: float) -> list:
    """Return the nodes that the result of the temporal betweenness lists, sorted."""
    return sorted(plain(node) for node in temporal_betweenness_centrality(_temporal_graph(spec), delta=delta))


########################################################################################
# Generators with planted clusters
########################################################################################


def planted_cluster_walks(num_walks: int, seed: int) -> tuple[list[tuple], dict[int, int]]:
    """Return the two-event walks of `temporal_clusters` as pairs of events, and the cluster of each node.

    The two events of a walk are consecutive events of the graph.
    """
    graph = temporal_clusters(num_walks=num_walks, order=2, cluster_strength=1.0, seed=seed)
    events = graph.temporal_edges
    return list(zip(events[::2], events[1::2])), dict(zip(plain(graph.nodes), plain(graph["node_cluster"])))


def block_walks(
    num_walks: int, order: int, walk_length: int | None, probability: float, separation: int, seed: int
) -> tuple[list[list[tuple]], dict[int, int]]:
    """Return the events of each walk of `higher_order_block_walks`, and the cluster of each of its 12 nodes."""
    graph = higher_order_block_walks(
        num_nodes=12,
        num_clusters=3,
        num_walks=num_walks,
        order=order,
        walk_length=walk_length,
        intra_cluster_probability=probability,
        walk_separation=separation,
        seed=seed,
    )
    events, length = graph.temporal_edges, walk_length or order
    walks = [events[first : first + length] for first in range(0, len(events), length)]
    return walks, dict(zip(plain(graph.nodes), plain(graph["node_cluster"])))
