from __future__ import annotations

import linecache
import warnings

import numpy as _np
import pytest
import torch
from torch_geometric.data import Data

from pathpyG.algorithms import centrality
from pathpyG.algorithms.centrality import (
    path_node_traversals,
    path_visitation_probabilities,
    temporal_betweenness_centrality,
    temporal_closeness_centrality,
)
from pathpyG.core.graph import Graph
from pathpyG.core.temporal_graph import TemporalGraph


def test_closeness_centrality(simple_graph):
    r = centrality.closeness_centrality(simple_graph)
    assert r == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_betweenness_centrality(simple_graph):
    r = centrality.betweenness_centrality(simple_graph)
    assert r == {"a": 0.0, "b": 0.0, "c": 0.0}


@pytest.mark.parametrize("name", ["group_in_degree_centrality", "group_out_degree_centrality"])
def test_group_degree_centrality_of_undirected_graph(name):
    # networkx refuses undirected graphs here, so it gets both directions of every edge
    graph = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "d")]).to_undirected()
    assert getattr(centrality, name)(graph, [0, 1]) == 0.5


def test_edge_attributes_reach_networkx_only_if_named():
    graph = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "d")])
    graph.data["weight"] = torch.tensor([1.0, 2.0, 4.0])
    weighted = {"a": 0.0, "b": 1 / 3, "c": 4 / 15, "d": 3 / 17}
    assert centrality.closeness_centrality(graph, distance="weight") == pytest.approx(weighted)
    assert centrality.closeness_centrality(graph, None, "weight") == pytest.approx(weighted)
    # `laplacian_centrality` reads the edge attribute "weight" by default
    undirected = graph.to_undirected()
    unweighted = centrality.laplacian_centrality(undirected)
    undirected.data["weight"] = torch.tensor([1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
    assert centrality.laplacian_centrality(undirected) == unweighted
    assert centrality.laplacian_centrality(undirected, weight="weight") != unweighted


@pytest.mark.parametrize("name", ["cost", "edge_cost", "edge_index_cost", "cost_index"])
@pytest.mark.parametrize("values", [torch.tensor([1.0, 2.0, 4.0]), [1.0, 2.0, 4.0]], ids=["tensor", "list"])
def test_edge_attribute_with_any_name_reaches_networkx(name, values):
    graph = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "d")])
    graph.data[name] = values
    expected = {"a": 0.0, "b": 1 / 3, "c": 4 / 15, "d": 3 / 17}
    assert centrality.closeness_centrality(graph, distance=name) == pytest.approx(expected)


@pytest.mark.parametrize(
    "values",
    [_np.array([[1.0], [2.0], [4.0]]), torch.ones(3, 2), [[1.0], [2.0], [4.0]], torch.tensor([1.0]), 1.0],
    ids=["column", "columns", "nested_list", "short", "number"],
)
def test_named_edge_attribute_without_one_number_per_edge_is_refused(values):
    graph = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "d")])
    graph.data["edge_cost"] = values
    with pytest.raises(ValueError, match="'edge_cost' must have a single number for each stored edge"):
        centrality.closeness_centrality(graph, distance="edge_cost")


def test_attribute_that_was_not_sorted_with_the_edges_is_refused():
    # with four nodes and four edges, only the prefix tells `Graph` to sort the values with the edges
    values = torch.tensor([20.0, 1.0, 12.0, 2.0])
    data = Data(edge_index=torch.tensor([[2, 0, 1, 0], [0, 1, 2, 2]]), num_nodes=4, weight=values, edge_weight=values)
    graph = Graph(data)
    assert centrality.closeness_centrality(graph, distance="edge_weight")[1] == pytest.approx(2 / 33)
    with pytest.raises(ValueError, match="'weight' may not be in the order of the edges"):
        centrality.closeness_centrality(graph, distance="weight")


def test_time_that_may_belong_to_the_nodes_is_refused():
    # a static graph can have a time for each node, and here it has as many nodes as edges
    data = Data(edge_index=torch.tensor([[2, 0, 1], [0, 1, 2]]), num_nodes=3, time=torch.tensor([20.0, 1.0, 12.0]))
    with pytest.raises(ValueError, match="'time' may not be in the order of the edges"):
        centrality.closeness_centrality(Graph(data), distance="time")


def test_e_id_is_the_name_of_an_edge_attribute():
    # also with as many nodes as edges, because the constructor sorts it with the edges
    graph = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a")])
    graph["e_id"] = graph["edge_weight"] = torch.tensor([1.0, 2.0, 3.0])
    result = centrality.closeness_centrality(graph, distance="e_id")
    assert result == centrality.closeness_centrality(graph, distance="edge_weight")
    assert result == pytest.approx({"a": 0.25, "b": 0.4, "c": 0.4})


def test_plain_edge_index_reaches_networkx():
    graph = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "d")])
    expected = centrality.degree_centrality(graph)
    graph.data.edge_index = graph.data.edge_index.as_tensor().clone()
    assert centrality.degree_centrality(graph) == expected


MERGED = "Parallel edges are merged for {}(), while Graph.degrees() counts each of them."


@pytest.mark.parametrize("name", ["degree_centrality", "in_degree_centrality", "closeness_centrality"])
@pytest.mark.parametrize("undirected", [False, True])
def test_warning_about_parallel_edges(name, undirected):
    edges = [("a", "b"), ("a", "b"), ("a", "b"), ("b", "c"), ("b", "c")]
    if undirected:
        edges += [(w, v) for v, w in edges]
    graph = Graph.from_edge_list(edges, is_undirected=undirected)
    with pytest.warns(UserWarning, match="Parallel edges are merged") as record:
        getattr(centrality, name)(graph)
    # one warning for the call, which points at the line of the call
    [warning] = record
    assert str(warning.message) == MERGED.format(name)
    assert warning.filename == __file__
    assert "getattr(centrality, name)(graph)" in linecache.getline(__file__, warning.lineno)


def test_no_warning_without_parallel_edges():
    # both directions of an edge and a self-loop are not parallel edges
    graph = Graph.from_edge_list([("a", "a"), ("a", "b"), ("b", "a"), ("b", "c")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        centrality.degree_centrality(graph)
        centrality.degree_centrality(graph.to_undirected())


def test_merged_edge_keeps_last_attribute():
    graph = Graph.from_edge_list([("a", "b"), ("a", "b")])
    graph["edge_weight"] = torch.tensor([5.0, 2.0])
    with pytest.warns(UserWarning, match="Parallel edges are merged") as record:
        assert centrality.closeness_centrality(graph, distance="edge_weight") == {"a": 0.0, "b": 0.5}
    last = " The merged edge keeps the attributes of the last stored one."
    assert [str(warning.message) for warning in record] == [MERGED.format("closeness_centrality") + last]


def test_node_traversals(simple_walks):
    print(simple_walks)
    traversals_dict = path_node_traversals(simple_walks)
    assert set(traversals_dict.keys()) == {"A", "B", "C", "D", "E", "F"}
    assert traversals_dict["A"] == 1
    assert traversals_dict["B"] == 2
    assert traversals_dict["C"] == 1
    assert traversals_dict["D"] == 3
    assert traversals_dict["E"] == 1
    assert traversals_dict["F"] == 1


def test_visitation_probabilities(simple_walks):
    visitations_dict = path_visitation_probabilities(simple_walks)
    assert set(visitations_dict.keys()) == {"A", "B", "C", "D", "E", "F"}
    assert visitations_dict["A"] == 1 / 9
    assert visitations_dict["B"] == 2 / 9
    assert visitations_dict["C"] == 1 / 9
    assert visitations_dict["D"] == 3 / 9
    assert visitations_dict["E"] == 1 / 9
    assert visitations_dict["F"] == 1 / 9


def test_temporal_betweenness(long_temporal_graph):
    bw = temporal_betweenness_centrality(long_temporal_graph, delta=5)
    assert bw["a"] == 2.0
    assert bw["b"] == 2.0
    assert bw["c"] == 4.5
    assert bw["d"] == 0
    assert bw["e"] == 0
    assert bw["f"] == 2.0
    assert bw["g"] == 0.5
    assert bw["h"] == 0
    assert bw["i"] == 0


def test_temporal_closeness(long_temporal_graph):
    c = temporal_closeness_centrality(long_temporal_graph, delta=5)
    assert c == {
        "a": 12.0,
        "b": 16.0,
        "c": 16.0,
        "d": 14.666666666666666,
        "e": 14.666666666666666,
        "f": 24.0,
        "g": 14.666666666666666,
        "h": 28.0,
        "i": 24.0,
    }


@pytest.mark.parametrize("undirected", [False, True])
def test_temporal_centralities_of_a_static_graph_with_timestamps(undirected):
    t = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3), ("c", "d", 3), ("e", "f", 2)])
    if undirected:
        t = t.to_undirected()
    # a static graph with one timestamp per edge, which has no `num_events`
    g = Graph(t.data, t.mapping)
    betweenness = temporal_betweenness_centrality(g, delta=1)
    assert betweenness["b"] > 0
    assert betweenness == temporal_betweenness_centrality(t, delta=1)
    closeness = temporal_closeness_centrality(g, delta=1)
    assert closeness["c"] > 0
    assert closeness == temporal_closeness_centrality(t, delta=1)
