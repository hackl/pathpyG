from __future__ import annotations

import copy
import typing

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

import pathpyG as pp
from pathpyG.core.base_graph import BaseGraph


def _graphs() -> dict[str, BaseGraph]:
    temporal_graph = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
    graph = pp.Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a")])
    return {
        "Graph": graph,
        "TemporalGraph": temporal_graph,
        "EventGraph": pp.EventGraph.from_temporal_graph(temporal_graph),
        "HigherOrderGraph": pp.HigherOrderGraph.from_graph(graph),
    }


def test_exported():
    assert pp.BaseGraph is BaseGraph
    assert "BaseGraph" in pp.__all__


def test_cannot_be_instantiated():
    data = Data(edge_index=torch.tensor([[0, 1], [1, 2]]), num_nodes=3)
    with pytest.raises(TypeError, match="abstract class BaseGraph"):
        BaseGraph(data)


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph", "EventGraph", "HigherOrderGraph"])
def test_all_graphs_are_base_graphs(name):
    graph = _graphs()[name]
    assert type(graph).__name__ == name
    assert isinstance(graph, BaseGraph)


def test_other_classes_are_no_base_graphs():
    assert not issubclass(pp.PathData, BaseGraph)
    assert not issubclass(pp.MultiOrderModel, BaseGraph)


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph", "EventGraph", "HigherOrderGraph"])
def test_annotations_of_to_can_be_read(name):
    hints = typing.get_type_hints(type(_graphs()[name]).to)
    assert set(hints) == {"device", "return"}


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph", "EventGraph", "HigherOrderGraph"])
def test_to_returns_the_graph_itself(name):
    graph = _graphs()[name]
    assert graph.to(torch.device("cpu")) is graph


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph", "EventGraph", "HigherOrderGraph"])
@pytest.mark.parametrize("device", ["meta", torch.device("meta")], ids=["name", "device"])
def test_to_moves_the_edges_and_the_index_of_the_neighbours(name, device):
    # "meta" is a device of PyTorch that every machine has
    graph = _graphs()[name].to(device)
    assert graph.device == torch.device("meta")
    names = [] if name == "TemporalGraph" else ["row", "row_ptr", "col", "col_ptr"]
    assert {key: getattr(graph, key).device.type for key in names} == dict.fromkeys(names, "meta")


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph", "EventGraph", "HigherOrderGraph"])
@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy])
def test_a_copy_has_its_own_data_object(name, duplicate):
    """What is assigned to one of the two graphs does not reach the other one."""
    graph = _graphs()[name]
    graph["edge_x"] = torch.arange(graph.data.num_edges)
    other = duplicate(graph)
    assert type(other) is type(graph) and set(vars(other)) == set(vars(graph))
    assert other.data is not graph.data
    # only a deep copy has its own tensors
    assert (other["edge_x"] is graph["edge_x"]) == (duplicate is copy.copy)
    edge_x = graph["edge_x"].tolist()
    other["edge_x"] = torch.full((graph.data.num_edges,), -1)
    other["node_x"] = torch.zeros(graph.n)
    assert graph["edge_x"].tolist() == edge_x and "node_x" not in graph.node_attrs()
    graph["edge_y"] = torch.zeros(graph.data.num_edges)
    del graph.data["edge_x"]
    assert "edge_y" not in other.edge_attrs() and set(other["edge_x"].tolist()) == {-1}
    assert other.nodes == graph.nodes


@pytest.mark.parametrize("name", ["Graph", "HigherOrderGraph"])
def test_edges_replaced_in_a_copy_leave_the_lookups_of_the_original_alone(name):
    graph = _graphs()[name]
    graph["edge_x"] = torch.arange(graph.data.num_edges)
    v, w = graph.edges[0]
    assert graph["edge_x", v, w] == 0
    other = copy.copy(graph)
    other.data.edge_index = other.data.edge_index.flip(0)
    other["edge_x"] = torch.full((graph.data.num_edges,), 7)
    assert graph["edge_x", v, w] == 0 and graph.edges[0] == (v, w)


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph"])
@pytest.mark.parametrize("attr, entries", [("node_x", "nodes"), ("edge_x", "edges")])
@pytest.mark.parametrize("container", [torch.tensor, np.array, list, tuple])
def test_values_of_a_whole_attribute_in_any_container(name, attr, entries, container):
    """The number of entries is checked for tensors, arrays, lists and tuples alike."""
    # four nodes and three edges, so that the two numbers cannot be confused
    graph = {
        "Graph": pp.Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "d")]),
        "TemporalGraph": pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)]),
    }[name]
    number = 4 if entries == "nodes" else 3
    values = container([10 * i for i in range(number)])
    graph[attr] = values
    assert graph[attr] is values
    assert graph[(attr, "b") if entries == "nodes" else (attr, "b", "c")] == 10
    for wrong in (container([0] * (number + 1)), container([0] * (number - 1)), container([])):
        with pytest.raises(ValueError, match=f"same length as number of {entries}"):
            graph[attr] = wrong
    assert graph[attr] is values


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph"])
def test_number_of_rows_of_an_array_with_two_dimensions(name):
    """The rows are counted and not the numbers in the array, and a single number has no rows."""
    graph = _graphs()[name]
    for attr in ("node_x", "edge_x"):
        graph[attr] = np.arange(6).reshape(3, 2)
        assert graph[attr].shape == (3, 2)
        for wrong in (np.arange(6).reshape(2, 3), np.array(3)):
            with pytest.raises(ValueError, match="same length as number of"):
                graph[attr] = wrong


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph"])
@pytest.mark.parametrize("attr", ["node_x", "edge_x"])
def test_number_is_no_array_with_the_value_of_a_single_node_or_edge(name, attr):
    """An array without a dimension has no entries, so it does not fit a graph with one node and one edge either."""
    data = Data(edge_index=torch.tensor([[0], [0]]), num_nodes=1)
    if name == "TemporalGraph":
        data.edge_time = torch.tensor([1])
    graph = getattr(pp, name)(data)
    with pytest.raises(ValueError, match="same length as number of"):
        graph[attr] = np.array(3)
    assert attr not in graph.data
    graph[attr] = np.array([3])
    assert graph[attr].tolist() == [3]
