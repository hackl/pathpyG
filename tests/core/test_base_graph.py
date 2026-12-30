from __future__ import annotations

import typing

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
