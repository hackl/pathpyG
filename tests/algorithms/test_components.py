from __future__ import annotations

import numpy as _np
import pytest
import torch
from torch_geometric.data import Data

from pathpyG import HigherOrderGraph, IndexMap, TemporalGraph
from pathpyG.algorithms import connected_components, largest_connected_component
from pathpyG.core.graph import Graph


def test_connected_components_undirected_1():
    # undirected graph with two connectecd components
    n = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f")]
    ).to_undirected()
    n, labels = connected_components(n)
    assert n == 2
    assert (labels == _np.array([0, 0, 0, 1, 1, 1, 1])).all()


def test_lcc_undirected_1():
    # undirected graph with two connectecd components
    n = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f")]
    ).to_undirected()
    lcc = largest_connected_component(n)
    assert lcc.n == 4
    assert set(lcc.mapping.node_ids) == set(["d", "e", "f", "g"])


def test_connected_components_undirected_2():
    # undirected graph with single connected component
    n = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f"), ("c", "d")]
    ).to_undirected()
    n, labels = connected_components(n)
    assert n == 1
    assert (labels == _np.array([0, 0, 0, 0, 0, 0, 0])).all()


def test_lcc_undirected_2():
    # undirected graph with single connectecd component
    n = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f"), ("c", "d")]
    ).to_undirected()
    lcc = largest_connected_component(n)
    assert lcc.n == 7
    assert set(lcc.mapping.node_ids) == set(["a", "b", "c", "d", "e", "f", "g"])


def test_connected_components_directed_1():
    # directed graph with single weak and two strongly connected components
    g = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f"), ("c", "d")]
    )
    n, labels = connected_components(g, connection="weak")
    assert n == 1
    assert (labels == _np.array([0, 0, 0, 0, 0, 0, 0])).all()

    n, labels = connected_components(g, connection="strong")
    assert n == 2
    assert (labels == _np.array([1, 1, 1, 0, 0, 0, 0])).all()


def test_lcc_directed_1():
    # directed graph with single weak and two strongly connected components
    g = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f"), ("c", "d")]
    )
    lcc = largest_connected_component(g, connection="weak")
    assert lcc.n == 7
    assert set(lcc.mapping.node_ids) == set(["a", "b", "c", "d", "e", "f", "g"])

    lcc = largest_connected_component(g, connection="strong")
    assert lcc.n == 4
    assert set(lcc.mapping.node_ids) == set(["d", "e", "f", "g"])


def test_connected_components_directed_2():
    # directed graph with two weak and two strongly connected components
    g = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f")]
    )
    n, labels = connected_components(g, connection="weak")
    assert n == 2
    assert (labels == _np.array([0, 0, 0, 1, 1, 1, 1])).all()

    n, labels = connected_components(g, connection="strong")
    assert n == 2
    assert (labels == _np.array([0, 0, 0, 1, 1, 1, 1])).all()


def test_lcc_directed_2():
    # directed graph with two weak and two strongly connected components
    g = Graph.from_edge_list(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f")]
    )
    lcc = largest_connected_component(g, connection="weak")
    assert lcc.n == 4
    assert set(lcc.mapping.node_ids) == set(["d", "e", "f", "g"])

    lcc = largest_connected_component(g, connection="strong")
    assert lcc.n == 4
    assert set(lcc.mapping.node_ids) == set(["d", "e", "f", "g"])


def test_lcc_orders_nodes_by_id():
    # c is node 0 of the graph; the nodes of the component are in the order of their IDs
    g = Graph.from_edge_index(torch.tensor([[1, 2, 0], [2, 0, 1]]), mapping=IndexMap(["c", "a", "b", "x"]))
    g["node_name"] = torch.tensor([3, 1, 2, 9])
    lcc = largest_connected_component(g)
    assert lcc.nodes == ["a", "b", "c"]
    assert lcc["node_name"].tolist() == [1, 2, 3]
    assert lcc.edges == [("a", "b"), ("b", "c"), ("c", "a")]

    # IDs that consist of digits are in numerical order
    g = Graph.from_edge_list([("2", "10"), ("10", "3"), ("x", "y")])
    assert largest_connected_component(g).nodes == ["2", "3", "10"]


def test_lcc_without_ids_keeps_node_indices():
    g = Graph.from_edge_index(torch.tensor([[3, 1], [1, 2]]))
    lcc = largest_connected_component(g)
    assert lcc.nodes == [1, 2, 3]
    assert lcc.edges == [(1, 2), (3, 1)]


def test_lcc_keeps_attributes_that_are_no_tensors():
    data = Data(
        edge_index=torch.tensor([[3, 1, 0], [4, 2, 1]]),
        num_nodes=5,
        node_list=["n0", "n1", "n2", "n3", "n4"],
        edge_array=_np.array([3.0, 2.0, 1.0]),
        edge_list=["e34", "e12", "e01"],
        edge_label_index=torch.tensor([[0, 1], [4, 4]]),
    )
    lcc = largest_connected_component(Graph(data))
    assert lcc.data.node_list == ["n0", "n1", "n2"]
    assert lcc.data.edge_array.tolist() == [1.0, 2.0]
    assert lcc.data.edge_list == ["e01", "e12"]
    # this attribute has no entry per edge
    assert "edge_label_index" not in lcc.data


@pytest.mark.parametrize(
    "value",
    ["m", 16, None, {"a": 1}, ["a", "b"], torch.tensor(2.0), _np.array(2.0), torch.arange(8).reshape(2, 4)],
    ids=["text", "number", "none", "dict", "short_list", "scalar", "array_scalar", "matrix"],
)
def test_lcc_leaves_out_node_attributes_without_one_value_per_node(value):
    data = Data(edge_index=torch.tensor([[0, 1], [1, 2]]), num_nodes=4, node_x=torch.arange(4), node_other=value)
    lcc = largest_connected_component(Graph(data))
    assert lcc.edges == [(0, 1), (1, 2)]
    assert lcc.node_attrs() == ["node_x"]


def test_lcc_leaves_out_labelled_pairs_of_nodes():
    # node 3 is not in the component; there are as many pairs as edges
    data = Data(edge_index=torch.tensor([[0, 1], [1, 2]]), num_nodes=4, edge_label_index=torch.tensor([[0, 1], [3, 3]]))
    assert largest_connected_component(Graph(data)).edge_attrs() == []


@pytest.mark.parametrize("to_values", [torch.tensor, _np.array], ids=["tensor", "array"])
def test_lcc_of_a_component_cuts_its_columns(to_values):
    """The first component has as many edges as the attribute has rows, so the shape does not tell the edges."""
    t = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 2), ("b", "c", 3), ("d", "e", 4)])
    t.data["edge_c_index"] = to_values([[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400]])
    graph = t.to_time_aggregated_graph(edge_reduce={"edge_c_index": "sum"})
    weak = largest_connected_component(graph, connection="weak")
    assert weak.edges == [("a", "b"), ("b", "a"), ("b", "c")]
    assert weak["edge_c_index"].tolist() == [[1, 2, 3], [10, 20, 30], [100, 200, 300]]
    strong = largest_connected_component(weak, connection="strong")
    assert strong.edges == [("a", "b"), ("b", "a")]
    assert strong["edge_c_index"].tolist() == [[1, 2], [10, 20], [100, 200]]


@pytest.mark.parametrize("to_values", [torch.tensor, _np.array], ids=["tensor", "array"])
def test_lcc_of_a_component_cuts_its_rows(to_values):
    """An attribute with one row per edge keeps its columns, also if it replaces one with a column per edge."""
    graph = Graph.from_edge_list([("a", "b"), ("b", "a"), ("b", "c"), ("d", "e")])
    graph["edge_c_index"] = to_values([[1, 10, 100], [2, 20, 200], [3, 30, 300], [4, 40, 400]])
    weak = largest_connected_component(graph, connection="weak")
    assert weak["edge_c_index"].tolist() == [[1, 10, 100], [2, 20, 200], [3, 30, 300]]
    strong = largest_connected_component(weak, connection="strong")
    assert strong["edge_c_index"].tolist() == [[1, 10, 100], [2, 20, 200]]

    graph.data["edge_c_index"] = to_values([[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400]])
    weak = largest_connected_component(graph, connection="weak")
    weak["edge_c_index"] = to_values([[1, 10, 100], [2, 20, 200], [3, 30, 300]])
    strong = largest_connected_component(weak, connection="strong")
    assert strong["edge_c_index"].tolist() == [[1, 10, 100], [2, 20, 200]]


@pytest.mark.parametrize("to_values", [torch.tensor, _np.array], ids=["tensor", "array"])
def test_lcc_sorts_the_columns_with_the_edges(to_values):
    """The nodes are put into the order of their IDs, which changes the order of the edges."""
    data = Data(edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 0, 4]]), num_nodes=5, edge_x=torch.tensor([1, 2, 3, 4]))
    data["edge_c_index"] = to_values([[1, 2, 3, 4], [10, 20, 30, 40], [100, 200, 300, 400]])
    data["edge_r_index"] = to_values([[1, 10, 100], [2, 20, 200], [3, 30, 300], [4, 40, 400]])
    lcc = largest_connected_component(Graph(data, mapping=IndexMap(["c", "a", "b", "x", "y"])))
    assert lcc.edges == [("a", "b"), ("b", "c"), ("c", "a")]
    assert lcc["edge_x"].tolist() == [2, 3, 1]
    assert lcc["edge_c_index"].tolist() == [[2, 3, 1], [20, 30, 10], [200, 300, 100]]
    assert lcc["edge_r_index"].tolist() == [[2, 20, 200], [3, 30, 300], [1, 10, 100]]


def test_lcc_has_64_bit_edge_index():
    g = Graph.from_edge_index(torch.tensor([[0, 1], [1, 2]], dtype=torch.int32), num_nodes=3)
    assert largest_connected_component(g).data.edge_index.dtype == torch.int64


def test_lcc_of_higher_order_graph():
    data = Data(edge_index=torch.tensor([[0], [1]]), num_nodes=3, node_sequence=torch.tensor([[0, 1], [1, 2], [3, 4]]))
    g = HigherOrderGraph(data, mapping=IndexMap([(0, 1), (1, 2), (3, 4)]))
    lcc = largest_connected_component(g)
    assert lcc.nodes == [(0, 1), (1, 2)]
    assert lcc.edges == [((0, 1), (1, 2))]
