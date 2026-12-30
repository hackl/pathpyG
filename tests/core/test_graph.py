# pylint: disable=missing-function-docstring,missing-module-docstring
# pylint: disable=invalid-name

from __future__ import annotations

import linecache
import warnings
from collections import namedtuple
from contextlib import contextmanager

import numpy as np
import pytest
import scipy.sparse as s
import torch
from torch_geometric.data import Data
from torch_geometric.edge_index import EdgeIndex
from torch_geometric.testing import get_random_edge_index

from pathpyG import Graph, HigherOrderGraph, IndexMap, MultiOrderModel, TemporalGraph


def test_init():
    edge_index = get_random_edge_index(100, 100, 1000)
    data = Data(edge_index=edge_index, num_nodes=100)
    g = Graph(data)
    assert isinstance(g, Graph)
    assert isinstance(g.data, Data)
    assert isinstance(g.mapping, IndexMap)
    assert isinstance(g.edge_to_index, dict)
    assert "node_sequence" not in g.data
    # only a HigherOrderGraph has an order
    assert not hasattr(g, "order")


def test_init_rejects_node_sequence():
    """A Graph is always first-order; graphs whose nodes are paths are HigherOrderGraphs."""
    data = Data(edge_index=torch.tensor([[0, 1], [1, 2]]), num_nodes=3, node_sequence=torch.tensor([[0], [1], [2]]))
    with pytest.raises(ValueError):
        Graph(data)


def test_init_with_edge_index():
    edge_index = EdgeIndex(get_random_edge_index(100, 100, 1000))
    data = Data(edge_index=edge_index, num_nodes=100)
    g = Graph(data)
    assert isinstance(g, Graph)
    assert isinstance(g.data, Data)
    assert isinstance(g.mapping, IndexMap)
    assert isinstance(g.edge_to_index, dict)


def test_init_with_presorted_edge_index_keeps_edge_attrs():
    # An EdgeIndex that already carries sort_order="row" is returned by sort_by without a
    # permutation, in which case the edge attributes must be left as they are.
    edge_index = EdgeIndex([[0, 0, 1], [1, 2, 2]], sparse_size=(3, 3), sort_order="row")
    edge_weight = torch.tensor([1.0, 2.0, 3.0])
    g = Graph(Data(edge_index=edge_index, num_nodes=3, edge_weight=edge_weight))
    assert g.data.edge_weight.shape == edge_weight.shape
    assert torch.equal(g.data.edge_weight, edge_weight)


def unsorted_data(num_nodes, **attributes):
    """Return the edges 2 -> 0, 0 -> 1, 1 -> 2 and 0 -> 2, which are sorted by moving them to the places 3, 0, 2, 1."""
    return Data(edge_index=torch.tensor([[2, 0, 1, 0], [0, 1, 2, 2]]), num_nodes=num_nodes, **attributes)


@contextmanager
def no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def test_init_reorders_edge_attrs_without_prefix():
    negative_edges = torch.tensor([[2, 1, 1, 0], [2, 1, 0, 0]])
    with pytest.warns(UserWarning, match="was reordered") as record:
        g = Graph(unsorted_data(3, weight=torch.tensor([20, 1, 12, 2]), neg_edge_index=negative_edges))
    assert list(zip(g.edges, g["weight"].tolist())) == [((0, 1), 1), ((0, 2), 2), ((1, 2), 12), ((2, 0), 20)]
    # PyG concatenates an index along its second dimension
    assert g["neg_edge_index"].tolist() == [[1, 0, 1, 2], [1, 0, 0, 2]]
    messages = [str(warning.message) for warning in record]
    assert len(messages) == 2
    for name, message in zip(("neg_edge_index", "weight"), messages):
        assert f"'{name}' was reordered" in message
        assert "prefix 'edge_'" in message


def test_init_reorders_edge_attrs_that_are_no_tensors():
    values = ["20", "01", "12", "02"]
    with no_warning():
        g = Graph(unsorted_data(3, edge_list=values, edge_tuple=tuple(values), edge_array=np.array(values)))
    with pytest.warns(UserWarning, match="was reordered") as record:
        g_unprefixed = Graph(unsorted_data(3, names=values, array=np.array(values)))
    assert g["edge_list"] == g_unprefixed["names"] == ["01", "02", "12", "20"]
    assert g["edge_tuple"] == ("01", "02", "12", "20")
    assert g["edge_array"].tolist() == g_unprefixed["array"].tolist() == ["01", "02", "12", "20"]
    assert len(record) == 2


Box = namedtuple("Box", "left right top bottom")


@pytest.mark.parametrize(
    "values",
    [torch.tensor([20, 1, 12]), torch.arange(5), np.arange(3), ["20", "01"]],
    ids=["short", "long", "array", "list"],
)
def test_init_refuses_edge_attr_with_wrong_number_of_values(values):
    # the values cannot be sorted with the four edges
    with pytest.raises(ValueError, match="'edge_weight' must have one value for each of the 4 stored edges"):
        Graph(unsorted_data(3, edge_weight=values))


def test_init_ignores_stored_number_of_edges():
    # the number of edges that a data object carries can differ from that of the stored edges
    g = Graph(unsorted_data(3, edge_weight=torch.tensor([20, 1, 12, 2]), num_edges=3))
    assert g["edge_weight"].tolist() == [1, 2, 12, 20]


def test_init_leaves_labelled_pairs_of_a_graph_with_two_edges():
    # the two rows are sources and targets and do not belong to the two edges
    pairs = torch.tensor([[0, 1, 2], [2, 2, 0]])
    g = Graph(Data(edge_index=torch.tensor([[1, 0], [2, 1]]), num_nodes=3, edge_label_index=pairs))
    assert g["edge_label_index"] is pairs


def test_init_leaves_attrs_without_one_value_per_edge():
    attributes = {
        "edge_label": torch.tensor([1, 0]),
        "edge_label_index": torch.tensor([[0, 1], [2, 2]]),
        "edge_scale": torch.tensor(2.0),
        "edge_unit": "metres",
        # a tuple with field names is one record and not one value per edge, and so is a shape
        "edge_box": Box(1, 2, 3, 4),
        "box": Box(1, 2, 3, 4),
        "shape": torch.Size([1, 2, 3, 4]),
    }
    with no_warning():
        g = Graph(unsorted_data(3, **attributes))
    for name, value in attributes.items():
        assert g[name] is value


def test_init_reorders_rows_of_prefixed_attr_with_index_in_its_name():
    g = Graph(unsorted_data(3, edge_index_triple=torch.tensor([[20, 0, 0], [1, 0, 0], [12, 0, 0], [2, 0, 0]])))
    assert g["edge_index_triple"][:, 0].tolist() == [1, 2, 12, 20]


@pytest.mark.parametrize("name", ["edge_label_index", "edge_index_values", "edge_values"])
@pytest.mark.parametrize("num_values", [2, 4])
def test_init_sorts_the_rows_of_an_attribute_whatever_its_name(name, num_values):
    # with four values for each of the four edges, both dimensions have the size of the edges
    # the name edge_values, and edge_index_values with two values, protect what was right before
    values = torch.tensor([20, 1, 12, 2])[:, None] + 100 * torch.arange(num_values)
    g = Graph(unsorted_data(3, **{name: values}))
    assert g[name].tolist() == [[value + 100 * i for i in range(num_values)] for value in (1, 2, 12, 20)]


def test_to_undirected_keeps_pairs_of_nodes_at_their_edges():
    # sorting so many edges by their source also changes the order of edges with the same source
    edges = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    data = Data(edge_index=torch.tensor(edges).t().contiguous(), num_nodes=10, edge_label_index=torch.tensor(edges))
    g = Graph(data).to_undirected()
    assert g["edge_label_index"].tolist() == [sorted(edge) for edge in g.edges]


def test_init_with_as_many_nodes_as_edges():
    # the length does not tell node and edge attributes apart, so the name decides
    values = torch.tensor([20, 1, 12, 2])
    by_edge = {"edge_weight": values, "e_id": values}
    by_node = {name: values for name in ("x", "y", "pos", "train_mask", "batch", "node_value")}
    by_node["node_list"] = list("abcd")
    with no_warning():
        g = Graph(unsorted_data(4, **by_edge, **by_node))
    with pytest.warns(UserWarning) as record:
        g_ambiguous = Graph(unsorted_data(4, weight=values, names=list("abcd"), my_edge_value=values, time=values))
    for name in by_edge:
        assert g[name].tolist() == [1, 2, 12, 20]
    for name, value in by_node.items():
        assert g[name] is value

    assert g_ambiguous["weight"].tolist() == [20, 1, 12, 2]
    assert g_ambiguous["names"] == list("abcd")
    # a static graph can have a time for each node
    assert g_ambiguous["time"] is values
    assert g_ambiguous["my_edge_value"].tolist() == [1, 2, 12, 20]
    messages = [str(warning.message) for warning in record]
    assert len(messages) == 4
    assert "'my_edge_value' was reordered" in messages[0]
    for name, message in zip(("names", "time", "weight"), messages[1:]):
        assert f"'{name}' was taken for a node attribute" in message
        assert "prefix 'edge_'" in message


def test_init_reorders_graph_vector_that_has_the_length_of_the_edges():
    # the size cannot tell that these four values describe the graph and not its four edges
    with pytest.warns(UserWarning, match="'graph_vector' was reordered"):
        g = Graph(unsorted_data(3, graph_vector=torch.tensor([1, 0, 1, 2])))
    assert g["graph_vector"].tolist() == [0, 2, 1, 1]


def test_degrees_ignore_the_mode_of_an_undirected_graph():
    g = Graph.from_edge_list([("a", "b"), ("b", "c")]).to_undirected()
    assert g.degrees("total") == g.degrees("in") == {"a": 1, "b": 2, "c": 1}


def test_init_with_sorted_edges_leaves_attrs_without_prefix():
    values = torch.tensor([1, 2, 12, 20])
    for num_nodes in (3, 4):
        data = Data(edge_index=torch.tensor([[0, 0, 1, 2], [1, 2, 2, 0]]), num_nodes=num_nodes, weight=values)
        with no_warning():
            g = Graph(data)
        assert g["weight"] is values


def test_sum_of_temporal_graphs_keeps_times_with_edges():
    # the sum has three nodes and three edges
    t1 = TemporalGraph.from_edge_list([("c", "a", 1), ("a", "b", 2)])
    t2 = TemporalGraph.from_edge_list([("b", "c", 3)])
    with no_warning():
        g = t1 + t2
    assert list(zip(g.edges, g["time"].tolist())) == [(("a", "b"), 2), (("b", "c"), 3), (("c", "a"), 1)]


def unsorted_temporal_graph(events, **attributes):
    source, target, time = zip(*events)
    data = Data(edge_index=torch.tensor([source, target]), time=torch.tensor(time), num_nodes=3, **attributes)
    return TemporalGraph(data, mapping=IndexMap(["a", "b", "c"]))


@pytest.mark.parametrize("last", [[], [(0, 1, 5)]], ids=["as many nodes as edges", "more edges than nodes"])
def test_sum_of_temporal_graphs_reorders_all_attrs_once(last):
    t1 = unsorted_temporal_graph([(2, 0, 1), (0, 1, 2)], edge_list=["1", "2"], edge_x=torch.tensor([10, 20]))
    second = [(1, 2, 3), *last]
    times = [time for _, _, time in second]
    t2 = unsorted_temporal_graph(second, edge_list=[str(t) for t in times], edge_x=10 * torch.tensor(times))
    with no_warning():
        g = t1 + t2
    times = dict(zip([1, 2, 3, 5], [("c", "a"), ("a", "b"), ("b", "c"), ("a", "b")]))
    assert g.edges == [times[t] for t in g["time"].tolist()]
    assert g["edge_x"].tolist() == [10 * t for t in g["time"].tolist()]
    assert g["edge_list"] == [str(t) for t in g["time"].tolist()]
    assert set(g.data.keys()) == {"edge_index", "num_nodes", "time", "edge_list", "edge_x"}


def test_sum_of_temporal_graphs_reorders_attrs_without_prefix():
    t1 = unsorted_temporal_graph([(2, 0, 1), (0, 1, 2)], weight=torch.tensor([10, 20]))
    t2 = unsorted_temporal_graph([(1, 2, 3), (0, 1, 5)], weight=torch.tensor([30, 50]))
    with pytest.warns(UserWarning, match="'weight' was reordered") as record:
        g = t1 + t2
    assert len(record) == 1
    assert g["weight"].tolist() == [10 * t for t in g["time"].tolist()]
    assert g.edges == [("a", "b"), ("a", "b"), ("b", "c"), ("c", "a")]


def test_sum_keeps_times_in_a_column_with_edges():
    # the sum has three nodes and three edges
    g1 = Graph(Data(edge_index=torch.tensor([[1, 2], [2, 0]]), num_nodes=3, time=torch.tensor([[1], [2]])))
    g2 = Graph(Data(edge_index=torch.tensor([[0], [1]]), num_nodes=3, time=torch.tensor([[3]])))
    with no_warning():
        g = g1 + g2
    assert g.edges == [(0, 1), (1, 2), (2, 0)]
    assert g["time"].tolist() == [[3], [1], [2]]


def test_sum_of_static_graphs_with_a_list_as_time():
    g1 = Graph.from_edge_list([("a", "b")])
    g2 = Graph.from_edge_list([("b", "a")])
    g1.data["time"], g2.data["time"] = [1, 2], [3, 4]
    assert (g1 + g2)["time"] == [1, 2, 3, 4]


@pytest.mark.parametrize("num_nodes, message", [(3, "was reordered"), (4, "was taken for a node attribute")])
@pytest.mark.parametrize("graph_class", [Graph, HigherOrderGraph])
def test_warning_about_attr_without_prefix_points_at_the_call(graph_class, num_nodes, message):
    # the constructor of a subclass calls that of `Graph`, and the warning leaves both
    with pytest.warns(UserWarning, match=message) as record:
        graph_class(unsorted_data(num_nodes, weight=torch.tensor([20, 1, 12, 2])))
    [warning] = record
    assert warning.filename == __file__
    assert "graph_class(unsorted_data(" in linecache.getline(__file__, warning.lineno)
    with no_warning():
        graph_class(unsorted_data(num_nodes, edge_weight=torch.tensor([20, 1, 12, 2])))


def test_init_leaves_the_data_object_with_its_attrs_unchanged():
    values = ["20", "01", "12", "02"]
    attributes = {
        "edge_tensor": torch.tensor([20, 1, 12, 2]),
        "edge_array": np.array(values),
        "edge_list": values,
        "edge_tuple": tuple(values),
        "weight": torch.tensor([20, 1, 12, 2]),
    }
    data = unsorted_data(3, **attributes)
    edge_index = data.edge_index
    g = Graph(data)
    assert g.edges == [(0, 1), (0, 2), (1, 2), (2, 0)]
    for name, value in attributes.items():
        assert [int(x) for x in g[name]] == [1, 2, 12, 20]
        assert data[name] is value
        assert [int(x) for x in value] == [20, 1, 12, 2]
    assert data.edge_index is edge_index
    assert edge_index.tolist() == [[2, 0, 1, 0], [0, 1, 2, 2]]


def test_init_with_mapping():
    edge_index = get_random_edge_index(100, 100, 1000)
    data = Data(edge_index=edge_index, num_nodes=100)
    idxs = [str(i) for i in range(100)]
    mapping = IndexMap(idxs)
    g = Graph(data, mapping)
    assert isinstance(g, Graph)
    assert isinstance(g.data, Data)
    assert isinstance(g.mapping, IndexMap)
    assert isinstance(g.edge_to_index, dict)


def test_from_edge_index():
    edge_index = get_random_edge_index(100, 100, 1000)
    g = Graph.from_edge_index(edge_index)
    assert isinstance(g, Graph)
    assert isinstance(g.data, Data)
    assert isinstance(g.mapping, IndexMap)
    assert isinstance(g.edge_to_index, dict)


def test_from_edge_list():
    edge_list = [
        ("a", "b"),
        ("c", "a"),
        ("b", "c"),
    ]
    g = Graph.from_edge_list(edge_list)
    assert isinstance(g, Graph)
    assert isinstance(g.data, Data)
    assert isinstance(g.mapping, IndexMap)
    assert g.mapping.to_idx("a") == 0
    assert g.mapping.to_idx("b") == 1
    assert g.mapping.to_idx("c") == 2
    assert isinstance(g.edge_to_index, dict)
    assert torch.equal(g.data.edge_index, EdgeIndex([[0, 1, 2], [1, 2, 0]]))

    edge_list = [
        ("a", "c"),
        ("b", "c"),
    ]
    g = Graph.from_edge_list(edge_list)
    # Since node labels are strings, they are sorted lexicographically.
    assert g.mapping.to_idx("a") == 0
    assert g.mapping.to_idx("b") == 1
    assert g.mapping.to_idx("c") == 2

    edge_list = [
        (1, 12),
        (2, 1),
    ]
    g = Graph.from_edge_list(edge_list)
    # Since node labels are ints, they are sorted numerically.
    assert g.mapping.to_idx(1) == 0
    assert g.mapping.to_idx(2) == 1
    assert g.mapping.to_idx(12) == 2

    edge_list = [("1", "12"), ("2", "1"), ("21", "3")]
    g = Graph.from_edge_list(edge_list)
    # Node labels are strings, but since ALL of them are numeric, they are sorted
    # numerically, not lexicographically.
    assert g.mapping.to_idx("1") == 0
    assert g.mapping.to_idx("2") == 1
    assert g.mapping.to_idx("3") == 2
    assert g.mapping.to_idx("12") == 3
    assert g.mapping.to_idx("21") == 4


def test_from_edge_list_undirected():
    edge_list = [
        ("a", "b"),
        ("b", "a"),
        ("b", "c"),
        ("c", "b"),
        ("c", "a"),
        ("a", "c"),
    ]
    g = Graph.from_edge_list(edge_list, is_undirected=True)
    assert isinstance(g, Graph)
    assert isinstance(g.data, Data)
    assert isinstance(g.mapping, IndexMap)
    assert isinstance(g.edge_to_index, dict)


@pytest.mark.parametrize(
    "values", [np.array(["red"]), np.array([1.5]), np.array([[1, 2]]), [7]], ids=["text", "number", "row", "list"]
)
def test_to_undirected_keeps_the_only_value_of_an_attribute_in_a_sequence(values):
    # numpy takes a tensor with one element for an integer, which selects the value itself
    g = Graph(Data(edge_index=torch.tensor([[0], [0]]), num_nodes=1, edge_x=values)).to_undirected()
    assert type(g.data.edge_x) is type(values)
    assert np.array_equal(g.data.edge_x, values)


def test_to_undirected(simple_graph):
    g_u = simple_graph.to_undirected()
    assert g_u.data.edge_index.is_undirected


def test_weighted_graph(simple_graph_multi_edges):
    assert simple_graph_multi_edges.m == 4
    weighted_graph = simple_graph_multi_edges.to_weighted_graph()
    assert weighted_graph.data.num_edges == 3
    assert weighted_graph.data.num_nodes == 3
    assert weighted_graph["edge_weight", "a", "b"] == 2


def test_node_attrs(simple_graph):
    node_attrs = simple_graph.node_attrs()
    assert isinstance(node_attrs, list)
    assert len(node_attrs) == 0

    simple_graph.data["node_class"] = torch.tensor([[1], [2], [3]])
    node_attrs = simple_graph.node_attrs()
    assert len(node_attrs) == 1


def test_edge_attrs(simple_graph):
    edge_attrs = simple_graph.edge_attrs()
    assert isinstance(edge_attrs, list)
    assert len(edge_attrs) == 0

    simple_graph.data["edge_weight"] = torch.tensor([[1], [1], [2]])
    edge_attrs = simple_graph.edge_attrs()
    assert len(edge_attrs) == 1


def test_nodes(simple_graph):
    i = 0
    for node in simple_graph.nodes:
        assert node in ["a", "b", "c"]
        i += 1
    assert i == 3


def test_edges(simple_graph):
    i = 0
    for edge in simple_graph.edges:
        assert tuple(edge) in [("a", "b"), ("b", "c"), ("a", "c")]
        i += 1
    assert i == 3


def test_successors(simple_graph):
    s = simple_graph.successors("a")
    assert s == ["b", "c"]

    s = simple_graph.successors("c")
    assert len(s) == 0


def test_predecessors(simple_graph):
    s = simple_graph.predecessors("b")
    assert s == ["a"]

    s = simple_graph.predecessors("a")
    assert len(s) == 0


def test_is_edge(simple_graph):
    assert simple_graph.is_edge("a", "b")
    assert not simple_graph.is_edge("b", "a")
    assert simple_graph.is_edge("a", "c")
    assert not simple_graph.is_edge("c", "a")
    assert simple_graph.is_edge("b", "c")
    assert not simple_graph.is_edge("c", "b")


def test_sparse_adj_matrix(simple_graph):
    adj = simple_graph.sparse_adj_matrix()
    assert adj.shape == (3, 3)
    assert adj.nnz == 3

    edge_weight = torch.tensor([[1], [1], [2]])
    simple_graph.data["edge_weight"] = edge_weight
    weighted_adj = simple_graph.sparse_adj_matrix("edge_weight")
    assert weighted_adj.shape == (3, 3)
    assert weighted_adj.nnz == 3
    assert isinstance(weighted_adj, s.coo_matrix)
    assert weighted_adj.data[0] == 1
    assert weighted_adj.data[1] == 1
    assert weighted_adj.data[2] == 2

    g = Graph.from_edge_index(torch.tensor([[0], [1]]), num_nodes=5)
    adj = g.sparse_adj_matrix()
    assert adj.shape == (5, 5)
    assert adj.nnz == 1

    g.data.edge_attr = torch.tensor([[1]])
    adj = g.sparse_adj_matrix("edge_attr")
    assert adj.shape == (5, 5)
    assert adj.nnz == 1


def test_degrees(simple_graph):
    in_degrees = simple_graph.degrees("in")
    assert in_degrees["a"] == 0
    assert in_degrees["b"] == 1
    assert in_degrees["c"] == 2

    out_degrees = simple_graph.degrees("out")
    assert out_degrees["a"] == 2
    assert out_degrees["b"] == 1
    assert out_degrees["c"] == 0


def test_in_degrees(simple_graph):
    in_degrees = simple_graph.in_degrees
    assert in_degrees["a"] == 0
    assert in_degrees["b"] == 1
    assert in_degrees["c"] == 2


def test_out_degrees(simple_graph):
    out_degrees = simple_graph.out_degrees
    assert out_degrees["a"] == 2
    assert out_degrees["b"] == 1
    assert out_degrees["c"] == 0


def test_weighted_outdegrees(simple_graph):
    # Test on graph without defined weights
    out_degrees = simple_graph.degrees(mode="out", return_tensor=True)
    assert out_degrees.equal(torch.tensor([2, 1, 0]))

    # Test on graph with defined weights
    simple_graph.data["edge_weight"] = torch.tensor([1, 3, 2])
    out_degrees = simple_graph.degrees(mode="out", edge_attr="edge_weight", return_tensor=True)
    assert out_degrees.equal(torch.tensor([4, 2, 0]))


def test_transition_probabilities(simple_graph):
    # Test on graph without defined weights
    transition_probs = simple_graph.transition_probabilities()
    assert transition_probs.equal(torch.tensor([0.5, 0.5, 1]))

    # Test on graph with defined weights
    simple_graph.data["edge_weight"] = torch.tensor([1, 3, 2])
    transition_probs = simple_graph.transition_probabilities(edge_attr="edge_weight")
    assert transition_probs.equal(torch.tensor([0.25, 0.75, 1]))


def test_laplacian(simple_graph):
    laplacian = simple_graph.laplacian()
    assert laplacian.shape == (3, 3)
    assert laplacian.nnz == 6
    assert isinstance(laplacian, s.coo_matrix)
    assert laplacian.data[0] == -1
    assert laplacian.data[1] == -1
    assert laplacian.data[2] == -1
    assert laplacian.data[3] == 2
    assert laplacian.data[4] == 1
    assert laplacian.data[5] == 0


def test_add_operator_wo_indices():
    g1 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), num_nodes=4)
    g2 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), num_nodes=4)
    g = g1 + g2
    assert g.n == g1.n  # No relabeling - number of nodes stays the same
    assert g.m == g1.m + g2.m  # No deduplication - number of edges goes up
    assert torch.equal(g.data.edge_index, torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 2, 3, 2, 3]]))

    g3 = Graph.from_edge_index(torch.IntTensor([[0, 2, 3], [2, 3, 4]]), num_nodes=5)
    g = g1 + g2 + g3
    assert g.n == 5
    assert g.m == g1.m + g2.m + g3.m
    assert torch.equal(g.data.edge_index, torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2, 3], [1, 1, 2, 2, 3, 2, 3, 3, 4]]))


def test_add_operator_complete_overlap():
    # complete overlap
    g1 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "c", "d"]))
    g2 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "c", "d"]))
    g = g1 + g2
    assert g.n == g1.n  # No relabeling - number of nodes stays the same
    assert g.m == g1.m + g2.m  # No deduplication - number of edges goes up
    assert torch.equal(g.data.edge_index, torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 2, 3, 2, 3]]))


def test_add_operator_no_overlap():
    # no overlap
    g1 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "c", "d"]))
    g2 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["e", "f", "g", "h"]))
    g = g1 + g2
    assert g.n == g1.n + g2.n
    assert g.m == g1.m + g2.m
    assert torch.equal(g.data.edge_index, torch.tensor([[0, 1, 1, 4, 5, 5], [1, 2, 3, 5, 6, 7]]))


def test_add_operator_partial_overlap():
    # partial overlap
    g1 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "c", "d"]))
    g2 = Graph.from_edge_index(torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "g", "h"]))
    g = g1 + g2
    assert g.n == 6
    assert g.m == g1.m + g2.m
    assert torch.equal(g.data.edge_index, torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 2, 3, 4, 5]]))


@pytest.mark.parametrize("graph_class, time", [(Graph, ()), (TemporalGraph, (1,))])
def test_add_directed_and_undirected_graph_warns(graph_class, time):
    d = graph_class.from_edge_list([("a", "b", *time), ("b", "c", *time)])
    u = graph_class.from_edge_list([("a", "b", *time), ("b", "a", *time)], is_undirected=True)
    with no_warning():
        assert (d + d).is_directed()
        assert (u + u).is_undirected()
    for first, second in ((d, u), (u, d)):
        with pytest.warns(UserWarning, match="is directed, and each undirected edge .* in both directions") as record:
            g = first + second
        assert g.is_directed()
        assert sorted(g.edges) == [("a", "b"), ("a", "b"), ("b", "a"), ("b", "c")]
        [warning] = record
        assert warning.filename == __file__
        assert "g = first + second" in linecache.getline(__file__, warning.lineno)


def test_warning_points_at_a_module_whose_name_starts_like_the_package():
    # `pathpyG_tools` is code of a user and not a part of pathpyG
    namespace = {"__name__": "pathpyG_tools"}
    exec(compile("def add(first, second):\n    return first + second\n", "pathpyG_tools.py", "exec"), namespace)
    d = Graph.from_edge_list([("a", "b")])
    with pytest.warns(UserWarning, match="in both directions") as record:
        namespace["add"](d, d.to_undirected())
    assert [(warning.filename, warning.lineno) for warning in record] == [("pathpyG_tools.py", 2)]


def test_add_with_node_attrs():
    g1 = Graph.from_edge_index(
        torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "c", "d"])
    )
    g1["node_class"] = torch.tensor([[1], [2], [3], [4]])

    g2 = Graph.from_edge_index(
        torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "g", "h"])
    )
    g2["node_class"] = torch.tensor([[5], [6], [7], [8]])

    g = g1 + g2
    assert g.n == 6
    assert g.m == g1.m + g2.m
    assert torch.equal(g.data.edge_index, torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 2, 3, 4, 5]]))
    assert torch.equal(g["node_class"], torch.tensor([[6], [8], [3], [4], [7], [8]]))


def test_add_with_edge_attrs():
    g1 = Graph.from_edge_index(
        torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "c", "d"])
    )
    g1["edge_weight"] = torch.tensor([[1], [2], [3]])

    g2 = Graph.from_edge_index(
        torch.IntTensor([[0, 1, 1], [1, 2, 3]]), mapping=IndexMap(["a", "b", "g", "h"])
    )
    g2["edge_weight"] = torch.tensor([[4], [5], [6]])

    g = g1 + g2
    assert g.n == 6
    assert g.m == g1.m + g2.m
    assert torch.equal(g.data.edge_index, torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 2, 3, 4, 5]]))
    assert torch.equal(g["edge_weight"], torch.tensor([[1], [4], [2], [3], [5], [6]]))


def test_higher_order_graph(simple_walks, simple_walks_2):
    """Adding two higher-order graphs merges their nodes and sums their observation counts."""
    ho_g1 = MultiOrderModel.from_path_data(simple_walks, max_order=2).layers[2]
    ho_g2 = MultiOrderModel.from_path_data(simple_walks_2, max_order=2).layers[2]
    g = ho_g1 + ho_g2

    assert g.n == 4
    # both graphs contain the same two paths, whose weights are summed
    assert g.m == 2
    assert g.mapping.to_ids(torch.arange(g.n)).tolist() == [["A", "C"], ["B", "C"], ["C", "D"], ["C", "E"]]
    assert g.data.edge_weight.tolist() == (ho_g1.data.edge_weight + ho_g2.data.edge_weight).tolist()


def test_get_node_attr(simple_graph):
    simple_graph.data["node_class"] = torch.tensor([[1], [2], [3]])
    assert simple_graph["node_class"].shape == (3, 1)
    assert torch.equal(simple_graph["node_class"], torch.tensor([[1], [2], [3]]))
    assert simple_graph["node_class", "a"].item() == 1
    assert simple_graph["node_class", "b"].item() == 2
    assert simple_graph["node_class", "c"].item() == 3

    with pytest.raises(KeyError):
        simple_graph["node_class", "d"].item()

    with pytest.raises(KeyError):
        simple_graph["node_class_1", "a"].item()


def test_get_edge_attr(simple_graph):
    # Edge indices are sorted during initialization
    # Potentially leads to wrong weight assignment
    simple_graph.data["edge_weight"] = torch.tensor([[1], [1], [2]])
    assert simple_graph["edge_weight"].shape == (3, 1)
    assert torch.equal(simple_graph["edge_weight"], torch.tensor([[1], [1], [2]]))
    assert simple_graph["edge_weight", "a", "b"].item() == 1
    assert simple_graph["edge_weight", "b", "c"].item() == 2
    assert simple_graph["edge_weight", "a", "c"].item() == 1

    with pytest.raises(KeyError):
        simple_graph["edge_weight", "a", "d"].item()

    with pytest.raises(KeyError):
        simple_graph["edge_weight_1", "a", "b"].item()


def test_get_graph_attr(simple_graph):
    simple_graph.data["graph_feature"] = torch.tensor([42])
    assert simple_graph["graph_feature"].item() == 42


def test_set_node_attr(simple_graph):
    simple_graph["node_class"] = torch.tensor([[1], [2], [3]])
    assert simple_graph["node_class"].shape == (3, 1)
    assert torch.equal(simple_graph["node_class"], torch.tensor([[1], [2], [3]]))
    assert simple_graph["node_class", "a"].item() == 1
    assert simple_graph["node_class", "b"].item() == 2
    assert simple_graph["node_class", "c"].item() == 3

    simple_graph["node_class", "a"] = 42
    assert simple_graph["node_class", "a"].item() == 42

    with pytest.raises(KeyError):
        simple_graph["node_class", "d"] = 42

    with pytest.raises(KeyError):
        simple_graph["node_class_1", "a"] = 42


def test_set_edge_attr(simple_graph):
    simple_graph["edge_weight"] = torch.tensor([[1], [1], [2]])
    assert simple_graph["edge_weight"].shape == (3, 1)
    assert torch.equal(simple_graph["edge_weight"], torch.tensor([[1], [1], [2]]))
    assert simple_graph["edge_weight", "a", "b"].item() == 1
    assert simple_graph["edge_weight", "a", "c"].item() == 1
    assert simple_graph["edge_weight", "b", "c"].item() == 2

    simple_graph["edge_weight", "a", "b"] = 42
    assert simple_graph["edge_weight", "a", "b"].item() == 42

    with pytest.raises(KeyError):
        simple_graph["edge_weight", "a", "d"] = 42

    with pytest.raises(KeyError):
        simple_graph["edge_weight_1", "a", "b"] = 42


def test_set_graph_attr(simple_graph):
    simple_graph["graph_feature"] = torch.tensor([42])
    assert simple_graph["graph_feature"].item() == 42

    with pytest.raises(KeyError):
        simple_graph["graph_feature", "a"] = 42


def test_N(simple_graph):
    assert simple_graph.n == 3


def test_M(simple_graph):
    assert simple_graph.m == 3


def test_is_directed(simple_graph):
    assert simple_graph.is_directed()


def test_is_undirected(simple_graph):
    assert not simple_graph.is_undirected()


def test_has_self_loops(simple_graph):
    assert not simple_graph.has_self_loops()


def test_str(simple_graph):
    assert isinstance(str(simple_graph), str)


def test_error_names_the_number_of_nodes_that_the_edge_index_does_not_fit():
    edge_index = EdgeIndex([[0, 0], [1, 1]], sparse_size=(2, 2))
    with pytest.raises(ValueError, match="sparse size of EdgeIndex must match number of nodes, n = 3"):
        Graph(Data(edge_index=edge_index, num_nodes=3))
