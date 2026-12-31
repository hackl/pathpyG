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

import pathpyG as pp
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
    assert g.temporal_edges == [("c", "a", 1), ("a", "b", 2), ("b", "c", 3)]


def unsorted_temporal_graph(events, **attributes):
    source, target, time = zip(*events)
    data = Data(edge_index=torch.tensor([source, target]), edge_time=torch.tensor(time), num_nodes=3, **attributes)
    return TemporalGraph(data, mapping=IndexMap(["a", "b", "c"]))


@pytest.mark.parametrize("last", [[], [(0, 1, 5)]], ids=["as many nodes as edges", "more edges than nodes"])
def test_sum_of_temporal_graphs_reorders_all_attrs_once(last):
    t1 = unsorted_temporal_graph([(2, 0, 1), (0, 1, 2)], edge_list=["1", "2"], edge_x=torch.tensor([10, 20]))
    second = [(1, 2, 3), *last]
    times = [time for _, _, time in second]
    t2 = unsorted_temporal_graph(second, edge_list=[str(t) for t in times], edge_x=10 * torch.tensor(times))
    with no_warning():
        g = t1 + t2
    assert g.temporal_edges == [("c", "a", 1), ("a", "b", 2), ("b", "c", 3), ("a", "b", 5)][: 3 + len(last)]
    assert g["edge_x"].tolist() == [10 * t for t in g["edge_time"].tolist()]
    assert g["edge_list"] == [str(t) for t in g["edge_time"].tolist()]
    assert set(g.data.keys()) == {"edge_index", "num_nodes", "edge_time", "edge_list", "edge_x"}


def test_sum_of_temporal_graphs_reorders_attrs_without_prefix():
    t1 = unsorted_temporal_graph([(2, 0, 1), (0, 1, 2)], weight=torch.tensor([10, 20]))
    t2 = unsorted_temporal_graph([(1, 2, 3), (0, 1, 5)], weight=torch.tensor([30, 50]))
    with no_warning():
        g = t2 + t1
    assert g["weight"].tolist() == [10, 20, 30, 50]
    assert g.temporal_edges == [("c", "a", 1), ("a", "b", 2), ("b", "c", 3), ("a", "b", 5)]


def test_sum_of_temporal_graphs_reorders_attrs_without_prefix_if_there_are_as_many_nodes_as_events():
    # the number of values no longer tells whether they belong to the nodes or to the events, but both graphs know it
    t1 = unsorted_temporal_graph([(2, 0, 4), (0, 1, 2)], weight=torch.tensor([40, 20]), x=torch.tensor([7, 8, 9]))
    t2 = unsorted_temporal_graph([(1, 2, 3)], weight=torch.tensor([30]), x=torch.tensor([4, 5, 6]))
    with no_warning():
        g = t1 + t2
        assert (g + t2)["weight"].tolist() == [20, 30, 30, 40]
    assert g.n == g.num_events == 3
    assert g["weight"].tolist() == [20, 30, 40]
    # values of the nodes are put one after the other
    assert g["x"].tolist() == [7, 8, 9, 4, 5, 6]


def temporal_graph_with_weight(events, assign=True):
    """Return a temporal graph of the nodes in `events`, whose attribute `weight` is ten times the timestamp."""
    graph = TemporalGraph.from_edge_list(events)
    weight = 10 * graph.data.edge_time
    if assign:
        graph["weight"] = weight
        return graph
    return TemporalGraph(Data(**graph.data.to_dict(), weight=weight), mapping=graph.mapping)


@pytest.mark.parametrize("assign", [True, False], ids=["assigned afterwards", "given to the constructor"])
@pytest.mark.parametrize(
    "first, second",
    [
        # only the sum has as many nodes as events
        ([("a", "b", 3), ("b", "c", 4)], [("c", "d", 1), ("d", "a", 2)]),
        # one of the two graphs has as many nodes as events as well
        ([("a", "b", 2), ("b", "c", 3), ("c", "a", 4)], [("d", "a", 1)]),
        # two graphs with one event
        ([("a", "b", 2)], [("b", "a", 1)]),
    ],
)
def test_sum_of_temporal_graphs_keeps_weights_with_events_if_one_graph_tells(first, second, assign):
    t1, t2 = temporal_graph_with_weight(first, assign), temporal_graph_with_weight(second, assign)
    with no_warning():
        sums = [t1 + t2, t2 + t1]
    for g in sums:
        assert g.n == g.num_events
        assert g["edge_time"].tolist() == sorted(g["edge_time"].tolist())
        assert g["weight"].tolist() == [10 * time for time in g["edge_time"].tolist()]


def test_sum_of_temporal_graphs_warns_if_values_can_belong_to_nodes():
    # both graphs and the sum have as many nodes as events
    t1 = temporal_graph_with_weight([("a", "b", 3), ("b", "a", 4)])
    t2 = temporal_graph_with_weight([("c", "d", 1), ("d", "c", 2)])
    for graph in (t1, t2):
        graph["x"], graph["e_id"], graph["edge_x"] = (graph["weight"].clone() for _ in range(3))
    with pytest.warns(UserWarning) as record:
        g = t1 + t2
    [warning] = record
    assert "'weight' was taken for a node attribute and not sorted with the events" in str(warning.message)
    assert "prefix 'edge_'" in str(warning.message)
    assert warning.filename == __file__
    assert g["weight"].tolist() == g["x"].tolist() == [30, 40, 10, 20]
    assert g["edge_x"].tolist() == g["e_id"].tolist() == [10, 20, 30, 40]
    # nothing has to be sorted
    with no_warning():
        assert (t2 + t1)["weight"].tolist() == [10, 20, 30, 40]


def test_sum_of_temporal_graphs_keeps_values_of_nodes_in_place():
    # the values of the nodes have the length of the events only when they are put one after the other
    t1 = TemporalGraph.from_edge_list([("a", "b", 4), ("b", "a", 5), ("a", "b", 6)])
    t2 = TemporalGraph.from_edge_list([("c", "d", 1), ("d", "e", 2)])
    t1["size"], t2["size"] = torch.tensor([1, 2]), torch.tensor([3, 4, 5])
    with no_warning():
        g = t1 + t2
    assert g.n == g.num_events == 5
    assert g["size"].tolist() == [1, 2, 3, 4, 5]


def test_sum_of_temporal_graphs_is_known_as_a_summand():
    # the sum has as many nodes as events, but it still knows that the weights belong to the events
    t = unsorted_temporal_graph([(2, 0, 4), (0, 1, 2)], weight=torch.tensor([40, 20]))
    t += unsorted_temporal_graph([(1, 2, 3)], weight=torch.tensor([30]))
    # with one event and four nodes, or with as many nodes as events
    loop = Data(edge_index=torch.tensor([[0], [0]]), edge_time=torch.tensor([1]), num_nodes=1, weight=torch.tensor([10]))
    for last in (temporal_graph_with_weight([("d", "a", 1)]), TemporalGraph(loop, mapping=IndexMap(["d"]))):
        with no_warning():
            g = t + last
        assert g.n == g.num_events == 4
        assert g["weight"].tolist() == [10, 20, 30, 40]


def test_sum_of_temporal_graphs_keeps_the_order_of_simultaneous_events():
    t1 = unsorted_temporal_graph([(0, 1, 5), (1, 2, 5)], weight=torch.tensor([1, 2]))
    t2 = unsorted_temporal_graph([(2, 0, 1)], weight=torch.tensor([3]))
    g = t1 + t2
    assert g.temporal_edges == [("c", "a", 1), ("a", "b", 5), ("b", "c", 5)]
    assert g["weight"].tolist() == [3, 1, 2]


@pytest.mark.parametrize("assign", [True, False])
@pytest.mark.parametrize("num_events", [1, 2, 3])
def test_sum_of_temporal_graphs_sorts_values_in_the_last_dimension(assign, num_events):
    # PyG joins an attribute along its last dimension if its name contains "index", so the events are there,
    # also if the sum has two events and the attribute two rows
    def graph(events):
        t = TemporalGraph.from_edge_list(events, mapping=IndexMap(["a", "b", "c", "d"]))
        pairs = torch.stack([t.data.edge_time, 10 * t.data.edge_time])
        if assign:
            t["pair_index"] = pairs
            return t
        return TemporalGraph(Data(**t.data.to_dict(), pair_index=pairs), mapping=t.mapping)

    g = graph([("a", "b", 3), ("b", "c", 4), ("b", "d", 5)][:num_events]) + graph([("c", "d", 1)])
    times = g.data.edge_time.tolist()
    assert times == [1, 3, 4, 5][: num_events + 1]
    assert g["pair_index"].tolist() == [times, [10 * time for time in times]]


def _temporal_graph_with(times, name, values, num_nodes=4):
    """Return a temporal graph with one event per timestamp, in the given order, and an attribute."""
    num_events = len(times)
    edge_index = torch.stack([torch.arange(num_events), torch.arange(1, num_events + 1)]) % num_nodes
    return TemporalGraph(Data(edge_index=edge_index, edge_time=torch.tensor(times), num_nodes=num_nodes, **{name: values}))


@pytest.mark.parametrize("name", ["edge_label_index", "edge_pair_index"])
def test_sum_of_temporal_graphs_keeps_rows_that_are_no_events(name):
    # two rows and two events in the sum, but three and two columns for one event each
    first, second = torch.tensor([[0, 0, 0], [1, 2, 3]]), torch.tensor([[1, 1], [2, 3]])
    total = _temporal_graph_with([3], name, first) + _temporal_graph_with([1], name, second)
    assert total.data.edge_time.tolist() == [1, 3]
    assert total[name].tolist() == torch.cat([first, second], dim=1).tolist()


@pytest.mark.parametrize("rows", [2, 3])
@pytest.mark.parametrize("num_events", [1, 2, 3])
def test_sum_of_temporal_graphs_sorts_columns_with_a_prefix(num_events, rows):
    def values(times):
        return torch.stack([10**row * torch.tensor(times) for row in range(rows)])

    times = [3, 4, 5][:num_events]
    # the constructor of the sum takes the rows for the events if there are as many
    first = _temporal_graph_with(times, "edge_pair_index", values(times))
    second = _temporal_graph_with([1], "edge_pair_index", values([1]))
    assert (first + second)["edge_pair_index"].tolist() == values([1, *times]).tolist()


def test_sum_of_temporal_graphs_is_known_as_a_summand_for_values_in_columns():
    def graph(events, nodes):
        source, target, times = zip(*events)
        data = Data(edge_index=torch.tensor([source, target]), edge_time=torch.tensor(times), num_nodes=len(nodes))
        data["pair_index"] = torch.tensor([times, [10 * time for time in times]])
        return TemporalGraph(data, mapping=IndexMap(nodes))

    with no_warning():
        nodes = ["a", "b", "c"]
        total = graph([(2, 0, 4), (0, 1, 2)], nodes) + graph([(1, 2, 3)], nodes) + graph([(0, 0, 1)], ["d"])
    assert total.n == total.num_events
    assert total["pair_index"].tolist() == [[1, 2, 3, 4], [10, 20, 30, 40]]


def test_sum_of_temporal_graphs_does_not_warn_about_values_that_it_sorted():
    # both graphs have as many nodes as events, the sum does not
    def graph(times):
        data = Data(edge_index=torch.tensor([[0, 1], [1, 0]]), edge_time=torch.tensor(times), num_nodes=2)
        return TemporalGraph(data.update({"pair_index": torch.tensor([times, [10 * time for time in times]])}))

    with no_warning():
        total = graph([3, 5]) + graph([1, 4])
    assert total["pair_index"].tolist() == [[1, 3, 4, 5], [10, 30, 40, 50]]


@pytest.mark.parametrize("name", ["label", "edge_label"])
@pytest.mark.parametrize("types", [(tuple, tuple), (list, tuple), (tuple, list), (list, list)])
def test_sum_of_temporal_graphs_sorts_lists_and_tuples(name, types):
    first = _temporal_graph_with([2, 5], name, types[0](["two", "five"]))
    second = _temporal_graph_with([3], name, types[1](["three"]))
    assert (first + second)[name] == ["two", "three", "five"]


def test_sum_of_temporal_graphs_sorts_sparse_values():
    def graph(time):
        t = TemporalGraph.from_edge_list([("a", "b", time)])
        t.data["weight"] = torch.tensor([[time, 10 * time]]).to_sparse()
        return t

    total = graph(5) + graph(2)
    assert total.data.edge_time.tolist() == [2, 5]
    assert total.data["weight"].to_dense().tolist() == [[2, 20], [5, 50]]


def test_sum_of_temporal_graphs_joins_values_if_only_one_graph_has_one_per_event():
    first = _temporal_graph_with([3, 4], "weight", torch.tensor([3, 4]))
    second = _temporal_graph_with([1], "weight", torch.tensor([7, 8, 9]))
    assert (first + second)["weight"].tolist() == [3, 4, 7, 8, 9]
    assert (second + first)["weight"].tolist() == [7, 8, 9, 3, 4]


def test_sum_of_temporal_graphs_joins_lists_that_are_no_events():
    first = _temporal_graph_with([3], "names", ["x", "y"])
    second = _temporal_graph_with([1, 2], "names", ["z"])
    # three events and three names in the sum
    assert (first + second)["names"] == ["x", "y", "z"]


def test_sum_of_temporal_graphs_does_not_take_joined_values_for_events():
    # three events and three values in the sum, which do not move when a copy of the events is sorted
    total = _temporal_graph_with([1], "size", torch.tensor([1, 2])) + _temporal_graph_with(
        [2, 3], "size", torch.tensor([3])
    )
    total.data.edge_time = torch.tensor([3, 2, 1])
    assert total._in_time_order()["size"].tolist() == [1, 2, 3]
    # an assignment would have to sort the graph itself, and the length does not tell what the values belong to
    with pytest.raises(ValueError, match="'size' has as many entries"):
        total["edge_time"] = torch.tensor([3, 2, 1])


def _pair_of_nodes_with(times, nodes, **attrs):
    """Return a temporal graph with as many nodes as events, in which each attribute holds the timestamps."""
    data = Data(edge_index=torch.tensor([[0, 1], [1, 0]]), edge_time=torch.tensor(times), num_nodes=2)
    for name in attrs:
        data[name] = torch.tensor(times)
    graph = TemporalGraph(data, mapping=IndexMap(nodes))
    return graph


def test_sum_of_temporal_graphs_does_not_warn_about_values_with_the_prefix_of_nodes():
    with no_warning():
        total = _pair_of_nodes_with([3, 4], ["a", "b"], node_x=True) + _pair_of_nodes_with(
            [1, 2], ["c", "d"], node_x=True
        )
    assert total.data.edge_time.tolist() == [1, 2, 3, 4]
    assert total["node_x"].tolist() == [3, 4, 1, 2]


def test_sum_of_temporal_graphs_warns_in_the_order_of_the_names():
    names = [f"{letter}_value" for letter in "zyxwvu"]
    first, second = _pair_of_nodes_with([3, 4], ["a", "b"]), _pair_of_nodes_with([1, 2], ["c", "d"])
    for graph in (first, second):
        for name in names:
            graph.data[name] = graph.data.edge_time.clone()
    with pytest.warns(UserWarning, match="was taken for a node attribute") as record:
        first + second
    assert [str(warning.message).split("'")[1] for warning in record] == sorted(names)


def test_sum_of_temporal_graphs_is_a_temporal_graph_for_plots_and_files(tmp_path):
    total = TemporalGraph.from_edge_list([("a", "b", 3)]) + TemporalGraph.from_edge_list([("b", "c", 1)])
    file = tmp_path / "sum.csv"
    pp.io.write_csv(total, path_or_buf=file)
    assert file.read_text().split() == ["v,w,t", "b,c,1", "a,b,3"]
    # the events are shown over time, which matplotlib cannot draw
    with pytest.raises(ValueError, match="not supported"):
        pp.plot(total, filename=str(tmp_path / "sum.png"))


@pytest.mark.parametrize("other", [5, None, "graph"])
def test_sum_of_a_temporal_graph_and_no_graph(other):
    t = TemporalGraph.from_edge_list([("a", "b", 1)])
    with pytest.raises(TypeError, match="unsupported operand"):
        t + other
    with pytest.raises(TypeError, match="unsupported operand"):
        sum([t, t])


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


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.uint8, torch.bool])
@pytest.mark.parametrize("normalization", [None, "sym", "rw"])
def test_laplacian_with_whole_numbers_as_weights(normalization, dtype):
    # "d" has no outgoing edge, and the self-loop of "b" is ignored
    g = Graph.from_edge_list([("a", "b"), ("a", "c"), ("b", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
    whole_numbers = torch.tensor([2, 3, 7, 1, 4, 5]).to(dtype)
    g.data.edge_count = whole_numbers
    g.data.edge_weight = whole_numbers.float()

    laplacian = g.laplacian(normalization=normalization, edge_attr="edge_count")
    expected = g.laplacian(normalization=normalization, edge_attr="edge_weight")

    assert laplacian.dtype == np.float32
    assert np.array_equal(laplacian.toarray(), expected.toarray())
    # the values of the graph keep their type
    assert g.data.edge_count.dtype == dtype


def test_laplacian_keeps_the_type_of_float_weights(simple_graph):
    simple_graph.data.edge_weight = torch.tensor([1, 3, 2], dtype=torch.float64)
    assert simple_graph.laplacian(normalization="sym", edge_attr="edge_weight").dtype == np.float64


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
        edges = g.edges if graph_class is Graph else [(v, w) for v, w, _ in g.temporal_edges]
        assert sorted(edges) == [("a", "b"), ("a", "b"), ("b", "a"), ("b", "c")]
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
