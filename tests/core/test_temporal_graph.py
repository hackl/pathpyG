from __future__ import annotations

import copy
import itertools
import math
import pickle
import warnings
from collections import Counter, OrderedDict, defaultdict, deque, namedtuple
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
import torch
from torch import equal
from torch.nn.utils.rnn import PackedSequence, pack_sequence
from torch_geometric import EdgeIndex
from torch_geometric.data import Data

from pathpyG.algorithms.components import largest_connected_component
from pathpyG.algorithms.temporal import temporal_shortest_paths
from pathpyG.core.event_graph import EventGraph
from pathpyG.core.graph import Graph
from pathpyG.core.index_map import IndexMap
from pathpyG.core.multi_order_model import MultiOrderModel
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.utils import to_numpy
from pathpyG.visualisations.network_plot import NetworkPlot


def test_init():
    tdata = Data(edge_index=torch.IntTensor([[1, 3, 2, 4], [2, 4, 3, 5]]), edge_time=torch.Tensor([1000, 1100, 1010, 2000]))
    tgraph = TemporalGraph(tdata)
    # After ordering the edges by time
    assert (to_numpy(tgraph.data.edge_index) == np.array([[1, 2, 3, 4], [2, 3, 4, 5]])).all()
    assert equal(tgraph.data.edge_time, torch.tensor([1000, 1010, 1100, 2000]))

    # Case where n == m
    tdata = Data(edge_index=torch.IntTensor([[0, 1, 2, 3], [1, 2, 3, 2]]), edge_time=torch.Tensor([1000, 1100, 1010, 2000]), edge_weight=torch.Tensor([1, 2, 3, 4]))
    tgraph = TemporalGraph(tdata)
    assert (to_numpy(tgraph.data.edge_index) == np.array([[0, 2, 1, 3], [1, 3, 2, 2]])).all()
    assert equal(tgraph.data.edge_time, torch.tensor([1000, 1010, 1100, 2000]))
    assert equal(tgraph.data.edge_weight, torch.tensor([1, 3, 2, 4]))


def _check_num_events(graph, expected):
    assert type(graph.num_events) is int
    assert graph.num_events == expected
    assert graph.num_events == len(graph.temporal_edges)
    assert graph.num_events == len(graph.data.edge_time)


def test_num_events_directed():
    # an event that occurs twice at the same time is stored and counted twice
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 1), ("b", "a", 2), ("b", "c", 3)])
    graph["edge_weight"] = torch.arange(4)
    _check_num_events(graph, 4)
    assert graph.num_events == len(graph["edge_weight"])
    _check_num_events(graph.get_window(1, 3), 3)


def test_num_events_does_not_read_an_attribute_num_edges():
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
    graph.data["num_edges"] = 7
    assert graph.data.num_edges == 7
    _check_num_events(graph, 3)


def test_num_events_undirected():
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)]).to_undirected()
    assert graph.is_undirected()
    _check_num_events(graph, 4)


def test_num_events_self_loop():
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "b", 2)])
    _check_num_events(graph, 2)
    # a self-loop is its own opposite direction, so it is stored once
    _check_num_events(graph.to_undirected(), 3)


@pytest.mark.parametrize("mapping, n", [(None, 0), (IndexMap(["a", "b"]), 2)])
def test_num_events_without_events(mapping, n):
    graph = TemporalGraph.from_edge_list([], mapping=mapping)
    assert graph.n == n
    _check_num_events(graph, 0)


def test_from_edge_list():
    tedges = [("a", "b", 1), ("b", "c", 5), ("c", "d", 9), ("c", "e", 9)]
    tgraph = TemporalGraph.from_edge_list(tedges)
    assert tgraph.n == 5
    assert tgraph.num_events == 4
    assert tgraph.start_time == 1
    assert tgraph.end_time == 9
    assert tgraph.data.edge_index.shape == (2, 4)
    assert tgraph.data.edge_time.dtype == torch.int64

    tedges = [("a", "b", 1.0), ("b", "c", 5.0), ("c", "d", 9.0), ("c", "e", 9.0)]
    tgraph = TemporalGraph.from_edge_list(tedges)
    assert tgraph.data.edge_time.dtype == torch.float64


@pytest.mark.parametrize(
    "times, dtype",
    [
        # as before: the first timestamp decides
        ([1, 2, 3], torch.int64),
        ([1, 2.0, 3], torch.int64),
        ([1, np.int64(2), 3], torch.int64),
        ([1, 2, 2**60 + 3], torch.int64),
        ([1.0, 2, 3], torch.float64),
        ([1.5, 2, 3], torch.float64),
        ([np.int64(1), 2, 3], torch.float64),
        # new: a timestamp that is not a whole number is no longer cut off
        ([1, 2, 3.5], torch.float64),
        ([1, np.float32(2.5), 3], torch.float64),
        # the limits of a signed 64-bit integer, and whole numbers beyond them
        ([1, 2**63 - 1, -(2**63)], torch.int64),
        ([1, 2, -(2.0**63)], torch.int64),
        ([1, 2**63, 2], torch.float64),
        ([1, 2**63, -1], torch.float64),
        ([1, 2**63, 2.0], torch.float64),
        ([1, 2.0, 2**64], torch.float64),
        ([2**64, 1, 2], torch.float64),
        ([1, 1e19, 2], torch.float64),
        ([1, 2, -1e19], torch.float64),
        ([1, 2, 1e300], torch.float64),
    ],
)
@pytest.mark.parametrize("nodes", [("a", "b", "c", "d"), (0, 1, 2, 3)])
def test_from_edge_list_type_of_timestamps(nodes, times, dtype):
    """The first timestamp decides the type, unless integers would change a later timestamp."""
    graph = TemporalGraph.from_edge_list(list(zip(nodes, nodes[1:], times)))
    assert graph.data.edge_time.dtype == dtype
    assert graph.data.edge_time.tolist() == sorted(times)


def test_from_edge_list_mapping():
    """A mapping can name nodes that occur in no edge, which become isolated nodes."""
    tedges = [("a", "b", 1), ("b", "c", 5)]
    tgraph = TemporalGraph.from_edge_list(tedges, mapping=IndexMap(["a", "b", "c", "d"]))
    assert tgraph.n == 4
    assert tgraph.mapping.num_ids() == 4
    assert sorted(tgraph.nodes) == ["a", "b", "c", "d"]


def test_from_edge_list_undirected():
    tedges = [("a", "b", 1), ("b", "a", 5)]
    tgraph = TemporalGraph.from_edge_list(tedges, is_undirected=True)
    assert tgraph.is_undirected()
    assert not tgraph.is_directed()


def test_from_edge_list_numeric_ids_match_graph():
    """Numeric node IDs must be indexed the same way as in a static graph."""
    tgraph = TemporalGraph.from_edge_list([("1", "2", 1), ("10", "2", 5)])
    graph = Graph.from_edge_list([("1", "2"), ("10", "2")])
    assert [tgraph.mapping.to_idx(i) for i in ["1", "2", "10"]] == [0, 1, 2]
    assert [tgraph.mapping.to_idx(i) for i in ["1", "2", "10"]] == [graph.mapping.to_idx(i) for i in ["1", "2", "10"]]


def test_from_edge_list_signature_matches_graph():
    """Temporal and static graphs are created from an edge list with the same arguments."""
    import inspect

    static = list(inspect.signature(Graph.from_edge_list).parameters)
    temporal = list(inspect.signature(TemporalGraph.from_edge_list).parameters)
    assert temporal == static


def test_N(long_temporal_graph):
    assert long_temporal_graph.n == 9


def test_num_events_long_graph(long_temporal_graph):
    assert long_temporal_graph.num_events == 20


def test_temporal_edges(long_temporal_graph):
    for i, (u, v, t) in enumerate(long_temporal_graph.temporal_edges):
        assert u == long_temporal_graph.mapping.to_id(long_temporal_graph.data.edge_index[0, i])
        assert v == long_temporal_graph.mapping.to_id(long_temporal_graph.data.edge_index[1, i])
        assert t == long_temporal_graph.data.edge_time[i]


def test_shuffle_time(long_temporal_graph):
    g_1 = long_temporal_graph.to_time_aggregated_graph()
    long_temporal_graph.shuffle_time()
    assert long_temporal_graph.n == 9
    assert long_temporal_graph.num_events == 20

    g_2 = long_temporal_graph.to_time_aggregated_graph()
    assert g_1.n == g_2.n
    # an event keeps its nodes
    assert _pairs(g_1, "edge_count") == _pairs(g_2, "edge_count")


def test_shuffle_time_keeps_attributes_with_their_events():
    """An event keeps its nodes and attributes, whatever their type, and the timestamps are the same ones."""
    events = [("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("d", "a", 4)]
    names = ["ab", "bc", "cd", "da"]
    for seed in range(5):
        graph = TemporalGraph.from_edge_list(events)
        graph.data["edge_tensor"] = torch.arange(4)
        graph.data["edge_array"] = np.array(names)
        graph.data["edge_list"] = list(names)
        graph.data["node_list"] = list("abcd")  # as many nodes as events
        torch.manual_seed(seed)
        graph.shuffle_time()

        found = [v + w for v, w, _ in graph.temporal_edges]
        assert [names[i] for i in graph.data["edge_tensor"].tolist()] == found
        assert graph.data["edge_array"].tolist() == found
        assert graph.data["edge_list"] == found
        assert graph.data["node_list"] == list("abcd")
        assert sorted(graph.data.edge_time.tolist()) == [1, 2, 3, 4]
        batch = graph.get_batch(0, 4)
        assert batch.data.edge_time.tolist() == [1, 2, 3, 4]
        assert batch.data["edge_list"] == [v + w for v, w, _ in batch.temporal_edges]
        assert graph.data.edge_index.sparse_size() == (4, 4)


def test_shuffle_time_of_undirected_graph_with_repeated_contacts():
    """Each of two equal contacts gets a time of its own, and a graph without events stays empty."""
    events = [("a", "b", 1), ("a", "b", 1), ("b", "a", 1), ("b", "a", 1), ("b", "b", 2), ("b", "c", 3), ("c", "b", 3)]
    pairs_of_repeated_contact = set()
    for seed in range(20):
        graph = TemporalGraph.from_edge_list(events, is_undirected=True)
        torch.manual_seed(seed)
        graph.shuffle_time()
        found = graph.temporal_edges
        assert graph.is_undirected()
        assert sorted((w, v, t) for v, w, t in found) == sorted(found)
        assert sorted(t for v, w, t in found if v <= w) == [1, 1, 2, 3]
        pairs_of_repeated_contact.add(tuple(sorted(t for v, w, t in found if (v, w) == ("a", "b"))))
    assert pairs_of_repeated_contact == {(1, 1), (1, 2), (1, 3), (2, 3)}

    edge_index = EdgeIndex(torch.empty((2, 0), dtype=torch.long), sparse_size=(3, 3), is_undirected=True)
    graph = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.empty(0, dtype=torch.long), num_nodes=3))
    graph.shuffle_time()
    assert graph.num_events == 0


def _layers(model):
    """Return the edges and weights of every layer above order 0 of a multi-order model."""
    return {
        order: sorted(zip(layer.edges, layer["edge_weight"].tolist())) for order, layer in model.layers.items() if order
    }


def _set_times(graph, times, through_data):
    """Assign new timestamps, which sorts the events, or write them into the data object, which does not."""
    if through_data:
        graph.data.edge_time = torch.tensor(times)
    else:
        graph["edge_time"] = torch.tensor(times)


@pytest.mark.parametrize("through_data", [False, True])
def test_new_timestamps_in_any_order(through_data):
    """New timestamps belong to the stored events, and every result follows the order of time."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("d", "b", 4), ("b", "a", 5)])
    graph["edge_x"] = torch.arange(5)
    assert graph["edge_x", "a", "b", 1] == 0  # creates the mapping of the old timestamps
    _set_times(graph, [3, 1, 2, 5, 4], through_data)
    events = [("a", "b", 3), ("b", "c", 1), ("c", "d", 2), ("d", "b", 5), ("b", "a", 4)]
    expected = TemporalGraph.from_edge_list(events)

    assert [graph["edge_x", v, w, t].item() for v, w, t in events] == [0, 1, 2, 3, 4]
    batch = graph.get_batch(0, 2)
    assert batch.temporal_edges == [("b", "c", 1), ("c", "d", 2)]
    assert batch["edge_x"].tolist() == [1, 2]

    event_graph = EventGraph.from_temporal_graph(graph, delta=2)
    assert event_graph.nodes == EventGraph.from_temporal_graph(expected, delta=2).nodes
    assert event_graph["node_x"].tolist() == [1, 2, 0, 4, 3]

    layers = _layers(MultiOrderModel.from_temporal_graph(expected, delta=2, max_order=3))
    edge_index = EventGraph.build_edge_index(graph, delta=2)
    assert _layers(MultiOrderModel.from_temporal_graph(graph, delta=2, max_order=3)) == layers
    assert _layers(MultiOrderModel.from_temporal_graph(graph, delta=2, max_order=3, event_graph=edge_index)) == layers
    assert _layers(MultiOrderModel.from_event_graph(event_graph, max_order=3)) == layers

    # none of the functions above changes the graph
    order = [0, 1, 2, 3, 4] if through_data else [1, 2, 0, 4, 3]
    assert graph.temporal_edges == [events[i] for i in order]
    assert graph["edge_x"].tolist() == order


UNCLEAR = {
    "cost": torch.tensor([1.0, 2.0, 3.0]),
    "names": ["x", "y", "z"],
    "codes": np.array([[1, 2], [3, 4], [5, 6]]),
    "pair_index": torch.tensor([[1, 2, 3], [4, 5, 6]]),
    "row_index": torch.tensor([[1, 2], [3, 4], [5, 6]]),
    "array_index": np.array([[1, 2], [3, 4], [5, 6]]),
    "index_pairs": torch.tensor([[1, 2], [3, 4], [5, 6]]),
    "face": torch.tensor([[1, 2], [3, 4], [5, 6]]),
}

# What the messages advise for these names. PyG joins the columns of a tensor whose name contains "index".
ADVISED = {name: f"edge_{name}" for name in UNCLEAR} | {
    "pair_index": "edge_pair_values",
    "row_index": "edge_row_values",
    "array_index": "edge_array_values",
    "index_pairs": "edge_pairs_values",
}


def test_set_edge_attr_of_undirected_graph():
    """A new value reaches both directions of a contact and no other contact."""
    graph = TemporalGraph.from_edge_list(
        [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2), ("c", "c", 3)], is_undirected=True
    )
    graph["edge_x"] = torch.zeros(5)
    graph["edge_x", "b", "a"] = 1.0
    graph["edge_x", "c", "c"] = 2.0
    assert graph["edge_x"].tolist() == [1.0, 1.0, 0.0, 0.0, 2.0]


def test_set_edge_attr_of_one_contact_in_any_order():
    """Both directions of the same contact change after new timestamps have put the contacts into another order."""
    events = [("a", "b", 1), ("b", "a", 1), ("a", "b", 2), ("b", "a", 2)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    graph["edge_x"] = torch.zeros(4)
    graph["edge_time"] = torch.tensor([5, 5, 1, 1])
    graph["edge_x", "a", "b"] = 9.0
    assert graph["edge_x"].tolist() == [0.0, 0.0, 9.0, 9.0]


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.float64])
def test_set_attribute_at_a_stored_time(dtype):
    """The time can be an element of the timestamps, or the number that a rounded timestamp was made from."""
    times = [1, 2] if dtype == torch.int64 else [0.1, 0.2]
    data = Data(edge_index=torch.tensor([[0, 1], [1, 2]]), edge_time=torch.tensor(times, dtype=dtype), num_nodes=3)
    graph = TemporalGraph(data)
    graph["edge_x"] = torch.zeros(2)
    graph["edge_x", 0, 1, graph["edge_time"][0]] = 1.0
    graph["edge_x", 1, 2, times[1]] = 2.0
    assert graph["edge_x"].tolist() == [1.0, 2.0]
    with pytest.raises(KeyError, match="at time 1.5"):
        graph["edge_x", 0, 1, 1.5] = 3.0


@pytest.mark.parametrize("times", [[], [3, 1], [3, 1, 2, 4]])
def test_number_of_timestamps_must_match(times):
    """A graph needs one timestamp per event, when it is constructed and when new ones are assigned."""
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    with pytest.raises(ValueError, match="one timestamp per event"):
        TemporalGraph(Data(edge_index=edge_index, edge_time=torch.tensor(times), num_nodes=3))
    graph = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.tensor([1, 2, 3]), num_nodes=3))
    with pytest.raises(ValueError, match="one timestamp per event"):
        graph["edge_time"] = torch.tensor(times)
    assert graph["edge_time"].tolist() == [1, 2, 3]


def test_set_the_nodes_of_an_event_is_refused():
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
    with pytest.raises(KeyError, match="edge_index is no edge attribute"):
        graph["edge_index", "a", "b"] = 1
    assert graph.temporal_edges == [("a", "b", 1), ("b", "c", 2)]


def test_has_self_loops():
    assert TemporalGraph.from_edge_list([("a", "b", 1), ("b", "b", 2)]).has_self_loops() is True
    assert TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 2)]).has_self_loops() is False


def test_set_attribute_of_an_event():
    """A new value reaches all equal events and, in an undirected graph, their opposite direction."""
    events = [("a", "b", 1), ("a", "b", 2), ("b", "a", 2), ("a", "b", 2), ("b", "a", 3), ("c", "c", 3)]
    for is_undirected in (False, True):
        graph = TemporalGraph.from_edge_list(events, is_undirected=is_undirected)
        graph["edge_x"] = torch.zeros(6)
        graph["edge_x", "a", "b", 2] = 5.0
        graph["edge_x", "c", "c", 3] = 7.0
        assert graph["edge_x"].tolist() == [0.0, 5.0, 5.0 if is_undirected else 0.0, 5.0, 0.0, 7.0]
        with pytest.raises(KeyError, match="from 'a' to 'b' at time 4"):
            graph["edge_x", "a", "b", 4] = 1.0

        # the time stamps that count are the current ones
        graph["edge_time"] = torch.tensor([4, 5, 5, 6, 7, 8])
        graph["edge_x", "a", "b", 4] = 9.0
        assert graph["edge_x", "a", "b", 4] == 9.0
        with pytest.raises(KeyError):
            graph["edge_x", "a", "b", 2] = 1.0
        graph.shuffle_time()
        for source, target, time in graph.temporal_edges:
            graph["edge_x", source, target, time] = time
        assert graph["edge_x"].tolist() == graph["edge_time"].tolist()


@pytest.mark.parametrize(
    "graph",
    [
        Graph.from_edge_list([("a", "b"), ("b", "a")], is_undirected=True),
        TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 1)], is_undirected=True),
    ],
    ids=["static", "temporal"],
)
def test_to_moves_every_tensor(graph):
    """Tensors move whatever their name, everything else stays the same."""
    graph["label"] = torch.tensor([1.0])
    graph["edge_x"] = torch.zeros(2)
    graph["pair"] = (3, torch.tensor([1.0]))
    graph["name"] = "example"
    meta = torch.device("meta")  # a device of PyTorch that every machine has
    assert graph.to(meta) is graph
    assert {value.device for value in graph.data.to_dict().values() if isinstance(value, torch.Tensor)} == {meta}
    assert graph["pair"][0] == 3 and graph["pair"][1].device == meta
    assert isinstance(graph["pair"], tuple)
    assert graph["name"] == "example"
    assert isinstance(graph.data.edge_index, EdgeIndex)
    assert graph.data.edge_index.sparse_size() == (2, 2)
    assert graph.is_undirected()


def test_to_keeps_other_values():
    """Values without a tensor stay the same objects, and containers with a tensor keep their type."""
    graph = Graph.from_edge_list([("a", "b"), ("b", "c")])
    values = [[("a", "b"), ("c",)], b"ab", defaultdict(int, a=1), OrderedDict(a=1), range(3), Counter("aab")]
    for i, value in enumerate(values):
        graph[f"value_{i}"] = value
    graph["nested"] = [(1, torch.ones(2))]
    graph["default"] = defaultdict(list, a=torch.ones(2))
    graph.to(torch.device("meta"))
    for i, value in enumerate(values):
        assert graph[f"value_{i}"] is value
    assert isinstance(graph["nested"][0], tuple) and graph["nested"][0][1].device.type == "meta"
    assert graph["default"]["a"].device.type == "meta"
    assert graph["default"]["b"] == []


Pair = namedtuple("Pair", "values number")


class _PairOfOnes(Pair):
    """A named tuple with a constructor of its own."""

    def __new__(cls, number):
        return super().__new__(cls, torch.ones(number), number)


class _NamedList(list):
    """A list with a constructor of its own."""

    def __init__(self, values, name):
        super().__init__(values)
        self.name = name


@pytest.mark.parametrize("graph_class", [Graph, TemporalGraph])
def test_to_moves_containers_of_special_types(graph_class):
    """Named tuples and packed sequences move, and a list of another type stays as it is."""
    graph = graph_class(Data(edge_index=torch.tensor([[0], [1]]), edge_time=torch.tensor([1]), num_nodes=2))
    graph["pair"] = Pair(torch.ones(2), 3)
    graph["ones"] = _PairOfOnes(3)
    graph["sequence"] = pack_sequence([torch.ones(3), torch.ones(2)])
    named_list = _NamedList([torch.ones(2)], "example")
    graph["named_list"] = named_list
    graph.to(torch.device("meta"))
    assert type(graph["pair"]) is Pair
    assert graph["pair"].values.device.type == "meta" and graph["pair"].number == 3
    assert type(graph["ones"]) is _PairOfOnes
    assert graph["ones"].values.device.type == "meta" and graph["ones"].number == 3
    assert isinstance(graph["sequence"], PackedSequence)
    assert graph["sequence"].data.device.type == "meta"
    assert graph["sequence"].batch_sizes.tolist() == [2, 2, 1]
    assert graph["named_list"] is named_list


def test_shuffle_time_leaves_graph_attributes_alone():
    """Values of the whole graph stay as they are, and values of the events follow the events."""
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]), edge_time=torch.tensor([1, 2, 3]), num_nodes=4)
    data.cost = torch.tensor([1.0, 2.0, 3.0])
    graph = TemporalGraph(data, mapping=IndexMap(["a", "b", "c", "d"]))
    graph["edge_x"] = torch.tensor([1.0, 2.0, 3.0])
    graph["params"] = torch.tensor([10.0, 20.0])
    graph["names"] = ["x", "y", "z", "u"]
    graph["pair_index"] = torch.tensor([[1, 2], [3, 4]])
    graph.data["edge_kind"] = "contact"
    torch.manual_seed(0)
    graph.shuffle_time()
    assert graph["edge_time"].tolist() == [1, 2, 3]
    assert graph["edge_x"].tolist() != [1.0, 2.0, 3.0]
    assert {(v, w): graph["edge_x", v, w].item() for v, w, _ in graph.temporal_edges} == {
        ("a", "b"): 1.0,
        ("b", "c"): 2.0,
        ("c", "d"): 3.0,
    }
    assert graph["cost"].tolist() == graph["edge_x"].tolist()
    assert graph["params"].tolist() == [10.0, 20.0]
    assert graph["names"] == ["x", "y", "z", "u"]
    assert graph["pair_index"].tolist() == [[1, 2], [3, 4]]
    assert graph["edge_kind"] == "contact"


def test_new_timestamps_in_data_leave_graph_attributes_alone():
    """Values that are assigned to the graph keep their order when a copy of the events is sorted by time."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    graph["params"] = torch.tensor([10.0, 20.0, 30.0])
    graph["pair_index"] = torch.tensor([[1, 2, 3], [4, 5, 6]])
    graph["cost"] = torch.tensor([1.0, 2.0, 3.0])
    graph.data.edge_time = torch.tensor([3, 1, 2])
    assert graph.get_batch(0, 1).temporal_edges == [("b", "c", 1)]
    # the name of the weight says that its values belong to the events
    layer = MultiOrderModel.from_temporal_graph(graph, delta=1, max_order=1, weight="cost").layers[1]
    assert layer.data.edge_num_walks.tolist() == [1.0, 2.0, 3.0]
    assert graph["cost"].tolist() == [1.0, 2.0, 3.0]
    del graph.data["pair_index"]
    assert EventGraph.from_temporal_graph(graph, 1)["params"].tolist() == [10.0, 20.0, 30.0]


def test_array_attribute_of_a_single_event():
    """The array of a graph with one event stays an array."""
    data = Data(edge_index=torch.tensor([[0], [1]]), edge_time=torch.tensor([1]), num_nodes=2, edge_kind=np.array(["mail"]))
    graph = TemporalGraph(data)
    graph.shuffle_time()
    for part in (graph, graph.get_batch(0, 1), graph.get_window(1, 2)):
        assert isinstance(part["edge_kind"], np.ndarray)
        assert part["edge_kind"].tolist() == ["mail"]
    assert graph.get_window(2, 3)["edge_kind"].tolist() == []


def test_edge_mappings(long_temporal_graph):
    """The mappings hold the index of the last occurrence of each edge and follow a permutation of the timestamps."""
    graph = long_temporal_graph
    for _ in range(2):
        source, target = graph.data.edge_index.as_tensor()
        assert graph.edge_to_index == {(u.item(), v.item()): i for i, (u, v) in enumerate(zip(source, target))}
        assert graph.tedge_to_index == {
            (u.item(), v.item(), t.item()): i for i, (u, v, t) in enumerate(zip(source, target, graph.data.edge_time))
        }
        graph.shuffle_time()


def test_to_time_aggregated_graph(long_temporal_graph):
    g = long_temporal_graph.to_time_aggregated_graph()
    assert g.n == long_temporal_graph.n
    assert g["edge_count"].sum() == long_temporal_graph.num_events
    assert g["edge_count", "a", "b"].item() == 2  # A -> B is two times in the temporal graph
    assert g["edge_count", "a", "c"].item() == 1  # A -> C is one time in the temporal graph


def test_to_undirected(long_temporal_graph):
    g = long_temporal_graph.to_undirected()
    assert g.n == long_temporal_graph.n
    assert g.is_undirected()
    # every event is one contact, which is stored in both directions
    assert g.num_events == long_temporal_graph.num_events * 2
    events = long_temporal_graph.temporal_edges
    assert sorted(g.temporal_edges) == sorted([*events, *((w, v, t) for v, w, t in events)])


def test_to_undirected_keeps_attributes_of_any_type():
    """The opposite direction of an event has its values, also if both directions are events of their own."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 1), ("b", "b", 2), ("b", "c", 3)])
    graph["edge_tensor"] = torch.arange(8).reshape(4, 2)
    graph.data["edge_array"] = np.array(["ab", "ba", "bb", "bc"])
    graph.data["edge_list"] = ["ab", "ba", "bb", "bc"]
    graph.data["node_list"] = ["a", "b", "c"]
    undirected = graph.to_undirected()

    # the first event from a to b and the first one from b to a are one contact
    expected = ["ab", "ab", "ba", "ba", "bb", "bc", "bc"]
    assert undirected.data["edge_array"].tolist() == expected
    assert undirected.data["edge_list"] == expected
    assert undirected["edge_tensor"][:, 0].tolist() == [0, 0, 2, 2, 4, 6, 6]
    assert undirected.data["node_list"] == ["a", "b", "c"]
    assert undirected.temporal_edges[2:4] == [("b", "a", 1), ("a", "b", 1)]
    # four contacts, one of them a self-loop
    assert undirected.num_events == 7
    assert graph.is_directed() and graph.num_events == 4

    # both directions of a contact stay together if one value is set or the timestamps are shuffled
    undirected["edge_tensor", "a", "b"] = torch.tensor([8, 8])
    assert undirected["edge_tensor"][:, 0].tolist() == [0, 0, 8, 8, 4, 6, 6]
    for seed in range(5):
        torch.manual_seed(seed)
        undirected.shuffle_time()
        events = list(zip(undirected.temporal_edges, undirected["edge_tensor"][:, 0].tolist()))
        assert sorted(((w, v, t), x) for (v, w, t), x in events) == sorted(events)


def test_to_undirected_keeps_values_of_the_whole_graph():
    """An edge attribute that is not a value per event is neither indexed nor lost."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
    graph.data["edge_kind"] = "contact"
    graph.data["edge_scale"] = torch.tensor(3.0)
    undirected = graph.to_undirected()
    assert undirected["edge_kind"] == "contact"
    assert undirected["edge_scale"] == 3.0
    assert undirected.num_events == 4


def test_to_undirected_of_an_undirected_graph():
    """The contacts of an undirected graph are not doubled, and an event without opposite direction gets one."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 1), ("b", "b", 2)], is_undirected=True)
    graph["edge_x"] = torch.tensor([1.0, 1.0, 2.0])
    undirected = graph.to_undirected()
    assert undirected is not graph
    assert undirected.is_undirected() and undirected.num_events == 3
    assert undirected.temporal_edges == graph.temporal_edges
    assert undirected["edge_x"].tolist() == [1.0, 1.0, 2.0]

    undirected = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)], is_undirected=True).to_undirected()
    assert undirected.temporal_edges == [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2)]


def test_get_batch(long_temporal_graph):
    t_1 = long_temporal_graph.get_batch(1, 9)
    # N stays the same
    assert t_1.n == 9
    assert t_1.num_events == 8
    t_2 = long_temporal_graph.get_batch(9, 13)
    assert t_2.n == 9
    assert t_2.num_events == 4

    # Check that edge attributes are also batched correctly
    long_temporal_graph.data.edge_tensor = torch.arange(long_temporal_graph.num_events)
    long_temporal_graph.data.edge_array = np.arange(long_temporal_graph.num_events)
    t_3 = long_temporal_graph.get_batch(1, 9)
    assert (t_3.data.edge_tensor == torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])).all()
    assert (t_3.data.edge_array == np.array([1, 2, 3, 4, 5, 6, 7, 8])).all()


def test_get_window(long_temporal_graph):
    t_1 = long_temporal_graph.get_window(1, 10)
    assert t_1.num_events == 4
    t_2 = long_temporal_graph.get_window(10, 14)
    assert t_2.num_events == 2

    # Check that edge attributes are also windowed correctly
    long_temporal_graph.data.edge_tensor = torch.arange(long_temporal_graph.num_events)
    long_temporal_graph.data.edge_array = np.arange(long_temporal_graph.num_events)
    t_3 = long_temporal_graph.get_window(2, 10)
    assert (t_3.data.edge_tensor == torch.tensor([1, 2, 3])).all()
    assert (t_3.data.edge_array == np.array([1, 2, 3])).all()


def test_direction_of_parts_of_an_undirected_graph():
    """A part is undirected if it holds both directions of its contacts, whatever the order of the events."""
    events = [("a", "b", 1), ("a", "b", 2), ("b", "a", 1), ("b", "a", 2), ("c", "c", 3)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    batches = {(0, 2): (True, 2), (0, 4): (True, 4), (4, 5): (True, 1), (2, 2): (True, 0), (0, 1): (False, 1)}
    # one direction of the contact at time 1 and the other one of the contact at time 2
    batches[1, 3] = (False, 2)
    for (start, end), expected in batches.items():
        batch = graph.get_batch(start, end)
        assert (batch.is_undirected(), batch.num_events) == expected

    graph["edge_time"] = torch.tensor([5, 5, 4, 4, 3])
    # two contacts, which are four events
    for part in (graph.get_window(4, 6), graph.get_batch(1, 5)):
        assert (part.is_undirected(), part.num_events) == (True, 4)
    part = graph.get_window(4, 6).to_time_aggregated_graph()
    assert (part.is_undirected(), part.m, part["edge_count"].tolist()) == (True, 1, [2, 2])


@pytest.mark.parametrize("num_contacts", [20, 1000])
def test_direction_with_many_contacts_between_two_nodes(num_contacts):
    """Many contacts between the same two nodes are recognised by their times, also if these are not sorted."""
    contacts = [("a", "b", time) for time in range(num_contacts)]
    events = [event for v, w, time in contacts for event in ((v, w, time), (w, v, time))]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    for _ in range(2):
        assert graph.to_undirected().data.edge_index.size(1) == 2 * num_contacts
        window, batch = graph.get_window(0, num_contacts), graph.get_batch(0, 2 * num_contacts)
        for part in (window, batch, graph.to_undirected()):
            assert part.is_undirected() and part.num_events == 2 * num_contacts
        assert graph.get_batch(0, 2 * num_contacts - 1).is_directed()
        graph["edge_time"] = graph["edge_time"].flip(0)


def test_window_with_one_direction_of_a_contact():
    """A graph that is marked as undirected but lacks the opposite direction of an event gives directed parts."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 5)], is_undirected=True)
    for part in (graph.get_window(0, 2), graph.get_batch(0, 1)):
        assert part.is_directed()
        assert part.temporal_edges == [("a", "b", 1)]
    part = graph.get_window(0, 2).to_time_aggregated_graph()
    assert part.is_directed()
    assert part.edges == [("a", "b")]


@pytest.mark.parametrize("view", [lambda time: time, lambda time: time.numpy(), lambda time: time.data])
def test_changes_past_the_graph_are_noticed(view):
    """Every call looks at the current events, also if PyTorch does not count the change of a tensor."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    assert graph.get_batch(0, 1).temporal_edges == [("a", "b", 1)]
    view(graph.data.edge_time)[0] = 9
    assert graph.get_batch(0, 1).temporal_edges == [("b", "c", 2)]
    graph.data.edge_time = torch.tensor([9, 8, 3])
    assert graph.get_batch(0, 1).temporal_edges == [("c", "d", 3)]

    events = [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    window, static = graph.get_window(1, 2), graph.get_window(1, 2).to_time_aggregated_graph()
    assert window.is_undirected() and window.num_events == 2
    assert static.is_undirected() and static.m == 1
    assert graph.to_undirected().data.num_edges == 4
    # the two directions of the first contact get different times
    view(graph.data.edge_time)[1] = 2
    assert graph.to_undirected().data.num_edges == 8
    assert graph.get_window(1, 2).temporal_edges == [("a", "b", 1)]
    window, static = graph.get_window(1, 2), graph.get_window(1, 2).to_time_aggregated_graph()
    assert window.is_directed() and window.num_events == 1
    assert static.is_directed() and static.m == 1


def test_sum_of_several_graphs_keeps_the_timestamps_with_their_edges():
    """The sum of two temporal graphs can be a summand itself."""
    first = TemporalGraph.from_edge_list([("c", "a", 1), ("a", "b", 2)])
    second = TemporalGraph.from_edge_list([("b", "c", 3), ("a", "c", 4)])
    third = TemporalGraph.from_edge_list([("a", "a", 5)])
    for total in (first + second + third, first + (second + third)):
        assert total.temporal_edges == [
            *first.temporal_edges,
            *second.temporal_edges,
            *third.temporal_edges,
        ]


def test_sum_keeps_attributes_and_timestamps_together():
    """Edge attributes and timestamps of a sum are in the order of time."""
    first = TemporalGraph.from_edge_list([("c", "a", 1), ("a", "b", 4)])
    second = TemporalGraph.from_edge_list([("b", "c", 3), ("a", "c", 2)])
    for graph in (first, second):
        graph["edge_x"] = graph["edge_time"] * 10
    total = first + second
    assert total.temporal_edges == [("c", "a", 1), ("a", "c", 2), ("b", "c", 3), ("a", "b", 4)]
    assert total["edge_x"].tolist() == [10, 20, 30, 40]


def test_sum_is_a_temporal_graph():
    """The sum has the nodes of both graphs, and an event of both graphs twice."""
    first = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 4)], mapping=IndexMap(["a", "b", "c", "z"]))
    second = TemporalGraph.from_edge_list([("b", "x", 2), ("b", "c", 4)])
    first["node_y"], second["node_y"] = torch.tensor([1, 2, 3, 4]), torch.tensor([10, 20, 30])
    total = first + second
    assert type(total) is TemporalGraph
    assert total.temporal_edges == [("a", "b", 1), ("b", "x", 2), ("b", "c", 4), ("b", "c", 4)]
    assert total.nodes == ["a", "b", "c", "x", "z"]
    assert total["node_y"].tolist() == [1, 12, 23, 30, 4]
    assert first.__add__(second, reduce="max")["node_y"].tolist() == [1, 10, 20, 30, 4]
    # the two graphs stay as they are
    assert first.num_events == second.num_events == 2
    assert first.nodes == ["a", "b", "c", "z"]
    with pytest.raises(TypeError, match="positional argument"):
        first.__add__(second, "max")


@pytest.mark.parametrize("through_data", [False, True])
def test_sum_sorts_new_timestamps(through_data):
    """Timestamps that were set later do not have to be in the order of time."""
    first = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
    first["edge_x"] = torch.tensor([1, 2])
    _set_times(first, [9, 5], through_data)
    second = TemporalGraph.from_edge_list([("a", "c", 7)])
    second["edge_x"] = torch.tensor([3])
    total = first + second
    assert total.temporal_edges == [("b", "c", 5), ("a", "c", 7), ("a", "b", 9)]
    assert total["edge_x"].tolist() == [2, 3, 1]


def test_sum_with_a_graph_without_events():
    """A graph without events adds its nodes."""
    empty = TemporalGraph.from_edge_list([], mapping=IndexMap(["x"]))
    graph = TemporalGraph.from_edge_list([("a", "b", 1)])
    for total in (empty + graph, graph + empty):
        assert (total.nodes, total.temporal_edges) == (["a", "b", "x"], [("a", "b", 1)])
    assert (empty + empty).num_events == 0


def _graph_for_sums(num_nodes):
    """Return a graph with six events. The number of its nodes, which is 4, can be missing in the data."""
    data = Data(edge_index=torch.tensor([[0, 1, 0, 2, 2, 3], [1, 2, 1, 0, 3, 0]]), edge_time=torch.arange(1, 7))
    if num_nodes is not None:
        data.num_nodes = num_nodes
    graph = TemporalGraph(data)
    graph["edge_x"] = graph["edge_time"] * 10
    return graph


def _assert_sum_of_events(total, first, second):
    """Check the events of a sum, the values that belong to them, and the nodes."""
    assert total.temporal_edges == sorted(first.temporal_edges + second.temporal_edges, key=lambda event: event[2])
    assert total["edge_x"].tolist() == [10 * time for _, _, time in total.temporal_edges]
    assert total.n == max(first.n, second.n)


@pytest.mark.parametrize("num_nodes", [4, None])
@pytest.mark.parametrize(
    "value",
    ["title", torch.tensor([7, 8]), [7, 8, 9], np.arange(3), {"a": 1}, torch.arange(4.0), torch.zeros(3, 7)],
    ids=["text", "tensor", "list", "array", "dict", "per node", "rows"],
)
def test_sum_of_windows_leaves_out_values_of_the_whole_graph(value, num_nodes):
    """Windows and batches share these values with the graph, and a sum would append one to the other."""
    graph = _graph_for_sums(num_nodes)
    graph.data["label"] = value
    parts = [
        *(graph.get_window(first, last) for first, last in ((1, 3), (2, 5), (4, 5), (1, 7), (8, 9))),
        *(graph.get_batch(first, last) for first, last in ((0, 2), (1, 4), (5, 6))),
        graph.get_window(1, 5).get_batch(1, 3),
    ]
    for first, second in itertools.product(parts, parts):
        total = first + second
        assert "label" not in total.data
        _assert_sum_of_events(total, first, second)
        assert first.data["label"] is second.data["label"] is value


@pytest.mark.parametrize("value", ["T", torch.tensor([7, 8])])
def test_sum_of_windows_after_a_value_of_the_whole_graph_is_deleted(value):
    """A window can lack a value that it had from its graph, and then the sum has nothing to leave out."""
    graph = _graph_for_sums(4)
    graph.data["label"] = value
    first, second, other = graph.get_window(1, 3), graph.get_window(3, 7), graph.get_batch(0, 4)
    del first.data["label"], other.data["label"]
    for left, right in itertools.product((first, second, other), repeat=2):
        total = left + right
        assert "label" not in total.data
        _assert_sum_of_events(total, left, right)
    # a value that is assigned later belongs to the window itself
    first.data["label"] = other.data["label"] = torch.tensor([1, 2, 3])
    assert (first + other)["label"].tolist() == [1, 2, 3, 1, 2, 3]


@pytest.mark.parametrize("value", ["T", torch.arange(4.0), torch.tensor([7, 8]), ["r", "s", "t"], {"a": 1}])
def test_sum_of_windows_that_were_event_graphs(value):
    """The temporal graph of an event graph knows as well what the window has from its graph."""
    graph = _graph_for_sums(4)
    graph.data["label"] = value
    windows = [graph.get_window(first, last) for first, last in ((1, 3), (2, 5), (4, 5), (1, 7))]
    copies = [EventGraph.from_temporal_graph(window).to_temporal_graph() for window in windows]
    for first, second in itertools.product(copies, [*copies, *windows]):
        total = first + second
        assert "label" not in total.data and "label" in first.data
        _assert_sum_of_events(total, first, second)
        _assert_sum_of_events(second + first, second, first)


@pytest.mark.parametrize("num_nodes", [4, None])
def test_sum_of_a_graph_and_its_window(num_nodes):
    """A window always stores its number of nodes. The graph that it was taken from can lack it."""
    graph = _graph_for_sums(num_nodes)
    for part in (graph.get_window(2, 5), graph.get_batch(0, 1), graph.get_window(8, 9)):
        _assert_sum_of_events(graph + part, graph, part)
        _assert_sum_of_events(part + graph, part, graph)
    assert ("num_nodes" in graph.data) == (num_nodes is not None)


def test_sum_of_windows_joins_their_own_values():
    """A sum leaves out only what a window has from its graph, and not what was assigned to the window."""
    graph = _graph_for_sums(4)
    graph.data["label"] = torch.tensor([7, 8])
    first, second = graph.get_window(1, 3), graph.get_window(3, 7)
    first.data["label"], second.data["label"] = torch.tensor([1, 2, 3]), torch.tensor([4])
    assert (first + second)["label"].tolist() == [1, 2, 3, 4]
    with pytest.raises(AttributeError, match="not compatible"):
        first + graph.get_window(3, 7)


@pytest.mark.parametrize("num_events", [1, 2, 4, 5, 6])
def test_sum_of_windows_joins_attributes_with_the_prefix_of_the_events(num_events):
    """An attribute with the prefix `edge_` that has no value per event is joined, unlike one without a prefix.

    Two windows with three events are left out: their sum would take the three values for those of the events.
    """
    graph = _graph_for_sums(4)
    graph.data["edge_levels"] = torch.tensor([3, 2, 1])
    window = graph.get_window(1, 1 + num_events)
    total = window + window
    _assert_sum_of_events(total, window, window)
    assert total["edge_levels"].tolist() == [3, 2, 1, 3, 2, 1]


def test_sum_with_a_static_graph_is_refused():
    """The sum of a temporal and a static graph has no meaning, in either order."""
    temporal = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
    static = temporal.to_time_aggregated_graph()
    for first, second in ((temporal, static), (static, temporal)):
        with pytest.raises(TypeError, match=r"to_time_aggregated_graph\(\).*one edge per pair of nodes.*edge_count"):
            first + second
    with pytest.raises(TypeError, match="can only be added to another TemporalGraph, got EventGraph"):
        temporal + EventGraph.from_temporal_graph(temporal, delta=1)


def test_static_graph_keeps_times_of_nodes():
    """The attribute `time` of a static graph can hold one value per node, also with as many edges as nodes."""
    data = Data(edge_index=torch.tensor([[2, 0, 1], [0, 1, 2]]), time=torch.tensor([10, 11, 12]), num_nodes=3)
    assert Graph(data)["time"].tolist() == [10, 11, 12]


def _part(graph):
    """Return the content of a graph that was made from another one."""
    if isinstance(graph, TemporalGraph):
        edges, number = graph.temporal_edges, graph.num_events
    else:
        edges, number = graph.edges, graph.m
    attributes = {key: graph[key].tolist() for key in graph.edge_attrs() + graph.node_attrs()}
    return edges, attributes, graph.n, number, graph.is_undirected()


def _shuffled(graph):
    torch.manual_seed(5)
    graph.shuffle_time()
    return graph.temporal_edges, graph["edge_x"].tolist()


def _assigned(graph, key):
    graph[key] = 9.0
    return graph[key].item(), graph["edge_x"].tolist()


def _first_time(graph, v, w):
    """Return the time of the first stored event from `v` to `w`."""
    return next(t for source, target, t in graph.temporal_edges if (source, target) == (v, w))


CALLS = {
    "get_batch": lambda graph: _part(graph.get_batch(1, 5)),
    "get_window": lambda graph: _part(graph.get_window(2, 4)),
    "to_time_aggregated_graph": lambda graph: _part(
        graph.to_time_aggregated_graph(edge_reduce={"edge_x": "first", "edge_time": "max"})
    ),
    "aggregated window": lambda graph: _part(
        graph.get_window(2, 4).to_time_aggregated_graph(edge_reduce={"edge_x": "sum"})
    ),
    "to_undirected": lambda graph: _part(graph.to_undirected()),
    "shuffle_time": _shuffled,
    "set value of edge": lambda graph: _assigned(graph, ("edge_x", "a", "b")),
    "set value of event": lambda graph: _assigned(graph, ("edge_x", "a", "b", _first_time(graph, "a", "b"))),
    "sum": lambda graph: _part(graph + graph),
}
CALLS_ON_EDGE_INDEX = {
    "to": lambda graph: _part(graph.to("cpu").get_window(1, 5)),
    "event graph": lambda graph: EventGraph.from_temporal_graph(graph, delta=1).edges,
    "multi-order model": lambda graph: _layers(MultiOrderModel.from_temporal_graph(graph, delta=1, max_order=2)),
}


def _graph_in_order(order, is_undirected):
    """Return a graph whose events are stored in time order, or have shuffled or new timestamps.

    Timestamps that are written into the data object leave the events in an order that is not that of time.
    """
    contacts = [("a", "b", 1), ("b", "c", 2), ("a", "c", 3), ("a", "b", 4)]
    events = [event for v, w, t in contacts for event in ((v, w, t), (w, v, t))]
    graph = TemporalGraph.from_edge_list(events, is_undirected=is_undirected)
    graph["edge_x"] = torch.arange(8.0) // 2
    graph["node_y"] = torch.arange(3.0)
    if order == "new":
        graph["edge_time"] = torch.tensor([4, 4, 1, 1, 3, 3, 2, 2])
    elif order == "written":
        graph.data.edge_time = torch.tensor([4, 4, 1, 1, 3, 3, 2, 2])
    elif order == "shuffled":
        torch.manual_seed(1)
        graph.shuffle_time()
    return graph


@pytest.mark.parametrize("built_inside, used_inside", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("order", ["sorted", "shuffled", "new", "written"])
@pytest.mark.parametrize("is_undirected", [False, True])
@pytest.mark.parametrize("name", [*CALLS, *CALLS_ON_EDGE_INDEX])
def test_inference_mode(name, is_undirected, order, built_inside, used_inside):
    """The results are the same inside and outside of the inference mode, wherever the graph was built."""
    if name.startswith("set value") and built_inside and not used_inside:
        pytest.skip("PyTorch forbids writing to these tensors outside of the inference mode")
    call = {**CALLS, **CALLS_ON_EDGE_INDEX}[name]
    expected = call(_graph_in_order(order, is_undirected))
    with torch.inference_mode(built_inside):
        graph = _graph_in_order(order, is_undirected)
    with torch.inference_mode(used_inside):
        assert call(graph) == expected


@pytest.mark.parametrize("order", ["sorted", "shuffled", "new", "written"])
@pytest.mark.parametrize("name", CALLS)
def test_edge_index_that_is_a_plain_tensor(name, order):
    """A plain tensor that is assigned as edge index gives the results of a directed graph."""
    graph = _graph_in_order(order, is_undirected=False)
    expected = CALLS[name](_graph_in_order(order, is_undirected=False))
    graph.data.edge_index = graph.data.edge_index.as_tensor().clone()
    assert graph.is_directed() and not graph.is_undirected()
    assert CALLS[name](graph) == expected


@pytest.mark.parametrize("graph_class", [Graph, TemporalGraph])
@pytest.mark.parametrize("built_inside, used_inside", [(False, True), (True, False), (True, True)])
def test_to_in_inference_mode(graph_class, built_inside, used_inside):
    """The edge index stays an `EdgeIndex` with its properties, although PyG returns a plain tensor."""
    with torch.inference_mode(built_inside):
        edge_index = EdgeIndex(torch.tensor([[0, 1], [1, 0]]), sparse_size=(3, 3), is_undirected=True)
        graph = graph_class(Data(edge_index=edge_index, edge_time=torch.tensor([1, 1]), num_nodes=3))
        graph["edge_x"] = torch.zeros(2)
    before = graph.data.edge_index
    with torch.inference_mode(used_inside):
        moved = graph.to("cpu").data.edge_index
        assert isinstance(moved, EdgeIndex) and graph.is_undirected()
        assert (moved.sparse_size(), moved.sort_order) == (before.sparse_size(), before.sort_order)
        assert moved.tolist() == [[0, 1], [1, 0]]
        if used_inside:
            graph["edge_x", 0, 1] = 5.0
            assert graph["edge_x"].tolist() == [5.0, 5.0]


@pytest.mark.parametrize("change", ["assignment", "shuffle_time"])
@pytest.mark.parametrize("changed", ["copy", "original"])
@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy])
def test_new_times_of_a_copy_leave_the_other_graph_alone(duplicate, changed, change):
    """The lookups that one of the two graphs remembers stay right when the other one gets new times."""
    events = [(0, 1, 1), (1, 2, 2), (2, 3, 3)]
    graph = TemporalGraph.from_edge_list(events)
    graph["edge_x"] = torch.tensor([10, 20, 30])
    # the lookups with and without time are remembered from here on
    assert (graph["edge_x", 0, 1], graph["edge_x", 0, 1, 1]) == (10, 10)
    other = duplicate(graph)
    changing, resting = (other, graph) if changed == "copy" else (graph, other)
    if change == "assignment":
        changing["edge_time"] = torch.tensor([3, 2, 1])
    else:
        torch.manual_seed(1)
        changing.shuffle_time()
    assert set(changing.temporal_edges) != set(events)
    assert resting.temporal_edges == events and resting["edge_x"].tolist() == [10, 20, 30]
    for v, w, t in events:
        assert resting["edge_x", v, w] == resting["edge_x", v, w, t] == 10 * t
    for v, w, t in changing.temporal_edges:
        assert changing["edge_x", v, w] == changing["edge_x", v, w, t] == 10 * w
    resting["edge_x", 0, 1] = -1
    assert resting["edge_x"].tolist() == [-1, 20, 30]


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, lambda graph: pickle.loads(pickle.dumps(graph))])
def test_changes_of_a_copy_are_noticed(duplicate):
    """A copy looks at its own events."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    graph.data.edge_time[2] = 4
    graph.data.edge_time[2] = 5
    assert graph.get_batch(0, 1).temporal_edges == [("a", "b", 1)]
    other = duplicate(graph)
    other.data.edge_time[0] = 9
    assert other.get_batch(0, 1).temporal_edges == [("b", "c", 2)]

    events = [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    graph.data.edge_time[2:] = 3
    graph.data.edge_time[2:] = 4
    assert graph.to_undirected().data.num_edges == 4
    other = duplicate(graph)
    other.data.edge_time[0] = 0
    assert other.to_undirected().data.num_edges == 8


def _write_edge_index(graph):
    graph.data.edge_index[1, 1] = 2


def _write_inner_tensor(graph):
    graph.data.edge_index.as_tensor()[1, 1] = 2


def _replace_edge_index(graph):
    edge_index = graph.data.edge_index.as_tensor().clone()
    edge_index[1, 1] = 2
    graph.data.edge_index = EdgeIndex(edge_index, sparse_size=(3, 3), is_undirected=True)


@pytest.mark.parametrize("change", [_write_edge_index, _write_inner_tensor, _replace_edge_index])
def test_changes_of_the_edge_index_are_noticed(change):
    """Directions are looked at again after `edge_index` is changed without the graph seeing it."""
    events = [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    assert graph.get_window(1, 2).is_undirected()
    assert graph.to_undirected().data.num_edges == 4
    change(graph)
    window = graph.get_window(1, 2)
    assert window.is_directed()
    assert window.temporal_edges == [("a", "b", 1), ("b", "c", 1)]
    assert graph.to_undirected().data.num_edges == 8


@pytest.mark.parametrize("seed", range(5))
def test_weights_assigned_before_shuffle_time(seed):
    """Weights that are assigned to the graph under a name with the prefix `edge_` stay with their events."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    graph["edge_cost"] = torch.tensor([1.0, 2.0, 3.0])
    torch.manual_seed(seed)
    graph.shuffle_time()
    layer = MultiOrderModel.from_temporal_graph(graph, delta=1, max_order=1, weight="edge_cost").layers[1]
    expected = {("a", "b"): 1.0, ("b", "c"): 2.0, ("c", "d"): 3.0}
    assert dict(zip(layer.edges, layer.data.edge_num_walks.tolist())) == expected
    assert {(v, w): cost for (v, w, _), cost in zip(graph.temporal_edges, graph["edge_cost"].tolist())} == expected


@pytest.mark.parametrize("name", UNCLEAR)
def test_attribute_that_may_belong_to_the_events_refuses_shuffle_time(name):
    """`shuffle_time` decides about attributes without the prefix `edge_` like the assignment of new times."""
    graph = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]))
    graph[name] = UNCLEAR[name]
    before = graph.data.to_dict()
    with pytest.raises(ValueError, match=f"'{name}' has as many entries .* such as '{ADVISED[name]}'"):
        graph.shuffle_time()
    assert set(graph.data.keys()) == set(before) and all(graph.data[key] is before[key] for key in before)
    del graph.data[name]
    graph.data["edge_note"] = deque([1, 2, 3])
    with pytest.raises(ValueError, match="'edge_note' has one value per event, but a value of type deque"):
        graph.shuffle_time()
    assert graph["edge_time"] is before["edge_time"]

    # with as many nodes as events, the length does not tell
    graph = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]), num_nodes=3)
    graph[name] = UNCLEAR[name]
    torch.manual_seed(0)
    with pytest.warns(UserWarning, match=rf"'{name}' was taken for a node attribute.*\"{ADVISED[name]}\"\] = values"):
        graph.shuffle_time()
    assert graph["edge_x"].tolist() != [1, 2, 3] and graph[name] is UNCLEAR[name]


@pytest.mark.parametrize("seed", range(5))
def test_shuffle_time_sorts_the_events_with_their_values(seed):
    graph = _ring_with_attributes(False)
    events = graph.temporal_edges
    torch.manual_seed(seed)
    times = graph["edge_time"][torch.randperm(4)].tolist()
    torch.manual_seed(seed)
    graph.shuffle_time()
    order = sorted(range(4), key=times.__getitem__)  # stable
    assert graph.temporal_edges == [(*events[i][:2], times[i]) for i in order]
    assert graph._in_time_order() is graph
    for name in ("edge_tensor", "edge_tuple", "edge_series", "edge_pandas", "weight", "e_id"):
        assert list(graph[name]) == order, name

    graph = _ring_with_attributes(True)
    torch.manual_seed(seed)
    graph.shuffle_time()
    assert graph["edge_time"].tolist() == [1, 1, 2, 2, 2, 2, 4, 4]
    pairs = [{0, 1}, {1, 2}, {2, 3}, {3, 0}]
    assert [{v, w} for v, w, _ in graph.temporal_edges] == [pairs[i] for i in graph["edge_tensor"].tolist()]


@pytest.mark.parametrize("is_undirected", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_results_after_shuffle_time(seed, is_undirected):
    """A shuffled graph gives the results of a new graph with the same events in the order of time."""
    events = [("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("d", "b", 4), ("b", "a", 5), ("a", "c", 6)]
    graph = TemporalGraph.from_edge_list(events)
    if is_undirected:
        graph = graph.to_undirected()
    graph["edge_x"] = torch.arange(graph.data.num_edges)
    torch.manual_seed(seed)
    graph.shuffle_time()

    order = torch.argsort(graph["edge_time"], stable=True)
    in_time_order = [graph.temporal_edges[i] for i in order.tolist()]
    expected = TemporalGraph.from_edge_list(in_time_order, is_undirected=is_undirected)
    expected["edge_x"] = graph["edge_x"][order]

    for part, expected_part in [
        (graph.get_batch(1, 5), expected.get_batch(1, 5)),
        (graph.get_window(2, 5), expected.get_window(2, 5)),
    ]:
        assert part.temporal_edges == expected_part.temporal_edges
        assert part["edge_x"].tolist() == expected_part["edge_x"].tolist()
        assert part.is_undirected() == expected_part.is_undirected()

    event_graph, expected_event_graph = (EventGraph.from_temporal_graph(g, delta=2) for g in (graph, expected))
    assert event_graph.nodes == expected_event_graph.nodes
    assert event_graph.edges == expected_event_graph.edges
    assert event_graph["node_x"].tolist() == expected_event_graph["node_x"].tolist()

    distances, predecessors = temporal_shortest_paths(graph, delta=2)
    expected_distances, expected_predecessors = temporal_shortest_paths(expected, delta=2)
    assert np.array_equal(distances, expected_distances)
    assert np.array_equal(predecessors, expected_predecessors)


def test_shuffle_time_of_an_array():
    """Timestamps that were assigned as a numpy array can be shuffled."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    graph["edge_time"] = np.array([4, 5, 6])
    graph.shuffle_time()
    assert sorted(graph["edge_time"].tolist()) == [4, 5, 6]


def test_graph_pickled_by_an_earlier_version():
    """A graph without the names of the attributes that the constructor found can be used."""

    def load():
        graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
        graph["edge_x"] = torch.tensor([1, 2, 3])
        del graph._constructed_event_attrs
        return pickle.loads(pickle.dumps(graph))

    graph = load()
    graph.shuffle_time()
    assert sorted(graph.get_batch(0, 3)["edge_time"].tolist()) == [1, 2, 3]
    assert load().to_undirected()["edge_x"].tolist() == [1, 1, 2, 2, 3, 3]
    graph = load()
    graph["edge_time"] = torch.tensor([3, 1, 2])
    batch = graph.get_batch(0, 1)
    assert batch.temporal_edges == [("b", "c", 1)] and batch["edge_x"].tolist() == [2]


def test_to_undirected_with_unknown_times():
    """An event without a known time is a contact of its own and keeps its attributes in both directions."""
    events = [(1, 0, float("nan")), (0, 1, 1.0), (2, 1, 2.0), *[(1, 0, float("nan"))] * 2000]
    graph = TemporalGraph.from_edge_list(events)
    graph["edge_x"] = torch.arange(len(events))
    undirected = graph.to_undirected()
    assert undirected.data.num_edges == 2 * len(events)
    assert undirected["edge_x"].bincount().tolist() == [2] * len(events)


@pytest.mark.parametrize("time", [[1, 2, 3], [3, 2, 1]], ids=["sorted", "unsorted"])
@pytest.mark.parametrize(
    "value",
    [
        "abc",
        b"abc",
        dict.fromkeys("abc", 1),
        {"a", "b", "c"},
        "mail",
        7,
        torch.tensor([10, 20]),
        torch.arange(5),
        torch.arange(6).view(2, 3),
        ["x", "y"],
        np.arange(5),
    ],
    ids=[
        "same text",
        "same bytes",
        "same dict",
        "same set",
        "text",
        "number",
        "two values",
        "five values",
        "two rows",
        "list",
        "array",
    ],
)
def test_parts_keep_values_of_the_whole_graph(value, time):
    """An attribute with the prefix `edge_` that does not hold one value per event is not cut.

    A text or a dictionary is one value, also if it has as many entries as the graph has events.
    """
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    graph.data["edge_kind"] = value
    graph["edge_x"] = torch.tensor([5, 6, 7])
    graph["edge_time"] = torch.tensor(time)
    x_in_time_order = [5, 6, 7] if time == [1, 2, 3] else [7, 6, 5]
    for num_events in range(4):
        for part in (graph.get_window(1, 1 + num_events), graph.get_batch(0, num_events)):
            assert part.data.num_edges == num_events
            assert part["edge_x"].tolist() == x_in_time_order[:num_events]
            assert part.data["edge_kind"] is value


def test_batch_cuts_every_sequence_with_a_value_per_event():
    """A batch takes the values of its events also from other types that can be sliced."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    graph.data["edge_series"] = pd.Series([10, 20, 30])
    graph.data["edge_range"] = range(3)
    batch = graph.get_batch(1, 3)
    assert batch.data["edge_series"].tolist() == [20, 30]
    assert batch.data["edge_range"] == range(1, 3)


@pytest.mark.parametrize(
    "value",
    [
        pd.Series([1, 2, 3]),
        namedtuple("Record", "source year weight")("survey", 2020, 1.0),
        deque([1, 2, 3]),
        torch.eye(3).to_sparse(),
        torch.eye(3).to_sparse_csr(),
        _NamedList([1, 2, 3], "example"),
        torch.nested.nested_tensor([torch.ones(1), torch.ones(2), torch.ones(3)]),
    ],
    ids=["series", "named tuple", "deque", "sparse tensor", "sparse rows", "named list", "nested tensor"],
)
def test_values_of_other_types(value):
    """Values of other types are treated as in version 0.3.1, and no call fails that worked there.

    With as many entries as events, `to_undirected` leaves them out. Otherwise they are kept as they are.
    """
    events = [("a", "b", 1), ("b", "a", 1), ("b", "c", 2)]
    graph = TemporalGraph.from_edge_list(events)
    graph.data["edge_other"] = value
    graph["edge_x"] = torch.arange(3)
    undirected = graph.to_undirected()
    assert "edge_other" not in undirected.data and undirected["edge_x"].tolist() == [0, 0, 1, 1, 2, 2]
    graph.data.edge_time = torch.tensor([3, 2, 1])
    assert graph._in_time_order().data["edge_other"] is value

    graph = TemporalGraph.from_edge_list([*events, ("c", "d", 3)])
    graph.data["edge_other"] = value
    for part in (graph.to_undirected(), graph.get_batch(0, 3), graph.get_window(1, 3)):
        assert part.data["edge_other"] is value


@pytest.mark.parametrize("is_undirected", [False, True])
def test_attribute_with_index_in_its_name(is_undirected):
    """Two values per event follow their event, although PyG looks at the last dimension because of the name."""
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    data = Data(
        edge_index=EdgeIndex(edge_index, sparse_size=(3, 3), is_undirected=is_undirected),
        edge_time=torch.tensor([2, 2, 1, 1]),
        num_nodes=3,
        edge_pair_index=torch.tensor([[1, 10], [1, 10], [2, 20], [2, 20]]),
    )
    constructed = TemporalGraph(data)
    assigned = TemporalGraph(Data(edge_index=data.edge_index, edge_time=torch.tensor([1, 1, 2, 2]), num_nodes=3))
    assigned["edge_pair_index"] = data.edge_pair_index
    assigned["edge_time"] = data.edge_time
    for graph in (constructed, assigned):
        undirected = graph.to_undirected()
        for part in (graph, graph.get_window(0, 9), graph.get_window(1, 2), graph.get_batch(0, 3), undirected):
            nodes = [min(v, w) + 1 for v, w, _ in part.temporal_edges]
            assert part["edge_pair_index"].tolist() == [[v, 10 * v] for v in nodes]
    assert constructed["edge_pair_index"][:, 0].tolist() == [2, 2, 1, 1]


@pytest.mark.parametrize("is_undirected", [False, True])
def test_to_undirected_drops_graph_attributes(is_undirected):
    """Attributes of the graph are not kept, whatever their shape and whether both directions exist already."""
    events = [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2), ("a", "c", 3), ("c", "a", 3)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=is_undirected)
    graph["edge_x"] = torch.arange(6)
    graph["node_x"] = torch.arange(3)
    graph["pair_index"] = torch.arange(12).view(2, 6)
    graph["params"] = torch.arange(6)
    graph["name"] = "example"
    graph.data["edge_pair_index"] = torch.arange(12).view(2, 6)
    graph.data["edge_kind"] = "mail"

    undirected = graph.to_undirected()
    assert set(undirected.data.keys()) == {
        "edge_index", "edge_time", "num_nodes", "edge_x", "node_x", "edge_pair_index", "edge_kind"
    }  # fmt: skip
    assert undirected.data.num_edges == (6 if is_undirected else 12)
    # the columns of `edge_pair_index` follow the events, like the values of `edge_x`
    assert undirected["edge_pair_index"].tolist() == [undirected["edge_x"].tolist(), (undirected["edge_x"] + 6).tolist()]
    assert undirected["edge_kind"] == "mail"
    if is_undirected:
        assert undirected.temporal_edges == graph.temporal_edges
        assert undirected["edge_x"].tolist() == [0, 1, 2, 3, 4, 5]
        # the copy does not share the values of the events
        undirected["edge_x", "a", "b", 1] = 9
        assert graph["edge_x"].tolist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("in_place", [False, True])
def test_set_attribute_after_changes_past_the_graph(in_place):
    """Single values are written at the current timestamps, also if these were written into `data` past the graph."""

    def set_time(graph, time):
        if in_place:
            graph.data.edge_time[:] = torch.tensor(time)
        else:
            graph.data.edge_time = torch.tensor(time)

    events = [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    graph["edge_x"] = torch.zeros(4)
    graph["edge_x", "a", "b"] = 1
    set_time(graph, [5, 5, 6, 6])
    graph["edge_x", "a", "b"] = 7
    assert graph["edge_x"].tolist() == [7, 7, 0, 0]

    # the value does not reach the other contact of the two nodes
    events = [("a", "b", 1), ("b", "a", 1), ("a", "b", 2), ("b", "a", 2)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    graph["edge_x"] = torch.zeros(4)
    graph["edge_x", "a", "b"] = 1
    set_time(graph, [2, 2, 1, 1])
    graph["edge_x", "a", "b"] = 9
    assert graph["edge_x"].tolist() == [0, 0, 9, 9]

    # nor the other self-loop of a node
    graph = TemporalGraph.from_edge_list([("a", "a", 1), ("a", "a", 2)], is_undirected=True)
    graph["edge_x"] = torch.zeros(2)
    graph["edge_x", "a", "a"] = 1
    set_time(graph, [2, 1])
    graph["edge_x", "a", "a"] = 9
    assert graph["edge_x"].tolist() == [0, 9]


@pytest.mark.parametrize("duplicate", [lambda graph: graph, copy.deepcopy])
def test_events_at_changed_times(duplicate):
    """The key with a time finds the events at the current timestamps for reading and for writing."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 2)])
    graph["edge_x"] = torch.zeros(2)
    graph["edge_x", "a", "b", 1] = 3
    assert graph["edge_x", "a", "b", 1] == 3
    graph = duplicate(graph)
    graph.data.edge_time = torch.tensor([5, 6])
    assert graph["edge_x", "a", "b", 5] == 3
    graph["edge_x", "a", "b", 5] = 7
    assert graph["edge_x"].tolist() == [7, 0]
    graph.data.edge_time[0] = 8
    assert graph["edge_x", "a", "b", 8] == 7
    for time in (1, 5):
        with pytest.raises(KeyError):
            graph["edge_x", "a", "b", time]
        with pytest.raises(KeyError):
            graph["edge_x", "a", "b", time] = 1
    # the two events exchange their timestamps
    graph.data.edge_time = torch.tensor([6, 8])
    graph["edge_x", "a", "b", 8] = 4
    assert graph["edge_x"].tolist() == [7, 4]
    assert graph["edge_x", "a", "b", 6] == 7
    # an edge index that is a tensor of PyTorch can be read as well
    graph.data.edge_index = torch.tensor([[1, 0], [0, 1]])
    assert graph["edge_x", "b", "a", 6] == 7


def test_equal_events_at_changed_times():
    """Reading takes the last of several equal events, and each position is compared with its current time."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 1)])
    graph["edge_x"] = torch.tensor([10, 20])
    assert graph["edge_x", "a", "b", 1] == 20
    # one of the two events moves to another time
    graph.data.edge_time[1] = 9
    assert graph["edge_x", "a", "b", 1] == 10
    graph["edge_x", "a", "b", 1] = 5
    assert graph["edge_x"].tolist() == [5, 20]
    assert graph["edge_x", "a", "b", graph.data.edge_time[1]] == 20


def test_assignment_keeps_the_mapping_of_the_events():
    """The positions of the opposite direction are not added to those that the mapping holds."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 1)], is_undirected=True)
    graph["edge_x"] = torch.zeros(2)
    graph["edge_x", "a", "b", 1] = 5
    graph["edge_x"] = torch.tensor([10, 20])
    assert graph["edge_x", "a", "b", 1] == 10
    assert graph["edge_x", "b", "a", 1] == 20


@pytest.mark.parametrize("time", [10**20, -(10**20), 2**64, 2.5, float("nan")])
@pytest.mark.parametrize("times", [[1, 2], [1.0, 2.0], [1, 1e20]], ids=["integers", "decimals", "large"])
def test_event_at_a_time_without_event(times, time):
    """A time that no event has raises a KeyError, also if no tensor can hold it."""
    graph = TemporalGraph.from_edge_list([("a", "b", times[0]), ("b", "c", times[1])])
    graph["edge_x"] = torch.zeros(2)
    with pytest.raises(KeyError) as error:
        graph["edge_x", "a", "b", time]
    assert error.value.args[0][:2] == (0, 1)
    with pytest.raises(KeyError, match="There is no event from 'a' to 'b' at time"):
        graph["edge_x", "a", "b", time] = 1.0
    assert graph["edge_x"].tolist() == [0, 0]
    # the event at the large time is found
    if times[1] == 1e20:
        graph["edge_x", "b", "c", 10**20] = 3.0
        assert graph["edge_x", "b", "c", 1e20] == 3


def test_single_events_in_inference_mode():
    """Events are found and missed in the inference mode as outside of it, also after their times changed."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
    graph["edge_x"] = torch.tensor([10, 20])
    with torch.inference_mode():
        assert graph["edge_x", "a", "b", 1] == 10
        with pytest.raises(KeyError):
            graph["edge_x", "a", "b", 5]
        graph.data.edge_time = torch.tensor([5, 6])
        assert graph["edge_x", "a", "b", 5] == 10
        with pytest.raises(KeyError):
            graph["edge_x", "a", "b", 1]


@pytest.mark.parametrize(
    "times, dtype",
    [
        ([2**60 + 1, 2**60 + 3], torch.int64),
        ([2**60 + 1, 2.0, 3], torch.int64),
        # the first whole numbers that a floating-point number cannot hold
        ([2**53 + 1, 2.0], torch.int64),
        ([-(2**53) - 1, 2.0], torch.int64),
        # nanoseconds since 1970, and a whole number that is written with a decimal point
        ([1735500000000000001, 1735500000000000002, 0.0], torch.int64),
        ([2**63 - 1, 2.0], torch.int64),
        ([2**63 - 400, 2.0, -(2**63)], torch.int64),
        # integers cannot hold this number
        ([1, 1e19], torch.float64),
        ([1, 3, 1e19], torch.float64),
    ],
)
@pytest.mark.parametrize("nodes", ["text", "integers"])
def test_from_edge_list_keeps_large_timestamps(nodes, times, dtype):
    """Integers that a floating-point number cannot hold stay exact, also next to a floating-point number."""
    node = (lambda i: f"v{i}") if nodes == "text" else (lambda i: i)
    graph = TemporalGraph.from_edge_list([(node(i), node(i + 1), time) for i, time in enumerate(times)])
    assert graph.data.edge_time.dtype == dtype
    assert graph.data.edge_time.tolist() == sorted(times)


def test_from_edge_list_with_unsigned_integers():
    """Whole numbers from 2**63 on do not become negative if numpy holds them as unsigned integers."""
    events = [(np.uint64(0), np.uint64(1), 2**63), (np.uint64(1), np.uint64(2), 2**63 + 4096)]
    graph = TemporalGraph.from_edge_list(events)
    assert graph.data.edge_time.dtype == torch.float64
    assert graph.data.edge_time.tolist() == [2.0**63, 2.0**63 + 4096]


def test_sum_of_static_graphs_keeps_times_of_nodes():
    """The attribute `time` with one value per node is not sorted like the edges, also with fewer edges than nodes."""

    def graph(edge_index, time):
        return Graph(Data(edge_index=torch.tensor(edge_index), time=torch.tensor(time), num_nodes=4))

    total = graph([[1, 0], [2, 1]], [1, 2, 3, 4]) + graph([[0], [2]], [5, 6, 7, 8])
    assert total.data.edge_index.tolist() == [[0, 0, 1], [1, 2, 2]]
    assert total["time"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("num_events", [2, 3])
@pytest.mark.parametrize("name, sorted_dim", [("pair_index", 1), ("edge_pair_index", 1), ("pairs", 0), ("edge_pairs", 0)])
def test_constructor_sorts_values_in_the_dimension_of_the_events(name, sorted_dim, num_events):
    # PyG joins an attribute along its last dimension if its name contains "index", so the events are there, also
    # if there are as many rows as events. With the prefix `edge_` an attribute has one row per event if it can.
    time = torch.tensor([3, 1, 2][:num_events])
    values = torch.stack([time, 10 * time]) if sorted_dim == 1 else torch.stack([time, 10 * time], dim=1)
    if name == "edge_pair_index" and num_events == 2:
        # two rows and two events: the prefix decides, as in `Graph`
        values, sorted_dim = values.t(), 0
    # four nodes, so that the number of values cannot be taken for the number of nodes
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]])[:, :num_events], edge_time=time, num_nodes=4)
    data[name] = values
    t = TemporalGraph(data)
    times = t.data.edge_time.tolist()
    assert times == sorted(times)
    expected = torch.tensor([times, [10 * time for time in times]])
    assert t[name].tolist() == (expected if sorted_dim == 1 else expected.t()).tolist()


def _graph_with(times, name, values, num_nodes=6):
    """Return a temporal graph with one event per timestamp, in the given order, and an attribute."""
    num_events = len(times)
    edge_index = torch.stack([torch.arange(num_events), torch.arange(1, num_events + 1)]) % num_nodes
    return TemporalGraph(Data(edge_index=edge_index, edge_time=torch.tensor(times), num_nodes=num_nodes, **{name: values}))


def _columns(times):
    """Return values with one column per event, which name the timestamp of the event."""
    return torch.tensor([list(times), [10 * time for time in times]])


@pytest.mark.parametrize("shape", [(2, 3), (5, 3), (2, 2, 3), (3, 2, 3)])
@pytest.mark.parametrize("as_array", [False, True])
@pytest.mark.parametrize("name", ["pair_index", "face"])
def test_constructor_sorts_columns_of_any_shape(name, shape, as_array):
    # PyG joins `face` along its last dimension as well
    values = torch.arange(torch.Size(shape).numel()).reshape(shape)
    t = _graph_with([3, 1, 2], name, values.numpy() if as_array else values)
    assert t[name].tolist() == values[..., [1, 2, 0]].tolist()


def test_node_pairs_that_are_no_events_stay_as_they_are():
    # two events and three node pairs: the two rows are the sources and the targets, as in `Graph`
    pairs = torch.tensor([[0, 0, 0], [1, 2, 3]])
    t = _graph_with([3, 1], "edge_label_index", pairs)
    assert t["edge_label_index"].tolist() == pairs.tolist()
    assert t.get_batch(0, 1)["edge_label_index"].tolist() == pairs.tolist()
    assert t.get_window(3, 4)["edge_label_index"].tolist() == pairs.tolist()
    assert t.to_undirected()["edge_label_index"].tolist() == pairs.tolist()
    t["edge_time"] = torch.tensor([2, 1])
    assert t._in_time_order()["edge_label_index"].tolist() == pairs.tolist()


def test_node_pairs_of_two_events_are_sorted_as_columns():
    t = _graph_with([3, 1], "edge_label_index", torch.tensor([[0, 1], [2, 3]]))
    assert t["edge_label_index"].tolist() == [[1, 0], [3, 2]]


@pytest.mark.parametrize("name, num_events", [("pair_index", 2), ("pair_index", 3), ("edge_pair_index", 3), ("edge_pair_index", 4)])
def test_values_in_columns_follow_new_times(name, num_events):
    times = list(range(1, num_events + 1))
    t = _graph_with(times, name, _columns(times))
    t["edge_time"] = torch.tensor(times[::-1])
    assert t._in_time_order()[name].tolist() == _columns(times[::-1]).tolist()
    # the events are the nodes of the event graph
    name_in_event_graph = name.replace("edge_", "node_")
    assert EventGraph.from_temporal_graph(t).data[name_in_event_graph].tolist() == _columns(times[::-1]).tolist()


@pytest.mark.parametrize("times", [[1, 2, 3, 4, 5], [5, 3, 1, 2, 4]])
def test_windows_and_batches_cut_values_in_columns(times):
    t = _graph_with([1, 2, 3, 4, 5], "edge_pair_index", _columns(times))
    # the new timestamps and the columns belong to the events in the same order
    t["edge_time"] = torch.tensor(times)
    assert t.get_batch(1, 4)["edge_pair_index"].tolist() == _columns([2, 3, 4]).tolist()
    assert t.get_window(2, 5)["edge_pair_index"].tolist() == _columns([2, 3, 4]).tolist()
    assert t.get_window(3, 4)["edge_pair_index"].tolist() == _columns([3]).tolist()
    assert t.get_window(7, 9)["edge_pair_index"].tolist() == [[], []]
    # two events and two rows: the columns are still the events
    assert t.get_batch(0, 2)["edge_pair_index"].tolist() == _columns([1, 2]).tolist()
    assert t.get_window(4, 6)["edge_pair_index"].tolist() == _columns([4, 5]).tolist()


def test_to_undirected_repeats_values_in_columns():
    undirected = _graph_with([3, 1, 2], "edge_pair_index", _columns([3, 1, 2])).to_undirected()
    assert undirected.data.edge_time.tolist() == [1, 1, 2, 2, 3, 3]
    assert undirected["edge_pair_index"].tolist() == _columns([1, 1, 2, 2, 3, 3]).tolist()


@pytest.mark.parametrize("as_array", [False, True])
def test_parts_cut_the_last_dimension_of_values_with_three_dimensions(as_array):
    values = torch.arange(2 * 5 * 3).reshape(2, 5, 3)
    t = _graph_with([1, 2, 3], "edge_pair_index", values.numpy() if as_array else values)
    assert t.get_batch(1, 3)["edge_pair_index"].tolist() == values[..., 1:].tolist()
    assert t.get_window(1, 2)["edge_pair_index"].tolist() == values[..., :1].tolist()
    assert t.to_undirected()["edge_pair_index"].tolist() == values[..., [0, 0, 1, 1, 2, 2]].tolist()


def test_window_keeps_the_order_of_simultaneous_events_for_values_in_columns():
    # three rows, so that the window of four events cannot take the rows for the events
    values = torch.tensor([[1, 2, 3, 4], [10, 20, 30, 40], [0, 0, 0, 0]])
    t = _graph_with([1, 2, 3, 4], "edge_pair_index", values)
    t["edge_time"] = torch.tensor([5, 5, 5, 1])
    window = t.get_window(1, 6)
    assert window.data.edge_index[0].tolist() == [3, 0, 1, 2]
    assert window["edge_pair_index"].tolist() == values[:, [3, 0, 1, 2]].tolist()


@pytest.mark.parametrize("num_columns", [2, 3, 4])
def test_window_of_two_events_keeps_the_rows_of_three_events_with_their_events(num_columns):
    # Three rows of an `edge_label_index` belong to the three events. The window has two of these rows, which
    # the constructor would take for the sources and the targets of node pairs.
    t = _graph_with([1, 2, 3], "edge_x", torch.tensor([10, 20, 30]))
    t["edge_label_index"] = t["edge_x"][:, None] + torch.arange(num_columns)
    t["edge_time"] = torch.tensor([3, 2, 1])
    window = t.get_window(2, 4)
    assert window.data.edge_time.tolist() == [2, 3]
    assert window["edge_x"].tolist() == [20, 10]
    assert window["edge_label_index"].tolist() == (window["edge_x"][:, None] + torch.arange(num_columns)).tolist()


def test_sparse_values_follow_the_events():
    # the constructor sorts them, so they also follow new timestamps
    t = _graph_with([3, 1, 2], "edge_sparse", torch.tensor([[3, 0], [0, 1], [2, 2]]).to_sparse())
    assert t["edge_sparse"].to_dense().tolist() == [[0, 1], [2, 2], [3, 0]]
    t["edge_time"] = torch.tensor([3, 2, 1])
    assert t._in_time_order()["edge_sparse"].to_dense().tolist() == [[3, 0], [2, 2], [0, 1]]


def test_sparse_matrix_of_the_nodes_stays_as_it_is():
    # PyG joins a sparse matrix whose name contains "adj" along both dimensions, so it has no dimension of events
    matrix = torch.eye(4).to_sparse()
    t = _graph_with([3, 1], "edge_adj", matrix, num_nodes=4)
    assert t.data.edge_time.tolist() == [1, 3]
    assert t.data["edge_adj"].to_dense().tolist() == torch.eye(4).tolist()
    static = Graph(Data(edge_index=torch.tensor([[1, 0], [0, 1]]), num_nodes=4, adj=matrix))
    assert static.data["adj"].to_dense().tolist() == torch.eye(4).tolist()


@pytest.mark.parametrize("value", [Pair(5, 7), torch.Size([5, 7])], ids=["named tuple", "size"])
def test_constructor_keeps_other_kinds_of_tuples(value):
    # two entries and two events, but such a tuple is one value
    assert _graph_with([3, 1], "span", value)["span"] == value


def test_attribute_deleted_after_construction():
    t = _graph_with([1, 2, 3], "weight", torch.tensor([1, 2, 3]))
    del t.data["weight"]
    t["edge_time"] = torch.tensor([3, 2, 1])
    assert t.get_batch(0, 3).temporal_edges == [(2, 3, 1), (1, 2, 2), (0, 1, 3)]
    assert t.to_undirected().num_events == 6


class _DataWithOwnRule(Data):
    """Data whose rule for joining objects knows no dimension for the timestamps."""

    def __cat_dim__(self, key, value, *args, **kwargs):
        return None if key == "edge_time" else super().__cat_dim__(key, value, *args, **kwargs)


def test_timestamps_are_sorted_whatever_the_rule_of_the_data_object():
    data = _DataWithOwnRule(edge_index=torch.tensor([[0, 1], [1, 2]]), edge_time=torch.tensor([3, 1]), num_nodes=4)
    assert TemporalGraph(data).temporal_edges == [(1, 2, 1), (0, 1, 3)]


def test_constructor_sorts_the_columns_of_a_square_sparse_tensor():
    values = torch.arange(1, 10).reshape(3, 3)
    t = _graph_with([3, 1, 2], "pair_index", values.to_sparse())
    assert t["pair_index"].to_dense().tolist() == values[:, [1, 2, 0]].tolist()


def test_constructor_sorts_a_subclass_of_list_and_keeps_the_object():
    t = _graph_with([3, 1, 2], "edge_note", _NamedList(["c", "a", "b"], "notes"))
    assert type(t["edge_note"]) is _NamedList
    assert (t["edge_note"], t["edge_note"].name) == (["a", "b", "c"], "notes")
    # it follows new timestamps like a list
    t["edge_time"] = torch.tensor([2, 3, 1])
    assert t._in_time_order()["edge_note"] == ["c", "a", "b"]


def test_constructor_does_not_change_a_subclass_of_list():
    notes = _NamedList(["c", "a", "b"], "notes")
    _graph_with([3, 1, 2], "edge_note", notes)
    assert notes == ["c", "a", "b"]


def test_list_that_cannot_be_changed():
    """The names of a pandas index are a subclass of list that refuses new entries."""
    names = pd.MultiIndex.from_tuples([(1, 2, 3)], names=["c", "a", "b"]).names
    t = _graph_with([3, 1, 2], "edge_note", names)
    assert type(t["edge_note"]) is type(names)
    assert list(t["edge_note"]) == ["a", "b", "c"]
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]), num_nodes=5, edge_note=names)
    notes = Graph(data).to_undirected()["edge_note"]
    assert type(notes) is type(names)
    assert sorted(notes) == ["a", "a", "b", "b", "c", "c"]


def test_subclass_of_list_with_a_value_computed_from_its_entries():
    class Total(list):
        def __init__(self, values=()):
            super().__init__(values)
            self.total = sum(self)

    data = Data(edge_index=torch.tensor([[0, 1], [1, 2]]), num_nodes=4, edge_note=Total([1, 2]))
    assert Graph(data).to_undirected()["edge_note"].total == 6


def test_subclass_of_list_whose_constructor_does_not_take_the_entries():
    class Limited(list):
        def __init__(self, limit=0):
            super().__init__()
            self.limit = limit

    notes = Limited(5)
    notes.extend(["c", "a", "b"])
    t = _graph_with([3, 1, 2], "edge_note", notes)
    assert type(t["edge_note"]) is Limited
    assert (t["edge_note"], t["edge_note"].limit) == (["a", "b", "c"], 5)
    assert notes == ["c", "a", "b"]


def test_static_graph_repeats_a_subclass_of_list_in_to_undirected():
    data = Data(edge_index=torch.tensor([[0, 1], [1, 2]]), num_nodes=4, edge_note=_NamedList(["a", "b"], "notes"))
    notes = Graph(data).to_undirected()["edge_note"]
    assert type(notes) is _NamedList and notes.name == "notes"
    assert sorted(notes) == ["a", "a", "b", "b"]


def test_value_of_the_graph_in_place_of_the_values_of_the_events():
    t = _graph_with([1, 2, 3], "edge_note", torch.tensor([1, 2, 3]))
    t.data["edge_note"] = "a text"
    t["edge_time"] = torch.tensor([3, 2, 1])
    assert t.get_batch(0, 2)["edge_note"] == "a text"


def test_nested_tensor_in_place_of_the_values_of_the_events():
    t = _graph_with([1, 2, 3], "edge_note", torch.tensor([1, 2, 3]))
    value = torch.nested.nested_tensor([torch.ones(1), torch.ones(2), torch.ones(3)])
    t.data["edge_note"] = value
    t.data.edge_time = torch.tensor([3, 2, 1])
    assert t._in_time_order().data["edge_note"] is value


def test_node_pairs_in_place_of_pairs_of_two_events():
    pairs = torch.tensor([[1, 2, 3], [4, 5, 6]])
    t = _graph_with([1, 2], "edge_label_index", pairs[:, :2])
    t.data["edge_label_index"] = pairs
    t["edge_time"] = torch.tensor([2, 1])
    assert t.get_batch(0, 2)["edge_label_index"].tolist() == pairs.tolist()


@pytest.mark.parametrize(
    "value",
    [pd.Series([1, 2, 3]), range(3), deque([1, 2, 3]), torch.eye(3).to_sparse_csr()],
    ids=["series", "range", "deque", "sparse rows"],
)
def test_value_of_another_type_in_place_of_the_values_of_the_events(value):
    """After a write into the data object, a value that the graph cannot sort is left alone and no call fails."""
    t = _graph_with([1, 2, 3], "edge_note", torch.tensor([1, 2, 3]))
    t.data["edge_note"] = value
    t.data.edge_time = torch.tensor([3, 2, 1])
    assert t._in_time_order().data["edge_note"] is value
    assert MultiOrderModel.from_temporal_graph(t, delta=1, max_order=1).layers[1].n == t.n
    if not isinstance(value, torch.Tensor):
        # the event graph constructs a temporal graph, which refuses this sparse tensor
        assert EventGraph.from_temporal_graph(t, delta=1).n == 3


@pytest.mark.parametrize("values, expected", [(["a", "b", "c"], ["c", "b"]), (["a"], ["a"])])
def test_subclass_of_list_in_place_of_the_values_of_the_events(values, expected):
    # with one entry per event it is sorted like a list; with another number of entries it is a value of the graph
    t = _graph_with([1, 2, 3], "edge_note", torch.tensor([1, 2, 3]))
    t.data["edge_note"] = _NamedList(values, "note")
    t["edge_time"] = torch.tensor([3, 2, 1])
    assert t.get_batch(0, 2)["edge_note"] == expected


def test_values_of_nodes_are_not_sorted_with_the_events():
    """A list with one value per node stays as it is, also if the graph has as many events as nodes."""
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
    data = Data(edge_index=edge_index, edge_time=torch.tensor([3, 1, 2]), num_nodes=3, node_l=["a", "b", "c"])
    graph = TemporalGraph(data)
    assert graph.data.edge_time.tolist() == [1, 2, 3]
    assert graph["node_l"] == ["a", "b", "c"]


def test_tuple_with_a_value_per_event():
    """A tuple is cut, sorted and repeated like a list."""
    parts = {}
    for sequence in (list, tuple):
        graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
        graph.data["edge_name"] = sequence(["x", "y", "z"])
        graph["edge_time"] = torch.tensor([3, 1, 2])
        parts[sequence] = [
            part.data["edge_name"] for part in (graph.get_batch(0, 2), graph.get_window(2, 4), graph.to_undirected())
        ]
    assert parts[tuple] == [("y", "z"), ("z", "x"), ("y", "y", "z", "z", "x", "x")]
    assert parts[list] == [list(part) for part in parts[tuple]]


def test_values_given_to_the_constructor_follow_their_events():
    """An attribute without a prefix that the constructor took for values of the events is moved with them."""
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    data = Data(edge_index=edge_index, edge_time=torch.tensor([1, 2, 3]), weight=torch.tensor([10, 20, 30]), num_nodes=4)
    graph = TemporalGraph(data)
    graph["edge_time"] = torch.tensor([3, 2, 1])
    assert graph._in_time_order().data["weight"].tolist() == [30, 20, 10]
    assert EventGraph.from_temporal_graph(graph, delta=1).data["weight"].tolist() == [30, 20, 10]


def test_static_graph_of_directions_at_different_times():
    """The static graph of an undirected graph is undirected, whatever the times of the two directions.

    A time window looks at the times, so it is directed, and so is its static graph.
    """
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 2)], is_undirected=True)
    static = graph.to_time_aggregated_graph()
    assert static.is_undirected() and static.m == 1
    # windows with both directions and with one of them
    for end, number in ((3, 2), (2, 1)):
        static = graph.get_window(1, end).to_time_aggregated_graph()
        assert static.is_directed() and static.m == number


def test_other_calls_with_an_edge_index_that_is_a_plain_tensor():
    """Moving the graph and counting its edges accept a plain tensor as edge index."""
    graph = _graph_in_order("new", is_undirected=False)
    expected = _part(graph.get_window(1, 5))
    graph.data.edge_index = graph.data.edge_index.as_tensor().clone()
    assert _part(graph.to("cpu").get_window(1, 5)) == expected
    assert not isinstance(graph.data.edge_index, EdgeIndex)

    static = Graph.from_edge_list([("a", "b"), ("b", "c"), ("a", "b")])
    expected = static.to_weighted_graph()
    static.data.edge_index = static.data.edge_index.as_tensor().clone()
    weighted = static.to_weighted_graph()
    assert weighted.data.edge_index.tolist() == expected.data.edge_index.tolist()
    assert weighted["edge_weight"].tolist() == expected["edge_weight"].tolist() == [2, 1]


def test_str(simple_temporal_graph):
    assert str(simple_temporal_graph)


def test_time_helpers_of_pyg_are_not_used(monkeypatch):
    """The library orders and selects the events itself, because the helpers of PyG look for one fixed name."""

    def refuse(*args, **kwargs):
        raise AssertionError("a time helper of PyG was called")

    for name in ("is_sorted_by_time", "sort_by_time", "up_to", "snapshot"):
        monkeypatch.setattr(Data, name, refuse)
    t = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    # a write past the graph leaves the events in another order than that of time
    t.data.edge_time[0] = 5
    assert t.get_batch(0, 2).temporal_edges == [("b", "c", 2), ("c", "d", 3)]
    assert t.get_window(3, 6).temporal_edges == [("c", "d", 3), ("a", "b", 5)]
    assert EventGraph.from_temporal_graph(t, delta=1).edges == [("b->c@2", "c->d@3")]
    model = MultiOrderModel.from_temporal_graph(t, delta=1, max_order=2)
    assert model.layers[2].edges == [(("b", "c"), ("c", "d"))]


def _without_events():
    return TemporalGraph.from_edge_list([], mapping=IndexMap(["a", "b", "c"]))


@pytest.mark.parametrize("name", ["start_time", "end_time"])
def test_graph_without_events_has_no_first_and_last_time(name):
    with pytest.raises(ValueError, match=f"has no events, so it has no `{name}`"):
        getattr(_without_events(), name)


@pytest.mark.parametrize(
    "build",
    [
        _without_events,
        lambda: _without_events().to_undirected(),
        lambda: TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)]).get_window(5, 6),
    ],
    ids=["no events", "undirected", "window"],
)
def test_graph_without_events_can_be_printed(build):
    """The line has no first and last time. A graph with events shows them."""
    assert str(build()).splitlines()[0] == "Temporal Graph with 3 nodes, 0 unique edges and 0 events"
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 4), ("a", "b", 2)])
    assert str(graph).splitlines()[0] == "Temporal Graph with 2 nodes, 2 unique edges and 3 events in [1, 4]"


def _data(**attributes):
    return Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]), num_nodes=3, **attributes)


@pytest.mark.parametrize(
    "names, message",
    [
        (["time"], r"`edge_time`, but the data has them in `time`. Use Data\(edge_index=..., edge_time=data.time\)"),
        ([], "`edge_time`, which the data does not have"),
        (["edge_time", "time"], "attributes `edge_time` and `time`.*Remove `time`"),
    ],
)
def test_constructor_needs_the_times_under_their_name(names, message):
    data = _data(**{name: torch.tensor([3, 1, 2]) for name in names})
    with pytest.raises(ValueError, match=message):
        TemporalGraph(data)


def test_edge_attrs_lists_the_times():
    graph = TemporalGraph(_data(edge_time=torch.tensor([3, 1, 2]), edge_x=torch.tensor([30, 10, 20])))
    for g in (graph, graph.get_window(1, 3), graph.get_batch(0, 2), graph.to_undirected(), graph + graph):
        assert sorted(g.edge_attrs()) == ["edge_time", "edge_x"]
        assert g["edge_x"].tolist() == [10 * time for time in g["edge_time"].tolist()]
        assert [time for _, _, time in g.temporal_edges] == g["edge_time"].tolist() == g.data.edge_time.tolist()
        assert "time" not in g.data
    assert graph["edge_time", 0, 1] == 3 and graph["edge_time", 1, 2, 1] == 1


TIMES = [
    (torch.tensor([3, 1, 2], dtype=torch.int32), torch.int32),
    (torch.tensor([3, 1, 2], dtype=torch.float32), torch.float32),
    (np.array([3, 1, 2], dtype=np.int32), torch.int32),
    (np.array([2, 1, 3], dtype=np.float32)[::-1], torch.float32),
    ([3, 1, 2], torch.int64),
    ((3, 1, 2), torch.int64),
    ([3.0, 1.0, 2.0], torch.float64),
]


@pytest.mark.parametrize("values, dtype", TIMES)
def test_times_can_be_a_tensor_an_array_or_a_list(values, dtype):
    """The times are stored as a tensor of the same type; the numbers of a list have double precision."""
    constructed = TemporalGraph(_data(edge_time=values))
    assert constructed.temporal_edges == [(1, 2, 1), (2, 0, 2), (0, 1, 3)]
    assigned = TemporalGraph(_data(edge_time=[1, 2, 3]))
    assigned["edge_time"] = values
    assert assigned.get_batch(0, 3).temporal_edges == [(1, 2, 1), (2, 0, 2), (0, 1, 3)]
    for graph in (constructed, assigned):
        assert isinstance(graph.data.edge_time, torch.Tensor)
        assert graph.data.edge_time.dtype == dtype and graph.data.edge_time.device == graph.device


@pytest.mark.parametrize(
    "values",
    [torch.tensor([[1], [2], [3]]), torch.tensor(1), np.array([[1, 2, 3]]), [[1], [2], [3]], 5, ["x", "y", "z"], None],
    ids=["column", "number", "row", "lists", "int", "text", "None"],
)
def test_times_that_are_not_one_dimensional_numbers_are_refused(values):
    if values is not None:
        with pytest.raises(ValueError, match="`edge_time` must be .*one-dimensional"):
            TemporalGraph(_data(edge_time=values))
    graph = TemporalGraph(_data(edge_time=[1, 2, 3]))
    with pytest.raises(ValueError, match="`edge_time` must be .*one-dimensional"):
        graph["edge_time"] = values
    assert graph["edge_time"].tolist() == [1, 2, 3]


@pytest.mark.parametrize("key", ["time", ("time", 0), ("time", 0, 1), ("time", 0, 1, 1)])
def test_name_time_is_refused(key):
    """The error names `edge_time`, for reading and for setting, and nothing is stored."""
    graph = TemporalGraph(_data(edge_time=[1, 2, 3]))
    with pytest.raises(KeyError, match="no attribute `time`.*`edge_time`"):
        graph[key]
    with pytest.raises(KeyError, match="no attribute `time`.*`edge_time`"):
        graph[key] = torch.tensor([4, 5, 6])
    assert "time" not in graph.data and graph["edge_time"].tolist() == [1, 2, 3]


@pytest.mark.parametrize("key", [("edge_time", "a", "b"), ("edge_time", "a", "b", 1), ("edge_time", "a", "c", 9)])
@pytest.mark.parametrize("is_undirected", [False, True])
def test_time_of_a_single_event_cannot_be_assigned(key, is_undirected):
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 1), ("a", "a", 2)], is_undirected=is_undirected)
    with pytest.raises(ValueError, match=r'only as a whole.*t\["edge_time"\] = values'):
        graph[key] = 5
    assert graph.temporal_edges == [("a", "b", 1), ("b", "a", 1), ("a", "a", 2)]


def test_time_of_a_single_event_can_be_read():
    """The time is read like the value of every other edge attribute."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 3), ("b", "c", 2)])
    graph["edge_x"] = graph["edge_time"].clone()
    for key in [("a", "b"), ("b", "c"), ("a", "b", 1), ("a", "b", 3)]:
        assert graph[("edge_time", *key)] == graph[("edge_x", *key)]
    assert graph["edge_time", "a", "b", 1] == 1 and graph["edge_time", "b", "c"] == 2
    for key in [("b", "a"), ("a", "b", 2)]:
        with pytest.raises(KeyError):
            graph[("edge_time", *key)]


@pytest.mark.parametrize(
    "times, split",
    [
        ([1, 1, 2, 3, 3, 4], "'a' to 'b' at time 1 .* times 2 and 3"),
        ([5, 5, 6, 6, 7, 8], "'b' to 'c' at time 2 .* times 7 and 8"),
        # every event would have a reverse event, but of another contact
        ([5, 6, 6, 5, 7, 7], "'a' to 'b' at time 1 .* times 5 and 6"),
        ([5.0, float("nan"), 6.0, 6.0, 7.0, 7.0], "'a' to 'b' at time 1 .* times 5.0 and nan"),
    ],
)
def test_two_times_for_one_contact_are_refused(times, split):
    """The contacts are those of the graph before the assignment, and nothing is changed."""
    events = [("a", "b", 1), ("a", "b", 1), ("b", "a", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2)]
    # the first event from a to b and the first one from b to a are one contact
    times = [times[i] for i in (0, 2, 1, 3, 4, 5)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    graph["edge_x"] = torch.arange(6)
    before = graph.data.edge_time
    with pytest.raises(ValueError, match=f"`edge_time` split a contact.*{split}"):
        graph["edge_time"] = times
    assert graph.data.edge_time is before and graph["edge_x"].tolist() == list(range(6))
    # a directed graph has no contacts
    graph = TemporalGraph.from_edge_list(events)
    graph["edge_time"] = times
    assert graph.num_events == 6


def test_one_time_for_both_events_of_a_contact():
    """Unknown times count as equal. A self-loop, or an event without a reverse event, is a contact of its own."""
    events = [("a", "b", 1.0), ("b", "a", 1.0), ("c", "c", 2.0), ("b", "c", 3.0)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    graph["edge_time"] = [2.0, 2.0, 3.0, 4.0]
    assert [time for _, _, time in graph.temporal_edges] == [2.0, 2.0, 3.0, 4.0]
    graph["edge_time"] = [5.0, 5.0, 6.0, float("nan")]
    assert graph["edge_time"][:3].tolist() == [5.0, 5.0, 6.0]
    graph = TemporalGraph.from_edge_list(events[:3], is_undirected=True)
    graph["edge_time"] = [float("nan"), float("nan"), 6.0]
    assert sorted(graph["edge_time"].isnan().tolist()) == [False, True, True]


@pytest.mark.parametrize("position, event", [(0, "'a' to 'b' at time 7"), (1, "'a' to 'b' at time 1")])
def test_times_changed_in_the_stored_tensor_do_not_split_a_contact(position, event):
    """The write has already changed the time that tells which events are a contact, so the result is checked."""
    events = [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2), ("c", "c", 3)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    times = graph["edge_time"]
    times[position] = 7
    split = rf"`edge_time` split a contact.* from {event} .*no reverse event.*\.clone\(\)"
    with pytest.raises(ValueError, match=split):
        graph["edge_time"] = times
    # the same change for both events is right, and so is a changed copy
    times[:2] = 7
    graph["edge_time"] = times
    assert Counter(graph.temporal_edges) == Counter([("a", "b", 7), ("b", "a", 7), *events[2:]])
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    times = graph["edge_time"].clone()
    times[position] = 7
    with pytest.raises(ValueError, match="`edge_time` split a contact.* times "):
        graph["edge_time"] = times
    assert graph.temporal_edges == events


def test_times_in_the_stored_tensor_without_a_reverse_event_or_unknown():
    """The result is not checked where an event has no reverse event or where a time is unknown."""
    events = [("a", "b", 1.0), ("b", "a", 1.0), ("b", "c", 2.0)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    times = graph["edge_time"]
    times[0] = 0.5
    graph["edge_time"] = times
    assert graph.temporal_edges == [("a", "b", 0.5), *events[1:]]
    # an unknown time leaves one event of its contact without a counterpart
    graph = TemporalGraph.from_edge_list(events[:2], is_undirected=True)
    times = graph["edge_time"]
    times[1] = float("nan")
    graph["edge_time"] = times
    assert graph["edge_time"].isnan().tolist() == [False, True]
    # it does not hide the other contacts
    events = [("a", "b", 1.0), ("b", "a", 1.0), ("b", "c", 2.0), ("c", "b", 2.0)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    times = graph["edge_time"]
    times[2:] = float("nan")
    times[0] = 0.5
    with pytest.raises(ValueError, match="`edge_time` split a contact.* from 'a' to 'b' at time 0.5"):
        graph["edge_time"] = times


UNPAIRED_EVENTS = {
    "other times": [("a", "b", 1), ("b", "a", 2), ("b", "c", 3), ("c", "b", 4)],
    "one contact and two events": [("a", "b", 1), ("b", "a", 1), ("b", "c", 3), ("c", "b", 4)],
    "event without a reverse event": [("a", "b", 1), ("b", "a", 2), ("b", "c", 3)],
}


@pytest.mark.parametrize("change", ["same", "shift", "other", "in place", "shuffle"])
@pytest.mark.parametrize("events", UNPAIRED_EVENTS.values(), ids=UNPAIRED_EVENTS)
def test_new_times_of_an_undirected_graph_whose_events_are_not_paired(events, change):
    """The events never had a reverse event at the same time, so new times cannot take it from them."""
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    times = graph["edge_time"].clone()
    if change == "shuffle":
        torch.manual_seed(1)
        graph.shuffle_time()
        assert sorted((v, w) for v, w, _ in graph.temporal_edges) == sorted((v, w) for v, w, _ in events)
        assert set(graph["edge_time"].tolist()) <= set(times.tolist())
    else:
        if change == "shift":
            times += 10
        elif change == "other":
            times = torch.tensor([5, 5, 7, 8]) if events[1][2] == 1 else torch.tensor([8, 7, 6, 5])[: len(events)]
        elif change == "in place":
            times = graph["edge_time"]
            times[0] = 9
        expected = [(v, w, t) for (v, w, _), t in zip(events, times.tolist())]
        graph["edge_time"] = times
        assert graph.temporal_edges == sorted(expected, key=lambda event: event[2])
    assert graph.is_undirected()


def test_events_are_paired_by_new_times():
    """The times that were set last tell whether the graph has contacts that a changed tensor can split."""

    def change_in_place(graph):
        times = graph["edge_time"]
        times[0] = 9
        graph["edge_time"] = times

    events = UNPAIRED_EVENTS["other times"]
    for times in ([1, 1, 2, 2], [2, 2, 1, 1]):
        graph = TemporalGraph.from_edge_list(events, is_undirected=True)
        graph["edge_time"] = times
        for same in (graph, copy.copy(graph), copy.deepcopy(graph), graph.get_window(0, 9), graph.to_undirected()):
            with pytest.raises(ValueError, match="would have no reverse event at the same time"):
                change_in_place(copy.deepcopy(same))
    # a graph that was pickled by an earlier version does not know it until its times are set
    del graph._has_paired_events
    change_in_place(graph)
    assert graph.temporal_edges == [("c", "b", 1), ("a", "b", 2), ("b", "a", 2), ("b", "c", 9)]
    graph["edge_time"] = [1, 2, 2, 1]
    with pytest.raises(ValueError, match="would have no reverse event at the same time"):
        change_in_place(graph)


def test_contact_whose_stored_time_is_unknown_gets_any_times():
    """Two unknown times do not tell that the events are one contact, also if the graph has other contacts."""
    nan = float("nan")
    events = [("a", "b", 1.0), ("b", "a", 1.0), ("b", "c", nan), ("c", "b", nan)]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    # a write into the stored tensor is still found
    times = graph["edge_time"]
    times[0] = 0.5
    with pytest.raises(ValueError, match="from 'a' to 'b' at time 0.5 would have no reverse event"):
        graph["edge_time"] = times
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    graph["edge_time"] = [1.0, 1.0, 3.0, 2.0]
    assert graph.temporal_edges == [("a", "b", 1.0), ("b", "a", 1.0), ("c", "b", 2.0), ("b", "c", 3.0)]


def test_unknown_time_of_the_only_event_without_a_reverse_event():
    """The other events have a reverse event, but not at the same time, and the graph as a whole is not paired."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1.0), ("b", "a", 2.0), ("b", "c", 3.0)], is_undirected=True)
    graph["edge_time"] = [1.0, 2.0, float("nan")]
    assert graph.temporal_edges[:2] == [("a", "b", 1.0), ("b", "a", 2.0)]
    # the time was unknown before
    events = [("a", "b", 1.0), ("b", "a", 1.0), ("b", "c", float("nan"))]
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    times = graph["edge_time"]
    times[1] = 2.0
    graph["edge_time"] = times
    assert graph.temporal_edges[:2] == [("a", "b", 1.0), ("b", "a", 2.0)]


def _ring_with_attributes(is_undirected, **attributes):
    """Return a graph with four contacts, more nodes than events, and edge attributes that name the contact."""
    contacts = [(0, 1, 1), (1, 2, 2), (2, 3, 2), (3, 0, 4)]
    events = [event for v, w, t in contacts for event in ([(v, w, t), (w, v, t)] if is_undirected else [(v, w, t)])]
    number = torch.tensor([i for i in range(4) for _ in range(1 + is_undirected)])
    edge_index = EdgeIndex(torch.tensor(events).t()[:2].contiguous(), sparse_size=(9, 9), is_undirected=is_undirected)
    data = Data(edge_index=edge_index, edge_time=torch.tensor(events)[:, 2], num_nodes=9, weight=number.double())
    graph = TemporalGraph(data)
    graph["edge_tensor"] = number.clone()
    graph["edge_rows"] = torch.stack([number, 10 * number], dim=1)
    graph.data["edge_pair_index"] = torch.stack([number, 10 * number, 5 * number])
    graph["e_id"] = number.clone()
    graph.data["edge_array"] = np.array(list("abcd"))[number.numpy()]
    graph.data["edge_list"] = [f"contact {i}" for i in number.tolist()]
    graph.data["edge_tuple"] = tuple(number.tolist())
    graph.data["edge_series"] = pd.Series(number.numpy(), name="number")
    graph.data["edge_labels"] = pd.Series(number.numpy(), index=[f"row {i}" for i in number.tolist()])
    graph.data["edge_pandas"] = pd.Index(number.numpy())
    graph.data["edge_table"] = pd.DataFrame({"number": number.numpy()})
    graph.data["edge_named_list"] = _NamedList(number.tolist(), "numbers")
    graph.data["edge_sparse"] = torch.eye(4)[number].to_sparse()
    return graph


@pytest.mark.parametrize("is_undirected", [False, True])
def test_new_times_sort_the_events_with_their_values(is_undirected):
    """The assignment sorts events and values at once, and simultaneous events keep their order."""
    graph = _ring_with_attributes(is_undirected)
    graph["node_x"] = torch.arange(9)
    graph["params"] = torch.arange(5)
    graph.data["edge_kind"] = "contact"
    untouched = {name: graph[name] for name in ("node_x", "params", "edge_kind")}
    stored = {name: graph[name] for name in ("edge_tensor", "edge_array", "edge_list")}
    before = copy.deepcopy(stored)
    data, repeat = graph.data, 1 + is_undirected
    assert graph["edge_tensor", 0, 1] == 0 and len(graph.tedge_to_index) == 4 * repeat  # creates the mappings

    times = [7, 5, 9, 5]
    graph["edge_time"] = torch.tensor(times).repeat_interleave(repeat)
    order = [i for i in (1, 3, 0, 2) for _ in range(repeat)]
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    expected = [(*(pairs[i] if j % repeat == 0 else pairs[i][::-1]), times[i]) for j, i in enumerate(order)]
    assert graph.data is data and graph.is_undirected() == is_undirected
    assert graph.temporal_edges == expected and graph["edge_time"].tolist() == sorted(times * repeat)
    for name in ("edge_tensor", "weight", "e_id", "edge_tuple", "edge_series", "edge_labels", "edge_pandas"):
        assert list(graph[name]) == order, name
    assert graph["edge_table"]["number"].tolist() == order
    assert (graph["edge_named_list"], graph["edge_named_list"].name) == (order, "numbers")
    assert graph["edge_rows"].tolist() == [[i, 10 * i] for i in order]
    assert graph["edge_pair_index"].tolist() == [order, [10 * i for i in order], [5 * i for i in order]]
    assert graph["edge_array"].tolist() == ["abcd"[i] for i in order]
    assert graph["edge_list"] == [f"contact {i}" for i in order]
    assert graph["edge_labels"].index.tolist() == [f"row {i}" for i in order]
    assert graph["edge_sparse"].to_dense().tolist() == torch.eye(4)[order].tolist()
    assert all(graph[name] is value for name, value in untouched.items())
    # the values of the caller are not changed
    assert all(np.array_equal(stored[name], before[name]) for name in stored)
    # single events are found at their new positions, also in a series whose labels are the positions
    for v, w, t in expected:
        contact = pairs.index((v, w) if (v, w) in pairs else (w, v))
        for name in ("edge_tensor", "edge_series"):
            assert graph[name, v, w] == graph[name, v, w, t] == contact


@pytest.mark.parametrize("times", [[2, 3, 3, 8], [8, 3, 3, 2]], ids=["sorted", "unsorted"])
@pytest.mark.parametrize("sequence", [torch.tensor, np.array])
def test_graph_keeps_a_copy_of_new_times(times, sequence):
    """The graph never shares the values of the caller, whether it has to sort the events or not."""
    graph = _ring_with_attributes(False)
    assert graph["edge_tensor", 0, 1, 1] == 0  # creates the mapping of the previous timestamps
    values = sequence(times)
    graph["edge_time"] = values
    values[0] = 100
    assert graph["edge_time"].tolist() == [2, 3, 3, 8]
    values = graph.data.edge_time
    graph["edge_time"] = values
    values[0] = 100
    assert graph["edge_time"].tolist() == [2, 3, 3, 8]
    assert set(graph.tedge_to_index) == set(graph.temporal_edges)
    with pytest.raises(KeyError):
        graph["edge_tensor", 0, 1, 1]


def test_direct_write_of_times_is_not_sorted():
    graph = _ring_with_attributes(True)
    graph.data.edge_time = torch.arange(8).flip(0)
    assert graph["edge_time"].tolist() == list(range(8))[::-1]
    assert graph["edge_tensor"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


@pytest.mark.parametrize("times", [[4, 5, 6], [6, 5, 4]], ids=["sorted", "unsorted"])
@pytest.mark.parametrize(
    "value",
    [range(3), deque([1, 2, 3]), torch.eye(3).to_sparse_csr(), torch.nested.nested_tensor([torch.ones(1)] * 3)],
    ids=["range", "deque", "sparse rows", "nested tensor"],
)
def test_values_that_cannot_be_sorted_refuse_new_times(value, times):
    graph = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]))
    graph.data["edge_note"] = value
    before = graph.data.to_dict()
    with pytest.raises(ValueError, match="'edge_note' has one value per event, but .* cannot be put into the order"):
        graph["edge_time"] = times
    assert set(graph.data.keys()) == set(before) and all(graph.data[name] is before[name] for name in before)
    # with another number of entries, or as the value of a single event, there is nothing to sort
    for other in (_graph_with([1, 2], "edge_x", [1, 2]), _graph_with([1], "edge_x", [1])):
        other.data["edge_note"] = value if other.num_events == 2 else deque([1])
        other["edge_time"] = times[: other.num_events]
        assert other.start_time == min(times[: other.num_events])


@pytest.mark.parametrize("times", [[4, 5, 6], [6, 5, 4]], ids=["sorted", "unsorted"])
@pytest.mark.parametrize("name", UNCLEAR)
def test_attribute_that_may_belong_to_the_events_refuses_new_times(name, times):
    """The length fits the events, but the library cannot know. The error says what to write."""
    graph = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]))
    graph[name] = UNCLEAR[name]
    before = graph.data.to_dict()
    with pytest.raises(ValueError, match=f"'{name}' has as many entries .* such as '{ADVISED[name]}'.*del t.data"):
        graph["edge_time"] = times
    assert set(graph.data.keys()) == set(before) and all(graph.data[key] is before[key] for key in before)
    # any name with the prefix will do, and columns stay columns if the name contains "index"
    graph.data[f"edge_{name}"] = graph.data[name]
    del graph.data[name]
    graph["edge_time"] = times
    assert graph["edge_time"].tolist() == [4, 5, 6]
    order = [0, 1, 2] if times == [4, 5, 6] else [2, 1, 0]
    values = np.array(UNCLEAR[name])
    expected = values[:, order] if name == "pair_index" else values[order]
    assert np.array_equal(np.array(graph[f"edge_{name}"]), expected)


@pytest.mark.parametrize("name", UNCLEAR)
def test_advice_for_an_attribute_that_may_belong_to_the_events(name):
    """The graph accepts what the error recommends, and the values then move with their events, also in a sum."""
    graph = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]))
    graph[name] = UNCLEAR[name]
    advice = f"a tensor, a numpy array or a list with one entry or row per event .* '{ADVISED[name]}'. Then, .* remove '{name}'"
    with pytest.raises(ValueError, match=advice):
        graph["edge_time"] = [6, 5, 4]
    # one column per event has to become one row per event
    rows = graph[name].T if name == "pair_index" else graph[name]
    graph[ADVISED[name]] = rows
    del graph.data[name]
    graph["edge_time"] = [6, 5, 4]
    assert graph["edge_x"].tolist() == [3, 2, 1]
    assert np.array_equal(np.array(graph[ADVISED[name]]), np.array(rows)[::-1])
    if not isinstance(rows, np.ndarray):  # PyG joins no arrays
        total = graph + graph
        assert total["edge_x"].tolist() == [3, 3, 2, 2, 1, 1]
        assert np.array_equal(np.array(total[ADVISED[name]]), np.array(rows)[::-1].repeat(2, axis=0))


@pytest.mark.parametrize(
    "name, advised",
    [
        ("label_index", "edge_label_values"),
        ("index", "edge_values"),
        ("label", "edge_label_values"),
        ("count", "edge_count_values"),
        ("weight", "edge_weight_values"),
        ("time", "edge_time_values"),
        ("size", "edge_size_values"),
        ("color", "edge_color_values"),
        ("opacity", "edge_opacity_values"),
        ("image", "edge_image_values"),
        ("sequence", "edge_sequence_values"),
        ("delta", "edge_delta_values"),
        ("first_order_node", "edge_first_order_node_values"),
        ("num_walks", "edge_num_walks_values"),
        ("time_index", "edge_time_values"),
        ("cost_indexes", "edge_cost_values"),
        ("cost", "edge_cost"),
    ],
)
def test_advice_names_no_attribute_with_a_special_meaning(name, advised):
    """Two rows of an `edge_label_index` are sources and targets, for example, so its columns would move."""
    graph = _graph_with([1, 2], "edge_x", torch.tensor([1, 2]))
    rows = torch.tensor([[1, 2, 3], [4, 5, 6]])
    graph.data[name] = rows  # the graph itself refuses the name `time`
    with pytest.raises(ValueError, match=f"prefix 'edge_', such as '{advised}'. Then"):
        graph["edge_time"] = [6, 5]
    graph[advised] = rows
    del graph.data[name]
    graph["edge_time"] = [6, 5]
    assert graph["edge_x"].tolist() == [2, 1] and graph[advised].tolist() == [[4, 5, 6], [1, 2, 3]]
    # the event graph refuses names that would become one of its own node attributes
    event_graph = EventGraph.from_temporal_graph(graph)
    assert event_graph[advised.replace("edge_", "node_", 1)].tolist() == [[4, 5, 6], [1, 2, 3]]
    aggregated = graph.to_time_aggregated_graph(edge_reduce={advised: "sum"})
    assert aggregated[advised].tolist() == rows.tolist() and aggregated["edge_count"].tolist() == [1, 1]
    assert (graph + graph)[advised].tolist() == [[4, 5, 6], [4, 5, 6], [1, 2, 3], [1, 2, 3]]


def test_advice_names_no_attribute_that_a_plot_draws():
    """The values would change the plot, for example as the widths of the edges."""
    graph = _graph_with([1, 2, 3], "edge_x", torch.arange(3))
    expected = NetworkPlot(graph, layout=None)
    for name in [*expected.attributes, "weight"]:
        graph.data[name] = torch.tensor([100, 5000, 20])
        with pytest.raises(ValueError, match=f"'{name}' has as many entries") as error:
            graph["edge_time"] = [6, 5, 4]
        advised = str(error.value).partition("such as '")[2].partition("'")[0]
        graph[advised] = graph.data[name]
        del graph.data[name]
    assert {f"edge_{name}_values" for name in ("color", "size", "opacity", "image", "weight")} <= {*graph.edge_attrs()}
    for plot in (NetworkPlot(graph, layout=None), NetworkPlot(graph.to_time_aggregated_graph(), layout=None)):
        pd.testing.assert_frame_equal(plot.data["edges"], expected.data["edges"])
    graph["edge_size"] = graph["edge_size_values"]
    assert NetworkPlot(graph, layout=None).data["edges"]["size"].tolist() == [100, 5000, 20]


@pytest.mark.parametrize("name", [*UNCLEAR, "index", "label", "label_index", "weight", "time", "size"])
def test_warnings_advise_the_same_name_as_the_error(name):
    """The values move with the events if they are stored as the warning says, before new times or a sum."""
    values = UNCLEAR.get(name, torch.tensor([1.0, 2.0, 3.0]))
    refused = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]))
    refused.data[name] = values
    with pytest.raises(ValueError) as error:
        refused["edge_time"] = [6, 5, 4]
    advised = str(error.value).partition("such as '")[2].partition("'")[0]
    assert advised.startswith("edge_") and "index" not in advised

    def graphs():
        """Return two graphs with three nodes and three events, which hold the values."""
        graphs = [_graph_with(times, "edge_x", torch.tensor([1, 2, 3]), num_nodes=3) for times in ([4, 5, 6], [1, 2, 3])]
        for graph, letters in zip(graphs, ("abc", "def")):
            graph.mapping = IndexMap(list(letters))
            graph.data[name] = values
        return graphs

    first, second = graphs()
    with pytest.warns(UserWarning, match=f"'{name}' was taken for a node attribute and not sorted") as caught:
        first["edge_time"] = [9, 8, 7]
    first, second = graphs()
    has_columns = name == "pair_index"
    # PyG joins no arrays, it joins columns if the name contains "index", and it takes a list for values of the edges
    warns_in_sum = isinstance(values, torch.Tensor) and (values.dim() == 1 or has_columns) and name != "time"
    if warns_in_sum:
        with pytest.warns(UserWarning, match=f"'{name}' was taken for a node attribute and not sorted") as caught_in_sum:
            first + second
        caught = [*caught, *caught_in_sum]
    assert len(caught) == 1 + warns_in_sum
    for warning in caught:
        assert "with one entry or row per event under a name with the prefix 'edge_'" in str(warning.message)
        assert f't["{advised}"] = values' in str(warning.message)

    rows = values.T if has_columns else values
    for graph in (first, second):
        graph[advised] = rows
        del graph.data[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        if isinstance(rows, (torch.Tensor, list)):
            assert np.array_equal(np.array((first + second)[advised]), np.concatenate([rows, rows]))
        first["edge_time"] = [9, 8, 7]
    assert np.array_equal(np.array(first[advised]), np.array(rows)[::-1])


@pytest.mark.parametrize("container", [torch.tensor, np.array, list])
def test_advice_for_values_that_cannot_be_sorted(container):
    graph = _graph_with([1, 2, 3], "edge_note", deque([1, 2, 3]))
    with pytest.raises(ValueError, match="Store it as a dense tensor, a numpy array or a list, or remove it"):
        graph["edge_time"] = [6, 5, 4]
    graph["edge_note"] = container(list(graph["edge_note"]))
    graph["edge_time"] = [6, 5, 4]
    assert list(graph["edge_note"]) == [3, 2, 1]


def test_rows_in_an_attribute_that_the_constructor_gets():
    """The constructor sees no values of the events in the rows if the name contains "index"."""
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    columns, rows = torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[1, 2], [3, 4], [5, 6]])
    graph = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.arange(3), num_nodes=5, pair_index=rows))
    with pytest.raises(ValueError, match="'pair_index' has as many entries"):
        graph["edge_time"] = [6, 5, 4]
    assert graph["edge_time"].tolist() == [0, 1, 2]
    # columns that it took for values of the events move, but not if rows replace them
    graph = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.arange(3), num_nodes=5, pair_index=columns))
    graph["edge_time"] = [6, 5, 4]
    assert graph["pair_index"].tolist() == [[3, 2, 1], [6, 5, 4]]
    graph["pair_index"] = rows
    with pytest.raises(ValueError, match="'pair_index' has as many entries"):
        graph["edge_time"] = [6, 5, 4]
    assert graph["pair_index"] is rows


@pytest.mark.parametrize("name", UNCLEAR)
def test_attribute_of_a_graph_with_as_many_nodes_as_events_stays(name):
    """The length does not tell nodes and events apart, so the attribute stays where it is, with a warning."""
    graph = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]), num_nodes=3)
    graph[name] = UNCLEAR[name]
    graph["x"] = torch.tensor([7, 8, 9])  # PyG uses this name for the nodes
    with warnings.catch_warnings():
        # nothing is moved, so there is nothing to warn about
        warnings.simplefilter("error")
        graph["edge_time"] = [4, 5, 6]
    with pytest.warns(UserWarning, match=f"'{name}' was taken for a node attribute") as caught:
        graph["edge_time"] = [6, 5, 4]
    assert len(caught) == 1 and caught[0].filename == __file__
    assert graph["edge_x"].tolist() == [3, 2, 1] and graph["x"].tolist() == [7, 8, 9]
    assert graph[name] is UNCLEAR[name]


def test_node_attribute_whose_name_contains_index_gives_no_warning():
    """The prefix `node_` says that the rows belong to the nodes, also if there are as many nodes as events."""
    rows = torch.tensor([[1, 2], [3, 4], [5, 6]])
    graph = _graph_with([1, 2, 3], "edge_x", torch.tensor([1, 2, 3]), num_nodes=3)
    graph["node_index"] = rows
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph["edge_time"] = [6, 5, 4]
    assert graph["edge_x"].tolist() == [3, 2, 1] and graph["node_index"] is rows


@pytest.mark.parametrize("value", ["abc", {"a": 1, "b": 2, "c": 3}, Pair(5, 7), 3, torch.arange(5)])
def test_values_of_the_whole_graph_allow_new_times(value):
    """A text, a dictionary or a named tuple is one value, whatever its length."""
    graph = _graph_with([1, 2] if isinstance(value, tuple) else [1, 2, 3], "span", value)
    graph["edge_time"] = [6, 5, 4][: graph.num_events]
    assert graph["span"] is value


def test_new_times_of_one_event_and_of_no_event():
    graph = _graph_with([1], "edge_x", torch.tensor([10]))
    graph["cost"] = torch.tensor([5.0])
    graph["edge_time"] = [7]
    assert graph.temporal_edges == [(0, 1, 7)] and graph["cost"].tolist() == [5.0]
    for is_undirected in (False, True):
        edge_index = EdgeIndex(torch.empty((2, 0), dtype=torch.long), sparse_size=(3, 3), is_undirected=is_undirected)
        graph = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.empty(0), num_nodes=3))
        graph["names"] = []
        graph["edge_time"] = torch.empty(0, dtype=torch.long)
        assert graph.temporal_edges == [] and graph["edge_time"].dtype == torch.long
        assert graph.is_undirected() == is_undirected


def test_static_graph_can_have_an_attribute_time():
    graph = Graph.from_edge_list([("a", "b"), ("b", "c")])
    graph["time"] = torch.tensor([5, 6])
    assert graph["time"].tolist() == [5, 6]


VALUES_OF_THE_GRAPH = {
    "title": "abc",
    "meta": {"a": 1, "b": 2, "c": 3},
    "year": 2020,
    "y": torch.tensor([1.0, 2.0]),
    "names": ["r", "s"],
    "pair": Pair(5, 7),
    "x": torch.arange(5.0),
    "pos": np.zeros((5, 2)),
}


@pytest.mark.parametrize("num_events", [0, 1, 3, 4])
def test_part_of_the_events_has_all_nodes(num_events):
    """PyG would take the number of nodes from an attribute such as `node_x` or `x`."""
    graph = _graph_with(list(range(num_events)), "node_x", torch.arange(3), num_nodes=7)
    for part in (graph.get_window(0, 9), graph.get_batch(0, num_events), graph.get_window(0, 2).get_window(0, 1)):
        assert part.n == part.data.num_nodes == part.data["num_nodes"] == 7


def test_attributes_that_belong_to_the_whole_graph():
    """An attribute without a prefix belongs to the events only if it has one value for each of them."""
    values = {**VALUES_OF_THE_GRAPH, "cost": torch.arange(3), "pair_index": torch.zeros(2, 3), "e_id": torch.arange(3)}

    def names(num_events, num_nodes):
        graph = _graph_with(list(range(num_events)), "edge_x", torch.arange(num_events), num_nodes)
        for name, value in values.items():
            graph.data[name] = value
        return {name for name in graph.data.keys() if name not in ("edge_index", "edge_time", "edge_x", "num_nodes")
                and graph._is_value_of_graph(name)}  # fmt: skip

    assert names(3, 5) == set(VALUES_OF_THE_GRAPH)
    # as many nodes as events, or at most one event: the length does not say that the values belong to the events
    assert names(3, 3) == names(1, 5) == names(0, 5) == set(values) - {"e_id"}


def test_attribute_that_the_constructor_sorted_belongs_to_the_events():
    """The constructor sorts this list with the events, although the graph has as many nodes as events."""
    graph = _graph_with([3, 1, 2], "cost", [30, 10, 20], num_nodes=3)
    assert graph["cost"] == [10, 20, 30] and not graph._is_value_of_graph("cost")
    graph.data["cost"] = "high"
    assert graph._is_value_of_graph("cost")


def _graph_with_values(num_events=6, num_nodes=5):
    """Return a graph with values of the whole graph, some of which have as many entries as a part has events."""
    graph = _graph_with(list(range(num_events)), "edge_x", torch.arange(num_events), num_nodes)
    for name, value in VALUES_OF_THE_GRAPH.items():
        graph.data[name] = value
    return graph


def _assert_values_of_graph(graph, left_out=()):
    """Check that the graph shares the values of the whole graph."""
    assert all(graph.data[name] is value for name, value in VALUES_OF_THE_GRAPH.items())
    assert not any(name in graph.data for name in left_out)


@pytest.mark.parametrize("num_nodes", [5, 9])
def test_parts_keep_attributes_without_a_prefix(num_nodes):
    """The content of a window does not depend on the number of its events. All lengths from 0 to 6 occur."""
    graph = _graph_with_values(num_nodes=num_nodes)
    graph.data["cost"] = torch.arange(6.0)
    graph.data["pair_index"] = torch.zeros(2, 6)
    graph["codes"] = list("abcdef")
    graph["e_id"] = torch.arange(6)
    left_out = ("cost", "pair_index", "codes", "e_id")
    for num_events in range(7):
        for part in (graph.get_window(0, num_events), graph.get_batch(0, num_events)):
            assert part.num_events == num_events and part.n == num_nodes
            assert part["edge_x"].tolist() == list(range(num_events))
            _assert_values_of_graph(part, left_out)
            # a value is recognised again, whatever the number of events in between
            for smaller in (part.get_window(0, 2), part.get_batch(0, 1), part.get_window(3, 5).get_batch(0, 9)):
                _assert_values_of_graph(smaller, left_out)


def test_parts_keep_values_in_a_graph_with_as_many_nodes_as_events():
    """The length does not say that the values belong to the events, so they are kept with all entries."""
    graph = _graph_with([3, 1, 2], "cost", torch.tensor([30, 10, 20]), num_nodes=3)
    graph["x"] = torch.arange(3)
    graph["e_id"] = torch.arange(3)
    for part in (graph.get_window(1, 3), graph.get_batch(0, 3), graph.get_batch(1, 2).get_batch(0, 1)):
        assert part["cost"] is graph["cost"] and part["x"] is graph["x"] and "e_id" not in part.data


@pytest.mark.parametrize("num_events", [0, 1])
def test_parts_of_a_graph_with_at_most_one_event_keep_attributes_without_a_prefix(num_events):
    graph = _graph_with_values(num_events)
    graph["cost"] = torch.ones(num_events)
    graph["e_id"] = torch.arange(num_events)
    for part in (graph.get_window(0, 9), graph.get_window(5, 9), graph.get_batch(0, 1)):
        _assert_values_of_graph(part, ("e_id",))
        assert part["cost"] is graph["cost"]
    # the constructor sorts a value of one event, which says nothing about the value
    assert _graph_with([4], "y", torch.tensor([7.0])).get_window(4, 5)["y"].tolist() == [7.0]


def test_values_that_the_constructor_sorted_are_left_out_of_parts():
    graph = _graph_with([3, 1, 2], "cost", torch.tensor([30, 10, 20]))
    assert "cost" not in graph.get_window(1, 3).data and "cost" not in graph.get_batch(0, 2).data
    # the sum of graphs with as many events as nodes knows that these are values of the events
    total = _graph_with([1, 2], "cost", torch.tensor([1, 2])) + _graph_with([3, 4], "cost", torch.tensor([3, 4]))
    assert total["cost"].tolist() == [1, 2, 3, 4] and "cost" not in total.get_batch(0, 3).data


def test_parts_of_events_in_another_order_keep_values_of_the_whole_graph():
    """Times that are written into the data object make `get_batch` use a sorted copy of the graph."""
    graph = _graph_with_values().get_batch(0, 5)
    graph.data.edge_time = torch.tensor([5, 4, 3, 2, 1])
    for part in (graph.get_batch(0, 2), graph.get_window(1, 3)):
        assert part["edge_x"].tolist() == [4, 3]
        _assert_values_of_graph(part)


def test_new_value_in_place_of_a_value_of_the_whole_graph():
    """The library knows only the value that it copied. The length decides about a value that replaces it."""
    window = _graph_with_values().get_window(0, 2)
    window["y"] = torch.tensor([3.0, 4.0])
    window["names"] = ["r", "s", "t"]
    part = window.get_window(0, 1)
    assert "y" not in part.data and part["names"] is window["names"]
    assert "y" in _graph_with_values().get_window(0, 2).get_window(0, 1).data


@pytest.mark.parametrize(
    "duplicate",
    [
        lambda graph: graph.to("cpu"),
        copy.copy,
        copy.deepcopy,
        lambda graph: pickle.loads(pickle.dumps(graph)),
        lambda graph: EventGraph.from_temporal_graph(graph).to_temporal_graph(),
    ],
    ids=["moved", "copy", "deepcopy", "pickle", "event graph"],
)
def test_copy_of_a_window_knows_the_values_of_the_whole_graph(duplicate):
    window = duplicate(_graph_with_values().get_window(0, 2))
    assert window.get_window(0, 1)["y"].tolist() == [1.0, 2.0]


def test_moved_window_knows_the_values_of_the_whole_graph():
    graph = _graph_with_values()
    window, other = graph.get_window(0, 2), graph.get_window(0, 2)
    window["names"] = ["t", "u"]
    window.to("meta")
    assert window["y"].device.type == "meta" and window._is_value_of_graph("y")
    assert not window._is_value_of_graph("names")
    # the other window of the same graph is not changed
    assert other["y"] is graph["y"] and other._is_value_of_graph("y")


def test_window_with_values_of_the_whole_graph_allows_new_times():
    """The values are known not to belong to the events, so they stay, without an error or a warning."""
    for num_events in (2, 5):
        window = _graph_with_values().get_window(0, num_events)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            window["edge_time"] = list(range(num_events))[::-1]
            window.shuffle_time()
        assert sorted(window["edge_x"].tolist()) == list(range(num_events))
        _assert_values_of_graph(window)


def test_parts_of_an_undirected_graph_keep_values_of_the_whole_graph():
    graph = _graph_with_values(3).to_undirected()
    for name, value in VALUES_OF_THE_GRAPH.items():
        graph.data[name] = value
    window = graph.get_window(0, 1)
    assert window.is_undirected() and window.num_events == 2
    _assert_values_of_graph(window)
    _assert_values_of_graph(window.get_batch(0, 1))


def test_parts_keep_a_value_with_the_name_of_a_property_of_pyg():
    graph = _graph_with([1, 2, 3], "edge_x", torch.arange(3))
    graph.data["num_edges"] = 42
    window = graph.get_window(1, 3)
    assert window.data["num_edges"] == 42 and window.num_events == 2 and window["edge_x"].tolist() == [0, 1]
    assert window.get_window(1, 2).num_events == 1


def _pairs(graph, name):
    """Return the value of an edge attribute for each pair of nodes, and check that there is one edge per pair."""
    values = graph.data[name]
    edges = graph.edges
    assert len(set(edges)) == len(edges) == len(values) and graph.data.edge_index.tolist() == _sorted_columns(graph)
    return dict(zip(edges, values if isinstance(values, (list, tuple)) else values.tolist()))


def _sorted_columns(graph):
    """Return the edge index with its columns sorted by source and then by target."""
    columns = sorted(graph.data.edge_index.t().tolist())
    return [[v for v, _ in columns], [w for _, w in columns]]


def _repeated_events():
    """Return a graph in which some pairs have several events, whose values are not in the order of the times."""
    events = [("b", "a", 1), ("a", "c", 2), ("a", "b", 3), ("a", "b", 5), ("a", "c", 6), ("a", "b", 8), ("c", "c", 9)]
    graph = TemporalGraph.from_edge_list(events, mapping=IndexMap(["a", "b", "c", "d", "e"]))
    graph["edge_weight"] = torch.tensor([1.0, 7.0, 4.0, 2.0, 5.0, 6.0, 3.0])
    return graph


def test_time_aggregated_graph_counts_the_events_of_each_pair():
    graph = _repeated_events()
    graph["node_x"] = torch.arange(5)
    with pytest.warns(UserWarning):
        static = graph.to_time_aggregated_graph()
    assert type(static) is Graph and static.is_directed()
    assert (static.n, static.nodes, static.m) == (5, ["a", "b", "c", "d", "e"], 4)
    assert static.mapping is graph.mapping and static["node_x"] is graph["node_x"]
    assert _pairs(static, "edge_count") == {("a", "b"): 3, ("a", "c"): 2, ("b", "a"): 1, ("c", "c"): 1}
    assert static["edge_count"].dtype == torch.int64
    assert static.edge_attrs() == ["edge_count"]
    assert static.degrees(mode="out", edge_attr="edge_count") == {"a": 5, "b": 1, "c": 1, "d": 0, "e": 0}


def test_time_aggregated_graph_of_an_undirected_graph():
    """Each direction carries the number of contacts, and a self-loop is stored once."""
    static = TemporalGraph.from_edge_list(
        [("a", "b", 1), ("b", "a", 1), ("a", "b", 2), ("b", "a", 2), ("c", "c", 3)], is_undirected=True
    ).to_time_aggregated_graph()
    assert static.is_undirected() and static.m == 2
    assert _pairs(static, "edge_count") == {("a", "b"): 2, ("b", "a"): 2, ("c", "c"): 1}


@pytest.mark.parametrize(
    "events, counts, is_undirected",
    [
        ([("a", "b", 1), ("b", "a", 2)], [1, 1], True),
        ([("a", "b", 1), ("a", "b", 2), ("b", "a", 2)], [2, 1], False),
        ([("a", "b", 1)], [1], False),
    ],
    ids=["different times", "different numbers", "one direction"],
)
def test_direction_of_the_time_aggregated_graph(events, counts, is_undirected):
    """Both directions of every pair must exist equally often, whatever their times."""
    graph = TemporalGraph.from_edge_list(events, is_undirected=True)
    static = graph.to_time_aggregated_graph()
    assert static.is_undirected() == is_undirected and static["edge_count"].tolist() == counts
    assert not TemporalGraph.from_edge_list(events).to_time_aggregated_graph().is_undirected()


@pytest.mark.parametrize(
    "rule, expected",
    [
        ("sum", [12.0, 12.0, 1.0, 3.0]),
        ("mean", [4.0, 6.0, 1.0, 3.0]),
        ("min", [2.0, 5.0, 1.0, 3.0]),
        ("max", [6.0, 7.0, 1.0, 3.0]),
        ("mul", [48.0, 35.0, 1.0, 3.0]),
        ("first", [4.0, 7.0, 1.0, 3.0]),
    ],
)
@pytest.mark.parametrize("as_array", [False, True])
def test_time_aggregated_graph_applies_a_rule(rule, expected, as_array):
    graph = _repeated_events()
    if as_array:
        graph.data["edge_weight"] = graph["edge_weight"].numpy()
    before = graph["edge_weight"].tolist()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        static = graph.to_time_aggregated_graph(edge_reduce={"edge_weight": rule})
    assert isinstance(static["edge_weight"], np.ndarray) == as_array
    assert static["edge_weight"].tolist() == expected and static["edge_count"].tolist() == [3, 2, 1, 1]
    assert static.edges == [("a", "b"), ("a", "c"), ("b", "a"), ("c", "c")]
    assert graph["edge_weight"].tolist() == before


def test_time_aggregated_graph_takes_the_first_value_of_any_type():
    """The first event of a pair is the earliest one, whatever the order in which the events were given."""
    times = [6, 2, 4, 1, 5, 3]
    pairs = [(0, 1), (0, 1), (2, 0), (2, 0), (2, 0), (0, 1)]
    number = torch.tensor(times)
    data = Data(edge_index=torch.tensor(pairs).t(), edge_time=number, num_nodes=3, edge_tensor=number.clone())
    data.edge_rows = torch.stack([number, 10 * number], dim=1)
    data.edge_pair_index = torch.stack([number, 10 * number])
    data.edge_array = np.array([f"at {t}" for t in times])
    data.edge_list = [f"at {t}" for t in times]
    data.edge_tuple = tuple(times)
    names = [name for name in data.keys() if name not in ("edge_index", "edge_time", "num_nodes")]
    static = TemporalGraph(data).to_time_aggregated_graph(edge_reduce=dict.fromkeys(names, "first"))
    assert static.edges == [(0, 1), (2, 0)] and static["edge_count"].tolist() == [3, 3]
    # the first times are 2 and 1
    assert static["edge_tensor"].tolist() == [2, 1]
    assert static["edge_rows"].tolist() == [[2, 20], [1, 10]] and static["edge_pair_index"].tolist() == [[2, 1], [20, 10]]
    assert static["edge_array"].tolist() == static["edge_list"] == ["at 2", "at 1"] and static["edge_tuple"] == (2, 1)


def test_time_aggregated_graph_merges_columns():
    graph = _graph_with([1, 2, 3, 4], "edge_pair_index", _columns([1, 2, 3, 4]), num_nodes=2)
    static = graph.to_time_aggregated_graph(edge_reduce={"edge_pair_index": "sum"})
    assert static.edges == [(0, 1), (1, 0)] and static["edge_pair_index"].tolist() == [[4, 6], [40, 60]]


@pytest.mark.parametrize("as_array", [False, True])
@pytest.mark.parametrize("num_rows", [1, 2, 3, 5])
def test_time_aggregated_graph_knows_the_columns_of_its_edges(num_rows, as_array):
    """The merged columns belong to the edges, also if there are as many rows as edges."""
    events = [("a", "b", 1), ("a", "b", 2), ("b", "c", 3), ("d", "e", 4)]
    graph = TemporalGraph.from_edge_list(events)
    values = torch.arange(num_rows)[:, None] * 100 + torch.arange(1, 5)
    graph.data["edge_pair_index"] = values.numpy() if as_array else values
    # the rows of this attribute belong to the events
    graph.data["edge_row_index"] = values.T
    static = graph.to_time_aggregated_graph(edge_reduce={"edge_pair_index": "max", "edge_row_index": "max"})
    expected = [[100 * row + time for time in (2, 3, 4)] for row in range(num_rows)]
    for same in (static, copy.deepcopy(static), static.to("cpu")):
        assert same["edge_pair_index"].tolist() == same["edge_row_index"].T.tolist() == expected
        component = largest_connected_component(same)
        assert component.edges == [("a", "b"), ("b", "c")]
        assert component["edge_pair_index"].tolist() == [row[:2] for row in expected]
        assert component["edge_row_index"].T.tolist() == [row[:2] for row in expected]


def test_time_aggregated_graph_uses_the_order_of_time_after_a_direct_write():
    graph = _repeated_events()
    graph.data.edge_time = torch.arange(7).flip(0)
    static = graph.to_time_aggregated_graph(edge_reduce={"edge_weight": "first", "edge_time": "first"})
    assert static["edge_weight"].tolist() == [6.0, 5.0, 1.0, 3.0] and static["edge_time"].tolist() == [1, 2, 6, 0]
    assert graph["edge_weight"].tolist() == [1.0, 7.0, 4.0, 2.0, 5.0, 6.0, 3.0]


@pytest.mark.parametrize("events", [[("a", "b", 1), ("a", "b", 2)], [("a", "b", 1), ("b", "a", 2)], []])
def test_time_aggregated_graph_warns_about_values_without_a_rule(events):
    """One warning names all attributes, also if no pair has two events. The call in it works."""
    graph = TemporalGraph.from_edge_list(events, mapping=IndexMap(["a", "b"]))
    graph["edge_weight"] = torch.arange(len(events))
    graph["edge_y"] = torch.arange(len(events))
    graph.data["edge_kind"] = ["mail"] * len(events)
    with pytest.warns(UserWarning) as caught:
        static = graph.to_time_aggregated_graph(edge_reduce={"edge_y": "sum"})
    assert len(caught) == 1 and caught[0].filename == __file__
    message = str(caught[0].message)
    assert "left out" in message and "'edge_weight', 'edge_kind'" in message
    assert "edge_time" not in message and "edge_y" not in message
    assert 't.to_time_aggregated_graph(edge_reduce={"edge_weight": "sum"})' in message
    assert static.edge_attrs() == ["edge_count", "edge_y"]
    del graph.data["edge_weight"], graph.data["edge_y"]
    with pytest.warns(UserWarning, match=r'edge_reduce=\{"edge_kind": "first"\}'):
        graph.to_time_aggregated_graph()


def test_time_aggregated_graph_has_times_only_with_a_rule():
    graph = _repeated_events()
    del graph.data["edge_weight"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "edge_time" not in graph.to_time_aggregated_graph().data
        first = graph.to_time_aggregated_graph(edge_reduce={"edge_time": "min"})
        last = graph.to_time_aggregated_graph(edge_reduce={"edge_time": "max"})
    assert _pairs(first, "edge_time") == {("a", "b"): 3, ("a", "c"): 2, ("b", "a"): 1, ("c", "c"): 9}
    assert last["edge_time"].tolist() == [8, 6, 1, 9]


@pytest.mark.parametrize("events", [[("a", "b", 1), ("a", "b", 2)], [("a", "b", 1), ("b", "a", 2)], []])
def test_time_aggregated_graph_needs_a_rule_for_counts(events):
    """Counts of the events are never replaced by their number, also if no pair has two events."""
    graph = TemporalGraph.from_edge_list(events, mapping=IndexMap(["a", "b"]))
    graph["edge_count"] = torch.tensor([5, 6][: len(events)], dtype=torch.long)
    with pytest.raises(ValueError, match="'edge_count'.*edge_reduce={'edge_count': 'sum'}"):
        graph.to_time_aggregated_graph()
    static = graph.to_time_aggregated_graph(edge_reduce={"edge_count": "sum"})
    assert static["edge_count"].tolist() == ([] if not events else [11] if events[0][:2] == events[1][:2] else [5, 6])
    assert static.edge_attrs() == ["edge_count"]


def test_time_aggregated_graph_keeps_values_that_are_not_per_event():
    """Such a value is kept without a warning, also if its length equals the number of edges of the result."""
    graph = _repeated_events()
    del graph.data["edge_weight"]
    values = {
        "edge_kind": "mail",
        "edge_label_index": torch.tensor([[0, 1, 2], [4, 4, 4]]),
        "edge_palette": np.arange(4)[::-1],
        "edge_levels": ["low", "high"],
    }
    for name, value in values.items():
        graph.data[name] = value
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        static = graph.to_time_aggregated_graph()
    assert all(static.data[name] is value for name, value in values.items())
    assert set(static.edge_attrs()) == {"edge_count", *values}
    for name in values:
        with pytest.raises(KeyError, match=name):
            graph.to_time_aggregated_graph(edge_reduce={name: "first"})


@pytest.mark.parametrize("num_events", [0, 3])
@pytest.mark.parametrize(
    "edge_reduce, error, message",
    [
        ("sum", TypeError, "must be a dictionary"),
        ({"edge_y": "sum"}, KeyError, "edge_y"),
        ({"node_x": "sum"}, KeyError, "node_x"),
        ({"title": "first"}, KeyError, "title"),
        ({"edge_index": "first"}, KeyError, "edge_index"),
        ({"edge_count": "sum"}, KeyError, "Leave out the rule"),
        ({"edge_x": "median"}, ValueError, "Unknown rule 'median'"),
        ({"edge_names": "sum"}, ValueError, "'edge_names'.*'first'"),
    ],
)
def test_time_aggregated_graph_checks_the_rules_first(edge_reduce, error, message, num_events):
    """The errors do not depend on whether there are events, and no warning comes before them."""
    graph = _graph_with(list(range(num_events)), "edge_x", torch.arange(num_events))
    graph.data["edge_names"] = ["r", "s", "t"][:num_events]
    graph["node_x"] = torch.arange(6)
    graph["title"] = "abc"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(error, match=message):
            graph.to_time_aggregated_graph(edge_reduce=edge_reduce)


@pytest.mark.parametrize("is_undirected", [False, True])
@pytest.mark.parametrize("num_nodes", [0, 3])
def test_time_aggregated_graph_without_events(num_nodes, is_undirected):
    edge_index = EdgeIndex(
        torch.empty((2, 0), dtype=torch.long), sparse_size=(num_nodes, num_nodes), is_undirected=is_undirected
    )
    graph = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.empty(0), num_nodes=num_nodes, title="abc"))
    static = graph.to_time_aggregated_graph()
    assert (static.n, static.m, static.is_undirected()) == (num_nodes, 0, is_undirected)
    assert static["edge_count"].tolist() == [] and static["edge_count"].dtype == torch.int64
    assert static["title"] == "abc"


@pytest.mark.parametrize("num_nodes", [4, 7, 9])
def test_time_aggregated_graph_keeps_values_of_the_whole_graph(num_nodes):
    """The values keep their order, also if there is one entry for each edge of the result."""
    graph = _graph_with(list(range(7))[::-1], "node_x", torch.arange(num_nodes), num_nodes)
    for name, value in VALUES_OF_THE_GRAPH.items():
        graph.data[name] = value
    labels = {num_edges: torch.arange(num_edges).flip(0) for num_edges in (1, 2, 3, 4, 6)}
    for num_edges, label in labels.items():
        graph[f"label_{num_edges}"] = label
    graph["e_id"] = torch.arange(7)
    if num_nodes != 7:
        graph["codes"] = torch.arange(7)
    for num_events in range(8):
        window = graph.get_window(0, num_events)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            static = window.to_time_aggregated_graph()
        assert static.m == static.data.edge_index.size(1) == min(num_events, num_nodes)
        assert static.data["edge_count"].sum() == num_events
        _assert_values_of_graph(static, ("e_id", "codes"))
        assert all(static[f"label_{num_edges}"] is label for num_edges, label in labels.items())
    # the values are noted for the next operation
    assert static._copied_values.keys() >= {"y", "x", "label_4"} and "node_x" not in static._copied_values


def test_time_aggregated_graph_with_a_value_named_like_a_property_of_pyg():
    """The number of edges is that of the edge index, whatever the attribute `num_edges` says."""
    graph = _repeated_events()
    del graph.data["edge_weight"]
    expected = graph.to_time_aggregated_graph()
    graph.data["num_edges"] = 42
    static = graph.to_time_aggregated_graph()
    assert static.data["num_edges"] == 42 and static.m == expected.m == 4
    assert static.transition_probabilities().tolist() == expected.transition_probabilities().tolist()
    assert static.to_undirected().edges == expected.to_undirected().edges


def _random_temporal_graph(seed):
    """Return a random list of events, with self-loops and repeated events, and its temporal graph."""
    generator = np.random.default_rng(seed)
    num_nodes, num_events = generator.integers(1, 8), generator.integers(0, 40)
    pairs, times = generator.integers(num_nodes, size=(num_events, 2)), generator.integers(12, size=num_events)
    events = [(int(v), int(w), int(t)) for (v, w), t in zip(pairs, times)]
    is_undirected = bool(seed % 2)
    if is_undirected:
        events += [(w, v, t) for v, w, t in events if v != w]
    edge_index = torch.tensor(events, dtype=torch.long).reshape(-1, 3).t()
    data = Data(
        edge_index=EdgeIndex(
            edge_index[:2].contiguous(), sparse_size=(num_nodes, num_nodes), is_undirected=is_undirected
        ),
        edge_time=edge_index[2],
        num_nodes=int(num_nodes),
    )
    return events, TemporalGraph(data)


@pytest.mark.parametrize("seed", range(200))
def test_time_aggregated_graph_of_random_events(seed):
    events, graph = _random_temporal_graph(seed)
    counts = Counter((v, w) for v, w, _ in events)
    static = graph.to_time_aggregated_graph()
    assert _pairs(static, "edge_count") == counts and static.n == graph.n
    assert static.is_undirected() == graph.is_undirected()
    window = graph.get_window(3, 9).to_time_aggregated_graph(edge_reduce={"edge_time": "min"})
    first_times = {}
    for v, w, t in events:
        if 3 <= t < 9:
            first_times[v, w] = min(t, first_times.get((v, w), t))
    assert _pairs(window, "edge_time") == first_times and window.is_undirected() == graph.is_undirected()


def _graph_with_values_of_events(num_rows, as_array=False):
    """Return a graph with eight events between two nodes, and values in the columns and in the rows of attributes."""
    values = torch.arange(num_rows)[:, None] * 100 + torch.arange(1, 9)
    graph = _graph_with(range(1, 9), "edge_pair_index", values.numpy() if as_array else values, num_nodes=2)
    # the rows of these attributes belong to the events, although the name contains "index"
    graph.data["edge_row_index"] = graph.data["edge_pair_index"].T
    graph.data["edge_label_index"] = values.T
    return graph


def _assert_values_of_events(graph, times, num_rows):
    """Check that the graph has the values of the events that had the given times at first, in this order."""
    expected = [[100 * row + time for time in times] for row in range(num_rows)]
    assert graph["edge_pair_index"].tolist() == expected
    assert graph["edge_row_index"].T.tolist() == graph["edge_label_index"].T.tolist() == expected


@pytest.mark.parametrize("as_array", [False, True])
@pytest.mark.parametrize("num_rows", [2, 3])
@pytest.mark.parametrize("num_events", range(9))
def test_values_in_columns_in_parts_of_any_size(num_events, num_rows, as_array):
    """A part can have as many events as an attribute has rows. The columns still belong to the events."""
    graph = _graph_with_values_of_events(num_rows, as_array)
    names = ("edge_pair_index", "edge_row_index", "edge_label_index")
    for first in range(1, 9 - num_events + 1):
        times = list(range(first, first + num_events))
        for part in (graph.get_window(first, first + num_events), graph.get_batch(first - 1, first - 1 + num_events)):
            _assert_values_of_events(part, times, num_rows)
            # two nodes, so the odd and the even times are the two pairs
            static = part.to_time_aggregated_graph(edge_reduce=dict.fromkeys(names, "sum"))
            groups = [group for group in (times[first % 2 == 0 :: 2], times[first % 2 :: 2]) if group]
            expected = [[sum(100 * row + time for time in group) for group in groups] for row in range(num_rows)]
            assert static["edge_pair_index"].tolist() == expected
            assert static["edge_row_index"].T.tolist() == static["edge_label_index"].T.tolist() == expected
            for size in range(num_events + 1):
                _assert_values_of_events(part.get_window(first, first + size), times[:size], num_rows)
                _assert_values_of_events(part.get_batch(0, size).get_batch(0, 9), times[:size], num_rows)


@pytest.mark.parametrize("num_rows", [2, 3])
@pytest.mark.parametrize("num_events", range(2, 9))
def test_values_in_columns_of_a_window_follow_new_times(num_events, num_rows):
    """The values move in the dimension in which the window cut them, also if the times change more than once."""
    window = _graph_with_values_of_events(num_rows).get_window(1, 1 + num_events)
    times = list(range(1, num_events + 1))
    window["edge_time"] = times[::-1]
    _assert_values_of_events(window, times[::-1], num_rows)
    _assert_values_of_events(window.get_batch(0, 2), times[::-1][:2], num_rows)
    window["edge_time"] = times[::-1]
    _assert_values_of_events(window, times, num_rows)
    # times that are written into the data are sorted in a copy
    window.data.edge_time = torch.tensor(times[::-1])
    _assert_values_of_events(window.get_batch(0, num_events), times[::-1], num_rows)
    names = ["edge_pair_index", "edge_row_index", "edge_label_index"]
    first = window.to_time_aggregated_graph(edge_reduce=dict.fromkeys(names, "first"))
    assert sorted(first["edge_pair_index"][0].tolist()) == times[-2:]


@pytest.mark.parametrize(
    "duplicate",
    [
        lambda graph: graph.to("cpu"),
        copy.copy,
        copy.deepcopy,
        lambda graph: pickle.loads(pickle.dumps(graph)),
        lambda graph: EventGraph.from_temporal_graph(graph).to_temporal_graph(),
    ],
    ids=["moved", "copy", "deepcopy", "pickle", "event graph"],
)
def test_copy_of_a_window_knows_the_columns_of_the_events(duplicate):
    window = duplicate(_graph_with_values_of_events(2).get_window(3, 5))
    _assert_values_of_events(window.get_window(4, 5), [4], 2)


def test_moved_window_knows_the_columns_of_the_events():
    graph = _graph_with_values_of_events(2)
    window, other = graph.get_window(3, 5), graph.get_window(3, 5)
    window.to("meta")
    assert window["edge_pair_index"].device.type == "meta" and window._edge_dim("edge_pair_index") == -1
    assert window._edge_dim("edge_row_index") == 0
    _assert_values_of_events(other.get_window(4, 5), [4], 2)


def test_new_value_in_place_of_the_columns_of_the_events():
    """The window knows only the value that it has cut. The shape decides about a value that replaces it."""
    for value in (torch.tensor([[1, 2], [3, 4], [5, 6]]), torch.arange(9).reshape(3, 3)):
        window = _graph_with_values_of_events(3).get_window(1, 4)
        window["edge_pair_index"] = value
        for same in (window, EventGraph.from_temporal_graph(window).to_temporal_graph(), window.to("cpu")):
            assert same.get_window(2, 4)["edge_pair_index"].tolist() == value[1:].tolist()


@pytest.mark.parametrize("changes_times", [False, True])
@pytest.mark.parametrize("num_rows", [2, 3])
@pytest.mark.parametrize("num_events", range(1, 9))
def test_window_that_was_an_event_graph_aggregates_like_the_window(num_events, num_rows, changes_times):
    """The event graph copies the values, and the copies are known like the values of the window."""
    graph = _graph_with_values_of_events(num_rows)
    for name, value in {**VALUES_OF_THE_GRAPH, **VALUES_OF_THE_GRAPH_WITH_A_PREFIX}.items():
        if name not in graph.data:
            graph.data[name] = value
    edge_reduce = dict.fromkeys(("edge_pair_index", "edge_row_index", "edge_label_index"), "sum")
    for first in range(1, 9 - num_events + 1):
        window = graph.get_window(first, first + num_events)
        copied = EventGraph.from_temporal_graph(window).to_temporal_graph()
        times = list(range(first, first + num_events))
        if changes_times:
            window["edge_time"] = copied["edge_time"] = times[::-1]
            times = times[::-1]
        _assert_values_of_events(copied, times, num_rows)
        for part in (lambda g: g, lambda g: g.get_batch(0, 2)):
            expected, static = (part(g).to_time_aggregated_graph(edge_reduce=edge_reduce) for g in (window, copied))
            assert static.edges == expected.edges and set(static.data.keys()) == set(expected.data.keys())
            assert {*VALUES_OF_THE_GRAPH, "edge_kind", "edge_palette", "edge_levels"} <= set(static.data.keys())
            for name in expected.data.keys():
                assert np.array_equal(static.data[name], expected.data[name]), name


VALUES_OF_THE_GRAPH_WITH_A_PREFIX = {
    "edge_kind": "mail",
    "edge_palette": ["red", "blue"],
    "edge_levels": torch.tensor([0.5, 1.5, 2.5]),
    "edge_limits": np.arange(4),
    "edge_pair": Pair(5, 7),
    "edge_size": torch.Size([1, 2, 3, 4, 5, 6]),
    "edge_label_index": torch.tensor([[0, 1, 2], [4, 4, 4]]),
    "edge_series": pd.Series([1, 2, 3, 4, 5]),
    "edge_count": torch.tensor([7, 8]),
}


@pytest.mark.parametrize("num_events", range(7))
def test_parts_keep_values_of_the_graph_with_the_prefix_of_the_events(num_events):
    """A value that is not per event is in every part, also if the part has as many events as it has entries."""
    graph = _graph_with([0, 1, 2, 3, 4, 5], "edge_x", torch.arange(6))
    values = VALUES_OF_THE_GRAPH_WITH_A_PREFIX
    for name, value in values.items():
        graph.data[name] = value

    def assert_kept(result):
        assert all(result.data[name] is value for name, value in values.items() if name != "edge_count")

    for part in (graph.get_window(0, num_events), graph.get_batch(0, num_events)):
        for size in range(num_events + 1):
            assert_kept(part.get_window(0, size))
            assert_kept(part.get_batch(0, size))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            static = part.to_time_aggregated_graph(edge_reduce={"edge_x": "sum"})
            assert_kept(static)
            assert static["edge_count"].tolist() == [1] * num_events
            part["edge_time"] = list(range(num_events))[::-1]
        assert_kept(part)
        assert part["edge_count"] is values["edge_count"]
        assert part["edge_x"].tolist() == list(range(num_events))[::-1]
        # times that are written into the data are sorted in a copy
        part.data.edge_time = torch.arange(num_events).flip(0)
        assert_kept(part.get_batch(0, num_events))
        with pytest.raises(KeyError, match="edge_palette"):
            part.to_time_aggregated_graph(edge_reduce={"edge_palette": "first"})


def test_parts_keep_a_sparse_tensor_with_one_column_per_event():
    """The columns of a sparse tensor in the CSR layout cannot be cut, so a part has all of them."""
    graph = _graph_with([1, 2, 3], "edge_x", torch.arange(3))
    columns = torch.arange(1.0, 7.0).reshape(2, 3).to_sparse_csr()
    graph.data["edge_column_index"] = columns
    for part in (graph.get_window(1, 3), graph.get_batch(0, 2), graph.get_batch(0, 1), graph.get_window(8, 9)):
        assert part["edge_x"].tolist() == list(range(part.num_events))
        assert part["edge_column_index"] is columns


def test_rows_of_a_value_of_the_whole_graph_allow_new_times_of_a_window():
    """The graph has no value per event in these attributes, so the size of a window makes none of them unclear."""
    graph = _graph_with([1, 2, 3, 4, 5], "edge_x", torch.arange(5))
    values = {"pair_index": torch.zeros(3, 7), "square_index": torch.zeros(3, 3)}
    for name, value in values.items():
        graph.data[name] = value
    window = graph.get_window(1, 4)
    window["edge_time"] = [3, 2, 1]
    assert window["edge_x"].tolist() == [2, 1, 0]
    assert all(window[name] is value for name, value in values.items())


def test_sum_of_time_aggregated_graphs_leaves_out_values_of_the_whole_graph():
    """A sum of static graphs would join these values, or raise an error for a text."""
    graph = _graph_with(range(1, 7), "edge_x", torch.arange(1, 7) * 10, num_nodes=3)
    graph["node_x"] = torch.tensor([1, 2, 3])
    values = {"title": "T", "y": torch.tensor([7, 8]), "x": torch.arange(3), "edge_kind": "mail", "edge_levels": [1, 2, 3]}
    for name, value in values.items():
        graph.data[name] = value
    parts = [graph, *(graph.get_window(1, last) for last in range(1, 7)), graph.get_batch(2, 5)]
    aggregated = [part.to_time_aggregated_graph(edge_reduce={"edge_x": "sum"}) for part in parts]
    for first, second in itertools.product(aggregated, aggregated):
        assert all(first.data[name] is value for name, value in values.items())
        total = first + second
        assert not {*values} & {*total.data.keys()}
        assert Counter(zip(total.edges, total["edge_count"].tolist(), total["edge_x"].tolist())) == Counter(
            row for g in (first, second) for row in zip(g.edges, g["edge_count"].tolist(), g["edge_x"].tolist())
        )
        assert total.n == 3 and total["node_x"].tolist() == [2, 4, 6]


def test_mean_of_times_is_between_the_first_and_the_last():
    """In float32, the mean of times in seconds since 1970 was before the first of them."""
    times = [1_700_000_001, 1_700_000_003]
    graph = TemporalGraph.from_edge_list([("a", "b", time) for time in times])
    mean = graph.to_time_aggregated_graph(edge_reduce={"edge_time": "mean"})["edge_time"]
    assert mean.dtype == torch.float64 and mean.tolist() == [1_700_000_002]


BASE = 1_700_000_000  # a time in seconds since 1970; float32 has only every 128th number of this size


def _as_stored(limit, dtype):
    """Return a limit as a number of Python, rounded like the stored times if these are floating-point numbers."""
    limit = limit.item() if hasattr(limit, "item") else limit
    return torch.tensor(limit, dtype=torch.float64).to(dtype).item() if dtype.is_floating_point else limit


def _assert_windows_against_plain_python(times, limits):
    """Compare the events of the windows between any two limits with those that Python selects."""
    graph = TemporalGraph(Data(edge_index=torch.zeros((2, len(times)), dtype=torch.long), edge_time=times, num_nodes=1))
    graph["edge_x"] = torch.arange(len(times))
    stored = graph["edge_time"].tolist()
    for start, end in itertools.product(limits, limits):
        first, last = _as_stored(start, times.dtype), _as_stored(end, times.dtype)
        expected = [i for i, time in enumerate(stored) if first <= time < last]
        window = graph.get_window(start, end)
        assert window["edge_x"].tolist() == expected, (start, end)
        assert window["edge_time"].tolist() == [stored[i] for i in expected]


@pytest.mark.parametrize("base", [0, BASE, -BASE])
@pytest.mark.parametrize("step", [0.1, 0.3, 0.7, 0.5, 60.0])
def test_decimal_limits_of_whole_number_times(base, step):
    """The limits are not rounded, neither those near a whole number nor those of large times."""
    offsets = [0, 1, 2, 3, 7, 30, 59, 60, 61, 90, 120]
    limits, limit = [], float(base)
    for _ in range(11):
        limits.append(limit)
        limit += step
    limits += [math.nextafter(base + offset, side) for offset in (1, 7, 60) for side in (-math.inf, math.inf)]
    _assert_windows_against_plain_python(torch.tensor(offsets) + base, [*limits, base + 60, base + 61.0])


@pytest.mark.parametrize(
    "dtype", ["uint8", "int8", "int16", "int32", "int64", "bool", "float16", "bfloat16", "float32", "float64"]
)
def test_limits_of_any_size(dtype):
    """Limits outside the range of a type of whole numbers are later or earlier than every time of this type.

    For floating-point times, a limit is rounded to their type, which can give infinity.
    """
    dtype = getattr(torch, dtype)
    if dtype.is_floating_point:
        times = torch.tensor([-math.inf, -3.0, 0.1, 0.3, 0.7, 1.0, torch.finfo(dtype).max, math.inf], dtype=dtype)
    elif dtype == torch.bool:
        times = torch.tensor([False, True])
    else:
        times = torch.tensor([torch.iinfo(dtype).min, 0, 1, 100, torch.iinfo(dtype).max], dtype=dtype)
    limits = [0, 1, 0.1, 0.3, 0.7, -0.5, 100.5, 127.5, 300, -300, 3_000_000_000, 2**63 - 1, 2**63, -(2**63), 1e30, -1e30]
    limits += [math.inf, -math.inf, math.nan]
    if not dtype.is_floating_point:
        limits += [2**70, -(2**70)]
    _assert_windows_against_plain_python(times, limits)


@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.float64])
def test_limits_as_numbers_of_numpy_and_torch(dtype):
    limits = [np.float32(0.7), np.float64(0.7), np.int64(2), np.float32(1.5), torch.tensor(0.7), torch.tensor(2)]
    limits += [np.float32(math.inf), torch.tensor(-math.inf), torch.tensor(math.nan)]
    graph = TemporalGraph(
        Data(edge_index=torch.zeros((2, 4), dtype=torch.long), edge_time=torch.tensor([0, 0.7, 1, 2], dtype=dtype), num_nodes=1)
    )
    for start, end in itertools.product(limits, limits):
        first, last = _as_stored(start, dtype), _as_stored(end, dtype)
        expected = [time for time in graph["edge_time"].tolist() if first <= time < last]
        assert graph.get_window(start, end)["edge_time"].tolist() == expected
    for limit in ("1", None):
        with pytest.raises(TypeError):
            graph.get_window(0, limit)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64, torch.float16, torch.float32, torch.float64])
def test_limits_of_every_type_of_numpy(dtype):
    times = torch.tensor([1, 2, 3, 4], dtype=dtype)
    graph = TemporalGraph(Data(edge_index=torch.zeros((2, 4), dtype=torch.long), edge_time=times, num_nodes=1))
    integers = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)
    for start, end in itertools.product(integers, integers):
        assert graph.get_window(start(2), end(4))["edge_time"].tolist() == [2, 3]
    for start, end in itertools.product((np.float16, np.float32, np.float64, np.longdouble), repeat=2):
        assert graph.get_window(start(1.5), end(3.5))["edge_time"].tolist() == [2, 3]
        assert graph.get_window(start(2), end(4))["edge_time"].tolist() == [2, 3]
        assert graph.get_window(start(-math.inf), end(math.inf)).num_events == 4
        assert graph.get_window(start(math.nan), end(4)).num_events == 0


@pytest.mark.parametrize("number", [float, np.float32, np.float64, np.longdouble])
@pytest.mark.parametrize("end_of_range", [2.0**63, -(2.0**63)])
def test_limits_at_the_ends_of_int64(number, end_of_range):
    """The largest time, 2**63 - 1, is before the limit 2**63, although float64 rounds both to the same number."""
    lowest, largest = torch.iinfo(torch.int64).min, torch.iinfo(torch.int64).max
    times = [lowest, lowest + 1, -1, 0, 1, largest - 1, largest]
    edge_index = torch.zeros((2, len(times)), dtype=torch.long)
    graph = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.tensor(times), num_nodes=1))
    limit = number(end_of_range)
    for value in (limit, *(np.nextafter(limit, number(side)) for side in (-math.inf, math.inf))):
        # numpy would round a time to the type of the limit, and a fraction is compared exactly
        exact = Fraction(*value.as_integer_ratio())
        assert graph.get_window(value, math.inf)["edge_time"].tolist() == [time for time in times if time >= exact]
        assert graph.get_window(-math.inf, value)["edge_time"].tolist() == [time for time in times if time < exact]


@pytest.mark.parametrize("number", [int, np.int64, torch.tensor])
def test_limits_that_float64_cannot_hold(number):
    """Whole-number times are compared with them exactly. For float64, PyTorch rounds them to times that exist."""
    base = 2**53
    start, end = number(base + 1), number(base + 3)

    def offsets(dtype):
        times = torch.tensor([0, 1, 2, 3, 4]) + base
        graph = TemporalGraph(
            Data(edge_index=torch.zeros((2, 5), dtype=torch.long), edge_time=times.to(dtype), num_nodes=1)
        )
        return [int(time) - base for time in graph.get_window(start, end)["edge_time"].tolist()]

    assert offsets(torch.int64) == [1, 2]
    # the times are stored as 0, 0, 2, 4, 4, and the limits become 0 and 4
    assert offsets(torch.float64) == [0, 0, 2]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_limits_are_rounded_like_decimal_times(dtype):
    """In float32, the time 0.7 is stored as 0.69999999, and the limit 0.7 finds this event."""
    times = torch.tensor([0.5, 0.7], dtype=dtype)
    graph = TemporalGraph(Data(edge_index=torch.tensor([[0, 1], [1, 2]]), edge_time=times, num_nodes=3))
    assert graph.get_window(0.7, 1)["edge_time"].tolist() == [times[1].item()]
    assert graph.get_window(0.5, 0.7)["edge_time"].tolist() == [0.5]
    # the key with a time finds the same event
    graph["edge_x"] = torch.tensor([1, 2])
    graph["edge_x", 1, 2, 0.7] = 3
    assert graph.get_window(0.7, 1)["edge_x"].tolist() == [3]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_every_decimal_time_is_in_its_own_window(dtype):
    """No event is lost or in two windows if the limits are the decimal numbers that the times were given as."""
    number = 20 if dtype == torch.bfloat16 else 100  # bfloat16 has the same number for 25.3 and 25.4, for example
    times = torch.tensor([k / 10 for k in range(number)], dtype=dtype)
    graph = TemporalGraph(Data(edge_index=torch.zeros((2, number), dtype=torch.long), edge_time=times, num_nodes=1))
    graph["edge_x"] = torch.arange(number)
    windows = [graph.get_window(k / 10, (k + 1) / 10)["edge_x"].tolist() for k in range(number)]
    assert windows == [[k] for k in range(number)]
