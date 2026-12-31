from __future__ import annotations

import random
from decimal import Decimal

import numpy as np
import pytest
import torch
from scipy.sparse.csgraph import dijkstra
from torch_geometric.data import Data

from pathpyG.core.event_graph import EventGraph
from pathpyG.core.higher_order_graph import HigherOrderGraph
from pathpyG.core.index_map import IndexMap
from pathpyG.core.multi_order_model import MultiOrderModel
from pathpyG.core.temporal_graph import TemporalGraph

DELTA = 2


# Example temporal graph used in the tests:
#
#       a
#       | t=1
#       v
#       b -------- t=5 --------> d
#       | t=2
#       v
#       c
#       | t=3
#       v
#       e
#
# Event graph corresponding to the above (with DELTA = 2):
#
#   0 --gap 1--> 1 --gap 1--> 2
#   3 (isolated event)
#
#   where
#
#   event 0: (a->b)@1
#   event 1: (b->c)@2
#   event 2: (c->e)@3
#   event 3: (b->d)@5

@pytest.fixture
def temporal_graph() -> TemporalGraph:
    return TemporalGraph.from_edge_list(
        [
            ("a", "b", 1),
            ("b", "c", 2),
            ("b", "d", 5),
            ("c", "e", 3),
        ]
    )


@pytest.fixture
def event_graph(temporal_graph) -> EventGraph:
    return EventGraph.from_temporal_graph(temporal_graph, delta=DELTA)


def test_basic(event_graph):
    """Basic counts (delta, events, nodes) match the source temporal graph."""
    assert event_graph.delta == DELTA
    assert len(event_graph) == 4
    assert event_graph.num_events == 4
    assert event_graph.n == 4
    assert event_graph.n_first_order == 5


def test_str(event_graph):
    """The string representation summarizes counts, time range, delta and attributes."""
    s = str(event_graph)
    assert s.startswith(
        "Event Graph (delta=2) with 5 first-order nodes, 4 events and 2 edges in [1, 5]\n"
    )
    assert "'node_time'" in s
    assert "'edge_delta'" in s


def test_node_time(event_graph):
    """Each event node carries the timestamp of its underlying edge."""
    assert event_graph.data.node_time.tolist() == [1, 2, 3, 5]


def test_node_sequence(event_graph):
    """Each event node stores the (source, target) first-order node pair."""
    assert event_graph.data.node_sequence.tolist() == [[0, 1], [1, 2], [2, 4], [1, 3]]


def test_first_order_mapping(event_graph, temporal_graph):
    """The first-order node mapping round-trips and matches the temporal graph."""
    fo = event_graph.first_order_mapping
    assert fo.num_ids() == 5
    for node in "abcde":
        assert fo.to_id(fo.to_idx(node)) == node
        assert fo.to_idx(node) == temporal_graph.mapping.to_idx(node)


def test_continuation_edge_index(event_graph):
    """The continuation edge index matches the expected result."""
    got = event_graph.data.edge_index.as_tensor()
    got_set = {tuple(c) for c in got.t().tolist()}
    assert got_set == {(0, 1), (1, 2)}


def test_event_time(event_graph, ):
    """event_time(i) returns the timestamp of the i-th event."""
    assert [event_graph.event_time(i) for i in range(event_graph.num_events)] == [1, 2, 3, 5]


def test_event_labels(event_graph):
    """Events are labeled with as "u->v@t"."""
    assert event_graph.nodes == ["a->b@1", "b->c@2", "c->e@3", "b->d@5"]
    assert event_graph.edges == [("a->b@1", "b->c@2"), ("b->c@2", "c->e@3")]
    assert event_graph.successors("a->b@1") == ["b->c@2"]
    assert event_graph.predecessors("c->e@3") == ["b->c@2"]


def test_isolated_events(event_graph):
    """Events with no predecessors or successors are correctly identified."""
    isolated = [
        i
        for i in range(event_graph.num_events)
        if event_graph.get_successors(i).numel() == 0 and event_graph.get_predecessors(i).numel() == 0
    ]
    assert isolated == [3]


def test_edge_deltas(event_graph):
    """Every edge_delta lies within (0, delta]."""
    for i in range(event_graph.num_events):
        for nxt in event_graph.get_successors(i):
            nxt = int(nxt.item())
            delta = event_graph.data.edge_delta[event_graph.edge_to_index[(i, nxt)]].item()
            assert 0 < delta <= event_graph.delta


def test_edge_delta_map(event_graph):
    """Per-edge time delta map matches the expected value."""
    assert event_graph.edge_delta_map() == {(0, 1): 1, (1, 2): 1}


def test_shortest_paths_distances(event_graph):
    """shortest_paths() distances match the expected result."""
    dist, _pred = event_graph.shortest_paths()
    expected = np.array(
        [
            [0, 1, 2, np.inf, 3],
            [np.inf, 0, 1, 1, 2],
            [np.inf, np.inf, 0, np.inf, 1],
            [np.inf, np.inf, np.inf, 0, np.inf],
            [np.inf, np.inf, np.inf, np.inf, 0],
        ]
    )
    np.testing.assert_array_equal(dist, expected)


def test_shortest_paths_predecessors(event_graph):
    """shortest_paths() predecessors match the expected result."""
    _dist, pred = event_graph.shortest_paths()
    expected = np.array(
        [
            [0, 0, 1, -1, 2],
            [-1, 1, 1, 1, 2],
            [-1, -1, 2, -1, 2],
            [-1, -1, -1, 3, -1],
            [-1, -1, -1, -1, 4],
        ]
    )
    np.testing.assert_array_equal(pred, expected)


def test_shortest_paths_a_to_d_is_unreachable(event_graph):
    """Transition a->d needs a->b@1 then b->d@5, gap of 4 > delta."""
    dist, _pred = event_graph.shortest_paths()
    assert dist[0, 3] == np.inf


def test_fastest_path_distances(event_graph):
    """Fastest-path distances over edge deltas match the expected result."""
    fastest = dijkstra(event_graph.sparse_adj_matrix(edge_attr="edge_delta"), directed=True)
    expected = np.array(
        [
            [0, 1, 2, np.inf],
            [np.inf, 0, 1, np.inf],
            [np.inf, np.inf, 0, np.inf],
            [np.inf, np.inf, np.inf, 0],
        ]
    )
    np.testing.assert_array_equal(fastest, expected)


def test_to_temporal_graph_round_trip(event_graph, temporal_graph):
    """An EventGraph converts back to an equivalent TemporalGraph."""
    rebuilt = event_graph.to_temporal_graph()
    assert isinstance(rebuilt, TemporalGraph)
    assert torch.equal(
        rebuilt.data.edge_index.as_tensor(),
        temporal_graph.data.edge_index.as_tensor(),
    )
    assert torch.equal(rebuilt.data.edge_time, temporal_graph.data.edge_time)
    assert rebuilt.n == temporal_graph.n
    for node in ("a", "b", "c", "d", "e"):
        assert rebuilt.mapping.to_idx(node) == temporal_graph.mapping.to_idx(node)


def test_multi_order_model_construction(event_graph, temporal_graph):
    """A MultiOrderModel built from an EventGraph matches one from a TemporalGraph."""
    mom_eg = MultiOrderModel.from_event_graph(event_graph, max_order=2)
    mom_tg = MultiOrderModel.from_temporal_graph(temporal_graph, delta=DELTA, max_order=2)

    for k in (1, 2):
        assert torch.equal(
            mom_eg.layers[k].data.edge_index.as_tensor(),
            mom_tg.layers[k].data.edge_index.as_tensor(),
        )
        assert torch.equal(
            mom_eg.layers[k].data.edge_weight,
            mom_tg.layers[k].data.edge_weight,
        )


def test_higher_order_graph_from_weighted_event_graph(temporal_graph):
    """Aggregating an EventGraph respects the edge weights of the temporal graph.

    Regression test: order 2 used to count each continuation once instead of carrying
    the weight of the event it starts from, so it disagreed with the temporal-graph
    route for every order but 2.

    The De Bruijn weight that propagates the temporal edge weights is `edge_num_walks`;
    `edge_weight` holds the observation statistics used for model selection.
    """
    temporal_graph.data.edge_weight = torch.tensor([2.0, 5.0, 11.0, 7.0])
    event_graph = EventGraph.from_temporal_graph(temporal_graph, delta=DELTA)

    for k in (1, 2, 3):
        from_eg = HigherOrderGraph.from_event_graph(event_graph, order=k)
        from_tg = MultiOrderModel.from_temporal_graph(temporal_graph, delta=DELTA, max_order=k).layers[k]

        assert from_eg.order == k
        assert from_eg.nodes == from_tg.nodes
        assert torch.equal(
            from_eg.data.edge_index.as_tensor(),
            from_tg.data.edge_index.as_tensor(),
        )
        assert torch.equal(from_eg.data.edge_weight, from_tg.data.edge_weight)
        assert torch.equal(from_eg.data.edge_num_walks, from_tg.data.edge_num_walks)

    # The weights must actually reflect the temporal graph, not just agree with each other.
    order_2 = HigherOrderGraph.from_event_graph(event_graph, order=2)
    assert order_2.nodes == [("a", "b"), ("b", "c"), ("b", "d"), ("c", "e")]
    # (a,b)->(b,c) carries the weight of event (a->b)@1, (b,c)->(c,e) that of (b->c)@2
    assert order_2.data.edge_num_walks.tolist() == [2.0, 5.0]
    # The two observed walks of two events are (a->b, b->c) and (b->c, c->e), so (b,c) occurs
    # twice and (a,b) and (c,e) once each. (b,d) is isolated in the event graph and realized by
    # no walk of two events: it stays in the De Bruijn topology but carries weight zero and
    # contributes nothing to any likelihood. The order-2 nodes are the order-1 edges, whose
    # weights therefore count these occurrences.
    order_1 = MultiOrderModel.from_event_graph(event_graph, max_order=2).layers[1]
    occurrences = dict(zip(order_1.edges, order_1.data.edge_weight.tolist()))
    assert occurrences == {("a", "b"): 1.0, ("b", "c"): 2.0, ("b", "d"): 0.0, ("c", "e"): 1.0}


def test_to_device(event_graph):
    """Moving an EventGraph moves its underlying TemporalGraph too."""
    moved = event_graph.to(torch.device("cpu"))
    assert isinstance(moved, EventGraph)
    assert moved is event_graph
    assert moved.to_temporal_graph().data.edge_index.device.type == "cpu"


def test_reduce_delta(temporal_graph, event_graph):
    """Reducing delta reproduces the graph built directly with the smaller delta."""
    eg_delta4 = EventGraph.from_temporal_graph(temporal_graph, delta=4)
    eg_delta2 = eg_delta4.reduce_delta(decrement=2)

    assert eg_delta2.delta == 2
    assert eg_delta2.num_events == event_graph.num_events
    assert eg_delta2.n_first_order == event_graph.n_first_order
    assert torch.equal(eg_delta2.data.node_time, event_graph.data.node_time)
    assert torch.equal(eg_delta2.data.node_sequence, event_graph.data.node_sequence)
    assert eg_delta2.edge_delta_map() == event_graph.edge_delta_map()


@pytest.fixture
def attributed_temporal_graph(temporal_graph) -> TemporalGraph:
    """Temporal graph carrying one edge-, node- and graph-level attribute."""
    # edges are sorted by time, i.e. (a,b)@1, (b,c)@2, (c,e)@3, (b,d)@5
    temporal_graph.data.edge_weight = torch.tensor([10.0, 20.0, 30.0, 40.0])
    temporal_graph.data.edge_temperature = np.array([4, 3, 2, 1])  # arbitrary edge-level attribute
    temporal_graph.data.node_color = torch.arange(5)
    temporal_graph.data.dataset_name = "toy"
    return temporal_graph


def test_lift_attrs(attributed_temporal_graph):
    """Edge attributes become node attributes, node attributes are dropped, graph attributes stay."""
    attrs = EventGraph.lift_attrs(attributed_temporal_graph)

    assert set(attrs) == {"node_temperature", "node_weight", "dataset_name"}
    assert torch.equal(attrs["node_weight"], torch.tensor([10.0, 20.0, 30.0, 40.0]))
    np.testing.assert_array_equal(attrs["node_temperature"], np.array([4, 3, 2, 1]))
    assert attrs["dataset_name"] == "toy"


def test_lift_attrs_copies(attributed_temporal_graph):
    """Lifted ndarray/tensor attributes are copies, so the event graph does not alias the temporal graph."""
    attrs = EventGraph.lift_attrs(attributed_temporal_graph)
    attrs["node_weight"][0] = -1.0
    attrs["node_temperature"][0] = -1.0

    assert attributed_temporal_graph.data.edge_weight[0].item() == 10.0
    assert attributed_temporal_graph.data.edge_temperature[0].item() == 4


def test_from_temporal_graph_propagates_attrs(attributed_temporal_graph):
    """Building an event graph propagates the attributes of the temporal graph."""
    eg = EventGraph.from_temporal_graph(attributed_temporal_graph, delta=DELTA)

    assert torch.equal(eg.data.node_weight, torch.tensor([10.0, 20.0, 30.0, 40.0]))
    assert eg.data.dataset_name == "toy"
    assert "node_color" not in eg.data
    # the lifted attribute is recognized as a node attribute of the event graph
    assert "node_weight" in eg.node_attrs()
    assert "node_temperature" in eg.node_attrs()
    assert "node_weight" not in eg.edge_attrs()


def test_from_temporal_graph_getitem(attributed_temporal_graph):
    """Indexing an EventGraph works as expected."""
    eg = EventGraph.from_temporal_graph(attributed_temporal_graph, delta=DELTA)

    assert eg["dataset_name"] == "toy"
    assert eg["node_weight"][0].item() == 10.0
    assert eg["node_temperature"][0].item() == 4
    assert eg[("node_temperature", "b->c@2")] == 3


def test_reduce_delta_keeps_attrs(attributed_temporal_graph):
    """Reducing delta keeps node and graph attributes and masks edge attributes."""
    eg = EventGraph.from_temporal_graph(attributed_temporal_graph, delta=DELTA)
    eg.data.edge_label = torch.arange(eg.m)
    kept = eg.data.edge_delta <= 1

    reduced = eg.reduce_delta(1)

    assert torch.equal(reduced.data.node_weight, eg.data.node_weight)
    assert reduced.data.dataset_name == "toy"
    assert torch.equal(reduced.data.edge_label, eg.data.edge_label[kept])
    assert reduced.data.edge_label.size(0) == reduced.m


def test_reduce_delta_to_zero_removes_all_edges(event_graph):
    """Reducing delta 2->0 leaves the events but drops every continuation edge."""
    reduced = event_graph.reduce_delta(2)
    assert reduced.delta == 0
    assert reduced.num_events == event_graph.num_events
    assert reduced.data.edge_index.as_tensor().numel() == 0
    with pytest.raises(ValueError):
        event_graph.reduce_delta(3)  # would make delta negative


"""
The following tests illustrate that an EventGraph can be constructed from a raw
`torch_geometric.data.Data` object.
"""
@pytest.fixture
def event_data() -> Data:
    return Data(
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        num_nodes=4,
        node_sequence=torch.tensor([[0, 1], [1, 2], [2, 4], [1, 3]]),
        node_time=torch.tensor([1, 2, 3, 5]),
    )


def test_construct_from_data(event_data):
    """An EventGraph can be built from a raw Data object with correct edge deltas."""
    eg = EventGraph(event_data, delta=DELTA)
    got = {
        tuple(c): d
        for c, d in zip(
            eg.data.edge_index.as_tensor().t().tolist(), eg.data.edge_delta.tolist()
        )
    }
    assert got == {(0, 1): 1, (1, 2): 1}


def test_construct_from_data_to_temporal_graph(event_data):
    """An EventGraph built from raw Data still converts to a TemporalGraph."""
    first_order_mapping = IndexMap(["a", "b", "c", "d", "e"])
    eg = EventGraph(event_data, delta=DELTA, first_order_mapping=first_order_mapping, n_first_order=5)
    tg = eg.to_temporal_graph()
    assert isinstance(tg, TemporalGraph)
    assert tg.n == 5
    assert torch.equal(
        tg.data.edge_index.as_tensor(),
        torch.tensor([[0, 1, 2, 1], [1, 2, 4, 3]]),
    )
    assert tg.data.edge_time.tolist() == [1, 2, 3, 5]


def _enumerated_edge_index(temporal_graph: TemporalGraph, times: list[Decimal], delta: Decimal) -> list[list[int]]:
    """Compare every pair of events in exact arithmetic, ordered as `EventGraph.build_edge_index` promises."""
    source, target = temporal_graph.data.edge_index.as_tensor().tolist()
    events = range(len(times))
    pairs = [
        (i, j)
        for i in sorted(events, key=lambda i: (times[i], i))
        for j in events
        if target[i] == source[j] and times[i] < times[j] <= times[i] + delta
    ]
    return [[i for i, _ in pairs], [j for _, j in pairs]]


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize(
    "start, step, deltas",
    [
        ("0", "1", ["-1", "0", "0.5", "1", "2.5", "7", "1000"]),
        ("1400000000", "1", ["0.5", "1", "1.5", "7"]),
        ("0", "0.1", ["-0.1", "0", "0.1", "0.3", "0.7", "1", "1000"]),
        ("1400000000", "0.1", ["0.1", "0.3", "0.7", "1"]),
    ],
)
def test_build_edge_index_matches_enumeration(start, step, deltas, shuffled):
    """The event graph has the right edges in the right order, also for large and for decimal timestamps."""
    rng = random.Random(0)
    for trial in range(60):
        num_nodes, num_events, num_times = rng.choice([2, 4, 10]), rng.choice([1, 2, 10, 40]), rng.choice([3, 30])
        times = [Decimal(start) + rng.randrange(num_times) * Decimal(step) for _ in range(num_events)]
        if not shuffled:
            times.sort()
        convert = int if Decimal(step) == 1 else float
        graph = TemporalGraph(
            Data(edge_index=torch.randint(num_nodes, (2, num_events)), edge_time=torch.arange(num_events), num_nodes=num_nodes)
        )
        graph.data.edge_time = torch.tensor([convert(t) for t in times], dtype=torch.long if convert is int else torch.double)

        for delta in deltas:
            number = int(delta) if Decimal(delta) % 1 == 0 else float(delta)
            edge_index = EventGraph.build_edge_index(graph, delta=number)
            assert edge_index.dtype == torch.long
            assert edge_index.tolist() == _enumerated_edge_index(graph, times, Decimal(delta)), (trial, delta)


def test_event_graph_with_events_in_any_order():
    """Models and shortest paths do not depend on the order in which an event graph stores its events."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("d", "b", 4), ("b", "a", 5)])
    by_time = EventGraph.from_temporal_graph(graph, delta=2)
    stored = torch.tensor([3, 0, 4, 1, 2])
    event_graph = EventGraph(
        Data(
            edge_index=torch.argsort(stored)[by_time.data.edge_index.as_tensor()],
            num_nodes=5,
            node_sequence=by_time.data.node_sequence[stored],
            node_time=by_time.data.node_time[stored],
        ),
        delta=2,
        first_order_mapping=graph.mapping,
    )
    for found, expected in ((event_graph, by_time), (event_graph.reduce_delta(1), by_time.reduce_delta(1))):
        assert (found.shortest_paths()[0] == expected.shortest_paths()[0]).all()
        layers, expected_layers = (
            [
                sorted(zip(layer.edges, layer["edge_weight"].tolist()))
                for layer in (HigherOrderGraph.from_event_graph(each, order=order) for order in (1, 2, 3))
            ]
            for each in (found, expected)
        )
        assert layers == expected_layers


def test_build_edge_index_with_large_timestamps_and_decimal_delta():
    """Events that are further apart than a decimal `delta` are not connected at the scale of Unix time."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1_400_000_000), ("b", "c", 1_400_000_001), ("b", "d", 1_400_000_050)])
    assert EventGraph.build_edge_index(graph, delta=0.5).tolist() == [[], []]
    assert EventGraph.build_edge_index(graph, delta=1.5).tolist() == [[0], [1]]


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32, torch.float64])
def test_build_edge_index_with_unlimited_delta(dtype):
    """An infinite or very large `delta` connects an event with all later events at its target node."""
    time = torch.tensor([1_700_000_000, 1_800_000_000, 1_900_000_000], dtype=dtype)
    graph = TemporalGraph(Data(edge_index=torch.tensor([[0, 1, 1], [1, 2, 0]]), edge_time=time, num_nodes=3))
    for delta in (float("inf"), 10**15):
        assert EventGraph.build_edge_index(graph, delta=delta).tolist() == [[0, 0], [1, 2]]


def test_build_edge_index_without_events():
    """A temporal graph without events has an empty event graph."""
    edge_index = EventGraph.build_edge_index(TemporalGraph.from_edge_list([]), delta=1)
    assert edge_index.shape == (2, 0)
    assert edge_index.dtype == torch.long


def test_build_edge_index_rejects_too_large_graphs():
    """A graph whose sort key does not fit into an integer is rejected instead of being connected wrongly."""
    data = Data(edge_index=torch.tensor([[0, 1], [1, 2**62]]), edge_time=torch.tensor([1, 2]), num_nodes=3)
    graph = TemporalGraph.__new__(TemporalGraph)
    graph.data = data
    with pytest.raises(ValueError, match=r"too many nodes .* \(2 distinct timestamps\)"):
        EventGraph.build_edge_index(graph, delta=1)


def test_reduce_delta_with_decimal_timestamps():
    """Reducing `delta` gives the same edges as building the event graph for the smaller `delta`."""
    graph = TemporalGraph.from_edge_list([("a", "b", 0.7), ("b", "c", 0.8), ("b", "d", 0.9)])
    expected = EventGraph.from_temporal_graph(graph, delta=0.1)
    assert expected.data.edge_index.tolist() == [[0], [1]]
    reduced = EventGraph.from_temporal_graph(graph, delta=0.2).reduce_delta(0.1)
    assert reduced.data.edge_index.tolist() == expected.data.edge_index.tolist()


def test_construction_leaves_the_data_object_unchanged():
    """The graph adds and converts attributes in its own data object."""
    data = Data(
        edge_index=torch.tensor([[1, 0], [2, 1]]),
        num_nodes=3,
        node_sequence=torch.tensor([[0, 1], [1, 2], [2, 0]]),
        node_time=torch.tensor([1, 2, 3]),
        edge_x=torch.tensor([10, 20]),
    )
    before = dict(data.to_dict())
    event_graph = EventGraph(data, delta=1)
    assert event_graph["edge_x"].tolist() == [20, 10]
    assert data.to_dict().keys() == before.keys()
    assert all(data[key] is value for key, value in before.items())


def test_shortest_paths_do_not_depend_on_the_returned_temporal_graph():
    """The distances follow the events of the event graph, also after its temporal graph was shuffled."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    event_graph = EventGraph.from_temporal_graph(graph, delta=1)
    distances, predecessors = event_graph.shortest_paths()
    torch.manual_seed(0)
    event_graph.to_temporal_graph().shuffle_time()
    assert event_graph.to_temporal_graph().temporal_edges != graph.temporal_edges
    shuffled_distances, shuffled_predecessors = event_graph.shortest_paths()
    assert shuffled_distances.tolist() == distances.tolist()
    assert shuffled_predecessors.tolist() == predecessors.tolist()


@pytest.mark.parametrize("sequence", [torch.tensor, np.array])
@pytest.mark.parametrize("is_weighted", [False, True])
def test_models_do_not_depend_on_the_returned_temporal_graph(is_weighted, sequence):
    """The layers follow the events and the weights of the event graph, whatever happens to its temporal graph."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("d", "a", 4)])
    if is_weighted:
        graph.data["edge_weight"] = sequence([5.0, 2.0, 7.0, 3.0])
    event_graph = EventGraph.from_temporal_graph(graph, delta=1)

    def layers():
        model = MultiOrderModel.from_event_graph(event_graph, max_order=3)
        return {
            order: (layer.edges, layer["edge_weight"].tolist(), layer["edge_num_walks"].tolist())
            for order, layer in model.layers.items()
            if order
        }

    expected = layers()
    assert expected[2][0] == [(("a", "b"), ("b", "c")), (("b", "c"), ("c", "d")), (("c", "d"), ("d", "a"))]
    assert expected[2][2] == ([5.0, 2.0, 7.0] if is_weighted else [1.0, 1.0, 1.0])
    returned = event_graph.to_temporal_graph()
    returned["edge_time"] = torch.tensor([4, 3, 2, 1])
    assert layers() == expected
    returned["edge_weight"] = torch.tensor([10.0, 20.0, 30.0, 40.0])
    assert layers() == expected


def _num_walks(event_graph):
    """Return the weights of the walks of two events, once with a model and once with a single layer."""
    model = MultiOrderModel.from_event_graph(event_graph, max_order=2)
    layer = HigherOrderGraph.from_event_graph(event_graph, order=2)
    return model.layers[2]["edge_num_walks"].tolist(), layer["edge_num_walks"].tolist()


def test_every_event_counts_once_after_the_weights_are_removed():
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    graph["edge_weight"] = torch.tensor([5.0, 2.0, 7.0])
    event_graph = EventGraph.from_temporal_graph(graph, delta=1)
    assert _num_walks(event_graph) == ([5.0, 2.0], [5.0, 2.0])
    del event_graph.data["node_weight"]
    assert _num_walks(event_graph) == ([1.0, 1.0], [1.0, 1.0])


def test_weights_that_the_returned_temporal_graph_gets_later_do_not_count():
    """The events had no weights, so a node attribute with the name `node_weight` does not become one."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    event_graph = EventGraph.from_temporal_graph(graph, delta=1)
    event_graph["node_weight"] = torch.tensor([5.0, 2.0, 7.0])
    event_graph.to_temporal_graph()["edge_weight"] = torch.tensor([10.0, 20.0, 30.0])
    assert _num_walks(event_graph) == ([1.0, 1.0], [1.0, 1.0])


@pytest.mark.parametrize("is_weighted", [False, True])
@pytest.mark.parametrize("has_temporal_graph", [False, True])
def test_models_of_an_event_graph_pickled_by_an_earlier_version(has_temporal_graph, is_weighted):
    """Such an event graph does not say whether its events have weights, but its temporal graph tells."""
    graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3)])
    if is_weighted:
        graph["edge_weight"] = torch.tensor([5.0, 2.0, 7.0])
    event_graph = EventGraph.from_temporal_graph(graph, delta=1)
    # a node attribute with this name does not come from the temporal graph
    event_graph["node_weight"] = torch.tensor([5.0, 2.0, 7.0])
    del event_graph._has_event_weights
    if not has_temporal_graph:
        event_graph._temporal_graph = None
    expected = [5.0, 2.0] if is_weighted and has_temporal_graph else [1.0, 1.0]
    for _ in range(2):
        layer = MultiOrderModel.from_event_graph(event_graph, max_order=2).layers[2]
        assert layer["edge_num_walks"].tolist() == expected
        assert HigherOrderGraph.from_event_graph(event_graph, order=2)["edge_num_walks"].tolist() == expected
        # the temporal graph that is created now has no weights either
        event_graph.to_temporal_graph()


@pytest.mark.parametrize("values", [np.array(["red"]), np.array([[1, 2]]), [7]], ids=["text", "row", "list"])
def test_reduce_delta_keeps_the_attribute_of_a_single_edge_in_a_sequence(values):
    # the second event follows the first after two time units
    temporal_graph = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 3)])
    event_graph = EventGraph.from_temporal_graph(temporal_graph, delta=3)
    event_graph.data["edge_x"] = values
    for decrement, expected in ((1, values), (2, values[:0])):
        reduced = event_graph.reduce_delta(decrement)
        assert reduced.m == len(expected)
        assert type(reduced.data.edge_x) is type(values)
        assert np.array_equal(reduced.data.edge_x, expected)
