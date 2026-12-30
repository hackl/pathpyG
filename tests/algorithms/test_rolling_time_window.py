from __future__ import annotations

import warnings
from itertools import islice, product

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from pathpyG import Graph, IndexMap, TemporalGraph
from pathpyG.algorithms.rolling_time_window import RollingTimeWindow


def test_rolling_time_window(long_temporal_graph):
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=False)
    snapshots = []
    for g in r:
        snapshots.append(g)
    # every window has all nodes of the temporal graph
    # aggregate network from 1 to 10
    assert snapshots[0].n == 9 and snapshots[0].m == 4
    # aggregate network from 11 to 20
    assert snapshots[1].n == 9 and snapshots[1].m == 3
    # aggregate network from 21 to 30
    assert snapshots[2].n == 9 and snapshots[2].m == 6
    # aggregate network from 31 to 40
    assert snapshots[3].n == 9 and snapshots[3].m == 3
    # aggregate network from 41 to 50
    assert snapshots[4].n == 9 and snapshots[4].m == 4


WINDOWS = [(1, 11), (11, 21), (21, 31), (31, 41), (41, 51)]


def _windows(rolling):
    return [window for _, window in rolling]


def test_every_loop_starts_at_the_first_window(long_temporal_graph):
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True)
    assert _windows(r) == WINDOWS
    assert _windows(r) == WINDOWS
    for _, window in r:
        if window == (11, 21):
            break
    assert _windows(r) == WINDOWS
    for _ in range(2):
        assert _windows(islice(r, 2)) == WINDOWS[:2]


def test_loops_do_not_disturb_each_other(long_temporal_graph):
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True)
    assert [(outer, inner) for _, outer in r for _, inner in r] == list(product(WINDOWS, WINDOWS))
    assert [(first, second) for (_, first), (_, second) in zip(r, r)] == [(window, window) for window in WINDOWS]


def test_object_is_no_iterator(long_temporal_graph):
    """Only `iter` gives an iterator, which goes on where it stopped."""
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True)
    with pytest.raises(TypeError, match="'RollingTimeWindow' object is not an iterator"):
        next(r)
    it = iter(r)
    assert next(it)[1] == WINDOWS[0]
    for _, window in it:
        if window == (11, 21):
            break
    assert _windows(it) == WINDOWS[2:]
    assert _windows(it) == []


def test_consecutive_windows_in_pairs(long_temporal_graph):
    """`zip` over the same iterator pairs consecutive windows."""
    it = iter(RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True))
    pairs = [(first, second) for (_, first), (_, second) in zip(it, it)]
    assert pairs == [(WINDOWS[0], WINDOWS[1]), (WINDOWS[2], WINDOWS[3])]


@pytest.mark.parametrize("size", [2, 3, 5, 7])
def test_windows_in_groups(long_temporal_graph, size):
    """Reading groups of windows ends, also if the last group is smaller than the others."""
    it = iter(RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True))
    groups = []
    while group := tuple(islice(it, size)):
        groups.append([window for _, window in group])
        assert len(groups) <= len(WINDOWS)  # ends this test if the object starts again on its own
    assert groups == [WINDOWS[i : i + size] for i in range(0, len(WINDOWS), size)]


EVENTS = [("a", "b", 1), ("a", "b", 2), ("b", "c", 2), ("c", "a", 7)]


def _counts(graph):
    return dict(zip(graph.edges, graph["edge_count"].tolist()))


def test_content_of_the_windows():
    """A window has one edge per pair of nodes, the number of events, and all nodes, also if it has no events."""
    t = TemporalGraph.from_edge_list(EVENTS, mapping=IndexMap(["a", "b", "c", "d"]))
    t["node_x"] = torch.arange(4)
    t["title"] = "contacts"
    graphs = list(RollingTimeWindow(t, 2, step_size=2))
    assert [_counts(g) for g in graphs] == [{("a", "b"): 2, ("b", "c"): 1}, {}, {}, {("c", "a"): 1}]
    for g in graphs:
        assert type(g) is Graph and g.is_directed()
        assert g.nodes == ["a", "b", "c", "d"]
        assert g["edge_count"].dtype == torch.int64
        assert g.edge_attrs() == ["edge_count"]
        assert g["node_x"].tolist() == [0, 1, 2, 3]
        assert g["title"] == "contacts"


def test_attributes_of_the_object():
    t = TemporalGraph.from_edge_list(EVENTS)
    r = RollingTimeWindow(t, 2)
    assert r.graph is t
    assert (r.window_size, r.step_size, r.return_window, r.edge_reduce) == (2, 1, False, {})
    for name in ("g", "weighted", "current_time"):
        assert not hasattr(r, name)
    with pytest.raises(TypeError, match="positional argument"):
        RollingTimeWindow(t, 2, 1)


@pytest.mark.parametrize(
    "size, step, expected",
    [
        (1, 1, [(1, 2), (2, 3), (3, 4), (4, 5)]),
        # the last window starts no later than the last event, also if an earlier one contains that event
        (3, 1, [(1, 4), (2, 5), (3, 6), (4, 7)]),
        (100, 3, [(1, 101), (4, 104)]),
        (1, 2, [(1, 2), (3, 4)]),
        (0.5, 1.5, [(1, 1.5), (2.5, 3.0), (4.0, 4.5)]),
    ],
)
def test_limits_of_the_windows(size, step, expected):
    t = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 4)])
    assert _windows(RollingTimeWindow(t, size, step_size=step, return_window=True)) == expected


def test_decimal_times():
    t = TemporalGraph.from_edge_list([("a", "b", 0.5), ("b", "c", 1.25)])
    windows = [(window, _counts(g)) for g, window in RollingTimeWindow(t, 0.5, step_size=0.5, return_window=True)]
    assert windows == [((0.5, 1.0), {("a", "b"): 1}), ((1.0, 1.5), {("b", "c"): 1})]


def test_undirected_graph():
    """The windows of an undirected graph are undirected, and a contact counts once."""
    t = TemporalGraph.from_edge_list(EVENTS).to_undirected()
    first, second, third, fourth = RollingTimeWindow(t, 2, step_size=2)
    assert all(g.is_undirected() for g in (first, second, third, fourth))
    assert [g.m for g in (first, second, third, fourth)] == [2, 0, 0, 1]
    assert _counts(first) == {("a", "b"): 2, ("b", "a"): 2, ("b", "c"): 1, ("c", "b"): 1}


def test_undirected_graph_with_different_times_of_the_directions():
    """A window with the two directions of a contact at different times is directed, like that of `get_window`."""
    t = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 2)], is_undirected=True)
    both, second = RollingTimeWindow(t, 2)
    assert both.is_directed() and _counts(both) == {("a", "b"): 1, ("b", "a"): 1}
    assert second.is_directed() and _counts(second) == {("b", "a"): 1}


@pytest.mark.parametrize("nodes", [["a"], ["a", "b"]])
def test_graph_without_events(nodes):
    t = TemporalGraph.from_edge_list([], mapping=IndexMap(nodes))
    assert list(RollingTimeWindow(t, 2)) == []
    assert list(RollingTimeWindow(t, 2, return_window=True)) == []


@pytest.mark.parametrize(
    "graph, name",
    [(Graph.from_edge_list([("a", "b")]), "Graph"), (None, "NoneType"), (Data(), "Data"), ([("a", "b", 1)], "list")],
)
def test_other_objects_are_refused(graph, name):
    with pytest.raises(TypeError, match=f"RollingTimeWindow needs a TemporalGraph.* and not a {name}"):
        RollingTimeWindow(graph, 2)


@pytest.mark.parametrize("name", ["window_size", "step_size"])
@pytest.mark.parametrize("size", [0, -1, -0.5, float("nan")])
def test_sizes_must_be_positive(name, size):
    t = TemporalGraph.from_edge_list(EVENTS)
    with pytest.raises(ValueError, match=f"{name} must be a positive number, got {size}"):
        RollingTimeWindow(t, **{"window_size": 2, name: size})


def _graph_with_values():
    t = TemporalGraph.from_edge_list(EVENTS)
    t["edge_x"] = torch.tensor([10, 20, 30, 40])
    t.data["edge_kind"] = ["r", "s", "t", "u"]
    return t


def test_one_warning_for_all_windows():
    """The constructor names all event attributes without a rule, at the line of the user. The loops do not warn."""
    t = _graph_with_values()
    with pytest.warns(UserWarning) as record:
        r = RollingTimeWindow(t, 2)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "'edge_x'" in str(record[0].message) and "'edge_kind'" in str(record[0].message)
    assert "edge_time" not in str(record[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            assert [g.edge_attrs() for g in r] == [["edge_count"]] * 7


@pytest.mark.parametrize("name", ["edge_x", "edge_kind"])
def test_warning_shows_the_call_that_keeps_the_attribute(name):
    """The advice is a call of `RollingTimeWindow` and works as it is written."""
    t = _graph_with_values()
    del t.data["edge_kind" if name == "edge_x" else "edge_x"]
    window_size = 2
    with pytest.warns(UserWarning, match=f"left out.*{name}") as record:
        RollingTimeWindow(t, window_size)
    advice = str(record[0].message).partition("for example ")[2].removesuffix(".")
    assert advice.startswith(f"RollingTimeWindow(t, window_size, edge_reduce={{\"{name}\"")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        windows = eval(advice, {"RollingTimeWindow": RollingTimeWindow, "t": t, "window_size": window_size})
        assert all(g.edge_attrs() == ["edge_count", name] for g in windows)


def test_rules_for_event_attributes():
    t = _graph_with_values()
    rules = {"edge_x": "sum", "edge_kind": "first", "edge_time": "max"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = RollingTimeWindow(t, 2, step_size=6, edge_reduce=rules)
        first, second = r
    assert r.edge_reduce == rules
    assert first.edges == [("a", "b"), ("b", "c")]
    assert [first[name] if name == "edge_kind" else first[name].tolist() for name in rules] == [
        [30, 30],
        ["r", "t"],
        [2, 2],
    ]
    assert _counts(first) == {("a", "b"): 2, ("b", "c"): 1}
    assert (second["edge_x"].tolist(), second["edge_kind"], second["edge_time"].tolist()) == ([40], ["u"], [7])


def test_rules_in_a_window_without_events():
    r = RollingTimeWindow(_graph_with_values(), 1, step_size=3, edge_reduce={"edge_x": "mean", "edge_kind": "first"})
    empty = list(r)[1]
    assert empty.m == 0
    assert (empty["edge_x"].tolist(), empty["edge_kind"], empty["edge_count"].tolist()) == ([], [], [])


@pytest.mark.parametrize(
    "rules, error, text",
    [
        (["edge_x"], TypeError, "must be a dictionary"),
        ({"edge_y": "sum"}, KeyError, "edge_y"),
        ({"edge_x": "median"}, ValueError, "Unknown rule 'median'"),
        ({"edge_kind": "sum"}, ValueError, "cannot be applied to 'edge_kind'"),
    ],
)
def test_wrong_rules_are_refused_by_the_constructor(rules, error, text):
    with pytest.raises(error, match=text):
        RollingTimeWindow(_graph_with_values(), 2, edge_reduce=rules)


def test_existing_counts_need_a_rule():
    t = TemporalGraph.from_edge_list(EVENTS)
    t["edge_count"] = torch.tensor([1, 2, 3, 4])
    with pytest.raises(ValueError, match="edge_count"):
        RollingTimeWindow(t, 2)
    first = next(iter(RollingTimeWindow(t, 2, edge_reduce={"edge_count": "sum"})))
    assert _counts(first) == {("a", "b"): 3, ("b", "c"): 3}


def test_loop_reads_the_current_events():
    """New times count in the next loop, and in the remaining windows of a loop that has started."""
    t = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 3)])
    r = RollingTimeWindow(t, 1, return_window=True)
    it = iter(r)
    assert next(it)[1] == (1, 2)
    t["edge_time"] = torch.tensor([2, 6])
    assert [(window, _counts(g)) for g, window in it] == [((2, 3), {("a", "b"): 1}), ((3, 4), {})]
    assert _windows(r) == [(2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]


@pytest.mark.parametrize("num_rows", [2, 3])
@pytest.mark.parametrize("size", range(1, 9))
def test_values_in_columns_in_windows_of_any_size(size, num_rows):
    """A window can have as many events as an attribute has rows. The columns are merged in every window."""
    times = range(1, 9)
    t = TemporalGraph.from_edge_list([("a", "b" if time % 2 else "c", time) for time in times])
    t.data["edge_pos_index"] = torch.arange(num_rows)[:, None] * 100 + torch.tensor(times)
    t.data["edge_row_index"] = t.data["edge_pos_index"].T
    rules = {"edge_pos_index": "sum", "edge_row_index": "sum"}
    for g, (start, end) in RollingTimeWindow(t, size, return_window=True, edge_reduce=rules):
        in_window = range(start, min(end, 9))
        groups = [group for group in ([x for x in in_window if x % 2], [x for x in in_window if not x % 2]) if group]
        assert g["edge_count"].tolist() == [len(group) for group in groups]
        expected = [[sum(100 * row + time for time in group) for group in groups] for row in range(num_rows)]
        assert g["edge_pos_index"].tolist() == g["edge_row_index"].T.tolist() == expected


@pytest.mark.parametrize("size", range(1, 8))
def test_values_of_the_whole_graph_are_in_windows_of_any_size(size):
    """No window lacks them, also if it has as many events as such a value has entries."""
    t = TemporalGraph.from_edge_list([("a", "b", time) for time in range(6)])
    values = {
        "title": "contacts",
        "y": torch.tensor([7, 8]),
        "edge_palette": ["red", "blue"],
        "edge_levels": torch.tensor([0.5, 1.5, 2.5]),
        "edge_limits": np.arange(4),
        "edge_unit": "days",
    }
    for name, value in values.items():
        t.data[name] = value
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        windows = list(RollingTimeWindow(t, size))
    assert [g["edge_count"].tolist() for g in windows] == [[min(size, 6 - start)] for start in range(6)]
    for g in windows:
        assert all(g.data[name] is value for name, value in values.items())
    # the sum of windows leaves these values out
    total = windows[0] + windows[1]
    assert total["edge_count"].tolist() == [min(size, 6), min(size, 5)]
    assert not {*values} & {*total.data.keys()}


@pytest.mark.parametrize("step", [0.1, 0.3, 0.7])
@pytest.mark.parametrize("size", [0.25, 0.5, 1, 2])
@pytest.mark.parametrize(
    "times",
    [
        torch.arange(20),
        torch.arange(20) + 1_700_000_000,
        torch.arange(40, dtype=torch.float64) / 10,
        torch.arange(40, dtype=torch.float32) / 10,
    ],
    ids=["whole", "seconds since 1970", "float64", "float32"],
)
def test_windows_with_decimal_limits_against_plain_python(times, size, step):
    """No event is in a wrong window: whole-number times are compared exactly, and limits are rounded like others."""
    edge_index = torch.stack([torch.arange(len(times)), torch.zeros_like(times).long()])
    t = TemporalGraph(Data(edge_index=edge_index, edge_time=times, num_nodes=len(times)))
    stored = times.tolist()
    start, expected = stored[0], []
    while start <= stored[-1]:
        window = (start, start + size)
        first, last = torch.tensor(window, dtype=times.dtype).tolist() if times.is_floating_point() else window
        expected.append((window, [i for i, time in enumerate(stored) if first <= time < last]))
        start += step
    windows = RollingTimeWindow(t, size, step_size=step, return_window=True)
    assert [(window, g.data.edge_index[0].tolist()) for g, window in windows] == expected


def test_windows_over_decimal_times_in_float32():
    """Every window of the size of the step has one event. A limit such as 0.7 is rounded like the time 0.7."""
    times = torch.tensor([k / 10 for k in range(100)])
    t = TemporalGraph(Data(edge_index=torch.zeros((2, 100), dtype=torch.long), edge_time=times, num_nodes=1))
    counts = [g["edge_count"].tolist() for g in RollingTimeWindow(t, 0.1, step_size=0.1)]
    # the sum of 99 steps is a little larger than the last time
    assert counts == [[1]] * 99


def test_decimal_size_of_windows_over_seconds():
    """In float32, the start and the end of these windows were the same number, so all windows were empty."""
    start = 1_700_000_000
    t = TemporalGraph.from_edge_list([("a", "b", start), ("b", "c", start + 30), ("c", "a", start + 90)])
    first, second = RollingTimeWindow(t, 60.0, step_size=60)
    assert _counts(first) == {("a", "b"): 1, ("b", "c"): 1}
    assert _counts(second) == {("c", "a"): 1}
