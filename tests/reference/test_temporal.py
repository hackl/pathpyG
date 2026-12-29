"""Temporal graphs, event graphs and time-respecting paths against brute force over the list of events."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from . import adapter_temporal as adapter
from . import oracle_temporal as oracle
from . import zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases
from .zoo import TemporalSpec

########################################################################################
# Temporal graphs that the zoo lacks
########################################################################################

NO_NODES = TemporalSpec("t_empty", (), (), True)
#: Integer IDs and an integer first time stamp: the later time stamps are cut off instead of a crash.
INT_IDS_MIXED_TIMES = TemporalSpec("t_int_ids_mixed_times", (10, 20, 30), ((10, 20, 1), (20, 30, 2.5)), True)
#: Different time stamps and no repeated node pair, so that a shuffle cannot create equal events.
LONG = TemporalSpec(
    "t_long",
    tuple("abcde"),
    (
        ("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("d", "e", 4),
        ("e", "b", 5), ("b", "a", 6), ("a", "c", 7), ("c", "e", 8),
    ),
    True,
)  # fmt: skip
EXTRA = (
    NO_NODES,
    TemporalSpec("t_no_events", tuple("abc"), (), True),
    TemporalSpec("t_one_node", ("a",), (), True),
    TemporalSpec("t_isolated_first", tuple("abcd"), (("b", "c", 1), ("c", "d", 2)), True),
    TemporalSpec("t_int_ids", (10, 20, 30, 40), ((30, 40, 3), (10, 20, 1), (20, 30, 2), (10, 30, 2)), True),
    # 0.7 + 0.1 < 0.8 in floating-point arithmetic, but the events follow each other for delta = 0.1
    TemporalSpec("t_decimal", tuple("abcd"), (("a", "b", 0.7), ("b", "c", 0.8), ("c", "d", 0.9)), True),
    # for delta = 1, the only walk from a to d passes b twice
    TemporalSpec("t_loop_back", tuple("abcd"), (("a", "b", 1), ("b", "c", 2), ("c", "b", 3), ("b", "d", 4)), True),
    # for delta = 1, the only walk from a to c uses the self-loop at b
    TemporalSpec("t_loop_middle", tuple("abc"), (("a", "b", 1), ("b", "b", 2), ("b", "c", 3)), True),
    TemporalSpec("t_self_loop_u", tuple("abc"), (("a", "a", 1), ("a", "b", 2), ("b", "c", 3)), False),
    LONG,
)
#: Shares the nodes a and b with most entries, and adds the node x.
OTHER = TemporalSpec("t_other", ("a", "b", "x"), (("x", "b", 0), ("b", "a", 2), ("a", "x", 9)), True)

#: Random draws of `temporal_clusters`, named like zoo entries.
CLUSTER_DRAWS = [SimpleNamespace(name=f"seed_{seed}", seed=seed) for seed in (0, 1, 2)]

DELTAS = (0, 0.1, 0.5, 1, 2, 4, 100)
SEEDS = range(10)

########################################################################################
# Which measure runs on which entries
########################################################################################

ALL = [*zoo.temporal(), *EXTRA]
DIRECTED = [spec for spec in ALL if spec.directed]
UNDIRECTED = [spec for spec in ALL if not spec.directed]
WITH_EVENTS = [spec for spec in ALL if spec.events]
UNIQUE = [spec for spec in ALL if not spec.has_duplicate_events]
UNIQUE_DIRECTED = [spec for spec in UNIQUE if spec.directed]
#: No repeated time stamp, so that the order of the events is known and no shuffle creates equal events.
DIFFERENT_TIMES = [
    spec for spec in DIRECTED if spec.events and len({time for _, _, time in spec.events}) == len(spec.events)
]
KEEP_DIRECTION = ("get_window", "to_static_graph", "weighted to_static_graph", "sum")

RUNS: dict[str, list[Any]] = {
    # construction and size
    "events": [*ALL, INT_IDS_MIXED_TIMES],
    "events from data": DIRECTED,
    "events from generator": [zoo.by_name("t_chain")],
    "caller data": DIRECTED,
    "nodes without mapping": [spec for spec in WITH_EVENTS if spec.directed and "isolated" not in spec.name],
    "size": ALL,
    "time range": WITH_EVENTS,
    "summary": DIRECTED,
    "degrees": ALL,
    "neighbours": ALL,
    "move graph attribute": [zoo.by_name("t_chain")],
    # attributes
    "read attribute": UNIQUE,
    "read attribute after shuffle": [LONG],
    "write attribute": [spec for spec in UNIQUE_DIRECTED if spec.events],
    "write attribute at unknown time": [zoo.by_name("t_chain")],
    "window attributes": UNIQUE,
    "undirected attributes": UNIQUE_DIRECTED,
    "set attribute after to_undirected": UNIQUE_DIRECTED,
    "static attributes": ALL,
    "event graph attributes": UNIQUE,
    # windows, sums and conversions
    "window": ALL,
    "batch": DIFFERENT_TIMES,
    "to_undirected": DIRECTED,
    "to_undirected direction": DIRECTED,
    "sum with itself": ALL,
    "sum with other": [spec for spec in ALL if spec.name != "t_int_ids"],
    "sum type": ALL,
    "static": ALL,
    "static window": WITH_EVENTS,
    "static empty window": ALL,
    "weighted static": ALL,
    "weighted static window": WITH_EVENTS,
    "rolling windows": WITH_EVENTS,
    "rolling windows weighted": WITH_EVENTS,
    "rolling windows twice": WITH_EVENTS,
    **{f"direction after {operation}": UNDIRECTED for operation in KEEP_DIRECTION},
    # event graph
    "event pairs": ALL,
    "event pair order": ALL,
    "event graph": [spec for spec in UNIQUE if spec.events],
    "event graph without events": [spec for spec in UNIQUE if not spec.events],
    "reduced event graph": [spec for spec in UNIQUE if spec.events],
    "event graph to temporal graph": UNIQUE,
    # walks
    "walk counts": ALL,
    "walks": ALL,
    "causal paths": ALL,
    "walks after writing time": [LONG],
    # shortest paths and centralities
    "distances": ALL,
    "predecessors": ALL,
    "distances from event graph": UNIQUE,
    "predecessors from event graph": UNIQUE,
    "closeness": ALL,
    "betweenness": ALL,
    "betweenness nodes": ALL,
    # after shuffle_time()
    "shuffled assignment": [LONG, zoo.by_name("t_toy_u")],
    "shuffled invariants": DIRECTED,
    "shuffled contacts": UNDIRECTED,
    "shuffled batch": DIFFERENT_TIMES,
    "shuffled event pairs": ALL,
    "shuffled event graph": DIFFERENT_TIMES,
    "shuffled event graph order": DIFFERENT_TIMES,
    "shuffled walk counts": ALL,
    "shuffled walks": ALL,
    "shuffled causal paths": ALL,
    "shuffled second-order edges": [LONG, zoo.by_name("t_dense")],
    "shuffled distances": ALL,
    "shuffled distances from event graph": DIFFERENT_TIMES,
    "shuffled closeness": ALL,
    "shuffled betweenness": ALL,
    # generator
    "planted clusters": CLUSTER_DRAWS,
}

#: These construct the temporal graph from a PyG data object and not from a list of events.
FROM_DATA = ("events from data", "caller data")

########################################################################################
# Known errors of pathpyG
#
# Undecided conventions are not listed: where the oracle knows several readings, the test accepts each.
########################################################################################


def _known(reason: str, measures: str, names: str = "", all_but: str | None = None) -> dict[tuple[str, str], str]:
    """Return one entry per measure and zoo entry.

    `measures` is separated by commas and `names` by spaces. With `all_but`, the entries are all those on
    which the measure runs, except the given ones, which pass today or fail for another reason.
    """
    entries = {}
    for measure in measures.split(", "):
        chosen = (
            names.split()
            if all_but is None
            else [spec.name for spec in RUNS[measure] if spec.name not in all_but.split()]
        )
        entries.update({(measure, name): reason for name in chosen})
    return entries


KNOWN_FAILURES: KnownFailures = {
    # ---- 0.3.2: static graphs and rolling windows
    **_known(
        "0.3.2: to_static_graph takes the number of nodes from the edges and loses or refuses an isolated last node",
        "static, weighted static",
        "t_isolated_last",
    ),
    **_known(
        "0.3.2: to_static_graph crashes without events (RuntimeError)",
        "static, weighted static",
        "t_no_events t_one_node",
    ),
    **_known(
        "0.3.2: to_static_graph crashes on an empty time window (RuntimeError)",
        "static empty window",
        all_but="",
    ),
    **_known(
        "0.3.2: to_static_graph loses or refuses the last nodes if they have no event in the time window",
        "static window, weighted static window",
        all_but="t_one_event t_same_time",
    ),
    **_known(
        "0.3.2: RollingTimeWindow loses the last nodes, or crashes because of them or of an empty window",
        "rolling windows, rolling windows weighted",
        all_but="t_one_event t_same_time t_float_times t_decimal",
    ),
    **_known("0.3.2: RollingTimeWindow is empty on a second iteration", "rolling windows twice", all_but=""),
    # ---- 0.3.2: to_undirected, sums, attributes, construction
    **_known("0.3.2: to_undirected drops node and edge attributes", "undirected attributes", all_but=""),
    **_known("0.3.2: to_undirected stores a self-loop twice", "to_undirected", "t_self_loop t_loop_middle"),
    **_known(
        "0.3.2: is_undirected() is False after to_undirected, so m counts every contact twice",
        "to_undirected direction",
        all_but="",
    ),
    **_known("0.3.2: to_static_graph drops node attributes", "static attributes", all_but=""),
    # a crash, but the repair of is_undirected() after to_undirected() would spread it to those graphs
    **_known(
        "0.3.2: g['edge_x'] = x compares the length with m, half the events if undirected (ValueError)",
        "read attribute",
        "t_chain_u t_toy_u t_self_loop_u",
    ),
    **_known(
        "0.3.2: t1 + t2 sorts the edges but not their time stamps",
        "sum with itself",
        all_but="t_one_event t_no_events t_one_node",
    ),
    **_known(
        "0.3.2: t1 + t2 sorts the edges but not their time stamps", "sum with other", all_but="t_no_events t_one_node"
    ),
    **_known(
        "0.3.2: g[attr, v, w, t] = x ignores t and changes the last event from v to w",
        "write attribute",
        "t_revisit t_toy t_dense",
    ),
    **_known(
        "0.3.2: g[attr, v, w, t] = x ignores t and does not raise for a time without event",
        "write attribute at unknown time",
        "t_chain",
    ),
    **_known("0.3.2: the constructor sorts the data object of the caller", "caller data", "t_unsorted t_toy t_int_ids"),
    **_known("0.3.2: 2.5 becomes 2 because the first time stamp is an integer", "events", "t_int_ids_mixed_times"),
    # ---- 0.3.2: shortest paths and centralities
    **_known(
        "0.3.2: takes m, the number of contacts, for the number of events of an undirected temporal graph",
        "distances, predecessors, distances from event graph, predecessors from event graph, closeness, betweenness,"
        " shuffled distances, shuffled closeness, shuffled betweenness",
        "t_chain_u t_toy_u t_self_loop_u",
    ),
    **_known(
        "0.3.2: takes m, the number of contacts, for the number of events of an undirected temporal graph",
        "betweenness nodes",
        "t_toy_u",
    ),
    **_known(
        "0.3.2: temporal betweenness leaves out nodes at which no event starts",
        "betweenness nodes",
        "t_chain t_gap t_branch t_revisit t_self_loop t_duplicate t_isolated_last t_unsorted t_isolated_first"
        " t_int_ids t_decimal t_loop_back t_loop_middle",
    ),
    # ---- 0.3.2: after shuffle_time()
    **_known(
        "0.3.2: after shuffle_time, extracted walks combine the events of two different orders",
        "shuffled walks, shuffled causal paths",
        "t_chain t_revisit t_unsorted t_toy t_dense t_decimal t_long t_chain_u t_toy_u t_self_loop_u",
    ),
    **_known(
        "0.3.2: after g['time'] = times, extracted walks combine the events of two different orders",
        "walks after writing time",
        "t_long",
    ),
    **_known(
        "0.3.2: after shuffle_time, the second-order model combines the events of two different orders",
        "shuffled second-order edges",
        "t_long t_dense",
    ),
    **_known(
        "0.3.2: after shuffle_time, get_batch does not follow the order of time",
        "shuffled batch",
        "t_chain t_revisit t_self_loop t_float_times t_unsorted t_decimal t_loop_back t_loop_middle t_long",
    ),
    **_known(
        "0.3.2: after shuffle_time, an event graph and its temporal graph have different orders",
        "shuffled event graph order",
        all_but="t_one_event",
    ),
    **_known(
        "0.3.2: after shuffle_time, an event graph and its temporal graph have different orders",
        "shuffled distances from event graph",
        "t_chain t_revisit t_self_loop t_float_times t_unsorted t_decimal t_loop_back t_long",
    ),
    # ---- 0.3.3
    # wrong and silent, but the repair changes the return type of `+`
    **_known(
        "0.3.3 block 1: t1 + t2 is a static Graph instead of a TemporalGraph",
        "sum type",
        all_but="t_no_events t_one_node",
    ),
    **_known(
        "0.3.3 block 1: successors and predecessors crash on a temporal graph (AttributeError: row_ptr)",
        "neighbours",
        all_but="",
    ),
    **_known(
        "0.3.3 block 1: printing a temporal graph without events crashes (RuntimeError)",
        "summary",
        "t_no_events t_one_node",
    ),
    **_known("0.3.3 block 1: from_edge_list refuses a generator (TypeError)", "events from generator", "t_chain"),
    **_known(
        "0.3.3 block 3: temporal_clusters pairs walk ends by position and misses matches in the same cluster",
        "planted clusters",
        all_but="",
    ),
    **_known(
        "0.3.3 block 2: an IndexMap of an empty list crashes (IndexError), so there is no event graph without events",
        "event graph attributes, event graph without events, event graph to temporal graph,"
        " distances from event graph, predecessors from event graph",
        "t_no_events t_one_node",
    ),
    **_known(
        "0.3.3 block 2: IndexMap maps an empty edge index to decimal numbers, so t1 + t2 crashes (ValueError)",
        "sum with itself, sum with other, sum type",
        "t_no_events t_one_node",
    ),
    **_known(
        "0.3.3 block 3: crashes on a temporal graph with one event (AssertionError) or none (ValueError)",
        "distances, predecessors, closeness, betweenness, betweenness nodes,"
        " shuffled distances, shuffled closeness, shuffled betweenness",
        "t_one_event t_no_events t_one_node",
    ),
    **_known(
        "0.3.3 block 3: crashes on a temporal graph with one event (AssertionError)",
        "distances from event graph, predecessors from event graph, shuffled distances from event graph",
        "t_one_event",
    ),
    # ---- 0.3.2: the direction and the contacts of undirected temporal graphs, moving to a device
    **_known(
        "0.3.2: the result for an undirected temporal graph is directed, so its m counts every contact twice",
        "direction after get_window, direction after weighted to_static_graph, direction after sum",
        "t_chain_u t_toy_u t_self_loop_u",
    ),
    **_known(
        "0.3.2: shuffle_time gives the two directions of an undirected contact different times",
        "shuffled contacts",
        "t_chain_u t_toy_u t_self_loop_u",
    ),
    **_known("0.3.2: to(device) leaves graph-level tensors behind", "move graph attribute", "t_chain"),
    # ---- entries that cannot be built, so that every measure fails; must stay last
    # left out: measures that fail for a reason of a later release even if the entry can be built
    **_known(
        "0.3.2: a decimal time stamp after an integer first one crashes from_edge_list (ValueError)",
        ", ".join(
            m
            for m in RUNS
            if any(spec.name == "t_int_then_float" for spec in RUNS[m])
            and m not in (*FROM_DATA, "neighbours", "sum type")
        ),
        "t_int_then_float",
    ),
    **_known(
        "0.3.3 block 2: an IndexMap of an empty list crashes (IndexError), so there is no graph without nodes",
        ", ".join(m for m in RUNS if any(spec.name == "t_empty" for spec in RUNS[m])),
        "t_empty",
    ),
}


def run(measure: str):
    """Return the parametrisation of a test over the entries of its measure."""
    return pytest.mark.parametrize("spec", cases(measure, RUNS[measure], KNOWN_FAILURES))


def windows(spec: TemporalSpec) -> list[tuple[float, float]]:
    """Return time windows with at least one event: all events, all but the last time, only the first, only the last."""
    first, last = oracle.time_range(spec)
    return [(first, last + 1), (first, last), (first, first + 0.5), (last, last + 1)][:: 1 if first < last else 3]


def shuffled(spec: TemporalSpec, seed: int) -> TemporalSpec:
    """Return a directed zoo entry with the events that the temporal graph has after `shuffle_time()`.

    The events of an undirected temporal graph contain both directions already.
    """
    return replace(spec, events=tuple(adapter.temporal_events(spec, seed)), directed=True)


def assert_one_of(found: Any, readings: dict[str, Any]) -> None:
    """Check a result that depends on an undecided convention: it must follow one reading throughout."""
    for expected in readings.values():
        try:
            assert_same(found, expected)
        except AssertionError:
            continue
        return
    name, expected = next(iter(readings.items()))
    assert_same(found, expected, where=f"no reading fits, compared with {name!r}")


########################################################################################
# Construction and size
########################################################################################


@run("events")
def test_events(spec):
    events = adapter.temporal_events(spec)
    assert [time for _, _, time in events] == [time for _, _, time in oracle.events(spec)]
    assert_same(sorted(events), sorted(oracle.events(spec)))


@run("events from data")
def test_events_from_data(spec):
    events = adapter.temporal_events_from_data(spec)
    assert [time for _, _, time in events] == [time for _, _, time in oracle.events(spec)]
    assert_same(sorted(events), sorted(oracle.events(spec)))


@run("events from generator")
def test_events_from_generator(spec):
    assert_same(adapter.temporal_events_from_generator(spec), oracle.events(spec))


@run("caller data")
def test_construction_leaves_the_data_of_the_caller_unchanged(spec):
    before, after = adapter.data_before_and_after_construction(spec)
    assert_same(after, before)


@run("nodes without mapping")
def test_nodes_without_mapping(spec):
    # documented: the index follows the lexicographic (for integers, numeric) order of the IDs
    assert_same(adapter.temporal_nodes_without_mapping(spec), sorted(spec.nodes))


@run("size")
def test_size(spec):
    assert_same(adapter.temporal_size(spec), oracle.size(spec))


@run("time range")
def test_time_range(spec):
    assert_same(adapter.temporal_time_range(spec), oracle.time_range(spec))


@run("summary")
def test_summary(spec):
    different_edges = {(source, target) for source, target, _ in spec.events}
    expected = [len(spec.nodes), len(different_edges), len(spec.events)]
    assert_same(adapter.temporal_summary_numbers(spec), expected)


@run("degrees")
def test_degrees_count_events(spec):
    for mode in ("in", "out"):
        assert_same(adapter.temporal_degrees(spec, mode), oracle.degrees(spec, mode), where=mode)


@run("neighbours")
def test_neighbours(spec):
    assert_same(adapter.temporal_neighbours(spec), oracle.neighbours(spec))


@run("move graph attribute")
def test_moving_to_a_device_moves_graph_attributes(spec):
    # "meta" is a device of PyTorch that every machine has
    assert_same(adapter.device_of_graph_attribute_after_move(spec, "meta"), "meta")


########################################################################################
# Attributes
########################################################################################


def event_values(spec: TemporalSpec) -> dict:
    """Return the attribute that the tests give to each event."""
    return {event: oracle.event_value(spec, event) for event in oracle.events(spec)}


def node_values(spec: TemporalSpec) -> dict:
    """Return the attribute that the tests give to each node."""
    return {node: oracle.node_value(spec, node) for node in spec.nodes}


@run("read attribute")
def test_read_attribute_by_time_stamp(spec):
    assert_same(adapter.event_values_by_time_stamp(spec, event_values(spec)), event_values(spec))


@run("read attribute after shuffle")
def test_read_attribute_by_time_stamp_after_shuffle(spec):
    for seed in SEEDS:
        stored, read = adapter.edge_values_by_time_stamp_after_shuffle(spec, seed)
        assert_same(read, stored, where=f"seed={seed}")


@run("write attribute")
def test_write_attribute_by_time_stamp(spec):
    for event in oracle.events(spec):
        expected = {**event_values(spec), event: -1.0}
        assert_same(
            adapter.event_values_after_update(spec, event_values(spec), event, -1.0), expected, where=str(event)
        )


@run("write attribute at unknown time")
def test_write_attribute_at_unknown_time_raises(spec):
    with pytest.raises(KeyError):
        adapter.event_values_after_update(spec, event_values(spec), ("a", "b", 99), -1.0)


@run("window attributes")
def test_window_keeps_attributes(spec):
    for start, end in windows(spec) if spec.events else [(0, 1)]:
        kept = oracle.window_events(spec, start, end)
        expected = {
            "events": sorted((event, oracle.event_value(spec, event)) for event in kept),
            "nodes": node_values(spec),
        }
        values = adapter.window_values(spec, event_values(spec), node_values(spec), start, end)
        assert_same(values, expected, where=f"[{start}, {end})")


@run("undirected attributes")
def test_to_undirected_keeps_attributes(spec):
    # a new event has the attribute of the event that it reverses
    values = event_values(spec)
    reversed_values = [((v, u, time), value) for (u, v, time), value in values.items() if u != v]
    expected = {"events": sorted([*values.items(), *reversed_values]), "nodes": node_values(spec)}
    assert_same(adapter.undirected_values(spec, values, node_values(spec)), expected)


@run("set attribute after to_undirected")
def test_set_attribute_after_to_undirected(spec):
    # the length is the number of events, not the number of contacts
    values = {event: oracle.event_value(spec, event) for event in oracle.both_directions(spec)}
    assert_same(adapter.event_values_set_after_to_undirected(spec, values), values)


@run("static attributes")
def test_to_static_graph_keeps_node_attributes(spec):
    for weighted in (False, True):
        values = adapter.static_node_values(spec, node_values(spec), weighted)
        assert_same(values, node_values(spec), where=f"weighted={weighted}")


@run("event graph attributes")
def test_event_graph_keeps_event_attributes(spec):
    assert_same(adapter.event_graph_values(spec, event_values(spec), delta=1), event_values(spec))


########################################################################################
# Windows, sums and conversions
########################################################################################


def nodes_and_events(spec: TemporalSpec, events: list) -> dict:
    """Return the expected content of a temporal graph with all nodes of the zoo entry and the given events."""
    return {"n": len(spec.nodes), "nodes": list(spec.nodes), "events": events}


@run("window")
def test_window(spec):
    for start, end in [*(windows(spec) if spec.events else []), (100, 200)]:
        expected = nodes_and_events(spec, oracle.window_events(spec, start, end))
        assert_same(adapter.temporal_window(spec, start, end), expected, where=f"[{start}, {end})")


@run("batch")
def test_batch(spec):
    for first, last in [(0, 1), (0, 2), (1, 3), (0, 100), (2, 2)]:
        expected = nodes_and_events(spec, oracle.events(spec)[first:last])
        assert_same(adapter.temporal_batch(spec, first, last), expected, where=f"{first}:{last}")


@run("to_undirected")
def test_to_undirected(spec):
    assert_same(adapter.undirected_events(spec), nodes_and_events(spec, oracle.both_directions(spec)))


@run("to_undirected direction")
def test_to_undirected_is_undirected(spec):
    # every event of the directed graph is one contact
    assert_same(adapter.direction_after(spec, "to_undirected"), {"undirected": True, "m": len(spec.events)})


@run("sum with itself")
def test_sum_with_itself(spec):
    assert_same(adapter.temporal_sum(spec, spec), oracle.summed(spec, spec))


@run("sum with other")
def test_sum_with_other(spec):
    assert_same(adapter.temporal_sum(spec, OTHER), oracle.summed(spec, OTHER))


@run("sum type")
def test_sum_is_a_temporal_graph(spec):
    assert_same(adapter.sum_is_temporal(spec), True)


@run("static")
def test_static_graph(spec):
    assert_same(adapter.static_graph_edges(spec), oracle.static_graph(spec))


@run("static window")
def test_static_graph_of_window(spec):
    for window in windows(spec):
        assert_same(adapter.static_graph_edges(spec, window), oracle.static_graph(spec, *window), where=str(window))


@run("static empty window")
def test_static_graph_of_empty_window(spec):
    expected = {"nodes": list(spec.nodes), "edges": []}
    assert_same(adapter.static_graph_edges(spec, (100, 200)), expected)


@run("weighted static")
def test_weighted_static_graph(spec):
    assert_same(adapter.weighted_static_graph_edges(spec), oracle.weighted_static_graph(spec))


@run("weighted static window")
def test_weighted_static_graph_of_window(spec):
    for window in windows(spec):
        expected = oracle.weighted_static_graph(spec, *window)
        assert_same(adapter.weighted_static_graph_edges(spec, window), expected, where=str(window))


@pytest.mark.parametrize(
    ("operation", "spec"),
    [
        pytest.param(operation, *case.values, marks=case.marks, id=f"{operation}-{case.id}")
        for operation in KEEP_DIRECTION
        for case in cases(f"direction after {operation}", UNDIRECTED, KNOWN_FAILURES)
    ],
)
def test_undirected_stays_undirected(operation, spec):
    contacts = [frozenset(event[:2]) for event in spec.events]
    number = {"sum": 2 * len(contacts), "weighted to_static_graph": len(set(contacts))}.get(operation, len(contacts))
    assert_same(adapter.direction_after(spec, operation), {"undirected": True, "m": number})


def assert_rolling_windows(spec: TemporalSpec, static_graph: Any, weighted: bool) -> None:
    """Compare the windows and their static graphs. The end of the analysis is not decided, see the oracle."""
    sizes = [(1, 1), (2, 1), (3, 2)]
    found = {(size, step): adapter.rolling_window_graphs(spec, size, step, weighted) for size, step in sizes}
    readings = {
        end: {
            (size, step): [
                {"window": window, **static_graph(spec, *window)}
                for window in oracle.rolling_windows(spec, size, step, end)
            ]
            for size, step in sizes
        }
        for end in oracle.ROLLING_ENDS
    }
    assert_one_of(found, readings)


@run("rolling windows")
def test_rolling_windows(spec):
    assert_rolling_windows(spec, oracle.static_graph, weighted=False)


@run("rolling windows weighted")
def test_rolling_windows_weighted(spec):
    assert_rolling_windows(spec, oracle.weighted_static_graph, weighted=True)


@run("rolling windows twice")
def test_rolling_windows_can_be_iterated_twice(spec):
    # a window over all events, and a step such that it is the only one
    first, last = oracle.time_range(spec)
    expected = [sorted(oracle.weighted_static_graph(spec)["edges"])]
    assert_same(adapter.rolling_window_edges_twice(spec, last - first + 1, last - first + 1), [expected, expected])


########################################################################################
# Event graph
########################################################################################


def event_graph_content(spec: TemporalSpec, delta: float) -> dict:
    """Return the expected content of the event graph."""
    pairs = oracle.event_pairs(spec, delta)
    return {
        "events": oracle.events(spec),
        "number_of_events": len(oracle.events(spec)),
        "number_of_nodes": len(spec.nodes),
        "time_range": oracle.time_range(spec),
        "number_of_pairs": len(pairs),
        "gaps": {(first, second): second[2] - first[2] for first, second in pairs},
    }


@run("event pairs")
def test_event_pairs(spec):
    for delta in DELTAS:
        assert_same(adapter.event_graph_pairs(spec, delta), oracle.event_pairs(spec, delta), where=f"delta={delta}")


@run("event pair order")
def test_event_pairs_are_ordered(spec):
    # documented: by the time of the first event, then by the index of the first and of the second event
    for seed in (None, *SEEDS):
        order = adapter.event_graph_pair_order(spec, 4, seed)
        assert order == sorted(order), f"seed={seed}"


@run("event graph")
def test_event_graph(spec):
    for delta in DELTAS:
        expected = event_graph_content(spec, delta)
        assert_same(adapter.event_graph_content(spec, delta), expected, where=f"delta={delta}")


@run("event graph without events")
def test_event_graph_without_events(spec):
    found = adapter.temporal_graph_of_event_graph(spec, reduced=False)
    assert_same(found, nodes_and_events(spec, []))


@run("reduced event graph")
def test_reduced_event_graph(spec):
    for delta, decrement in [(4, 2), (2, 1), (1, 1), (1, 0.5), (0.2, 0.1)]:
        expected = event_graph_content(spec, round(delta - decrement, 6))
        found = adapter.reduced_event_graph_content(spec, delta, decrement)
        assert_same(found, expected, where=f"delta={delta} - {decrement}")


@run("event graph to temporal graph")
def test_event_graph_gives_back_the_temporal_graph(spec):
    for reduced in (False, True):
        found = adapter.temporal_graph_of_event_graph(spec, reduced)
        assert_same(found, nodes_and_events(spec, oracle.events(spec)), where=f"reduced={reduced}")


def test_event_graph_labels():
    # by hand; the adapter reads the event from the label
    expected = [(("a", "b", 1), ("b", "c", 2)), (("b", "c", 2), ("c", "d", 3))]
    assert_same(adapter.event_graph_labels(zoo.by_name("t_chain"), delta=1), expected)


@pytest.mark.parametrize("spec", zoo.temporal(duplicates=True), ids=str)
def test_event_graph_refuses_duplicate_events(spec):
    with pytest.raises(ValueError):
        adapter.event_graph_content(spec, delta=1)


def test_reducing_delta_below_zero_raises():
    with pytest.raises(ValueError):
        adapter.reduced_event_graph_content(zoo.by_name("t_chain"), delta=1, decrement=2)


########################################################################################
# Walks
########################################################################################


def weighted(walks: list[tuple]) -> list[tuple]:
    """Return the walks with weight one each, as pathpyG documents."""
    return [(walk, 1.0) for walk in walks]


@run("walk counts")
def test_walk_counts(spec):
    for delta in DELTAS:
        for reverse in (False, True):
            for max_length in (0, 3):
                found = adapter.event_walk_counts(spec, delta, max_length, reverse)
                expected = oracle.walk_counts(spec, delta, max_length, reverse)
                assert_same(found, expected, where=f"delta={delta}, reverse={reverse}")


@run("walks")
def test_walks_of_a_length(spec):
    for delta in DELTAS:
        for length in (1, 2, 3, 4):
            found = adapter.time_respecting_walks(spec, delta, length)
            assert_same(
                found, weighted(oracle.walks_of_length(spec, delta, length)), where=f"delta={delta}, length={length}"
            )


@run("causal paths")
def test_causal_paths(spec):
    for delta in DELTAS:
        for max_length in (None, 1, 2, 3):
            found = adapter.causal_paths(spec, delta, max_length)
            expected = weighted(oracle.maximal_walks(spec, delta, max_length))
            assert_same(found, expected, where=f"delta={delta}, max_length={max_length}")


@run("walks after writing time")
def test_walks_after_writing_time(spec):
    events, walks = adapter.walks_after_writing_time(spec, times=[8, 3, 5, 1, 7, 2, 6, 4], delta=4, length=2)
    assert_same(walks, weighted(oracle.walks_of_length(replace(spec, events=tuple(events)), 4, 2)))


def test_walks_of_length_zero_raise():
    with pytest.raises(ValueError):
        adapter.time_respecting_walks(zoo.by_name("t_chain"), delta=1, length=0)


########################################################################################
# Shortest paths and centralities
########################################################################################


def assert_predecessors(found: dict, allowed: dict, where: str) -> None:
    """Check that each predecessor is one of the allowed ones; several shortest paths allow several."""
    assert set(found) == set(allowed), where
    for source in allowed:
        assert set(found[source]) == set(allowed[source]), where
        for target in allowed[source]:
            value = found[source][target]
            assert value in allowed[source][target], f"{where}, {source} to {target}: {value!r} before the target"


@run("distances")
def test_distances(spec):
    for delta in DELTAS:
        assert_same(adapter.temporal_distances(spec, delta), oracle.distances(spec, delta), where=f"delta={delta}")


@run("predecessors")
def test_predecessors(spec):
    for delta in DELTAS:
        assert_predecessors(
            adapter.temporal_predecessors(spec, delta), oracle.predecessors(spec, delta), f"delta={delta}"
        )


@run("distances from event graph")
def test_distances_from_event_graph(spec):
    for delta in DELTAS:
        found = adapter.temporal_distances(spec, delta, from_event_graph=True)
        assert_same(found, oracle.distances(spec, delta), where=f"delta={delta}")


@run("predecessors from event graph")
def test_predecessors_from_event_graph(spec):
    for delta in DELTAS:
        found = adapter.temporal_predecessors(spec, delta, from_event_graph=True)
        assert_predecessors(found, oracle.predecessors(spec, delta), f"delta={delta}")


@pytest.mark.parametrize("both", [True, False])
def test_shortest_paths_need_exactly_one_graph(both):
    with pytest.raises((AssertionError, TypeError, ValueError)):
        adapter.temporal_distances_with_wrong_arguments(zoo.by_name("t_chain"), both)


@run("closeness")
def test_closeness(spec):
    # without a normalisation, which is not decided, see the oracle and the adapter
    for delta in DELTAS:
        assert_same(adapter.temporal_closeness(spec, delta), oracle.closeness(spec, delta), where=f"delta={delta}")


@run("betweenness")
def test_betweenness(spec):
    # t_loop_back and t_loop_middle have shortest walks that pass a node twice; how to count them is not decided
    found = {delta: adapter.temporal_betweenness(spec, delta) for delta in DELTAS}
    readings = {
        revisits: {delta: oracle.betweenness(spec, delta, revisits) for delta in DELTAS} for revisits in oracle.REVISITS
    }
    assert_one_of(found, readings)


@run("betweenness nodes")
def test_betweenness_lists_every_node(spec):
    for delta in DELTAS:
        assert_same(adapter.nodes_with_temporal_betweenness(spec, delta), sorted(spec.nodes), where=f"delta={delta}")


########################################################################################
# After shuffle_time(): the same answers as for a temporal graph built from the shuffled events
########################################################################################


@run("shuffled assignment")
def test_shuffle_moves_the_times(spec):
    # without this test, a shuffle that does nothing would pass all others
    assignments = {tuple(sorted(adapter.temporal_events(spec, seed))) for seed in SEEDS}
    assert len(assignments) > 1, "every seed gives the same events"
    assert assignments != {tuple(sorted(oracle.events(spec)))}
    assert tuple(sorted(adapter.temporal_events(spec, 0))) in assignments, "a seed does not fix the shuffle"


@run("shuffled invariants")
def test_shuffle_changes_only_which_event_has_which_time(spec):
    for seed in SEEDS:
        events = adapter.temporal_events(spec, seed)
        assert_same(sorted(event[:2] for event in events), sorted(event[:2] for event in spec.events))
        assert_same(sorted(event[2] for event in events), sorted(event[2] for event in spec.events))
        assert_same(adapter.temporal_size(spec, seed), oracle.size(spec))
        if spec.events:
            assert_same(adapter.temporal_time_range(spec, seed), oracle.time_range(spec))


@run("shuffled contacts")
def test_shuffle_keeps_contacts_together(spec):
    # both directions of an undirected contact take place at the same time, and the contacts exchange their times
    for seed in SEEDS:
        events = adapter.temporal_events(spec, seed)
        assert_same(
            sorted((target, source, time) for source, target, time in events), sorted(events), where=f"seed={seed}"
        )
        contacts = [event for event in events if event[0] <= event[1]]
        assert_same(sorted(event[:2] for event in contacts), sorted(tuple(sorted(e[:2])) for e in spec.events))
        assert_same(sorted(event[2] for event in contacts), sorted(event[2] for event in spec.events))


@run("shuffled batch")
def test_batch_after_shuffle(spec):
    # documented: the numbers refer to the list of events ordered by time
    for seed in SEEDS:
        expected = nodes_and_events(spec, oracle.events(shuffled(spec, seed))[0:2])
        assert_same(adapter.temporal_batch(spec, 0, 2, seed), expected, where=f"seed={seed}")


@run("shuffled event pairs")
def test_event_pairs_after_shuffle(spec):
    for seed in SEEDS:
        assert_same(
            adapter.event_graph_pairs(spec, 2, seed), oracle.event_pairs(shuffled(spec, seed), 2), where=f"seed={seed}"
        )


@run("shuffled event graph")
def test_event_graph_after_shuffle(spec):
    for seed in SEEDS:
        expected = event_graph_content(shuffled(spec, seed), 2)
        assert_same(adapter.event_graph_content(spec, 2, seed), expected, where=f"seed={seed}")


@run("shuffled event graph order")
def test_event_graph_and_its_temporal_graph_agree_after_shuffle(spec):
    # node i of the event graph is event i of the temporal graph that belongs to it
    for seed in SEEDS:
        nodes, events = adapter.event_order_in_event_graph(spec, seed)
        assert_same(nodes, events, where=f"seed={seed}")


@run("shuffled walk counts")
def test_walk_counts_after_shuffle(spec):
    for seed in SEEDS:
        for reverse in (False, True):
            expected = oracle.walk_counts(shuffled(spec, seed), 2, 3, reverse)
            assert_same(adapter.event_walk_counts(spec, 2, 3, reverse, seed), expected, where=f"seed={seed}")


@run("shuffled walks")
def test_walks_after_shuffle(spec):
    for seed in SEEDS:
        for length in (1, 2, 3):
            expected = weighted(oracle.walks_of_length(shuffled(spec, seed), 2, length))
            assert_same(adapter.time_respecting_walks(spec, 2, length, seed), expected, where=f"seed={seed}")


@run("shuffled causal paths")
def test_causal_paths_after_shuffle(spec):
    for seed in SEEDS:
        expected = weighted(oracle.maximal_walks(shuffled(spec, seed), 2))
        assert_same(adapter.causal_paths(spec, 2, seed=seed), expected, where=f"seed={seed}")


@pytest.mark.parametrize("spec", [LONG, zoo.by_name("t_dense"), *UNDIRECTED], ids=str)
def test_second_order_edges(spec):
    assert_same(adapter.temporal_second_order_edges(spec, 2), oracle.second_order_edges(spec, 2))


@run("shuffled second-order edges")
def test_second_order_edges_after_shuffle(spec):
    for seed in SEEDS:
        expected = oracle.second_order_edges(shuffled(spec, seed), 4)
        assert_same(adapter.temporal_second_order_edges(spec, 4, seed), expected, where=f"seed={seed}")


@run("shuffled distances")
def test_distances_after_shuffle(spec):
    for seed in SEEDS:
        expected = shuffled(spec, seed)
        assert_same(adapter.temporal_distances(spec, 2, seed), oracle.distances(expected, 2), where=f"seed={seed}")
        assert_predecessors(
            adapter.temporal_predecessors(spec, 2, seed), oracle.predecessors(expected, 2), f"seed={seed}"
        )


@run("shuffled distances from event graph")
def test_distances_from_event_graph_after_shuffle(spec):
    for seed in SEEDS:
        found = adapter.temporal_distances(spec, 2, seed, from_event_graph=True)
        assert_same(found, oracle.distances(shuffled(spec, seed), 2), where=f"seed={seed}")


@run("shuffled closeness")
def test_closeness_after_shuffle(spec):
    for seed in SEEDS:
        assert_same(
            adapter.temporal_closeness(spec, 2, seed), oracle.closeness(shuffled(spec, seed), 2), where=f"seed={seed}"
        )


@run("shuffled betweenness")
def test_betweenness_after_shuffle(spec):
    found = {seed: adapter.temporal_betweenness(spec, 2, seed) for seed in SEEDS}
    readings = {
        revisits: {seed: oracle.betweenness(shuffled(spec, seed), 2, revisits) for seed in SEEDS}
        for revisits in oracle.REVISITS
    }
    assert_one_of(found, readings)


########################################################################################
# Generators with planted clusters
########################################################################################


@pytest.mark.parametrize("draw", cases("planted clusters", CLUSTER_DRAWS, KNOWN_FAILURES))
def test_temporal_clusters_reach_the_attainable_share(draw):
    # documented: `cluster_strength=1.0` gives the strongest signal the topology allows
    pairs, cluster = adapter.planted_cluster_walks(num_walks=3000, seed=draw.seed)
    assert len(pairs) == 3000 and all(first[1] == second[0] for first, second in pairs)
    share = sum(cluster[first[0]] == cluster[second[1]] for first, second in pairs) / len(pairs)
    assert_same(share, oracle.attainable_cluster_share(pairs, cluster))


@pytest.mark.parametrize(
    ("order", "walk_length", "separation"), [(1, 3, 1), (2, None, 1), (2, 5, 4), (3, 4, 2)], ids=str
)
def test_block_walks(order, walk_length, separation):
    # with probability 1, every node lies in the cluster of the node `order` steps before
    walks, cluster = adapter.block_walks(200, order, walk_length, 1.0, separation, seed=0)
    times = [[time for _, _, time in walk] for walk in walks]
    assert_same(times, oracle.block_walk_times(200, walk_length or order, separation))
    assert_same(sorted(cluster), list(range(12)))
    assert_same(sorted(cluster.values()), [0] * 4 + [1] * 4 + [2] * 4)
    for walk in walks:
        assert all(first[1] == second[0] for first, second in zip(walk, walk[1:]))
        nodes = [walk[0][0], *(target for _, target, _ in walk)]
        assert all(cluster[u] == cluster[v] for u, v in zip(nodes, nodes[order:]))


@pytest.mark.parametrize("probability", [0.0, 0.5, 0.8])
def test_block_walks_depend_only_on_the_node_order_steps_before(probability):
    walks, cluster = adapter.block_walks(20000, 2, None, probability, 1, seed=0)
    middle = sum(cluster[first[0]] == cluster[first[1]] for first, _ in walks) / len(walks)
    end = sum(cluster[first[0]] == cluster[second[1]] for first, second in walks) / len(walks)
    # five standard deviations of a share of 20000 independent draws are at most 0.018
    assert_same(middle, oracle.block_walk_share(0, 3), tol=0.018)
    assert_same(end, oracle.block_walk_share(probability, 3), tol=0.018)


def test_known_failures_are_used():
    used = [(measure, spec.name) for measure, specs in RUNS.items() for spec in specs]
    assert_no_stale_entries(KNOWN_FAILURES, used)
