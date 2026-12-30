"""Temporal graphs, their event graph, and time-respecting walks, paths and centralities.

Origin of every value: brute force over the list of events. An event is (source, target, time).
Event e2 can follow event e1 if target(e1) == source(e2) and 0 < time(e2) - time(e1) <= delta.
A time-respecting walk is a sequence of events in which each event follows the one before. Because
time increases along a walk, there are finitely many walks, and this module simply lists them all.

The length of a walk is its number of events. Two walks that pass the same nodes with different
events are two walks. An event that is listed twice counts as two events.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from typing import Any

from .zoo import TemporalSpec

Event = tuple[Any, Any, float]
Walk = tuple[int, ...]

########################################################################################
# The temporal graph itself
########################################################################################


def events(spec: TemporalSpec) -> list[Event]:
    """Return all events, sorted by (time, source, target). By definition.

    An undirected contact is one event in each direction, an undirected self-loop is one event.
    """
    result = list(spec.events)
    if not spec.directed:
        result += [(target, source, time) for source, target, time in spec.events if source != target]
    return sorted(result, key=lambda event: (event[2], event[0], event[1]))


def size(spec: TemporalSpec) -> dict[str, int]:
    """Return the number of nodes and of edges, isolated nodes included. By definition.

    The number of edges of an undirected temporal graph is its number of contacts, as pathpyG
    documents for `m`: the two directions of a contact count once.
    """
    return {"n": len(spec.nodes), "m": len(spec.events)}


def time_range(spec: TemporalSpec) -> list[float]:
    """Return the time of the first and of the last event. By definition; needs an event."""
    times = [time for _, _, time in spec.events]
    return [min(times), max(times)]


def degrees(spec: TemporalSpec, mode: str) -> dict[Any, int]:
    """Count the events that end at each node (`mode="in"`) or start at it (`mode="out"`). Brute force."""
    count = Counter(event[1 if mode == "in" else 0] for event in events(spec))
    return {node: count[node] for node in spec.nodes}


def neighbours(spec: TemporalSpec) -> dict[Any, dict[str, list]]:
    """Return the sets of successors and predecessors of each node, over all times, sorted. Brute force."""
    return {
        node: {
            "successors": sorted({target for source, target, _ in events(spec) if source == node}),
            "predecessors": sorted({source for source, target, _ in events(spec) if target == node}),
        }
        for node in spec.nodes
    }


def window_events(spec: TemporalSpec, start: float, end: float) -> list[Event]:
    """Return the events with start <= time < end, sorted. The half-open interval is what pathpyG documents."""
    return [event for event in events(spec) if start <= event[2] < end]


def both_directions(spec: TemporalSpec) -> list[Event]:
    """Return each event of a directed temporal graph together with its reversed event, sorted. By definition.

    A self-loop is its own reverse and occurs once, as everywhere in an undirected graph.
    """
    return events(replace(spec, directed=False))


def summed(first: TemporalSpec, second: TemporalSpec) -> dict[str, list]:
    """Return the sorted union of the nodes and all events of both temporal graphs, sorted. By definition."""
    all_events = sorted(events(first) + events(second), key=lambda event: (event[2], event[0], event[1]))
    return {"nodes": sorted({*first.nodes, *second.nodes}), "events": all_events}


def static_graph(spec: TemporalSpec, start: float = -math.inf, end: float = math.inf) -> dict[str, list]:
    """Return all nodes, and one edge per event with start <= time < end, sorted. By definition.

    Repeated events between two nodes are parallel edges, as in pathpyG today.
    """
    return {
        "nodes": list(spec.nodes),
        "edges": sorted((source, target) for source, target, _ in window_events(spec, start, end)),
    }


def weighted_static_graph(spec: TemporalSpec, start: float = -math.inf, end: float = math.inf) -> dict[str, Any]:
    """Return all nodes, and the number of events per node pair with start <= time < end. Brute force."""
    edges = Counter((source, target) for source, target, _ in window_events(spec, start, end))
    return {"nodes": list(spec.nodes), "edges": dict(edges)}


#: When a rolling analysis ends. NOT DECIDED: the documentation of pathpyG does not state it.
#: "last start": as long as the window starts no later than the last event (pathpyG today).
#: "covered": as soon as a window contains the last event.
ROLLING_ENDS = ("last start", "covered")


def rolling_windows(spec: TemporalSpec, size: float, step: float, end: str) -> list[list[float]]:
    """Return the time windows [start, start + size) of a rolling analysis. By definition.

    The first window starts at the first event, and the start moves by `step`. `end` is one of `ROLLING_ENDS`.
    """
    start, last = time_range(spec)
    windows = [[start, start + size]]
    while start + step <= last and (end == "last start" or start + size <= last):
        start += step
        windows.append([start, start + size])
    return windows


def event_value(spec: TemporalSpec, event: Event) -> float:
    """Return a number that is computed from the event, to be used as its attribute. By definition."""
    source, target, time = event
    return 1000 * spec.nodes.index(source) + 100 * spec.nodes.index(target) + time


def node_value(spec: TemporalSpec, node: Any) -> float:
    """Return a number that is computed from the node, to be used as its attribute. By definition."""
    return 10.0 + spec.nodes.index(node)


########################################################################################
# Event graph and time-respecting walks
########################################################################################


def exact(number: float) -> Fraction:
    """Return the decimal number as it is written, so that 0.8 - 0.7 is exactly 0.1."""
    return Fraction(str(number))


def follows(second: Event, first: Event, delta: float) -> bool:
    """Whether `second` can follow `first`: it starts where `first` ends, later, and at most `delta` later."""
    return first[1] == second[0] and 0 < exact(second[2]) - exact(first[2]) <= exact(delta)


@lru_cache(maxsize=None)
def walks(spec: TemporalSpec, delta: float) -> list[list[Walk]]:
    """Return every time-respecting walk; entry k holds those with k + 1 events. Brute force.

    A walk is a tuple of positions in `events(spec)`, so that equal events stay different.
    """
    listed = events(spec)
    levels = [[(position,) for position in range(len(listed))]]
    while levels[-1]:
        levels.append(
            [
                (*walk, position)
                for walk in levels[-1]
                for position, event in enumerate(listed)
                if follows(event, listed[walk[-1]], delta)
            ]
        )
    return levels[:-1]


def _nodes_of(spec: TemporalSpec, walk: Walk) -> tuple:
    """Return the sequence of nodes that a walk passes."""
    listed = events(spec)
    return (listed[walk[0]][0], *(listed[position][1] for position in walk))


def event_pairs(spec: TemporalSpec, delta: float) -> list[tuple[Event, Event]]:
    """Return all pairs of events of which the second can follow the first, sorted. Brute force."""
    listed = events(spec)
    return sorted((first, second) for first in listed for second in listed if follows(second, first, delta))


def walk_counts(spec: TemporalSpec, delta: float, max_length: int, reverse: bool) -> list[tuple[Event, list[int]]]:
    """Return for each event the number of walks with m further events, m = 0 ... max_length. Brute force.

    The walks start with the event, or end with it if `reverse` is true. Sorted by event.
    """
    levels = walks(spec, delta)
    result = []
    for position, event in enumerate(events(spec)):
        end = -1 if reverse else 0
        counts = [
            sum(walk[end] == position for level in levels[m : m + 1] for walk in level) for m in range(max_length + 1)
        ]
        result.append((event, counts))
    return sorted(result)


def walks_of_length(spec: TemporalSpec, delta: float, length: int) -> list[tuple]:
    """Return the node sequences of all walks with exactly `length` events, repetitions kept, sorted. Brute force."""
    return sorted(_nodes_of(spec, walk) for level in walks(spec, delta)[length - 1 : length] for walk in level)


def maximal_walks(spec: TemporalSpec, delta: float, max_length: int | None = None) -> list[tuple]:
    """Return the node sequences of all walks that cannot be extended at either end, sorted. Brute force.

    With `max_length`, a walk that starts like a maximal walk is cut off after `max_length` events
    and kept, as pathpyG documents.
    """
    listed = events(spec)
    has_predecessor = [any(follows(event, other, delta) for other in listed) for event in listed]
    has_successor = [any(follows(other, event, delta) for other in listed) for event in listed]
    return sorted(
        _nodes_of(spec, walk)
        for level in walks(spec, delta)[:max_length]
        for walk in level
        if not has_predecessor[walk[0]] and (not has_successor[walk[-1]] or len(walk) == max_length)
    )


def second_order_edges(spec: TemporalSpec, delta: float) -> dict[tuple, int]:
    """Count the walks u -> v -> w of two events as edges from (u, v) to (v, w). Brute force."""
    return dict(Counter(((u, v), (v, w)) for u, v, w in walks_of_length(spec, delta, 2)))


########################################################################################
# Shortest time-respecting paths and centralities
########################################################################################


@lru_cache(maxsize=None)
def _shortest_walks(spec: TemporalSpec, delta: float, simple: bool = False) -> dict[tuple, list[Walk]]:
    """Return for each pair (source, target) of different nodes all walks with the fewest events.

    With `simple`, only walks that pass no node twice are considered.
    """
    result: dict[tuple, list[Walk]] = {}
    for level in walks(spec, delta):  # by increasing length
        for walk in level:
            passed = _nodes_of(spec, walk)
            if simple and len(set(passed)) < len(passed):
                continue
            pair = (passed[0], passed[-1])
            if pair[0] != pair[1] and (pair not in result or len(result[pair][0]) == len(walk)):
                result.setdefault(pair, []).append(walk)
    return result


def distances(spec: TemporalSpec, delta: float) -> dict[Any, dict[Any, float]]:
    """Return the smallest number of events of a walk from source to target. Brute force.

    The distance is 0 from a node to itself and infinite if there is no walk.
    """
    shortest = _shortest_walks(spec, delta)
    return {
        source: {
            target: 0
            if source == target
            else len(shortest[source, target][0])
            if (source, target) in shortest
            else math.inf
            for target in spec.nodes
        }
        for source in spec.nodes
    }


def predecessors(spec: TemporalSpec, delta: float) -> dict[Any, dict[Any, set]]:
    """Return the nodes that come directly before the target on a shortest walk from the source. Brute force.

    Several shortest walks can give several nodes. The result is {source} from a node to itself (as
    in pathpyG) and {None} if there is no walk.
    """
    shortest = _shortest_walks(spec, delta)
    result: dict[Any, dict[Any, set]] = {}
    for source in spec.nodes:
        result[source] = {}
        for target in spec.nodes:
            found = {_nodes_of(spec, walk)[-2] for walk in shortest.get((source, target), [])}
            result[source][target] = {source} if source == target else found or {None}
    return result


def closeness(spec: TemporalSpec, delta: float) -> dict[Any, float]:
    """Return the sum over all other nodes u of 1 / distance(u, node). Formula on brute-force distances.

    Distances point towards the node. The sum has no factor, because THE NORMALISATION IS NOT DECIDED:
    pathpyG multiplies the sum by n - 1 today, and the article that it cites (Beauchamp 1965) defines
    an index of at most 1. The adapter removes the factor of pathpyG.
    """
    distance = distances(spec, delta)
    return {node: float(sum(1 / distance[u][node] for u in spec.nodes if u != node)) for node in spec.nodes}


#: How betweenness treats a shortest walk that passes a node more than once, which a waiting limit can enforce.
#: Decided: pathpyG counts "per visit". The three agree if no shortest walk does so; the other two show what
#: the decision excludes and are used by no test.
#: "per walk": the walk counts once for the node.
#: "per visit": the walk counts once for each visit of the node.
#: "simple paths": only walks without a repeated node are paths, and the shortest of those count.
REVISITS = ("per walk", "per visit", "simple paths")


def betweenness(spec: TemporalSpec, delta: float, revisits: str) -> dict[Any, float]:
    """Return the sum over all ordered pairs (s, z) of the share of shortest walks that pass the node. Brute force.

    Shortest means fewest events. s, z and the node are different. The sum is not normalised, and nodes
    that no shortest walk passes have the value 0. `revisits` is one of `REVISITS`.
    """
    result = {node: 0.0 for node in spec.nodes}
    for (source, target), shortest in _shortest_walks(spec, delta, simple=revisits == "simple paths").items():
        for node in set(spec.nodes) - {source, target}:
            visits = [_nodes_of(spec, walk).count(node) for walk in shortest]
            passes = visits if revisits == "per visit" else [min(number, 1) for number in visits]
            result[node] += sum(passes) / len(shortest)
    return result


########################################################################################
# Generators with planted clusters
########################################################################################


def attainable_cluster_share(pairs: list[tuple[Event, Event]], cluster: dict[Any, int]) -> float:
    """Return the largest share of two-event walks that can end in the cluster they start in. Formula.

    The last nodes may be exchanged between walks with the same middle node. Of the walks through a
    middle node that start in cluster c, at most as many can end in c as there are last nodes in c, and
    the clusters do not compete, so the maximum is the sum of the smaller of the two numbers.
    """
    starts = Counter((first[1], cluster[first[0]]) for first, _ in pairs)
    ends = Counter((second[0], cluster[second[1]]) for _, second in pairs)
    return sum(min(starts[key], ends[key]) for key in starts) / len(pairs)


def block_walk_times(num_walks: int, walk_length: int, separation: int) -> list[list[int]]:
    """Return the time stamps of each generated walk. Formula.

    The events of a walk take place at consecutive times, and the first event of a walk takes place
    `separation` after the last one of the walk before.
    """
    period = walk_length - 1 + separation
    return [[number * period + step for step in range(walk_length)] for number in range(num_walks)]


def block_walk_share(probability: float, num_clusters: int) -> float:
    """Return the probability that a node lies in the cluster of the node `order` steps before. Formula.

    It is drawn from that cluster with the given probability and otherwise from all nodes, of which
    one in `num_clusters` lies in the cluster.
    """
    return probability + (1 - probability) / num_clusters
