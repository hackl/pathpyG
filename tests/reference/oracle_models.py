"""Higher-order and multi-order models: the right answers, by enumeration and by formula.

Two kinds of data are modelled, and both are reduced to weighted walks, a list of pairs
(tuple of node IDs, weight):

- observed walks, given as they are;
- a temporal graph, whose observations are all time-respecting walks of exactly `walk_length`
  events, each with weight 1. `time_respecting_walks` enumerates them.

A layer of order k is a dictionary with "nodes", the sorted paths of k nodes, and "edges", a
dictionary from each path of k + 1 nodes to its weight. A path is always a tuple, also for k = 1;
the only node of order 0 is the empty path, and its edges are the paths of one node.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
from scipy.stats import chi2

from .zoo import GraphSpec, TemporalSpec

Walks = Sequence[tuple[tuple, float]]
Transitions = Iterable[tuple[Any, Any]]


def sorted_paths(paths: Iterable[tuple]) -> list[tuple]:
    """Return the paths in a fixed order that does not depend on the type of the node IDs."""
    return sorted(paths, key=repr)


########################################################################################
# Layers of observed walks
########################################################################################


def occurrences(walks: Walks, num_nodes: int) -> dict[tuple, float]:
    """Count how often every path of `num_nodes` nodes occurs in the walks. Origin: brute force.

    Every position of every walk counts, multiplied by the weight of the walk.
    """
    count: dict[tuple, float] = defaultdict(float)
    for walk, weight in walks:
        for start in range(len(walk) - num_nodes + 1):
            count[tuple(walk[start : start + num_nodes])] += weight
    return dict(count)


def path_layer(nodes: Sequence, walks: Walks, order: int) -> dict[str, Any]:
    """Return the layer of the given order of observed walks. Origin: brute force.

    The nodes are the paths of `order` nodes that occur, the edges the paths of `order` + 1 nodes,
    weighted by their occurrences. The orders 0 and 1 represent every node ID, also those no walk
    visits: with a weight of zero in order 0, as an isolated node in order 1.
    """
    edges = occurrences(walks, order + 1)
    if order == 0:
        return {"nodes": [()], "edges": {(node,): edges.get((node,), 0.0) for node in nodes}}
    paths = [(node,) for node in nodes] if order == 1 else occurrences(walks, order)
    return {"nodes": sorted_paths(paths), "edges": edges}


########################################################################################
# Layers of temporal graphs
########################################################################################


def stored_events(spec: TemporalSpec) -> list[tuple]:
    """Return the events with an undirected contact as one event per direction (a self-loop once)."""
    events = []
    for source, target, time in spec.events:
        events.append((source, target, time))
        if not spec.directed and source != target:
            events.append((target, source, time))
    return events


def time_respecting_event_walks(events: Sequence[tuple], delta: float, num_events: int) -> Iterator[tuple[int, ...]]:
    """Yield every time-respecting walk of `num_events` events as event positions. Origin: brute force.

    An event (v, w, t') can follow an event (u, v, t) if 0 < t' - t <= delta. Duplicate events are
    different events.
    """
    starting_at = defaultdict(list)
    for index, (source, _, time) in enumerate(events):
        starting_at[source].append((time, index))
    for entries in starting_at.values():
        entries.sort()

    def following(index: int) -> list[int]:
        _, target, time = events[index]
        entries = starting_at.get(target, [])
        found = []
        for later_time, later in entries[bisect_right(entries, (time, len(events))) :]:
            if later_time - time > delta:
                break
            found.append(later)
        return found

    continuations = [following(index) for index in range(len(events))] if num_events > 1 else []

    def extend(walk: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
        if len(walk) == num_events:
            yield walk
            return
        for later in continuations[walk[-1]]:
            yield from extend((*walk, later))

    for index in range(len(events)):
        yield from extend((index,))


def time_respecting_walks(events: Sequence[tuple], delta: float, num_events: int) -> Iterator[tuple]:
    """Yield the node path of every time-respecting walk, once per sequence of events that realises it."""
    for walk in time_respecting_event_walks(events, delta, num_events):
        yield (events[walk[0]][0], *(events[index][1] for index in walk))


def temporal_observations(events: Sequence[tuple], delta: float, walk_length: int) -> list[tuple[tuple, int]]:
    """Return the observations of a temporal graph as weighted walks. Origin: brute force.

    The observations are all time-respecting walks of exactly `walk_length` events. Walks along the
    same nodes are merged and their number is the weight, which changes none of the statistics.
    """
    return list(Counter(time_respecting_walks(events, delta, walk_length)).items())


def temporal_layer(
    nodes: Sequence, events: Sequence[tuple], delta: float, order: int, observations: Walks
) -> dict[str, Any]:
    """Return the layer of the given order of a temporal graph. Origin: brute force.

    The nodes are the paths of all time-respecting walks of `order` - 1 events (order 1: all node
    IDs), the edges those of `order` events. The weight of an edge is its number of occurrences in
    the observations, which is zero if no observation contains it. "distinct_walks" holds the number
    of time-respecting walks of `order` events that realise the edge; order 0 has none.
    """
    if order == 0:
        return path_layer(nodes, observations, 0)
    distinct = Counter(time_respecting_walks(events, delta, order))
    weight = occurrences(observations, order + 1)
    paths = [(node,) for node in nodes] if order == 1 else set(time_respecting_walks(events, delta, order - 1))
    return {
        "nodes": sorted_paths(paths),
        "edges": {path: weight.get(path, 0) for path in distinct},
        "distinct_walks": dict(distinct),
    }


def sum_of_layers(layer: dict[str, Any], other: dict[str, Any], reduce: Any) -> dict[str, Any]:
    """Return the union of two layers of temporal graphs. Origin: definition.

    The weights of an edge that both layers have are added, because they count observations. Its
    numbers of distinct walks are combined by `reduce`, a function of a list of numbers.
    """
    result: dict[str, Any] = {"nodes": sorted_paths({*layer["nodes"], *other["nodes"]})}
    for name, combine in (("edges", sum), ("distinct_walks", reduce)):
        both = (layer.get(name, {}), other.get(name, {}))
        result[name] = {
            path: combine([values[path] for values in both if path in values]) for path in {**both[0], **both[1]}
        }
    return result


########################################################################################
# Views of a layer
########################################################################################


def transition_probabilities(layer: dict[str, Any], weighted: bool) -> dict[tuple, float]:
    """Return the relative frequency of every edge among the edges that leave the same node.

    Unweighted, every edge counts once. If all edges of a node have weight zero, no frequency is
    defined, and its edges are left out. Origin: formula.
    """
    weight = layer["edges"] if weighted else dict.fromkeys(layer["edges"], 1)
    leaving: dict[tuple, float] = defaultdict(float)
    for path, value in weight.items():
        leaving[path[:-1]] += value
    return {path: value / leaving[path[:-1]] for path, value in weight.items() if leaving[path[:-1]]}


def first_order_projection(nodes: Sequence, layer: dict[str, Any], mode: str) -> dict[str, Any]:
    """Replace every node of a layer by the last or the first node of its path and add the weights.

    The edge v0 ... vk leads from the path v0 ... v(k-1) to the path v1 ... vk, so it is projected
    onto (v(k-1), vk) for "last" and onto (v0, v1) for "first". Origin: definition.
    """
    edges: dict[tuple, float] = defaultdict(float)
    for path, weight in layer["edges"].items():
        edges[path[-2:] if mode == "last" else path[:2]] += weight
    return {"nodes": sorted_paths((node,) for node in nodes), "edges": dict(edges)}


def bipartite_pairs(layer: dict[str, Any], mode: str) -> list[list]:
    """Pair every node of a layer with the last node of its path, the first one, or both.

    With "both", a path has two pairs, also if its first and last node are the same. Origin:
    definition.
    """
    pairs = []
    if mode in ("first", "both"):
        pairs += [[path, path[0]] for path in layer["nodes"]]
    if mode in ("last", "both"):
        pairs += [[path, path[-1]] for path in layer["nodes"]]
    return sorted(pairs, key=repr)


def graph_layer(spec: GraphSpec, weights: Sequence[float]) -> dict[str, Any]:
    """Return the layer of order 1 of a static graph; `weights` holds one weight per listed edge.

    Parallel edges are merged and their weights added. An undirected edge counts in both directions
    and an undirected self-loop once, as in the degrees of pathpyG. Origin: brute force.
    """
    edges: dict[tuple, float] = defaultdict(float)
    for (source, target), weight in zip(spec.edges, weights):
        edges[(source, target)] += weight
        if not spec.directed and source != target:
            edges[(target, source)] += weight
    return {"nodes": sorted_paths((node,) for node in spec.nodes), "edges": dict(edges)}


########################################################################################
# Likelihood and evidence
########################################################################################


def _transition_counts(walks: Walks, history_length: int) -> dict[tuple, dict[Any, float]]:
    """Count what follows every path of `history_length` nodes, over all positions."""
    counts: dict[tuple, dict[Any, float]] = defaultdict(lambda: defaultdict(float))
    for path, weight in occurrences(walks, history_length + 1).items():
        counts[path[:-1]][path[-1]] += weight
    return counts


def log_likelihood(walks: Walks, order: int, fitted_on: Walks | None = None) -> float:
    """Return the log-likelihood of the walks under a multi-order model. Origin: formula.

    The node at position i of a walk is drawn given the min(i, order) nodes before it. The
    probability of a transition is its relative frequency over all positions of the walks in
    `fitted_on` (by default the walks themselves), so for order 0 it is the visitation frequency.
    The result is minus infinity if a transition never occurs in `fitted_on`.
    """
    fitted_on = walks if fitted_on is None else fitted_on
    counts = [_transition_counts(fitted_on, length) for length in range(order + 1)]
    totals = [{history: sum(row.values()) for history, row in table.items()} for table in counts]
    result = 0.0
    for walk, weight in walks:
        for position, node in enumerate(walk):
            length = min(position, order)
            history = tuple(walk[position - length : position])
            count = counts[length].get(history, {}).get(node, 0)
            if count == 0:
                return -math.inf
            result += weight * math.log(count / totals[length][history])
    return result


def _drawn_transitions(walks: Walks, order: int) -> dict[tuple, dict[Any, float]]:
    """Count the transitions a model of the given order draws: history -> next node -> weight."""
    counts: dict[tuple, dict[Any, float]] = defaultdict(lambda: defaultdict(float))
    for walk, weight in walks:
        for position, node in enumerate(walk):
            counts[tuple(walk[max(0, position - order) : position])][node] += weight
    return counts


def _number_of_successors(nodes: Sequence, transitions: Transitions) -> dict[tuple, int]:
    """Return how many nodes may follow a history, keyed by its last node, () for the empty one."""
    successors: dict[tuple, set] = defaultdict(set)
    successors[()] = set(nodes)
    for source, target in transitions:
        successors[(source,)].add(target)
    return {last: len(targets) for last, targets in successors.items()}


def log_evidence(nodes: Sequence, walks: Walks, transitions: Transitions, order: int, prior: float) -> float:
    """Return the log marginal likelihood of the walks under a flat Dirichlet prior. Origin: formula.

    For every history h with the possible successors S(h), n(h) observed transitions and n(h, v) of
    them to v: log G(a |S|) - log G(a |S| + n(h)) + sum over v of log G(a + n(h, v)) - log G(a), with
    the Gamma function G and the prior a. A model of order K uses the histories of min(i, K) nodes.
    `transitions` says which node may follow which; every node may be the first of a walk.
    """
    support = _number_of_successors(nodes, transitions)
    result = 0.0
    for history, row in _drawn_transitions(walks, order).items():
        concentration = prior * support[history[-1:]]
        result += math.lgamma(concentration) - math.lgamma(concentration + sum(row.values()))
        result += sum(math.lgamma(prior + count) - math.lgamma(prior) for count in row.values())
    return result


def evidence_by_urn(nodes: Sequence, walks: Walks, transitions: Transitions, order: int, prior: float) -> Fraction:
    """Return the evidence itself, as an exact fraction, for integer weights. Origin: brute force.

    Needs no Gamma function: the transitions are drawn one after the other from a Polya urn, in which
    v follows h with the probability (a + earlier draws of v after h) / (a |S(h)| + earlier draws
    after h). `log_evidence` is the logarithm of the product of these probabilities.
    """
    support = _number_of_successors(nodes, transitions)
    alpha = Fraction(prior)
    result = Fraction(1)
    for history, row in _drawn_transitions(walks, order).items():
        drawn = 0
        for count in row.values():
            assert count == int(count), "the urn needs integer weights"
            for repetition in range(int(count)):
                result *= (alpha + repetition) / (alpha * support[history[-1:]] + drawn)
                drawn += 1
    return result


########################################################################################
# Degrees of freedom and model selection
########################################################################################


def degrees_of_freedom(nodes: Sequence, transitions: Transitions, order: int, per_history: bool) -> int:
    """Return the number of free parameters of a multi-order model. Origin: brute force.

    (|V| - 1) + sum over k = 1 .. order of (number of paths of k + 1 nodes) - C(k). The paths are
    enumerated in the first-order graph given by `transitions`. C(k) is the number of paths of k
    nodes that can be continued (`per_history`), or the number of nodes at which a path of k edges
    starts.
    """
    successors: dict[Any, set] = defaultdict(set)
    for source, target in transitions:
        successors[source].add(target)
    paths = [(node,) for node in nodes]
    result = len(paths) - 1
    for _ in range(order):
        longer = [(*path, node) for path in paths for node in successors.get(path[-1], ())]
        result += len(longer)
        result -= len({path[:-1] for path in longer}) if per_history else len({path[0] for path in longer})
        paths = longer
    return result


def degrees_of_freedom_by_matrix(nodes: Sequence, transitions: Transitions, order: int, per_history: bool) -> int:
    """Return the same as `degrees_of_freedom` from powers of the adjacency matrix. Origin: formula.

    The entry (v, w) of the k-th power of the binary adjacency matrix is the number of paths of k
    edges from v to w. Serves graphs with too many paths to enumerate them.
    """
    index = {node: position for position, node in enumerate(nodes)}
    adjacency = np.zeros((len(index), len(index)), dtype=np.int64)
    for source, target in transitions:
        adjacency[index[source], index[target]] = 1
    can_continue = adjacency.sum(axis=1) > 0
    power = np.eye(len(index), dtype=np.int64)
    result = len(index) - 1
    for _ in range(order):
        longer = power @ adjacency
        result += int(longer.sum())
        result -= int(power[:, can_continue].sum()) if per_history else int((longer.sum(axis=1) > 0).sum())
        power = longer
    return result


def p_value(log_likelihoods: Sequence[float], parameters: Sequence[int], null_order: int, order: int) -> float:
    """Return the p-value of the likelihood ratio test of two nested models. Origin: formula.

    P(X > x) for x = -2 (log L(null_order) - log L(order)) and a chi-squared X with as many degrees
    of freedom as `order` has additional parameters. Without additional parameters the value depends
    on a definition, see `p_values_without_parameters`.
    """
    statistic = -2 * (log_likelihoods[null_order] - log_likelihoods[order])
    additional = parameters[order] - parameters[null_order]
    assert additional > 0, "the p-value of a test without additional parameters is a matter of definition"
    return float(chi2.sf(statistic, additional))


def p_values_without_parameters(log_likelihoods: Sequence[float], null_order: int, order: int) -> dict[str, float]:
    """Return the p-value of a test without additional parameters under each definition in use.

    With no degree of freedom, a chi-squared variable is the constant 0. The value is then 0 if the
    likelihood differs and 1 if it does not (up to rounding). The other definition is that a model
    without additional parameters is never preferred, so the value is always 1.
    """
    statistic = -2 * (log_likelihoods[null_order] - log_likelihoods[order])
    differs = statistic > 1e-6 * max(1.0, abs(log_likelihoods[order]))
    return {"chi-squared is constant": 0.0 if differs else 1.0, "never preferred": 1.0}


def selected_order(beats: Any, max_order: int, rule: str) -> int:
    """Return the order a selection rule picks. Origin: the definition of the three rules.

    `beats(lower, higher)` says whether the higher order is accepted against the lower one.
    """
    if rule == "largest_significant":
        accepted = [order for order in range(1, max_order + 1) if beats(order - 1, order)]
        return max(accepted, default=0)
    if rule == "dominates_all_lower_orders":
        accepted = [order for order in range(1, max_order + 1) if all(beats(low, order) for low in range(order))]
        return max(accepted, default=0)
    assert rule == "stop_at_first_insignificant"
    refused = [order for order in range(1, max_order + 1) if not beats(order - 1, order)]
    return min(refused, default=max_order + 1) - 1


########################################################################################
# Data files and checksums
########################################################################################


def _node_id(text: str) -> int | str:
    """Return a node ID as an integer if it is written as one."""
    return int(text) if text.isdigit() else text


def _seconds(text: str) -> int:
    """Return a time stamp, given as an integer or as a date, in seconds."""
    return int(text) if text.isdigit() else int((datetime.fromisoformat(text) - datetime(1970, 1, 1)).total_seconds())


def read_events(path: Path, header: bool) -> list[tuple]:
    """Read the events (source, target, time) of a `.tedges` file, repeated events only once."""
    with path.open(newline="") as file:
        rows = list(csv.reader(file))[1 if header else 0 :]
    return list(dict.fromkeys((_node_id(row[0]), _node_id(row[1]), _seconds(row[2])) for row in rows))


def read_walks(path: Path) -> list[tuple[tuple, float]]:
    """Read the weighted walks of an `.ngram` file: node IDs and, in the last column, the weight."""
    with path.open(newline="") as file:
        return [(tuple(row[:-1]), float(row[-1])) for row in csv.reader(file)]


def checksum(weights: dict[tuple, float]) -> str:
    """Return the SHA-256 checksum over the sorted list of (path as list of IDs, weight) pairs.

    The list is written as JSON without spaces. The weights must be whole numbers and are written as
    integers, so that the checksum does not depend on their numerical type.
    """
    assert all(weight == int(weight) for weight in weights.values())
    pairs = [[list(path), int(weights[path])] for path in sorted(weights)]
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()
