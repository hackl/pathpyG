"""The De Bruijn graph neural network and its inputs, computed without pathpyG and without torch.

Terms used in this module:

- A path of order k is a tuple of k first-order node IDs. The nodes of the De Bruijn graph of order k
  are paths of order k, its edges are paths of order k + 1.
- `delta` is the longest waiting time between two events of a walk; it is None for path data.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .zoo import GraphSpec, TemporalSpec


@dataclass(frozen=True)
class WalksSpec:
    """Observed walks: all node IDs in index order and the walks as (tuple of node IDs, weight)."""

    name: str
    nodes: tuple[Any, ...]
    walks: tuple[tuple[tuple[Any, ...], float], ...]

    def __str__(self) -> str:
        """Return the name, which pytest shows as the ID of a test case."""
        return self.name


def edges_as_walks(spec: GraphSpec) -> WalksSpec:
    """Return the walks of two nodes along the edges of a static graph, each with weight 1.

    An undirected edge gives one walk in each direction, an undirected self-loop gives one walk.
    """
    walks = []
    for source, target in spec.edges:
        walks.append(((source, target), 1.0))
        if not spec.directed and source != target:
            walks.append(((target, source), 1.0))
    return WalksSpec(spec.name, spec.nodes, tuple(walks))


def without_repeated_events(spec: TemporalSpec) -> TemporalSpec:
    """Return the temporal graph in which identical events (source, target, time) are one event."""
    return replace(spec, events=tuple(dict.fromkeys(spec.events)))


########################################################################################
# De Bruijn graphs
########################################################################################


def _path_counts(spec: WalksSpec | TemporalSpec, order: int, delta: float | None) -> Counter:
    """Count how often each path of `order` nodes (at least 1) occurs in the data.

    Walks: every position in every walk counts, multiplied by the weight of the walk.
    Temporal graph: every sequence of `order` - 1 events counts once in which each event starts where
    the one before it ended, and follows it by more than 0 and at most `delta`. Two events with the
    same source, target and time are two events here; whether that is right is not decided, see
    `without_repeated_events` for the other reading. Origin: brute force.
    """
    count: Counter = Counter()
    if isinstance(spec, WalksSpec):
        for walk, weight in spec.walks:
            for start in range(len(walk) - order + 1):
                count[walk[start : start + order]] += weight
        return count

    events = list(spec.events)
    if not spec.directed:
        events += [(target, source, time) for source, target, time in spec.events if source != target]

    def extend(path: tuple, time: float) -> None:
        if len(path) == order:
            count[path] += 1
            return
        for source, target, next_time in events:
            if source == path[-1] and 0 < next_time - time <= delta:
                extend((*path, target), next_time)

    for source, target, time in events:
        extend((source, target), time)
    return count


def de_bruijn_nodes(spec: WalksSpec | TemporalSpec, order: int, delta: float | None = None) -> list[tuple]:
    """Return the nodes of the De Bruijn graph of order `order`, each as a tuple of node IDs.

    Order 1: every first-order node, also one that occurs in no walk or event. Higher orders: every
    path that occurs in the data. Sorted by the positions of the first-order nodes. Origin: brute force.
    """
    if order == 1:
        return [(node,) for node in spec.nodes]
    position = {node: index for index, node in enumerate(spec.nodes)}
    return sorted(_path_counts(spec, order, delta), key=lambda path: [position[node] for node in path])


def de_bruijn_edges(
    spec: WalksSpec | TemporalSpec, order: int, delta: float | None = None
) -> dict[tuple[tuple, tuple], float]:
    """Return the weight of every edge of the De Bruijn graph, keyed by (source path, target path).

    A path of `order` + 1 nodes connects its first `order` nodes with its last `order` nodes. The
    weight is the number of its occurrences, see `_path_counts`; it is not normalised. For a temporal
    graph this is the number of time-respecting walks of `order` events. Origin: brute force.
    """
    return {(path[:-1], path[1:]): float(n) for path, n in _path_counts(spec, order + 1, delta).items()}


def bipartite_edges(nodes: list[tuple], mapping: str, closed_twice: bool = True) -> list[tuple[tuple, Any]]:
    """Return the pairs (path, first-order node) that connect the De Bruijn graph with the first order.

    "last" connects a path with its last node, "first" with its first node, and "both" with both. It is
    not decided what "both" means for a closed path, which starts and ends at the same node (at order 1
    every path does): `closed_twice` lists its pair twice, otherwise it is listed once. Origin: by
    definition.
    """
    first = [(path, path[0]) for path in nodes]
    last = [(path, path[-1]) for path in nodes]
    if mapping == "both" and not closed_twice:
        return first + [pair for pair in last if pair not in set(first)]
    return {"first": first, "last": last, "both": first + last}[mapping]


########################################################################################
# The neural network
########################################################################################


def parameter_layout(
    num_nodes: int, num_higher_order_nodes: int, hidden_dims: list[int], num_classes: int
) -> list[dict[str, Any]]:
    """Return the role and the shape of every parameter tensor, in the order in which they are filled.

    `hidden_dims` holds one width per graph convolution (the same for both orders) and, as its last
    entry, the width of the bipartite layer. A weight has the shape (outputs, inputs). Origin: formula.
    """
    layout = []
    for part, inputs in (("higher order", num_higher_order_nodes), ("first order", num_nodes)):
        for number, outputs in enumerate(hidden_dims[:-1], start=1):
            layout.append({"role": f"{part}, convolution {number}, bias", "shape": [outputs]})
            layout.append({"role": f"{part}, convolution {number}, weight", "shape": [outputs, inputs]})
            inputs = outputs
    for part in ("higher order", "first order"):
        layout.append({"role": f"bipartite, {part}, weight", "shape": [hidden_dims[-1], hidden_dims[-2]]})
        layout.append({"role": f"bipartite, {part}, bias", "shape": [hidden_dims[-1]]})
    layout.append({"role": "output, weight", "shape": [num_classes, hidden_dims[-1]]})
    layout.append({"role": "output, bias", "shape": [num_classes]})
    return layout


#: How `parameter_values` fills the tensors, as text for the recorded results.
PARAMETER_FORMULA = (
    "value = 0.5 * sin(i), where i = 1, 2, 3, ... runs over all numbers of all tensors in the listed order, "
    "row by row within a tensor, and does not restart at the next tensor"
)


def parameter_values(shapes: list[list[int]]) -> list[Any]:
    """Return the fixed parameters as nested lists, one per shape. Origin: `PARAMETER_FORMULA`."""
    values, index = [], 1
    for shape in shapes:
        size = math.prod(shape)
        values.append((0.5 * np.sin(np.arange(index, index + size, dtype=float))).reshape(shape).tolist())
        index += size
    return values


def _elu(x: np.ndarray) -> np.ndarray:
    """Return x where x is positive and exp(x) - 1 elsewhere."""
    return np.where(x > 0, x, np.exp(x) - 1)


def _normalised_adjacency(nodes: list[tuple], edges: dict[tuple[tuple, tuple], float]) -> np.ndarray:
    """Return the matrix of a graph convolution (Kipf and Welling 2017) for a directed, weighted graph.

    Entry (v, u) is w(u, v) / sqrt(d(u) d(v)), where d is the sum of the weights that ENTER a node. A
    node without a self-loop gets one with weight 1 first; an existing self-loop keeps its weight. These
    are the conventions of the graph convolution in PyTorch Geometric. Origin: formula.
    """
    position = {node: index for index, node in enumerate(nodes)}
    matrix = np.zeros((len(nodes), len(nodes)))
    for (source, target), weight in edges.items():
        matrix[position[target], position[source]] = weight
    for index, node in enumerate(nodes):
        if (node, node) not in edges:
            matrix[index, index] = 1.0
    degree = matrix.sum(axis=1)
    return matrix / np.sqrt(np.outer(degree, degree))


def network_output(
    spec: WalksSpec | TemporalSpec,
    order: int,
    delta: float | None,
    mapping: str,
    hidden_dims: list[int],
    num_classes: int,
    parameters: list[Any] | None = None,
    closed_twice: bool = True,
) -> dict[Any, list[float]]:
    """Return the output of the network without dropout, one row of `num_classes` numbers per node.

    The network of Qarkaxhija, Perri and Scholtes (2022) with one-hot features at both orders:

    1. At each order, every layer computes H' = elu(A H W^T + b) with the matrix A of
       `_normalised_adjacency`, starting with H = identity.
    2. A first-order node v gets elu(sum over the paths p connected to v of (W1 h_p + b1) + (W2 h_v + b2)).
       The term of v is inside the sum, so it counts once per path, and a node without a path gets 0.
    3. The output is W x + b, without an activation.

    The one-hot features are numbered in the order of `spec.nodes` and of `de_bruijn_nodes`, and the
    parameters come from `parameter_values` unless they are given. For `closed_twice` see
    `bipartite_edges`. Origin: formula.
    """
    first_nodes = de_bruijn_nodes(spec, 1, delta)
    higher_nodes = de_bruijn_nodes(spec, order, delta)
    layout = parameter_layout(len(first_nodes), len(higher_nodes), hidden_dims, num_classes)
    values = parameter_values([entry["shape"] for entry in layout]) if parameters is None else parameters
    parameter = {
        entry["role"]: np.array(value).reshape(entry["shape"]) for entry, value in zip(layout, values, strict=True)
    }

    hidden = {}
    for part, part_order, nodes in (("higher order", order, higher_nodes), ("first order", 1, first_nodes)):
        adjacency = _normalised_adjacency(nodes, de_bruijn_edges(spec, part_order, delta))
        h = np.eye(len(nodes))
        for number in range(1, len(hidden_dims)):
            weight = parameter[f"{part}, convolution {number}, weight"]
            h = _elu(adjacency @ h @ weight.T + parameter[f"{part}, convolution {number}, bias"])
        hidden[part] = h @ parameter[f"bipartite, {part}, weight"].T + parameter[f"bipartite, {part}, bias"]

    path_position = {path: index for index, path in enumerate(higher_nodes)}
    node_position = {node: index for index, node in enumerate(spec.nodes)}
    received = np.zeros((len(first_nodes), hidden_dims[-1]))
    for path, node in bipartite_edges(higher_nodes, mapping, closed_twice):
        target = node_position[node]
        received[target] += hidden["higher order"][path_position[path]] + hidden["first order"][target]
    output = _elu(received) @ parameter["output, weight"].T + parameter["output, bias"]
    return dict(zip(spec.nodes, output.tolist(), strict=True))


def network_gradients(
    spec: WalksSpec | TemporalSpec,
    order: int,
    delta: float | None,
    mapping: str,
    hidden_dims: list[int],
    num_classes: int,
    loss_weights: list[list[float]],
    step: float = 1e-5,
) -> list[Any]:
    """Return the gradient of sum(loss_weights * output) for every parameter tensor, as nested lists.

    Every parameter is moved by `step` in both directions and `network_output` is evaluated. The error is
    of the order of 1e-9. Origin: central differences.
    """
    layout = parameter_layout(len(spec.nodes), len(de_bruijn_nodes(spec, order, delta)), hidden_dims, num_classes)
    parameters = [np.array(value) for value in parameter_values([entry["shape"] for entry in layout])]

    def loss() -> float:
        output = network_output(spec, order, delta, mapping, hidden_dims, num_classes, parameters)
        return float((np.array(loss_weights) * np.array([output[node] for node in spec.nodes])).sum())

    gradients = []
    for parameter in parameters:
        gradient = np.zeros_like(parameter)
        for index in np.ndindex(parameter.shape):
            value = parameter[index]
            parameter[index] = value + step
            above = loss()
            parameter[index] = value - step
            below = loss()
            parameter[index] = value
            gradient[index] = (above - below) / (2 * step)
        gradients.append(gradient.tolist())
    return gradients
