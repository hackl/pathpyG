"""Right answers for the random graph models: closed formulas, enumerations and properties of every draw.

A generated graph arrives here as the dictionary that `adapter_generative.py` describes: "nodes" in
index order, "edges" as stored (an undirected edge in both directions), "directed", "n" and "m".
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations, product
from typing import Any, Sequence

import networkx as nx

from .zoo import GraphSpec

########################################################################################
# Properties that hold for every draw
########################################################################################


def distinct_edges(graph: dict[str, Any]) -> Counter:
    """Count the edges between every pair of nodes, an undirected edge once.

    Directed: the keys are (source, target). Undirected: the keys are frozensets of the end points, so
    a self-loop has a key with one element; a self-loop is stored once and counts as one edge, which is
    the convention pathpyG has today. Origin: brute force over the stored edges.
    """
    stored = Counter(tuple(edge) for edge in graph["edges"])
    if graph["directed"]:
        return stored
    return Counter({frozenset(edge): count for edge, count in stored.items()})


def structure_errors(
    graph: dict[str, Any], nodes: Sequence[Any], directed: bool, self_loops: bool = False, parallel_edges: bool = False
) -> list[str]:
    """Return what is wrong with the structure of a generated graph; an empty list if nothing is.

    The nodes are exactly `nodes`, in that order. The graph is directed or undirected as requested. An
    undirected graph stores every edge in both directions, equally often. Self-loops and parallel edges
    occur only where they are allowed. The reported numbers of nodes and edges fit the stored ones.
    Origin: the definition of the models, checked by brute force.
    """
    errors = []
    if graph["nodes"] != list(nodes):
        errors.append(f"nodes are {graph['nodes']}, expected {list(nodes)}")
    if graph["n"] != len(nodes):
        errors.append(f"n is {graph['n']}, expected {len(nodes)}")
    if graph["directed"] != directed:
        errors.append(f"directed is {graph['directed']}, expected {directed}")
    stored = Counter(tuple(edge) for edge in graph["edges"])
    if not directed and any(stored[u, v] != stored[v, u] for u, v in list(stored)):
        errors.append("an undirected edge is not stored in both directions")
    if not self_loops and any(u == v for u, v in stored):
        errors.append("a self-loop occurs")
    if not parallel_edges and any(count > 1 for count in stored.values()):
        errors.append("parallel edges occur")
    if graph["m"] != sum(distinct_edges(graph).values()):
        errors.append(f"m is {graph['m']}, but {sum(distinct_edges(graph).values())} edges are stored")
    return errors


def degrees_of(graph: dict[str, Any]) -> dict[Any, int]:
    """Count the stored edges that start at every node: the degree (undirected) or out-degree (directed).

    Parallel edges count separately. Origin: brute force.
    """
    count = Counter(source for source, _ in graph["edges"])
    return {node: count[node] for node in graph["nodes"]}


def ring_lattice(nodes: Sequence[Any], s: int, directed: bool) -> set:
    """Return the edges of the ring in which node i is connected to the nodes i+1, ..., i+s (modulo n).

    The keys are those of `distinct_edges`. This is the Watts-Strogatz graph before rewiring, in which
    every node has 2s neighbours if 2s < n. Origin: by hand from the definition; the tests confirm the
    undirected ring with `networkx.watts_strogatz_graph(n, 2 * s, 0)`.
    """
    n = len(nodes)
    pairs = [(nodes[i], nodes[(i + step) % n]) for i in range(n) for step in range(1, s + 1)]
    return set(pairs) if directed else {frozenset(pair) for pair in pairs}


########################################################################################
# G(n,m) and G(n,p)
########################################################################################


def possible_edges(nodes: Sequence[Any], directed: bool, self_loops: bool) -> list:
    """List every edge that a graph without parallel edges can have, with the keys of `distinct_edges`.

    Origin: brute force over all ordered pairs of nodes.
    """
    pairs = [(u, v) for u, v in product(nodes, repeat=2) if self_loops or u != v]
    return pairs if directed else list({frozenset(pair): None for pair in pairs})


def max_edges(n: int, directed: bool, self_loops: bool) -> int:
    """Return n(n-1), halved if undirected, plus n if self-loops are allowed.

    Origin: formula in integer arithmetic; the tests confirm it with the length of `possible_edges`.
    """
    pairs = n * (n - 1) if directed else n * (n - 1) // 2
    return pairs + (n if self_loops else 0)


def gnp_likelihood(spec: GraphSpec, p: float) -> float:
    """Return P(G | p) = p^m (1-p)^(n(n-1)/2 - m) for a simple undirected graph with n nodes and m edges.

    This is the probability of this labelled graph, without a combinatorial factor. Origin: formula; the
    tests confirm it with `gnp_likelihood_by_pairs`.
    """
    pairs = math.comb(len(spec.nodes), 2)
    return p ** len(spec.edges) * (1 - p) ** (pairs - len(spec.edges))


def gnp_likelihood_by_pairs(spec: GraphSpec, p: float) -> float:
    """Return the same likelihood as a product over all pairs of nodes: p if linked, 1-p if not.

    Origin: brute force from the definition of G(n,p), in which all pairs are independent.
    """
    linked = {frozenset(edge) for edge in spec.edges}
    return math.prod(p if frozenset(pair) in linked else 1 - p for pair in combinations(spec.nodes, 2))


def gnp_log_likelihood(spec: GraphSpec, p: float) -> float:
    """Return m ln p + (n(n-1)/2 - m) ln(1-p), the natural logarithm of `gnp_likelihood`.

    A term with the factor 0 is 0, also for p = 0 and p = 1: the likelihood is 1 there if the graph has
    no edges or all edges, and its logarithm 0. A likelihood of 0 has the logarithm -inf. Origin: formula.
    """

    def term(count: int, probability: float) -> float:
        if count == 0:
            return 0.0
        return count * math.log(probability) if probability > 0 else -math.inf

    pairs = math.comb(len(spec.nodes), 2)
    return term(len(spec.edges), p) + term(pairs - len(spec.edges), 1 - p)


def gnp_estimated_probability(spec: GraphSpec) -> float:
    """Return m / (n(n-1)/2), the p that maximises `gnp_likelihood` for a simple undirected graph.

    Defined for at least two nodes. Origin: formula; the tests confirm the maximum on a grid.
    """
    return len(spec.edges) / math.comb(len(spec.nodes), 2)


########################################################################################
# Degree sequences
########################################################################################


def is_graphic(degrees: Sequence[int]) -> bool:
    """Return whether a simple undirected graph with these degrees exists. Origin: networkx."""
    return nx.is_graphical(list(degrees))


def graphic_sequences(n: int) -> set[tuple[int, ...]]:
    """Return the degree sequences, in descending order, of all simple undirected graphs with n nodes.

    Origin: brute force over all 2^(n(n-1)/2) graphs, so n should not exceed 5.
    """
    pairs = list(combinations(range(n), 2))
    found = set()
    for chosen in product((False, True), repeat=len(pairs)):
        count = Counter(node for pair, linked in zip(pairs, chosen) if linked for node in pair)
        found.add(tuple(sorted((count[node] for node in range(n)), reverse=True)))
    return found


def graphic_sequence_probabilities(n: int, distribution: dict[int, float]) -> dict[tuple[int, ...], float]:
    """Return the probability of every graphic sequence of n independent degrees, given that it is graphic.

    The keys are the sequences in node order. Origin: brute force over all sequences.
    """
    weights = {
        degrees: math.prod(distribution[degree] for degree in degrees)
        for degrees in product(distribution, repeat=n)
        if is_graphic(degrees)
    }
    total = sum(weights.values())
    return {degrees: weight / total for degrees, weight in weights.items()}
