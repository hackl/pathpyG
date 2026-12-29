"""The calls of pathpyG that the reference tests of the degree statistics and of clustering need.

Every function takes a zoo entry and plain values and returns plain Python values. The argument
`mode` is "in", "out" or "total" throughout.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

import pathpyG as pp

from .adapter import build_graph, per_node, plain
from .zoo import GraphSpec

########################################################################################
# Degree statistics
########################################################################################


def degree_sequence(spec: GraphSpec, mode: str) -> dict[Any, int]:
    """Return the degree of every node, from the degree sequence of the graph."""
    return per_node(spec, pp.statistics.degree_sequence(build_graph(spec), mode=mode))


def degree_distribution(spec: GraphSpec, mode: str) -> list[float]:
    """Return the fraction of nodes with degree 0, 1, 2, ... up to the largest degree."""
    return plain(pp.statistics.degree_distribution(build_graph(spec), mode=mode))


def degree_raw_moment(spec: GraphSpec, k: int, mode: str) -> float:
    """Return the k-th raw moment of the degree distribution."""
    return plain(pp.statistics.degree_raw_moment(build_graph(spec), k=k, mode=mode))


def degree_central_moment(spec: GraphSpec, k: int, mode: str) -> float:
    """Return the k-th central moment of the degree distribution."""
    return plain(pp.statistics.degree_central_moment(build_graph(spec), k=k, mode=mode))


def mean_degree(spec: GraphSpec, mode: str) -> float:
    """Return the mean degree."""
    return plain(pp.statistics.mean_degree(build_graph(spec), mode=mode))


def degree_generating_function(spec: GraphSpec, x: Any, mode: str, container: str | None = None) -> Any:
    """Return the generating function of the degree distribution at `x`.

    A number `x` gives a number. A list `x` gives a list; it is handed to pathpyG as the given
    `container`: "list", "array" (numpy) or "tensor" (torch).
    """
    argument = {None: lambda v: v, "list": list, "array": np.array, "tensor": torch.tensor}[container](x)
    return plain(pp.statistics.degree_generating_function(build_graph(spec), argument, mode=mode))


def degree_assortativity(spec: GraphSpec, mode: str) -> float:
    """Return the degree assortativity coefficient."""
    return plain(pp.statistics.degree_assortativity(build_graph(spec), mode=mode))


def mean_neighbor_degree(spec: GraphSpec, mode: str, exclude_backlink: bool) -> float:
    """Return the mean degree of the neighbours, as one number for the whole graph."""
    return plain(pp.statistics.mean_neighbor_degree(build_graph(spec), mode=mode, exclude_backlink=exclude_backlink))


########################################################################################
# Clustering
########################################################################################


def local_clustering_of_node(spec: GraphSpec, node: Any) -> float:
    """Return the local clustering coefficient of one node."""
    return plain(pp.statistics.local_clustering_coefficient(build_graph(spec), node))


def local_clustering(spec: GraphSpec) -> dict[Any, float]:
    """Return the local clustering coefficient of every node."""
    graph = build_graph(spec)
    return {node: plain(pp.statistics.local_clustering_coefficient(graph, node)) for node in spec.nodes}


def average_clustering(spec: GraphSpec) -> float:
    """Return the average of the local clustering coefficients."""
    return plain(pp.statistics.avg_clustering_coefficient(build_graph(spec)))


def closed_triads_of_node(spec: GraphSpec, node: Any) -> list[list[Any]]:
    """Return the edges (x, y) that close a triad around one node, as sorted pairs of node IDs."""
    return sorted(plain(list(pp.statistics.closed_triads(build_graph(spec), node))))


def closed_triads(spec: GraphSpec) -> dict[Any, list[list[Any]]]:
    """Return the edges that close a triad around every node, as sorted pairs of node IDs."""
    return {node: closed_triads_of_node(spec, node) for node in spec.nodes}
