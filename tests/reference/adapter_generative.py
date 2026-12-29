"""Calls to the random graph models of pathpyG, with plain Python values as input and output.

A generated graph is returned as a dictionary with these entries:

- "nodes": the node IDs in index order
- "edges": the stored edges as (source, target) pairs of IDs; an undirected edge appears in both directions
- "directed": whether pathpyG calls the graph directed
- "n" and "m": the number of nodes and of edges that pathpyG reports

Every function that draws a random graph takes a seed as its first argument.
"""

from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np
import torch

import pathpyG as pp
from pathpyG.algorithms import generative_models

from .adapter import build_graph, plain
from .zoo import GraphSpec


def _seed_generators(seed: int) -> None:
    """Seed the three random number generators that the models of pathpyG draw from."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _describe_graph(graph: pp.Graph) -> dict[str, Any]:
    """Return a pathpyG graph as plain values, see the docstring of this module."""
    return {
        "nodes": plain(list(graph.nodes)),
        "edges": [(plain(source), plain(target)) for source, target in graph.edges],
        "directed": graph.is_directed(),
        "n": plain(graph.n),
        "m": plain(graph.m),
    }


def _mapping(ids: Sequence[Any] | None) -> pp.IndexMap | None:
    """Return the mapping for a sequence of node IDs, or None for the default IDs of the model."""
    return None if ids is None else pp.IndexMap(list(ids))


########################################################################################
# G(n,m) and G(n,p)
########################################################################################


def max_edges(n: int, directed: bool, self_loops: bool, multi_edges: bool) -> float:
    """Return the largest number of edges of a graph with n nodes."""
    return plain(generative_models.max_edges(n, directed=directed, self_loops=self_loops, multi_edges=multi_edges))


def gnm_graph(
    seed: int,
    n: int,
    m: int,
    ids: Sequence[Any] | None = None,
    directed: bool = False,
    self_loops: bool = False,
    multi_edges: bool = False,
) -> dict[str, Any]:
    """Return a graph drawn from G(n,m)."""
    _seed_generators(seed)
    return _describe_graph(
        generative_models.erdos_renyi_gnm(
            n, m, mapping=_mapping(ids), self_loops=self_loops, multi_edges=multi_edges, directed=directed
        )
    )


def gnm_randomized_graph(
    seed: int, spec: GraphSpec, self_loops: bool = False, multi_edges: bool = False
) -> dict[str, Any]:
    """Return a graph drawn from G(n,m) with the nodes and the number of edges of a zoo entry."""
    _seed_generators(seed)
    return _describe_graph(
        generative_models.erdos_renyi_gnm_randomize(build_graph(spec), self_loops=self_loops, multi_edges=multi_edges)
    )


def gnp_graph(
    seed: int,
    n: int,
    p: float,
    ids: Sequence[Any] | None = None,
    directed: bool = False,
    self_loops: bool = False,
) -> dict[str, Any]:
    """Return a graph drawn from G(n,p)."""
    _seed_generators(seed)
    return _describe_graph(
        generative_models.erdos_renyi_gnp(n, p, mapping=_mapping(ids), self_loops=self_loops, directed=directed)
    )


def gnp_randomized_graph(seed: int, spec: GraphSpec, self_loops: bool = False) -> dict[str, Any]:
    """Return a graph drawn from G(n,p) with the nodes and the expected number of edges of a zoo entry."""
    _seed_generators(seed)
    return _describe_graph(generative_models.erdos_renyi_gnp_randomize(build_graph(spec), self_loops=self_loops))


def gnp_likelihood(spec: GraphSpec, p: float) -> float:
    """Return the likelihood of the link probability p, given a zoo entry."""
    return plain(generative_models.erdos_renyi_gnp_likelihood(p, build_graph(spec)))


def gnp_log_likelihood(spec: GraphSpec, p: float) -> float:
    """Return the log-likelihood of the link probability p, given a zoo entry."""
    return plain(generative_models.erdos_renyi_gnp_log_likelihood(p, build_graph(spec)))


def gnp_estimated_probability(spec: GraphSpec) -> float:
    """Return the maximum likelihood estimate of the link probability, given a zoo entry."""
    return plain(generative_models.erdos_renyi_gnp_mle(build_graph(spec)))


########################################################################################
# Watts-Strogatz and the stochastic block model
########################################################################################


def watts_strogatz_graph(
    seed: int,
    n: int,
    s: int,
    p: float,
    ids: Sequence[Any] | None = None,
    directed: bool = False,
    parallel_edges: bool = True,
    self_loops: bool = True,
) -> dict[str, Any]:
    """Return a graph drawn from the Watts-Strogatz model."""
    _seed_generators(seed)
    return _describe_graph(
        generative_models.watts_strogatz(
            n,
            s,
            p,
            undirected=not directed,
            allow_duplicate_edges=parallel_edges,
            allow_self_loops=self_loops,
            mapping=_mapping(ids),
        )
    )


def block_model_graph(
    seed: int, block_matrix: Sequence[Sequence[float]], blocks: Sequence[int], ids: Sequence[Any] | None = None
) -> dict[str, Any]:
    """Return a graph drawn from the stochastic block model."""
    _seed_generators(seed)
    return _describe_graph(
        generative_models.stochastic_block_model(
            np.array(block_matrix, dtype=float), np.array(blocks, dtype=int), mapping=_mapping(ids)
        )
    )


########################################################################################
# Degree sequences
########################################################################################


def is_graphic(degrees: Sequence[int]) -> bool:
    """Return whether pathpyG calls a degree sequence graphic."""
    return plain(generative_models.is_graphic_erdos_gallai(list(degrees)))


def drawn_degree_sequence(seed: int, n: int, distribution: Any, **arguments: Any) -> list[float]:
    """Return a graphic sequence of n degrees drawn from a dictionary or a scipy distribution."""
    _seed_generators(seed)
    return plain(generative_models.generate_degree_sequence(n, distribution, **arguments))


def molloy_reed_graph(
    seed: int,
    degrees: Sequence[int],
    ids: Sequence[Any] | None = None,
    parallel_edges: bool = False,
    relax: bool = False,
) -> dict[str, Any]:
    """Return a Molloy-Reed graph with a given degree sequence."""
    _seed_generators(seed)
    node_ids = None if ids is None else list(ids)
    return _describe_graph(
        generative_models.molloy_reed(list(degrees), multiedge=parallel_edges, relax=relax, node_ids=node_ids)
    )


def molloy_reed_randomized_graph(seed: int, spec: GraphSpec) -> dict[str, Any]:
    """Return a Molloy-Reed graph with the nodes and the degrees of a zoo entry."""
    _seed_generators(seed)
    return _describe_graph(generative_models.molloy_reed_randomize(build_graph(spec)))


def k_regular_graph(seed: int, k: int, n: int | None = None, ids: Sequence[Any] | None = None) -> dict[str, Any]:
    """Return a random graph in which every node has degree k."""
    _seed_generators(seed)
    return _describe_graph(generative_models.k_regular_random(k, n=n, node_ids=None if ids is None else list(ids)))
