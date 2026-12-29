"""Node similarities of pathpyG as plain values, to be merged into `adapter.py`.

Every similarity function of pathpyG takes one pair of nodes. The functions here take the pairs of
interest, so that an error for one pair does not hide the result of the others.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

from pathpyG.statistics import node_similarities

from .adapter import build_graph, plain
from .zoo import GraphSpec

Pair = tuple[Any, Any]


def _similarity_per_pair(
    spec: GraphSpec, pairs: Iterable[Pair], function: Callable[..., Any], **options: float
) -> dict[Pair, float]:
    """Call a similarity function of pathpyG for every pair and return the values keyed by pair."""
    graph = build_graph(spec)
    return {(v, w): plain(function(graph, v, w, **options)) for v, w in pairs}


def similarity_inverse_path_length(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the inverse of the shortest path length from the first to the second node of each pair."""
    return _similarity_per_pair(spec, pairs, node_similarities.inverse_path_length)


def similarity_common_neighbors(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the number of common neighbours of each pair."""
    return _similarity_per_pair(spec, pairs, node_similarities.common_neighbors)


def similarity_overlap(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the overlap coefficient of each pair."""
    return _similarity_per_pair(spec, pairs, node_similarities.overlap_coefficient)


def similarity_jaccard(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the Jaccard similarity of each pair."""
    return _similarity_per_pair(spec, pairs, node_similarities.jaccard_similarity)


def similarity_adamic_adar(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the Adamic-Adar index of each pair."""
    return _similarity_per_pair(spec, pairs, node_similarities.adamic_adar_index)


def similarity_cosine(spec: GraphSpec, pairs: Iterable[Pair]) -> dict[Pair, float]:
    """Return the cosine similarity of each pair."""
    return _similarity_per_pair(spec, pairs, node_similarities.cosine_similarity)


def similarity_katz(spec: GraphSpec, pairs: Iterable[Pair], beta: float) -> dict[Pair, float]:
    """Return the Katz index of each pair for the weight `beta` of a step."""
    return _similarity_per_pair(spec, pairs, node_similarities.katz_index, beta=beta)


def similarity_leicht_holme_newman(spec: GraphSpec, pairs: Iterable[Pair], alpha: float) -> dict[Pair, float]:
    """Return the Leicht-Holme-Newman index of each pair for the parameter `alpha`."""
    return _similarity_per_pair(spec, pairs, node_similarities.LeichtHolmeNewman_index, alpha=alpha)
