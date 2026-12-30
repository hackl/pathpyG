from __future__ import annotations

import numpy as _np
import pytest

from pathpyG.core.graph import Graph
from pathpyG.statistics.node_similarities import (
    LeichtHolmeNewman_index,
    adamic_adar_index,
    common_neighbors,
    cosine_similarity,
    jaccard_similarity,
    katz_index,
    overlap_coefficient,
)


def test_common_neighbors(toy_example_graph):
    assert common_neighbors(toy_example_graph, "c", "a") == 1
    assert common_neighbors(toy_example_graph, "a", "g") == 0
    assert common_neighbors(toy_example_graph, "d", "d") == 4
    assert common_neighbors(toy_example_graph, "f", "d") == 2


def test_overlap_coefficient(toy_example_graph):
    assert overlap_coefficient(toy_example_graph, "a", "b") == 1 / 2
    assert overlap_coefficient(toy_example_graph, "d", "f") == 2 / 3
    assert overlap_coefficient(toy_example_graph, "a", "a") == 1


def test_jaccard_similarity(toy_example_graph):
    assert jaccard_similarity(toy_example_graph, "a", "b") == 1 / 4
    assert jaccard_similarity(toy_example_graph, "a", "c") == 1 / 3
    assert jaccard_similarity(toy_example_graph, "d", "e") == 1 / 5


def test_adamic_adar_index(toy_example_graph):
    assert adamic_adar_index(toy_example_graph, "e", "g") == 1.0 / _np.log(3) + 1.0 / _np.log(4)


def test_cosine_similarity(toy_example_graph):
    assert _np.isclose(cosine_similarity(toy_example_graph, "c", "a"), 0.5)
    assert _np.isclose(cosine_similarity(toy_example_graph, "a", "g"), 0.0)


def test_LeichtHolmeNewman_index(toy_example_graph):
    assert _np.isclose(LeichtHolmeNewman_index(toy_example_graph, "e", "g", alpha=0.02), 0.0013079553726262417)
    assert _np.isclose(LeichtHolmeNewman_index(toy_example_graph, "e", "g", alpha=0.2), 0.14353902083713282)


def test_LeichtHolmeNewman_index_of_a_single_node():
    # m = 1, largest eigenvalue 1, degree 2 (in and out): 2 * 1 * 1 / (2 * 2) / (1 - 0.5)
    graph = Graph.from_edge_list([("a", "a")])
    assert _np.isclose(LeichtHolmeNewman_index(graph, "a", "a", alpha=0.5), 1.0)


def test_katz_index(toy_example_graph):
    assert _np.isclose(katz_index(toy_example_graph, "e", "g", beta=0.02), 0.0008178287973506426)
    assert _np.isclose(katz_index(toy_example_graph, "e", "g", beta=0.2), 0.12958435772871946)


def test_katz_index_close_to_the_limit():
    # In the complete graph of four nodes the largest eigenvalue is 3 and the others are -1, so the
    # index of two different nodes is (1 / (1 - 3 * beta) - 1 / (1 + beta)) / 4.
    graph = Graph.from_edge_list([("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "d")])
    graph = graph.to_undirected()
    for beta in (1 / 3, (1 - 1e-10) / 3, 0.34):
        with pytest.raises(ValueError, match="= 0.333333, got"):
            katz_index(graph, "a", "b", beta=beta)
    beta = (1 - 1e-6) / 3
    assert _np.isclose(katz_index(graph, "a", "b", beta=beta), (1 / (1 - 3 * beta) - 1 / (1 + beta)) / 4)


def test_katz_index_refuses_all_pairs_of_a_graph():
    # The limit is 1 / 2 because of the triangle, also for x and y, whose own series converges.
    graph = Graph.from_edge_list([("a", "b"), ("b", "c"), ("a", "c"), ("x", "y")]).to_undirected()
    assert _np.isclose(katz_index(graph, "x", "y", beta=0.49), 0.49 / (1 - 0.49**2))
    with pytest.raises(ValueError, match="= 0.5, got 0.7"):
        katz_index(graph, "x", "y", beta=0.7)
