import numpy as _np
import pytest
import torch
from torch_geometric.data import Data

from pathpyG import Graph, IndexMap
from pathpyG.statistics.clustering import avg_clustering_coefficient, closed_triads, local_clustering_coefficient


def test_clustering_coefficient(toy_example_graph):
    assert local_clustering_coefficient(toy_example_graph, "a") == 1.0
    assert local_clustering_coefficient(toy_example_graph, "b") == 1 / 3
    assert local_clustering_coefficient(toy_example_graph, "f") == 2 / 3
    assert _np.isclose(avg_clustering_coefficient(toy_example_graph), 0.7619, atol=0.0001)


def test_closed_triads_undirected(toy_example_graph):
    assert closed_triads(toy_example_graph, "a") == set([("b", "c"), ("c", "b")])
    assert closed_triads(toy_example_graph, "d") == set([("e", "f"), ("f", "e"), ("f", "g"), ("g", "f")])


def test_clustering_accepts_tuple_id_as_list_or_array():
    # the self-loop at (1, 2) is left out in every form of the ID
    ids = [(1, 2), (2, 3), (3, 1)]
    edges = [(ids[0], ids[1]), (ids[1], ids[2]), (ids[0], ids[2]), (ids[0], ids[0])]
    g = Graph.from_edge_list(edges, mapping=IndexMap(ids))
    for node in (ids[0], list(ids[0]), g.mapping.node_ids[0]):
        assert closed_triads(g, node) == {(ids[1], ids[2])}
        assert local_clustering_coefficient(g, node) == 0.5


def test_local_clustering_coefficient_of_a_graph_without_ids():
    # the edges 0-1, 0-2, 0-3 and 1-2 in both directions, and the isolated node 4
    edge_index = torch.tensor([[0, 1, 0, 2, 0, 3, 1, 2], [1, 0, 2, 0, 3, 0, 2, 1]])
    g = Graph(Data(edge_index=edge_index, num_nodes=5))
    assert [local_clustering_coefficient(g, v) for v in g.nodes] == [1 / 3, 1.0, 1.0, 0.0, 0.0]
    assert local_clustering_coefficient(g, _np.int64(1)) == 1.0
    assert _np.isclose(avg_clustering_coefficient(g), 7 / 15)


@pytest.mark.parametrize("node", [3, 99, _np.int64(3), -1, -2, -99])
def test_local_clustering_coefficient_refuses_an_unknown_index(node):
    g = Graph.from_edge_index(torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]]))
    with pytest.raises(KeyError, match=str(node)):
        local_clustering_coefficient(g, node)


@pytest.mark.parametrize("node", ["z", 0])
def test_local_clustering_coefficient_refuses_an_unknown_id(toy_example_graph, node):
    with pytest.raises(KeyError, match=str(node)):
        local_clustering_coefficient(toy_example_graph, node)


def test_closed_triads_directed(toy_example_graph_directed):
    assert closed_triads(toy_example_graph_directed, "a") == set()
    assert closed_triads(toy_example_graph_directed, "d") == set([("e", "f")])
