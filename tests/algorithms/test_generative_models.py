from collections import Counter

import numpy as _np
import numpy as np
import pytest
import scipy
import torch
from torch_geometric.utils import sort_edge_index

from pathpyG.algorithms import generative_models
from pathpyG.algorithms.components import connected_components
from pathpyG.algorithms.generative_models import (
    erdos_renyi_gnm,
    erdos_renyi_gnm_randomize,
    erdos_renyi_gnp,
    erdos_renyi_gnp_randomize,
    generate_degree_sequence,
    is_graphic_erdos_gallai,
    max_edges,
    molloy_reed,
    stochastic_block_model,
    watts_strogatz,
)
from pathpyG.core.graph import Graph
from pathpyG.core.index_map import IndexMap
from pathpyG.statistics.degrees import degree_sequence
from pathpyG.utils import to_numpy


def test_erdos_renyi_gnm():

    # test undirected graph w/o multi-edges, w/o self-loops and without IndexMapping
    n = 100
    m = 200
    m_1 = erdos_renyi_gnm(n=n, m=m, directed=False, self_loops=False)
    assert m_1.n == n
    assert m_1.m == m
    # no multiple edges
    assert len(set([(v, w) for v, w in m_1.edges])) == len([(v, w) for v, w in m_1.edges])
    assert m_1.is_directed() is False

    # test undirected graph w/o multi-edges, w/o self-loops and with custom IDs
    m_2 = erdos_renyi_gnm(n=n, m=m, mapping=IndexMap([str(i) for i in range(n)]))
    assert m_2.n == n
    assert m_2.m == m
    # no multiple edges
    assert len(set([(v, w) for v, w in m_2.edges])) == len([(v, w) for v, w in m_2.edges])
    assert m_2.is_directed() is False

    # test directed graph w/o multi-edges, w/o self-loops
    m_3 = erdos_renyi_gnm(n=n, m=m, directed=True)
    assert m_3.n == n
    assert m_3.m == m
    assert len(set([(v, w) for v, w in m_3.edges])) == len([(v, w) for v, w in m_3.edges])
    assert m_3.is_directed() is True

    # test undirected graph w/o multi-edges and with self-loops
    m_4 = erdos_renyi_gnm(n=n, m=m, self_loops=True)
    assert m_4.n == n
    assert m_4.m == m
    assert len(set([(v, w) for v, w in m_4.edges])) == len([(v, w) for v, w in m_4.edges])
    assert m_4.is_directed() is False


def test_erdos_renyi_gnp():

    # test undirected graph w/o multi-edges, w/o self-loops and without IndexMapping
    n = 100
    p = 0.01
    m_1 = erdos_renyi_gnp(n=n, p=p)
    assert m_1.n == n
    # no multiple edges
    assert len(set([(v, w) for v, w in m_1.edges])) == len([(v, w) for v, w in m_1.edges])
    assert m_1.is_directed() is False
    assert m_1.m / 2 <= max_edges(n)

    # test undirected graph w/o multi-edges, w/o self-loops and with custom IDs
    m_2 = erdos_renyi_gnp(n=n, p=p, mapping=IndexMap([str(i) for i in range(n)]))
    assert m_2.n == n
    # no multiple edges
    assert len(set([(v, w) for v, w in m_2.edges])) == len([(v, w) for v, w in m_2.edges])
    assert m_2.is_directed() is False
    assert m_2.m / 2 <= max_edges(n)

    # test directed graph w/o multi-edges, w/o self-loops
    m_3 = erdos_renyi_gnp(n=n, p=p, directed=True)
    assert m_3.n == n
    assert len(set([(v, w) for v, w in m_3.edges])) == len([(v, w) for v, w in m_3.edges])
    assert m_3.is_directed() is True
    assert m_3.m <= max_edges(n, directed=True)

    # test undirected graph w/o multi-edges and with self-loops
    m_4 = erdos_renyi_gnp(n=n, p=p, self_loops=True)
    assert m_4.n == n
    assert len(set([(v, w) for v, w in m_4.edges])) == len([(v, w) for v, w in m_4.edges])
    assert m_4.is_directed() is False
    assert m_4.m <= max_edges(n, directed=False, self_loops=True)


def test_empty_graphs():
    g = erdos_renyi_gnp(n=100, p=0)
    assert g.n == 100
    assert g.m == 0

    g = erdos_renyi_gnm(n=100, m=0)
    assert g.n == 100

    g = molloy_reed([])
    assert g.n == 0


def test_nodes_without_ids_are_kept():
    # the nodes of a graph without a mapping are their indices
    edges = torch.tensor([[0, 1], [1, 2]])
    for edge_index, m in ((edges, 2), (edges[:, :0], 0)):
        g = Graph.from_edge_index(edge_index, num_nodes=4)
        g_m = erdos_renyi_gnm_randomize(g)
        assert g_m.nodes == [0, 1, 2, 3]
        assert g_m.m == m
        assert erdos_renyi_gnp_randomize(g).nodes == [0, 1, 2, 3]

    g = stochastic_block_model(np.zeros((1, 1)), np.array([0, 0, 0]), IndexMap())
    assert g.nodes == [0, 1, 2]
    assert g.m == 0


def test_molloy_Reed():
    g = molloy_reed([2, 4, 3, 4, 3])
    assert (degree_sequence(g) == np.array([2., 4., 3., 4., 3.])).all()


def test_molloy_reed_repeated_node_ids():
    for degrees in ([1, 1, 1, 1], [2, 2, 2, 2]):
        with pytest.raises(ValueError, match="not unique"):
            molloy_reed(degrees, node_ids=["a", "b", "c", "c"])


def test_molloy_reed_multiedge_relax():
    # relax=True adds no parallel edges to the graph, also with multiedge=True
    for seed in range(20):
        np.random.seed(seed)
        g = molloy_reed([2, 2, 2, 2], multiedge=True, relax=True)
        assert g.n == 4
        assert len(set(g.edges)) == len(g.edges)


def test_erdos_renyi_gnm_randomize():
    n = 100
    m = 200

    g = erdos_renyi_gnm(n, m, directed=False, self_loops=False)
    g_r = erdos_renyi_gnm_randomize(g, self_loops=False)
    assert g_r.n == g.n
    assert g_r.is_directed() == g.is_directed()
    assert g_r.mapping == g.mapping
    assert g_r.m == g.m


def test_erdos_renyi_gnp_randomize():
    n = 100
    p = 0.01

    g = erdos_renyi_gnp(n, p)
    g_r = erdos_renyi_gnp_randomize(g)
    assert g_r.n == g.n
    assert g_r.mapping == g.mapping


def test_max_edges():
    assert max_edges(100) == 4950
    assert max_edges(100, directed=True) == 9900
    assert max_edges(100, directed=True, self_loops=True) == 10000
    assert max_edges(100, directed=True, self_loops=True, multi_edges=True) == _np.inf


def test_graphic_sequence():
    assert is_graphic_erdos_gallai([1, 0]) is False
    assert is_graphic_erdos_gallai([1, 3]) is False
    assert is_graphic_erdos_gallai([1, 1]) is True
    assert is_graphic_erdos_gallai([1, 3, 1, 1]) is True
    assert is_graphic_erdos_gallai([1, 3, 0, 2]) is False
    assert is_graphic_erdos_gallai([3, 2, 2, 1]) is True


def test_generate_degree_sequence():
    degree_prob_dict = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4}
    degree_sequence = generate_degree_sequence(100, degree_prob_dict)
    assert len(degree_sequence) == 100

    xk = _np.arange(7)
    pk = (0.1, 0.2, 0.3, 0.1, 0.1, 0.0, 0.2)

    custm = scipy.stats.rv_discrete(name="custm", values=(xk, pk))
    degree_sequence = generate_degree_sequence(100, custm)
    assert len(degree_sequence) == 100

    binom_dist = scipy.stats.binom(n=10, p=0.5)
    degree_sequence = generate_degree_sequence(100, binom_dist)
    assert len(degree_sequence) == 100

    norm_dist = scipy.stats.norm(loc=3, scale=1)
    degree_sequence = generate_degree_sequence(100, norm_dist)
    assert len(degree_sequence) == 100


def test_generate_degree_sequence_gives_up(monkeypatch):
    monkeypatch.setattr(generative_models, "_MAX_IMPOSSIBLE_SEQUENCES", 100)
    for n, distribution in ((4, {-2: 1.0}), (1, {2: 1.0}), (100, scipy.stats.norm(loc=-5, scale=1))):
        with pytest.raises(ValueError, match="no graphic degree sequence found"):
            generate_degree_sequence(n, distribution)


def test_watts_strogatz_simple():
    g = watts_strogatz(5, 1, 0.0)
    assert g.m == 5
    assert (
        to_numpy(g.data.edge_index) == np.array([[0, 0, 1, 1, 2, 2, 3, 3, 4, 4], [1, 4, 0, 2, 1, 3, 2, 4, 0, 3]])
    ).all()

    torch.manual_seed(1)
    g = watts_strogatz(5, 1, 0.5, allow_duplicate_edges=False, allow_self_loops=False)
    print(g.data.edge_index)
    assert g.m == 5
    assert g.n == 5
    assert g.has_self_loops() is False
    assert g.is_directed() is False

    g = watts_strogatz(5, 1, 0.5, allow_duplicate_edges=False, allow_self_loops=False, undirected=False)
    assert g.m == 5
    assert g.n == 5
    assert g.has_self_loops() is False
    assert g.is_directed() is True


def test_watts_strogatz():
    g = watts_strogatz(1000, 5, 0.0)
    m = g.m

    for _ in range(3):
        g = watts_strogatz(1000, 5, 0.5, allow_duplicate_edges=False, allow_self_loops=False)
        assert g.n == 1000
        assert g.m == m
        assert torch.unique(g.data.edge_index, dim=0).size(1) == g.data.edge_index.size(1)
        assert g.has_self_loops() is False


def test_watts_strogatz_rewiring():
    torch.manual_seed(1)
    n = 1000
    s = 1
    p = 0.5

    nodes = torch.arange(n)
    edges = (
        torch.stack([torch.stack((nodes, torch.roll(nodes, shifts=-i, dims=0))) for i in range(1, s + 1)], dim=0)
        .permute(1, 0, 2)
        .reshape(2, -1)
    )
    # edges = to_undirected(edges)

    g = watts_strogatz(n, s, p, allow_duplicate_edges=True, allow_self_loops=True, undirected=False)

    sorted_edges_g = sort_edge_index(g.data.edge_index.as_tensor())
    sorted_edges = sort_edge_index(edges)

    ratio = (sorted_edges_g[1] == sorted_edges[1]).sum() / edges.size(1)
    assert ratio > 0.4
    assert ratio < 0.6


@pytest.mark.parametrize("n, s, p, seed", [(4, 6, 0.9, 70), (10, 10, 0.9, 25), (4, 4, 0.0, 0)])
def test_watts_strogatz_directed_with_edges_to_all_nodes(n, s, p, seed):
    # a self-loop at a node with edges to all other nodes can only be replaced by a parallel edge
    torch.manual_seed(seed)
    g = watts_strogatz(n, s, p, undirected=False, allow_self_loops=False)
    assert not g.has_self_loops()
    assert set(g.out_degrees.values()) == {s}


def test_watts_strogatz_get_error():
    with pytest.raises(ValueError):
        print(watts_strogatz(5, 10, 0.5, allow_duplicate_edges=False))


def test_stochastic_block_model():
    M = np.matrix('0.95 0.15; 0.15 0.85')
    z = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    g = stochastic_block_model(M, z, IndexMap(list('abcdefgh')))

    assert g.n == 8
    assert g.is_undirected()

    M = np.matrix('1 0 0; 0 1 0;0 0 1')
    z = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    g = stochastic_block_model(M, z, IndexMap(list('abcdefghi')))

    assert g.n == 9
    assert g.m == 9
    assert g.is_undirected()
    _, labels = connected_components(g)
    assert Counter(labels) == {0: 3, 1: 3, 2: 3}
