"""Module for clustering coefficient calculations."""

from typing import Set

import torch

from pathpyG.core.graph import Graph, _refuse_temporal_graph


def _neighbors(g: Graph, v: str) -> Set:
    """Return the successors of a node without the node itself, each of them once."""
    # the mapping accepts a tuple ID also as a list or an array, which cannot be compared with the successors
    node = g.mapping.to_id(g.mapping.to_idx(v))  # type: ignore[arg-type]
    return {x for x in g.successors(v) if x != node}


def local_clustering_coefficient(g: Graph, u: str) -> float:
    """Calculates the local clustering coefficient $C_u$ for a given node $u$ from a [graph][pathpyG.core.graph.Graph] $G=(V, E)$.

    The local clustering coefficient is defined as the fraction of closed
    triads around node $u$ over the number of possible triads. In a directed graph,
    the neighbors of a node are its successors. Self-loops are ignored, and parallel
    edges count once.

    Args:
        g (Graph): The graph in which to calculate the clustering coefficient.
        u (str): The node for which to calculate the clustering coefficient.

    Returns:
        float: The local clustering coefficient of node u.

    Raises:
        KeyError: If the node does not exist.
    """
    _refuse_temporal_graph(g, "local_clustering_coefficient")
    # without node IDs, the mapping returns every index unchanged, also one that belongs to no node
    if not g.mapping.has_ids and not 0 <= u < g.n:  # type: ignore[operator]
        raise KeyError(u)

    # In an undirected graph, every edge between two neighbors is counted in both directions,
    # and so is every pair of neighbors in the denominator
    k_u = len(_neighbors(g, u))
    if k_u > 1:
        return len(closed_triads(g, u)) / (k_u * (k_u - 1))
    return 0.0


def avg_clustering_coefficient(g: Graph) -> float:
    r"""Calculates the average clustering coefficient $C$ of the [graph][pathpyG.core.graph.Graph] $G=(V, E)$.

    Given the local clustering coefficients $C_u$ for all nodes $u \in V$,
    the average clustering coefficient is defined as their mean:

    $$
    C = \frac{1}{n} \sum_{u \in V} C_u
    $$

    Warning:
        This measurement of global clustering should not be confused with the global clustering coefficient
        defined as the fraction of closed paths of length two over all paths of length two in the graph.

    ??? reference
        Proposed by Watts and Strogatz in their seminal paper on "Collective dynamics of 'small-world' networks"[^1].
        Further details can be found in in Chapter 7.3 in *Networks*[^2] by Mark Newman.

    [^1]: *Watts, D. J. & Strogatz, S. H. Collective dynamics of 'small-world' networks. Nature 393, 440-442 (1998).*
    [^2]: *Newman, M. E. J. Networks. (Oxford University Press, 2018). doi:10.1093/oso/9780198805090.001.0001.*

    Args:
        g (Graph): The graph in which to calculate the average clustering coefficient.

    Returns:
        float: The average clustering coefficient of the graph.
    """
    _refuse_temporal_graph(g, "avg_clustering_coefficient")
    return torch.mean(torch.tensor([local_clustering_coefficient(g, v) for v in g.nodes], dtype=torch.float32)).item()


def closed_triads(g: Graph, v: str) -> Set:
    """Calculates the set of edges that represent a closed triad around a given node $v$.

    These are the edges between two different neighbors of $v$. In a directed graph, the neighbors
    of a node are its successors. In an undirected graph, each edge is contained in both directions.
    Self-loops belong to no triad, and parallel edges are contained once.

    Args:
        g (Graph): The graph in which to calculate the list of closed triads.
        v (str): The node around which to calculate the closed triads.
    """
    _refuse_temporal_graph(g, "closed_triads")
    neighbors = _neighbors(g, v)
    return {(x, y) for x in neighbors for y in _neighbors(g, x) if y in neighbors}
