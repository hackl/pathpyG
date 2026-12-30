"""Algorithms to calculate centralities in (temporal) graphs.

The functions and submodules in this module allow to compute 
time-respecting or causal paths in temporal graphs and to
calculate (temporal) and higher-order graph metrics like centralities.

Example:
    ```py
    # Import pathpyG
    import pathpyG as pp

    # Generate toy example for temporal graph
    g = pp.TemporalGraph.from_edge_list([
        ('b', 'c', 2),
        ('a', 'b', 1),
        ('c', 'd', 3),
        ('d', 'a', 4),
        ('b', 'd', 2),
        ('d', 'a', 6),
        ('a', 'b', 7)
    ])

    bw_t = pp.algorithms.centrality.temporal_betweenness_centrality(g, delta=1)
    cl_t = pp.algorithms.centrality.temporal_closeness_centrality(g, delta=1)

    static_graph = g.to_time_aggregated_graph()
    bw_s = pp.algorithms.centrality.betweenness_centrality(static_graph)
    bw_s = pp.algorithms.centrality.closeness_centrality(static_graph)
    ```

Functions whose names start with `temporal_` take a temporal graph. All other functions take a static graph and
raise a `TypeError` for a temporal graph.

Centralities that this module does not define, such as `degree_centrality` or `katz_centrality`, are computed
by the `networkx` function of the same name. For these functions:

- Parallel edges are merged, and the call warns about it. `Graph.degrees()` counts each of them. The result of
  `TemporalGraph.to_time_aggregated_graph()` has no parallel edges. Its edge attribute `edge_count` holds the number
  of events of each edge.
- An undirected graph is passed on as an undirected graph. In `degree_centrality`, `networkx` counts an
  undirected self-loop twice, while `Graph.degrees()` counts it once.
- An edge attribute is passed on if the call names it, for example `distance="edge_weight"`. If parallel edges
  are merged, the value of the last one in the order of `Graph.edges` is used.
"""

import warnings
from collections import defaultdict, deque
from math import isnan
from typing import (
    Any,
    Dict,
    Iterable,
)

import numpy as _np
import torch
from networkx import centrality
from torch_geometric.utils import to_networkx
from tqdm import tqdm

from pathpyG.algorithms.temporal import temporal_shortest_paths
from pathpyG.core.base_graph import _as_tensor, _stacklevel_of_caller
from pathpyG.core.event_graph import EventGraph
from pathpyG.core.graph import Graph, _refuse_temporal_graph
from pathpyG.core.path_data import PathData
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.utils import to_numpy


def path_node_traversals(paths: PathData) -> dict:
    """Calculate the number of times any path traverses each of the nodes.

    Args:
        paths: `PathData` object that contains observations of paths in a graph
    """
    unique_node_seq, traversal_counts = torch.unique(paths.data.node_sequence, return_counts=True)
    return {paths.mapping.to_id(node): count.item() for node, count in zip(unique_node_seq, traversal_counts)}


def map_to_nodes(graph: Graph, centralities: Dict) -> Dict:
    """Map node-level centralities in dictionary to node IDs.

    Args:
        graph: Graph object
        centralities: dictionary mapping node indices to metrics

    Example:
        ```pycon
        >>> import pathpyG as pp
        >>> g = pp.Graph(torch.LongTensor([[1, 1, 2], [0, 2, 1]]),
        ...                               node_id=['a', 'b', 'c'])
        >>> c = {0: 0.5, 1: 2.7, 2: 0.3}
        >>> c_mapped = pp.algorithms.centrality.map_to_nodes(g, c)
        >>> print(c_mapped)
        {'a': 0.5, 'b': 2.7, 'c': 0.3}
        ```
    """
    _refuse_temporal_graph(graph, "map_to_nodes")
    return {graph.mapping.to_id(i): centralities[i] for i in centralities}


def betweenness_centrality(graph: Graph, sources: list[str] | None = None) -> dict[str, float]:
    """Calculate the betweenness centrality of nodes based on the fast algorithm proposed by Brandes[^1].

    The betweenness of a node is the sum over all pairs of other nodes of the share of shortest paths between
    them that pass the node. It is not normalized. Pairs are ordered in a directed graph and unordered in an
    undirected graph, as in `networkx.betweenness_centrality` with `normalized=False`. Parallel edges
    count as one edge.

    If `sources` is given, only shortest paths that start at these nodes are considered. On an undirected graph,
    every path from a source then counts as half, as in `networkx.betweenness_centrality_subset`. The results for
    separate groups of sources therefore add up, and all nodes as sources give the same result as no sources.

    The result has a value for every node, which is 0 for a node that no shortest path passes.

    [^1]: *U. Brandes: A faster algorithm for betweenness centrality, The Journal of Mathematical Sociology, 2001*
    
    Args:
        graph: `Graph` object for which betweenness centrality will be computed
        sources: optional list of source nodes for BFS-based shortest path calculation

    Example:
        ```py
        import pathpyG as pp
        graph = pp.Graph.from_edge_list([('a', 'b'), ('b', 'c'),
                            ('b', 'd'), ('c', 'e'), ('d', 'e')])
        bw = pp.algorithms.centrality.betweenness_centrality(graph)
        ```
    """
    _refuse_temporal_graph(graph, "betweenness_centrality")
    bw: dict[str, float] = dict.fromkeys(graph.nodes, 0.0)

    if sources is None:
        sources = graph.nodes

    for s in sources:
        S = list()
        P = defaultdict(list)

        sigma = defaultdict(lambda: 0)
        sigma[s] = 1

        d = defaultdict(lambda: -1)
        d[s] = 0

        Q = [s]
        while Q:
            v = Q.pop(0)
            S.append(v)
            # parallel edges lead to the same successor and are one path
            for w in dict.fromkeys(graph.successors(v)):
                if d[w] < 0:
                    Q.append(w)
                    d[w] = d[v] + 1
                if d[w] == d[v] + 1:
                    # we found shortest path from s via v to w
                    sigma[w] = sigma[w] + sigma[v]
                    P[w].append(v)
        delta: dict[str, float] = defaultdict(lambda: 0.0)
        while S:
            w = S.pop()
            for v in P[w]:
                delta[v] = delta[v] + sigma[v] / sigma[w] * (1 + delta[w])
            if w != s:
                bw[w] = bw[w] + delta[w]

    if graph.is_undirected():
        # every path of an undirected graph is found from both of its ends
        for v in bw:
            bw[v] /= 2
    return bw


def path_visitation_probabilities(paths: PathData) -> dict:
    """Calculate path visitation probabilities for nodes.
    
    Calculate the probabilities that a randomly chosen path passes through each of
    the nodes. If 5 out of 100 paths (of any length) traverse node v, node v will be
    assigned a visitation probability of 0.05. This measure can be interpreted as ground
    truth for the notion of importance captured by PageRank applied to a graphical
    abstraction of the paths.

    Args:
        paths: PathData object that contains path data
    """
    # entries capture the probability that a given node is visited on an arbitrary path
    # Note: this is identical to the subpath count of zero-length paths
    # (i.e. the relative frequencies of nodes across all pathways)
    visit_probabilities = path_node_traversals(paths)

    # total number of visits
    visits = 0.0
    for v in visit_probabilities:
        visits += visit_probabilities[v]

    for v in visit_probabilities:
        visit_probabilities[v] /= visits
    return visit_probabilities


def temporal_betweenness_centrality(graph: TemporalGraph, delta: int = 1) -> dict[str, float]:
    """Calculate the temporal betweenness of nodes in a temporal graph.

    The temporal betweenness centrality definition is based on shortest
    time-respecting paths with a given maximum time difference delta, where
    the length of a path is given as the number of traversed edges (i.e. not
    the temporal duration of a path or the earliest arrival at a node).

    The algorithm is an adaptation of Brandes' fast algorithm for betweenness
    centrality based on a work by Buss et al.[^1].

    Different from the algorithm proposed above, the temporal betweenness centrality
    implemented in pathpyG is based on a directed acyclic event graph representation of
    a temporal graph and it considers a maximum waiting time of delta. The complexity
    is in O(nm) where n is the number of nodes in the temporal graph and m is the number
    of time-stamped edges.

    A shortest time-respecting path can visit a node more than once, because the maximum waiting time can make it
    return to a node. Such a path counts once for each visit of the node, as in the definition of Brunelli et
    al.[^2]. A pair of nodes can therefore contribute more than 1 to the betweenness of a node.

    The result has a value for every node, which is 0 for a node that no shortest time-respecting path passes.

    [^1]: *S. Buss, H. Molter, R. Niedermeier, M. Rymar: Algorithmic Aspects of Temporal Betweenness, arXiv:2006.08668v2*
    [^2]: *F. Brunelli, P. Crescenzi, L. Viennot: Making Temporal Betweenness Computation Faster and Restless, arXiv:2501.12708*
    
    Args:
        graph: [`TemporalGraph`][pathpyG.TemporalGraph] object for which temporal betweenness centrality will be computed
        delta: maximum waiting time for time-respecting paths

    Example:
        ```py
        import pathpyG as pp
        t = pp.TemporalGraph.from_edge_list([('a', 'b', 1), ('b', 'c', 2),
                            ('b', 'd', 2), ('c', 'e', 3), ('d', 'e', 3)])
        bw = pp.algorithms.centrality.temporal_betweenness_centrality(t, delta=1)
        ```
    """
    # generate temporal event DAG
    edge_index = EventGraph.build_edge_index(graph, delta)

    # An undirected graph stores one event for each direction of a contact. A static graph with timestamps is
    # counted in the same way, and it has no `num_events`.
    num_events = graph.data.edge_index.size(1)

    # Add indices of first-order nodes as src of paths in augmented
    # temporal event DAG
    src_edges_src = graph.data.edge_index[0] + num_events
    src_edges_dst = torch.arange(0, graph.data.edge_index.size(1))

    # add edges from first-order source nodes to edge events
    src_edges = torch.stack([src_edges_src, src_edges_dst])
    edge_index = torch.cat([edge_index, src_edges], dim=1)
    src_indices = torch.unique(src_edges_src).tolist()

    event_graph = Graph.from_edge_index(edge_index, num_nodes=num_events + graph.n)

    e_i = to_numpy(graph.data.edge_index)

    fo_nodes = dict()
    for v in range(num_events + graph.n):
        if v < num_events:  # return first-order target node otherwise
            fo_nodes[v] = e_i[1, v]
        else:
            fo_nodes[v] = v - num_events

    bw: defaultdict[int, float] = defaultdict(lambda: 0.0)

    # for all first-order nodes
    for s in tqdm(src_indices):

        # for any given s, d[v] is the shortest path distance from s to v
        # Note that here we calculate topological distances from sources to events (i.e. time-stamped edges)
        delta_: defaultdict[int, float] = defaultdict(lambda: 0.0)

        # for any given s, sigma[v] counts shortest paths from s to v
        sigma: defaultdict[int, float] = defaultdict(lambda: 0.0)
        sigma[s] = 1.0

        sigma_fo: defaultdict[int, float] = defaultdict(lambda: 0.0)
        sigma_fo[fo_nodes[s]] = 1.0

        dist: defaultdict[int, int] = defaultdict(lambda: -1)
        dist[s] = 0

        dist_fo: defaultdict[int, int] = defaultdict(lambda: -1)
        dist_fo[fo_nodes[s]] = 0

        # for any given s, P[v] is the set of predecessors of v on shortest paths from s
        P = defaultdict(set)

        # Q is a queue, so we append at the right and pop from the left
        Q: deque = deque()
        Q.append(s)

        # S is a stack, so we append at the end and pop from the end
        S = list()

        # dijkstra with path counting
        while Q:
            v = Q.popleft()
            # for all successor events within delta
            for w in event_graph.successors(v):

                # we dicover w for the first time
                if dist[w] == -1:
                    dist[w] = dist[v] + 1
                    if dist_fo[fo_nodes[w]] == -1:
                        dist_fo[fo_nodes[w]] = dist[v] + 1
                    S.append(w)
                    Q.append(w)
                # we found a shortest path to event w via event v
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    P[w].add(v)
                    # we found a shortest path to first-order node of event w
                    if dist[w] == dist_fo[fo_nodes[w]]:
                        sigma_fo[fo_nodes[w]] += sigma[v]

        c = 0.0
        for i in dist_fo:
            if dist_fo[i] >= 0:
                c += 1.0
        bw[fo_nodes[s]] = bw[fo_nodes[s]] - c + 1.0

        while S:
            w = S.pop()
            # work backwards through paths to all targets and sum delta and sigma
            if dist[w] == dist_fo[fo_nodes[w]]:
                x = sigma[w] / sigma_fo[fo_nodes[w]]
                if isnan(x):
                    x = 0.0
                delta_[w] += x
            for v in P[w]:
                x = sigma[v] / sigma[w]
                if isnan(x):
                    x = 0.0
                delta_[v] += x * delta_[w]
                bw[fo_nodes[v]] += delta_[w] * x

    # map index-based centralities to node IDs
    return {node: float(bw[idx]) for idx, node in enumerate(graph.nodes)}


def temporal_closeness_centrality(graph: TemporalGraph, delta: int) -> dict[str, float]:
    """Calculates the temporal closeness centrality of nodes based on observed shortest time-respecting paths between all nodes.

    This algorithm follows the definition by M. A. Beauchamp[^1].

    [^1]: *Beauchamp, M. A. An improved index of centrality. Behavioral Science 10, 161-163 (1965).*
    
    Args:
        graph: `TemporalGraph` object for which temporal betweenness centrality will be computed
        delta: maximum waiting time for time-respecting paths

    Example:
        ```py
        import pathpyG as pp
        t = pp.TemporalGraph.from_edge_list([('a', 'b', 1), ('b', 'c', 2),
                            ('b', 'd', 2), ('c', 'e', 3), ('d', 'e', 3)])
        cl = pp.algorithms.centrality.temporal_closeness_centrality(t, delta=1)
        ```
    """
    centralities = dict()
    dist, _ = temporal_shortest_paths(graph, delta)
    for x in graph.nodes:
        centralities[x] = float(sum((graph.n - 1) / dist[_np.arange(graph.n) != graph.mapping.to_idx(x), graph.mapping.to_idx(x)]))

    return centralities


# networkx has these for directed graphs only; for an undirected graph they get an edge in each direction
_DIRECTED_ONLY = {
    "in_degree_centrality",
    "out_degree_centrality",
    "group_in_degree_centrality",
    "group_out_degree_centrality",
}


def _named_edge_attrs(graph: Graph, arguments: Iterable[Any]) -> list[str]:
    """Return the edge attributes of the graph that a call names, as in `weight="edge_weight"`.

    Args:
        graph: Graph object
        arguments: values of all arguments of the call

    Raises:
        ValueError: If a named attribute does not have a single number for each stored edge, or if it may belong
            to other edges.
    """
    names = {value for value in arguments if isinstance(value, str) and value in graph.data}
    edge_attrs = []
    for name in sorted(names):
        is_edge_name = name.startswith("edge_") or name == "e_id"
        has_edge_values = graph._edge_dim(name) is not None
        if name.startswith("node_") or not (is_edge_name or has_edge_values):
            continue
        value = graph.data[name]
        # a list has as many dimensions as its values, plus one
        dims = _np.ndim(value[0]) + 1 if isinstance(value, (list, tuple)) and value else _np.ndim(value)
        if not has_edge_values or dims != 1:
            raise ValueError(f"the attribute '{name}' must have a single number for each stored edge")
        # `Graph` takes such an attribute for a node attribute and does not sort it with the edges
        if graph.n == graph.data.edge_index.size(1) and not is_edge_name and "edge" not in name:
            raise ValueError(
                f"the attribute '{name}' may not be in the order of the edges, because the graph has as many nodes "
                "as stored edges; use the prefix 'edge_' for the names of edge attributes"
            )
        edge_attrs.append(name)
    return edge_attrs


def __getattr__(name: str) -> Any:
    """Map to corresponding functions in centrality module of networkx.

    Any call to a function that is not implemented in the module centrality
    and whose first argument is of type Graph will be delegated to the
    corresponding function in the networkx module `centrality`. Please
    refer to the [networkx documentation](https://networkx.org/documentation/stable/reference/algorithms/centrality.html)
    for a reference of available functions.

    Parallel edges are merged, and the call warns about it. The merged edge keeps the attributes of the last stored one.

    An undirected graph is passed to networkx as an undirected graph, except for the in- and out-degree
    centralities, which networkx only has for directed graphs. The result is that of networkx. In
    `degree_centrality`, an undirected self-loop therefore counts twice, while `Graph.degrees()` counts it once.

    An edge attribute is passed on if the call names it, for example `distance="edge_weight"`. It must have a
    single number for each stored edge. If the graph has as many nodes as stored edges, a name without the prefix
    `edge_` is refused, because `Graph` takes the attribute for a node attribute and does not sort it with the edges.

    Args:
        name: the name of the function that shall be called
    """

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 0:
            raise RuntimeError(f"Did not find method {name} with no arguments")
        _refuse_temporal_graph(args[0], name)
        # if first argument is of type Graph, delegate to networkx function
        if isinstance(args[0], Graph):
            as_undirected = args[0].is_undirected() and name not in _DIRECTED_ONLY
            edge_attrs = _named_edge_attrs(args[0], (*args[1:], *kwargs.values()))
            # "upper" adds only one of the two stored directions of each edge, and self-loops once
            g = to_networkx(args[0].data, edge_attrs=edge_attrs, to_undirected="upper" if as_undirected else False)
            function = getattr(centrality, name)
            source, target = _as_tensor(args[0].data.edge_index).long()
            # one number per ordered pair of nodes, which is much faster than comparing the columns
            if len(torch.unique(source * args[0].n + target)) < len(source):
                message = f"Parallel edges are merged for {name}(), while Graph.degrees() counts each of them."
                if edge_attrs:
                    message += " The merged edge keeps the attributes of the last stored one."
                warnings.warn(message, stacklevel=_stacklevel_of_caller())
            r = function(g, *args[1:], **kwargs)
            if name.index("centrality") > 0 and isinstance(r, dict):
                return map_to_nodes(args[0], r)
            return r
        else:
            return wrapper(*args, **kwargs)
            # raise RuntimeError(f'Did not find method {name} that accepts first argument of type {type(args[0])}')

    return wrapper
