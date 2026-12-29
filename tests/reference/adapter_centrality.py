"""Calls to pathpyG for the static centralities and the Weisfeiler-Leman test.

Every function takes a zoo entry or plain values and returns plain Python values.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

import pathpyG as pp
from pathpyG.algorithms import centrality

from .adapter import build_graph, build_temporal_graph, plain
from .adapter import per_node as shared_per_node
from .zoo import GraphSpec, TemporalSpec


def keyed_by_node(values: Mapping[Any, Any]) -> dict[Any, Any]:
    """Return a dictionary keyed by node ID with plain values; a tuple stays a tuple, so that it can be a key."""
    return {tuple(plain(key)) if isinstance(key, tuple) else plain(key): plain(item) for key, item in values.items()}


def per_node(spec: GraphSpec, values: Any) -> dict[Any, Any]:
    """Return a result with one value per node keyed by node ID, also if the IDs are tuples."""
    return keyed_by_node(values) if isinstance(values, dict) else shared_per_node(spec, values)


########################################################################################
# Betweenness centrality
########################################################################################


def betweenness_centrality(spec: GraphSpec, sources: Sequence[Any] | None = None) -> dict[Any, float]:
    """Return the betweenness of every node, optionally only for paths that start at `sources` (node IDs)."""
    sources = None if sources is None else list(sources)
    return per_node(spec, centrality.betweenness_centrality(build_graph(spec), sources=sources))


def betweenness_centrality_looked_up(spec: GraphSpec, node: Any) -> float:
    """Return what reading the key `node` from the result of the betweenness centrality gives."""
    return plain(centrality.betweenness_centrality(build_graph(spec))[node])


########################################################################################
# Centralities forwarded to networkx
########################################################################################


def forwarded_node_centrality(spec: GraphSpec, name: str, **options: Any) -> dict[Any, float]:
    """Return the values per node of the networkx centrality `name`."""
    return per_node(spec, getattr(centrality, name)(build_graph(spec), **options))


def forwarded_graph_number(spec: GraphSpec, name: str) -> float:
    """Return the single number that the networkx centrality `name` gives for the graph."""
    return plain(getattr(centrality, name)(build_graph(spec)))


def forwarded_betweenness_subset(spec: GraphSpec, sources: Sequence[Any], targets: Sequence[Any]) -> dict[Any, float]:
    """Return the betweenness for paths from `sources` to `targets` (node IDs).

    The forwarding understands only node indices, so the IDs are translated here.
    """
    result = centrality.betweenness_centrality_subset(
        build_graph(spec),
        sources=[spec.nodes.index(node) for node in sources],
        targets=[spec.nodes.index(node) for node in targets],
    )
    return per_node(spec, result)


def forwarded_edge_betweenness(spec: GraphSpec) -> dict[tuple[Any, Any], float]:
    """Return the edge betweenness keyed by (source, target); the pair is sorted if the graph is undirected."""
    result = centrality.edge_betweenness_centrality(build_graph(spec))
    pairs = {tuple(plain(edge)): plain(value) for edge, value in result.items()}
    return pairs if spec.directed else {tuple(sorted(edge)): value for edge, value in pairs.items()}


def forwarded_voterank(spec: GraphSpec) -> list[Any]:
    """Return the IDs of the influential nodes found by VoteRank, in the order of their election."""
    return plain(centrality.voterank(build_graph(spec)))


def forwarded_closeness_of_node(spec: GraphSpec, node: Any) -> float:
    """Return the closeness of the one node with the ID `node`, using the networkx argument `u`."""
    return plain(centrality.closeness_centrality(build_graph(spec), u=node))


def forwarded_weighted_closeness(spec: GraphSpec, weights: Mapping[tuple[Any, Any], float]) -> dict[Any, float]:
    """Return the closeness for edge lengths `weights`, stored as `edge_weight` and named in the call."""
    graph = build_graph(spec)
    if not spec.directed:
        weights = {**weights, **{(target, source): weight for (source, target), weight in weights.items()}}
    index_pairs = plain(graph.data.edge_index.as_tensor().T)
    graph.data["edge_weight"] = torch.tensor([float(weights[spec.nodes[i], spec.nodes[j]]) for i, j in index_pairs])
    return per_node(spec, centrality.closeness_centrality(graph, distance="edge_weight"))


def forwarded_closeness_of_other_object(value: Any) -> Any:
    """Call the forwarded closeness centrality with an argument that is not a pathpyG graph."""
    return centrality.closeness_centrality(value)


def forwarded_closeness_of_temporal_graph(spec: TemporalSpec) -> Any:
    """Call the forwarded (static) closeness centrality with a temporal graph."""
    return centrality.closeness_centrality(build_temporal_graph(spec))


def names_from_star_import() -> list[str]:
    """Return the names that `from pathpyG.algorithms.centrality import *` defines."""
    namespace: dict[str, Any] = {}
    exec("from pathpyG.algorithms.centrality import *", namespace)
    return sorted(namespace)


########################################################################################
# Helpers of the centrality module
########################################################################################


def centralities_mapped_to_ids(spec: GraphSpec, by_index: dict[int, float]) -> dict[Any, float]:
    """Return a dictionary keyed by node index as a dictionary keyed by node ID."""
    return keyed_by_node(centrality.map_to_nodes(build_graph(spec), by_index))


def _path_data(nodes: Sequence[Any], paths: Sequence[tuple]) -> pp.PathData:
    path_data = pp.PathData(pp.IndexMap(list(nodes)))
    for path in paths:
        path_data.append_walk(path)
    return path_data


def path_node_traversal_counts(nodes: Sequence[Any], paths: Sequence[tuple]) -> dict[Any, int]:
    """Return how often the paths (node ID sequences, each observed once) traverse each node.

    pathpyG leaves out the nodes that no path visits; they get the value 0 here.
    """
    result = keyed_by_node(centrality.path_node_traversals(_path_data(nodes, paths)))
    return {**dict.fromkeys(nodes, 0), **result}


def path_visitation_probabilities(nodes: Sequence[Any], paths: Sequence[tuple]) -> dict[Any, float]:
    """Return the visitation probability of each node for paths that are observed once each.

    pathpyG leaves out the nodes that no path visits; they get the value 0 here.
    """
    result = keyed_by_node(centrality.path_visitation_probabilities(_path_data(nodes, paths)))
    return {**dict.fromkeys(nodes, 0.0), **result}


########################################################################################
# Weisfeiler-Leman test
########################################################################################


def weisfeiler_leman(
    first: GraphSpec,
    second: GraphSpec,
    first_features: dict[Any, Any] | None = None,
    second_features: dict[Any, Any] | None = None,
) -> tuple[bool, list, list]:
    """Return the verdict and the fingerprint of every node of both graphs, in index order."""
    verdict, first_colours, second_colours = pp.algorithms.WeisfeilerLeman_test(
        build_graph(first), build_graph(second), features_g1=first_features, features_g2=second_features
    )
    return plain(verdict), plain(first_colours), plain(second_colours)


def weisfeiler_leman_without_ids(first: GraphSpec, second: GraphSpec) -> Any:
    """Call the test with two graphs whose nodes have no IDs."""
    return pp.algorithms.WeisfeilerLeman_test(pp.Graph(build_graph(first).data), pp.Graph(build_graph(second).data))
