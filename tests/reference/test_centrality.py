"""Static centralities and the Weisfeiler-Leman test against networkx, formulas and enumerations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable

import networkx as nx
import pytest

from . import adapter_centrality as adapter
from . import oracle_centrality as oracle
from . import zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases
from .zoo import GraphSpec

########################################################################################
# Inputs that the zoo lacks
########################################################################################


@dataclass(frozen=True)
class Case:
    """A named input that is not a graph of the zoo."""

    name: str
    value: Any = None


@dataclass(frozen=True)
class Pair:
    """Two graphs with disjoint node IDs and what the Weisfeiler-Leman test says about them (by hand)."""

    name: str
    first: GraphSpec
    second: GraphSpec
    verdict: bool


# d has two predecessors on shortest paths and a successor behind it
_DIAMOND_TAIL = (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d"), ("d", "e"))
# two shortest paths from a to c, one of them over a doubled edge
_PARALLEL_DETOUR = (("a", "b"), ("a", "b"), ("b", "c"), ("a", "d"), ("d", "c"))
_PAIRS = (("a", "b"), ("b", "c"), ("c", "d"))
EXTRA = [
    GraphSpec("diamond_tail_d", tuple("abcde"), _DIAMOND_TAIL, True),
    GraphSpec("diamond_tail_u", tuple("abcde"), _DIAMOND_TAIL, False),
    GraphSpec("parallel_detour_d", tuple("abcd"), _PARALLEL_DETOUR, True),
    GraphSpec("parallel_detour_u", tuple("abcd"), _PARALLEL_DETOUR, False),
    # node IDs that are tuples, as in a higher-order graph
    GraphSpec("tuple_ids_d", _PAIRS, tuple(zip(_PAIRS, _PAIRS[1:])), True),
]
# integer IDs that are the indices of other nodes
_SHIFTED_IDS = GraphSpec("shifted_ids_d", (1, 2, 0), ((1, 2), (2, 0)), True)


def graphs(**properties) -> list[GraphSpec]:
    """Return the zoo entries with these properties and the additional graphs of this module that match."""
    directed = properties.get("directed")
    return zoo.static(**properties) + [spec for spec in EXTRA if directed is None or spec.directed == directed]


def renamed(spec: GraphSpec, like: GraphSpec | None = None) -> GraphSpec:
    """Return an isomorphic copy with new IDs in reversed order; the IDs have the type of those in `like`."""
    integers = any(isinstance(node, int) for node in (like or spec).nodes)
    new = {node: 1000 + i if integers else f"new{i}" for i, node in enumerate(reversed(spec.nodes))}
    edges = tuple((new[source], new[target]) for source, target in spec.edges)
    return GraphSpec(spec.name, tuple(new.values()), edges, spec.directed)


_PATH3, _STAR = zoo.by_name("path3_u"), zoo.by_name("star_u")
_HEXAGON = GraphSpec("hexagon_u", tuple("abcdef"), tuple(zip("abcdef", "bcdefa")), False)
_TWO_TRIANGLES = GraphSpec("two_triangles_u", tuple("uvwxyz"), tuple(zip("uvwxyz", "vwuyzx")), False)
_PATH5 = GraphSpec("path5_u", tuple("12345"), tuple(zip("1234", "2345")), False)
_INT_IDS = zoo.by_name("int_ids_u")


def assert_same_as_one_of(value: Any, accepted: list[Any], tol: float = 1e-9) -> None:
    """Compare with several expected values, of which one must hold: the convention is not decided."""
    messages = []
    for expected in accepted:
        try:
            assert_same(value, expected, tol)
            return
        except AssertionError as error:
            messages.append(str(error))
    raise AssertionError("no accepted convention holds: " + " | ".join(dict.fromkeys(messages)))


def merged_or_counted(measure: Callable[..., dict], spec: GraphSpec, *args: Any) -> list[dict]:
    """Return the values with parallel edges merged and with every parallel edge counted.

    Degrees and matrices of pathpyG count every parallel edge, but whether that also holds for the
    measures it takes from networkx is not decided. Without parallel edges both values are equal.
    """
    return [measure(spec, *args, counted=counted) for counted in (False, True)]


########################################################################################
# Known errors of pathpyG
########################################################################################


def _known(measure: str, reason: str, names: str) -> dict[tuple[str, str], str]:
    """Return one entry for every zoo entry in `names`, which are separated by spaces."""
    return {(measure, name): reason for name in names.split()}


_EMPTY = "0.3.3 block 2: IndexMap refuses an empty list of node IDs (IndexError)"
_BW_MISSING = "0.3.2: betweenness leaves out the nodes that no other node reaches"
_BW_DOUBLED = "0.3.2: betweenness is doubled on undirected graphs"
_BW_DOUBLED_MISSING = "0.3.2: betweenness is doubled on undirected graphs and leaves out isolated nodes"
_BW_OVERCOUNT = "0.3.2: betweenness counts a node once per predecessor (and leaves out unreached nodes)"
_BW_PARALLEL = "0.3.2: betweenness counts parallel edges as separate paths (and leaves out unreached nodes)"
_AS_DIRECTED = "0.3.2: the forwarding passes an undirected graph to networkx as a directed one"
_REFUSED = "0.3.2: networkx refuses the undirected graph, because the forwarding passes it as a directed one"
_NO_EDGES = "0.3.3 block 2: IndexMap.to_idxs gives floats for no edges, so adding the two graphs fails (ValueError)"
_MIXED_IDS = "0.3.3 block 1: adding graphs with integer and text IDs turns the integers into text (KeyError)"
_ONE_SIDED = "0.3.3 block 3: features given for only one graph are ignored without a message"

_UNDIRECTED_WITH_EDGES = (
    "edge_u path3_u triangle_u star_u diamond_u complete4_u isolated_last_u isolated_first_u two_components_u "
    "self_loop_u parallel_u toy_u int_ids_u"
)
_UNDIRECTED_NOT_REGULAR = (
    "path3_u star_u isolated_last_u isolated_first_u two_components_u self_loop_u parallel_u toy_u int_ids_u"
)
_ALL_UNDIRECTED_NOT_EMPTY = "one_node_u two_isolated_u " + _UNDIRECTED_WITH_EDGES
_DIRECTED_WITH_EDGES = (
    "edge_d path3_d triangle_d star_d diamond_d complete4_d isolated_last_d isolated_first_d two_components_d "
    "self_loop_d parallel_d toy_d int_ids_d bidirectional_d two_sources_d cycle_tail_d"
)
_ALL_DIRECTED_NOT_EMPTY = "one_node_d two_isolated_d " + _DIRECTED_WITH_EDGES

KNOWN_FAILURES: KnownFailures = {
    # betweenness centrality
    **_known("betweenness", _EMPTY, "empty_d empty_u"),
    **_known("betweenness", _BW_MISSING, "one_node_d one_node_u two_isolated_d two_isolated_u edge_d path3_d star_d"),
    **_known("betweenness", _BW_MISSING, "diamond_d complete4_d isolated_last_d isolated_first_d two_components_d"),
    **_known("betweenness", _BW_MISSING, "self_loop_d int_ids_d two_sources_d tuple_ids_d"),
    **_known("betweenness", _BW_DOUBLED, "path3_u star_u diamond_u two_components_u self_loop_u toy_u int_ids_u"),
    **_known("betweenness", _BW_DOUBLED_MISSING, "isolated_last_u isolated_first_u"),
    **_known("betweenness", _BW_OVERCOUNT, "diamond_tail_d diamond_tail_u"),
    **_known("betweenness", _BW_PARALLEL, "parallel_d parallel_u parallel_detour_d parallel_detour_u"),
    **_known("betweenness_by_source", _EMPTY, "empty_d empty_u"),
    **_known("betweenness_by_source", _BW_MISSING, _ALL_DIRECTED_NOT_EMPTY + " tuple_ids_d"),
    **_known("betweenness_by_source", _BW_MISSING, _ALL_UNDIRECTED_NOT_EMPTY),
    **_known("betweenness_by_source", _BW_OVERCOUNT, "diamond_tail_d diamond_tail_u"),
    **_known("betweenness_by_source", _BW_PARALLEL, "parallel_d parallel_u parallel_detour_d parallel_detour_u"),
    **_known("betweenness_no_sources", _EMPTY, "empty_d empty_u"),
    **_known("betweenness_no_sources", _BW_MISSING, _ALL_DIRECTED_NOT_EMPTY + " " + _ALL_UNDIRECTED_NOT_EMPTY),
    ("betweenness_unknown_node", "path3_d"): "0.3.2: the result gives 0.0 for a node that does not exist",
    # centralities forwarded to networkx
    **_known("closeness", _EMPTY, "empty_d empty_u"),
    **_known("harmonic", _EMPTY, "empty_d empty_u"),
    **_known("degree", _EMPTY, "empty_d empty_u"),
    **_known("in_degree", _EMPTY, "empty_d"),
    **_known("out_degree", _EMPTY, "empty_d"),
    **_known("degree", _AS_DIRECTED, _UNDIRECTED_WITH_EDGES),
    **_known("laplacian", _AS_DIRECTED, "edge_u " + _UNDIRECTED_NOT_REGULAR),
    **_known("global_reaching", _AS_DIRECTED, _UNDIRECTED_NOT_REGULAR),
    **_known("betweenness_subset", _AS_DIRECTED, "path3_u diamond_u toy_u int_ids_u"),
    **_known("subgraph", _REFUSED, _ALL_UNDIRECTED_NOT_EMPTY),
    **_known(
        "edge_betweenness",
        "0.3.3 block 3: the forwarding maps edges as if they were node indices (IndexError)",
        _DIRECTED_WITH_EDGES + " " + _UNDIRECTED_WITH_EDGES,
    ),
    **_known(
        "voterank",
        "0.3.3 block 3: the forwarding fails for names without 'centrality' (ValueError)",
        "star_d star_u",
    ),
    **_known(
        "closeness_of_node",
        "0.3.3 block 3: the forwarding does not translate node IDs in the arguments (NodeNotFound)",
        "path3_d path3_u",
    ),
    (
        "closeness_of_node",
        "shifted_ids_d",
    ): "0.3.3 block 3: the forwarding takes a node ID in the arguments for an index (value of another node)",
    **_known(
        "weighted_closeness",
        "0.3.2: the forwarding drops the edge weights, also when the call names them",
        "diamond_d diamond_u",
    ),
    **_known(
        "not_a_graph",
        "0.3.3 block 3: the forwarding calls itself without end (RecursionError)",
        "number networkx_graph",
    ),
    ("star_import", "centrality"): "0.3.3 block 3: the module answers every name, also __all__ (TypeError)",
    # helpers
    **_known("map_to_nodes", _EMPTY, "empty_d empty_u"),
    # Weisfeiler-Leman test
    **_known("wl_copy", _EMPTY, "empty_d empty_u"),
    **_known("wl_copy", _NO_EDGES, "one_node_d one_node_u two_isolated_d two_isolated_u"),
    **_known("wl_others", _EMPTY, "empty_d empty_u"),
    **_known("wl_others", _NO_EDGES, "one_node_d one_node_u two_isolated_d two_isolated_u"),
    ("wl_mixed_ids", "integer_and_text_ids"): _MIXED_IDS,
    **_known("wl_one_sided_features", _ONE_SIDED, "first_only second_only"),
    ("wl_without_ids", "path3_u"): "0.3.3 block 3: graphs without IDs fail with a TypeError, not with the message",
}

_USED: set[tuple[str, str]] = set()


def known_cases(measure: str, specs: list) -> list:
    """Return `checks.cases` for this module and note the cases for the test of stale entries."""
    _USED.update((measure, spec.name) for spec in specs)
    return cases(measure, specs, KNOWN_FAILURES)


########################################################################################
# Betweenness centrality
########################################################################################


@pytest.mark.parametrize("spec", graphs(), ids=str)
def test_betweenness_oracles_agree(spec):
    # networkx against the enumeration of all shortest paths; pathpyG is not involved
    assert_same(oracle.betweenness_by_enumeration(spec), oracle.betweenness(spec))


@pytest.mark.parametrize("spec", known_cases("betweenness", graphs()))
def test_betweenness(spec):
    expected = oracle.betweenness(spec)
    assert_same(adapter.betweenness_centrality(spec), expected)
    if spec.directed:  # for undirected graphs see the next test
        assert_same(adapter.betweenness_centrality(spec, sources=spec.nodes), expected)


@pytest.mark.parametrize("spec", known_cases("betweenness_by_source", graphs()))
def test_betweenness_of_paths_from_given_sources(spec):
    # one source at a time and all of them. Whether the values of an undirected graph are halved when
    # sources are given is not decided: both are accepted, but it must be the same for all sources.
    groups = [[source] for source in spec.nodes] + [list(spec.nodes)]
    values = [adapter.betweenness_centrality(spec, sources=group) for group in groups]
    halved = [oracle.betweenness_by_enumeration(spec, group) for group in groups]
    not_halved = [{node: 2 * value for node, value in result.items()} for result in halved]
    assert_same_as_one_of(values, [halved] if spec.directed else [halved, not_halved])


@pytest.mark.parametrize("spec", known_cases("betweenness_no_sources", zoo.static()))
def test_betweenness_without_any_source_is_zero(spec):
    assert_same(adapter.betweenness_centrality(spec, sources=[]), dict.fromkeys(spec.nodes, 0.0))


@pytest.mark.parametrize("spec", known_cases("betweenness_unknown_node", [zoo.by_name("path3_d")]))
def test_betweenness_has_no_value_for_an_unknown_node(spec):
    with pytest.raises(KeyError):
        adapter.betweenness_centrality_looked_up(spec, "no such node")


def test_betweenness_refuses_an_unknown_source():
    with pytest.raises(KeyError):
        adapter.betweenness_centrality(zoo.by_name("path3_d"), sources=["no such node"])


########################################################################################
# Centralities forwarded to networkx
########################################################################################


@pytest.mark.parametrize("spec", known_cases("closeness", graphs()))
def test_closeness(spec):
    assert_same(adapter.forwarded_node_centrality(spec, "closeness_centrality"), oracle.closeness(spec))


@pytest.mark.parametrize("spec", known_cases("harmonic", zoo.static()))
def test_harmonic(spec):
    assert_same(adapter.forwarded_node_centrality(spec, "harmonic_centrality"), oracle.harmonic(spec))


@pytest.mark.parametrize("spec", known_cases("degree", zoo.static()))
def test_degree(spec):
    # not decided: parallel edges merged or counted, an undirected self-loop counted twice (networkx) or
    # once (the degrees of pathpyG)
    accepted = [
        oracle.degree(spec, counted=counted, undirected_loop_once=once)
        for counted, once in product((False, True), repeat=2)
    ]
    assert_same_as_one_of(adapter.forwarded_node_centrality(spec, "degree_centrality"), accepted)


@pytest.mark.parametrize("spec", known_cases("in_degree", zoo.static(directed=True)))
def test_in_degree(spec):
    value = adapter.forwarded_node_centrality(spec, "in_degree_centrality")
    assert_same_as_one_of(value, merged_or_counted(oracle.degree, spec, "in"))


@pytest.mark.parametrize("spec", known_cases("out_degree", zoo.static(directed=True)))
def test_out_degree(spec):
    value = adapter.forwarded_node_centrality(spec, "out_degree_centrality")
    assert_same_as_one_of(value, merged_or_counted(oracle.degree, spec, "out"))


@pytest.mark.parametrize("spec", known_cases("katz", zoo.static(min_nodes=1)))
def test_katz(spec):
    # networkx iterates; the options make it precise enough and show that they are passed on
    value = adapter.forwarded_node_centrality(spec, "katz_centrality", alpha=0.2, tol=1e-12, max_iter=10_000)
    assert_same_as_one_of(value, merged_or_counted(oracle.katz, spec, 0.2), tol=1e-8)


@pytest.mark.parametrize(
    "spec", known_cases("eigenvector", [spec for spec in graphs() if oracle.has_unique_eigenvector_centrality(spec)])
)
def test_eigenvector(spec):
    value = adapter.forwarded_node_centrality(spec, "eigenvector_centrality", tol=1e-12, max_iter=10_000)
    assert_same_as_one_of(value, merged_or_counted(oracle.eigenvector, spec), tol=1e-8)


@pytest.mark.parametrize("spec", known_cases("laplacian", zoo.static(directed=False, min_edges=1)))
def test_laplacian(spec):
    value = adapter.forwarded_node_centrality(spec, "laplacian_centrality")
    assert_same_as_one_of(value, merged_or_counted(oracle.laplacian, spec))


@pytest.mark.parametrize("spec", known_cases("subgraph", zoo.static(directed=False, min_nodes=1)))
def test_subgraph(spec):
    value = adapter.forwarded_node_centrality(spec, "subgraph_centrality")
    assert_same_as_one_of(value, merged_or_counted(oracle.subgraph, spec))


@pytest.mark.parametrize("spec", known_cases("global_reaching", zoo.static(min_edges=1)))
def test_global_reaching(spec):
    assert_same(adapter.forwarded_graph_number(spec, "global_reaching_centrality"), oracle.global_reaching(spec))


# graphs in which a shortest path leads from the first node to the last one
@pytest.mark.parametrize(
    "spec",
    known_cases(
        "betweenness_subset",
        [zoo.by_name(f"{name}_{kind}") for name in ("path3", "diamond", "toy", "int_ids") for kind in "du"],
    ),
)
def test_betweenness_subset(spec):
    sources, targets = spec.nodes[:1], spec.nodes[-1:]
    expected = oracle.betweenness_subset(spec, sources, targets)
    assert_same(adapter.forwarded_betweenness_subset(spec, sources, targets), expected)


@pytest.mark.parametrize("spec", known_cases("edge_betweenness", zoo.static(min_edges=1)))
def test_edge_betweenness(spec):
    assert_same(adapter.forwarded_edge_betweenness(spec), oracle.edge_betweenness(spec))


@pytest.mark.parametrize("spec", known_cases("voterank", [zoo.by_name("star_d"), zoo.by_name("star_u")]))
def test_voterank(spec):
    # by hand: every leaf votes for the centre, and after its election no votes are left
    assert_same(adapter.forwarded_voterank(spec), ["c"])


@pytest.mark.parametrize(
    "spec", known_cases("closeness_of_node", [zoo.by_name("path3_d"), zoo.by_name("path3_u"), _SHIFTED_IDS])
)
def test_closeness_of_one_node(spec):
    node = spec.nodes[1]
    assert_same(adapter.forwarded_closeness_of_node(spec, node), oracle.closeness(spec)[node])


@pytest.mark.parametrize(
    "spec", known_cases("weighted_closeness", [zoo.by_name("diamond_d"), zoo.by_name("diamond_u")])
)
def test_weighted_closeness(spec):
    lengths = dict(zip(spec.edges, (1, 10, 1, 1)))
    assert_same(adapter.forwarded_weighted_closeness(spec, lengths), oracle.closeness(spec, lengths))


@pytest.mark.parametrize(
    "case", known_cases("not_a_graph", [Case("number", 42), Case("networkx_graph", nx.path_graph(3))])
)
def test_forwarding_refuses_other_objects(case):
    # which error is not decided; without the forwarding it is an AttributeError. Today's RecursionError is none of them.
    with pytest.raises((TypeError, ValueError, AttributeError)):
        adapter.forwarded_closeness_of_other_object(case.value)


def test_forwarding_refuses_temporal_graphs():
    # without the forwarding the name does not exist (AttributeError)
    with pytest.raises((NotImplementedError, TypeError, AttributeError)):
        adapter.forwarded_closeness_of_temporal_graph(zoo.by_name("t_chain"))


def test_forwarding_refuses_unknown_names():
    with pytest.raises(AttributeError):
        adapter.forwarded_node_centrality(zoo.by_name("path3_d"), "no_such_centrality")


@pytest.mark.parametrize("case", known_cases("star_import", [Case("centrality")]))
def test_star_import(case):
    assert "betweenness_centrality" in adapter.names_from_star_import()


########################################################################################
# Helpers of the centrality module
########################################################################################


@pytest.mark.parametrize("spec", known_cases("map_to_nodes", zoo.static()))
def test_map_to_nodes(spec):
    by_index = {index: 0.5 + index for index in reversed(range(len(spec.nodes)))}
    assert_same(adapter.centralities_mapped_to_ids(spec, by_index), oracle.keyed_by_id(spec, by_index))
    last_only = dict(list(by_index.items())[:1])
    assert_same(adapter.centralities_mapped_to_ids(spec, last_only), oracle.keyed_by_id(spec, last_only))


def test_map_to_nodes_refuses_an_unknown_index():
    with pytest.raises((IndexError, KeyError)):
        adapter.centralities_mapped_to_ids(zoo.by_name("path3_d"), {3: 1.0})


@pytest.mark.parametrize(
    "paths",
    [
        pytest.param([], id="no_paths"),
        pytest.param([("a", "b"), ("b", "c", "d")], id="two_paths"),
        pytest.param([("a", "b", "a"), ("b", "d")], id="node_visited_twice"),
        pytest.param([("a", "b"), ("a", "b"), ("c",)], id="repeated_path_and_single_node"),
    ],
)
def test_path_node_traversals(paths):
    # whether a node that no path visits is listed with 0 or left out is not compared
    assert_same(adapter.path_node_traversal_counts("abcd", paths), oracle.path_node_traversals("abcd", paths))


@pytest.mark.parametrize(
    "paths",
    [
        # paths of one node each: both definitions give the same values
        pytest.param([("a",), ("a",), ("b",)], id="single_nodes"),
        pytest.param([("a", "b"), ("b", "c", "d")], id="two_paths"),
        pytest.param([("a", "b", "a"), ("b", "d")], id="node_visited_twice"),
    ],
)
def test_path_visitation_probabilities(paths):
    # not decided: the share of all visits (what the code computes) or the share of the paths that pass
    # the node (what its documentation says)
    accepted = [oracle.share_of_visits("abcd", paths), oracle.share_of_paths("abcd", paths)]
    assert_same_as_one_of(adapter.path_visitation_probabilities("abcd", paths), accepted)


########################################################################################
# Weisfeiler-Leman test
########################################################################################


# Not decided: whether the predecessors count in a directed graph, and whether a parallel edge repeats the
# neighbour. For undirected graphs without parallel edges all conventions give the same result.
WL_CONVENTIONS = [
    {"predecessors": predecessors, "merged": merged} for predecessors, merged in product((False, True), repeat=2)
]


def assert_same_test_result(first: GraphSpec, second: GraphSpec, *features) -> None:
    """Compare the verdict, and the classes of nodes with equal fingerprints over both graphs together."""
    verdict, first_colours, second_colours = adapter.weisfeiler_leman(first, second, *features)
    assert_same(len(first_colours), len(first.nodes))
    accepted = [oracle.weisfeiler_leman(first, second, *features, **convention) for convention in WL_CONVENTIONS]
    assert_same_as_one_of((verdict, oracle.partition(first_colours + second_colours)), accepted)


@pytest.mark.parametrize("spec", zoo.static(min_nodes=1), ids=str)
def test_weisfeiler_leman_oracle_agrees_with_networkx(spec):
    # pathpyG is not involved. Isomorphic graphs always pass the test. For undirected graphs without
    # parallel edges the hash of networkx, with enough rounds, must give the same verdicts. (Its hash of
    # directed graphs depends on the version of networkx.)
    for other, convention in product(zoo.static(directed=spec.directed, min_nodes=1), WL_CONVENTIONS):
        verdict, _ = oracle.weisfeiler_leman(spec, renamed(other), **convention)
        if other == spec:
            assert verdict is True
        if not spec.directed and not spec.has_parallel_edges and not other.has_parallel_edges:
            hashes = [
                nx.weisfeiler_lehman_graph_hash(oracle.simple_graph(graph), iterations=20) for graph in (spec, other)
            ]
            assert_same(verdict, hashes[0] == hashes[1], where=f"verdict for {spec} and {other}")
        elif not spec.has_parallel_edges and not other.has_parallel_edges and not verdict:
            assert not nx.is_isomorphic(oracle.simple_graph(spec), oracle.simple_graph(other))


@pytest.mark.parametrize("spec", known_cases("wl_copy", zoo.static()))
def test_weisfeiler_leman_accepts_a_renamed_copy(spec):
    assert adapter.weisfeiler_leman(spec, renamed(spec))[0] is True
    assert_same_test_result(spec, renamed(spec))


@pytest.mark.parametrize("spec", known_cases("wl_others", zoo.static()))
def test_weisfeiler_leman_against_all_other_graphs(spec):
    for other in zoo.static(directed=spec.directed, min_edges=1):
        assert_same_test_result(spec, renamed(other, like=spec))


@pytest.mark.parametrize(
    "pair",
    known_cases(
        "wl_pair",
        [
            Pair("path_and_star", _PATH5, _STAR, False),
            # not isomorphic, but every node has two neighbours, so the test cannot tell them apart
            Pair("hexagon_and_two_triangles", _HEXAGON, _TWO_TRIANGLES, True),
        ],
    ),
)
def test_weisfeiler_leman_pairs(pair):
    assert adapter.weisfeiler_leman(pair.first, pair.second)[0] is pair.verdict
    assert_same_test_result(pair.first, pair.second)


@pytest.mark.parametrize("case", known_cases("wl_mixed_ids", [Case("integer_and_text_ids")]))
def test_weisfeiler_leman_with_integer_and_text_ids(case):
    # not decided: compare the two graphs, or refuse to join them because their IDs differ in type
    try:
        verdict = adapter.weisfeiler_leman(_INT_IDS, renamed(_INT_IDS, like=_PATH3))[0]
    except (TypeError, ValueError):
        return
    assert verdict is True


@pytest.mark.parametrize("spec", known_cases("wl_features", zoo.static(min_edges=1)))
def test_weisfeiler_leman_with_features(spec):
    copy = renamed(spec)
    different = {node: 5 + position for position, node in enumerate(spec.nodes)}
    same_in_copy = dict(zip(reversed(copy.nodes), different.values()))
    constant = {node: 5 for node in copy.nodes}
    # one marked node: the first of the graph, and the last of the graph in the copy
    marked = {node: int(node == spec.nodes[0]) for node in spec.nodes}
    marked_in_copy = {node: int(node == copy.nodes[0]) for node in copy.nodes}

    assert adapter.weisfeiler_leman(spec, copy, different, same_in_copy)[0] is True
    assert adapter.weisfeiler_leman(spec, copy, different, constant)[0] is False
    assert_same_test_result(spec, copy, different, same_in_copy)
    assert_same_test_result(spec, copy, different, constant)
    assert_same_test_result(spec, copy, marked, marked_in_copy)


@pytest.mark.parametrize(
    "case",
    known_cases(
        "wl_one_sided_features",
        [
            Case("first_only", ({"a": 5, "b": 6, "c": 7}, None)),
            Case("second_only", (None, {"new0": 5, "new1": 6, "new2": 7})),
        ],
    ),
)
def test_weisfeiler_leman_does_not_ignore_one_sided_features(case):
    # three different features on one side and none on the other: refuse the call or tell the graphs apart
    try:
        verdict = adapter.weisfeiler_leman(_PATH3, renamed(_PATH3), *case.value)[0]
    except ValueError:
        return
    assert verdict is False


def test_weisfeiler_leman_refuses_overlapping_ids():
    with pytest.raises(Exception, match="overlap"):
        adapter.weisfeiler_leman(_PATH3, zoo.by_name("triangle_u"))


@pytest.mark.parametrize("spec", known_cases("wl_without_ids", [_PATH3]))
def test_weisfeiler_leman_refuses_graphs_without_ids(spec):
    # if every graph gets the IDs 0 to n - 1, the IDs of the two graphs overlap
    with pytest.raises(Exception, match="node IDs|overlap"):
        adapter.weisfeiler_leman_without_ids(spec, renamed(spec))


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, _USED)
