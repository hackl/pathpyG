"""The Graph class, connected components and shortest paths against networkx and brute force."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

import pytest

from . import adapter_graph, oracle_graph, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases
from .oracle_graph import edge_values, node_values

EMPTY = "0.3.3 block 2: IndexMap([]) raises an IndexError"
EMPTY_MEASURES = (
    *("nodes", "edges", "counts", "is_edge", "successors", "predecessors", "from_edge_list"),
    *("weighted_degrees", "degree_tensor", "degree_properties", "adjacency", "weighted_adjacency"),
    *("laplacian", "weighted_laplacian", "transition_probabilities", "weighted_transition_probabilities"),
    *("sum_with_itself", "sum", "to_undirected", "merged_edges", "merged_directedness", "get_node_value"),
    *("components", "distances", "path_predecessors"),
)

EDGELESS = ("one_node_d", "one_node_u", "two_isolated_d", "two_isolated_u")
#: graphs whose last nodes are isolated
LAST_ISOLATED = (*EDGELESS, "isolated_last_d", "isolated_last_u")
ALL_WITH_EDGES = [spec.name for spec in zoo.static(min_edges=1)]
UNDIRECTED_WITH_EDGES = [spec.name for spec in zoo.static(directed=False, min_edges=1)]
ACYCLIC = (
    *("edge_d", "path3_d", "star_d", "diamond_d", "complete4_d", "isolated_last_d", "isolated_first_d"),
    *("two_components_d", "parallel_d", "int_ids_d", "two_sources_d"),
)
#: graphs in which some node cannot be reached from another one
NOT_CONNECTED = (
    *ACYCLIC,
    *("self_loop_d", "toy_d", "bidirectional_d", "cycle_tail_d"),
    *("isolated_last_u", "isolated_first_u", "two_components_u"),
)


def failing(measure: str, names: Iterable[str], reason: str) -> KnownFailures:
    """Return the same reason for several zoo entries."""
    return {(measure, name): reason for name in names}


KNOWN_FAILURES: KnownFailures = {
    # ---- fixed in 0.3.2
    **failing("sum_kind", UNDIRECTED_WITH_EDGES, "0.3.2: the sum of two undirected graphs is directed, m is doubled"),
    **failing("laplacian", LAST_ISOLATED, "0.3.2: isolated last nodes are dropped"),
    **failing("weighted_laplacian", LAST_ISOLATED, "0.3.2: isolated last nodes are dropped"),
    **failing("largest_weak", EDGELESS, "0.3.2: a component of one isolated node becomes an empty graph"),
    **failing("largest_strong", EDGELESS, "0.3.2: a component of one isolated node becomes an empty graph"),
    **failing("largest_strong", ACYCLIC, "0.3.2: an acyclic directed graph gives an empty graph"),
    **failing("largest_values", ALL_WITH_EDGES, "0.3.2: node and edge attributes are dropped"),
    # to_weighted_graph() builds the new graph from m ones and without is_undirected: the same statement
    # crashes with edges and returns a directed graph without them
    **failing("merged_edges", UNDIRECTED_WITH_EDGES, "0.3.2: to_weighted_graph() raises an IndexError if undirected"),
    **failing("merged_directedness", ("one_node_u", "two_isolated_u"), "0.3.2: to_weighted_graph() is directed"),
    **failing("merged_directedness", UNDIRECTED_WITH_EDGES, "0.3.2: to_weighted_graph() is directed (or crashes)"),
    **failing("new_edge_attribute", UNDIRECTED_WITH_EDGES, "0.3.2: the right length is refused, m is expected"),
    **failing("wrong_edge_attribute", UNDIRECTED_WITH_EDGES, "0.3.2: m values are accepted, too few for the graph"),
    **failing(
        "set_edge_value",
        [name for name in UNDIRECTED_WITH_EDGES if name != "parallel_u"],
        "0.3.2: only one direction of an undirected edge changes",
    ),
    **failing("from_edge_list", EDGELESS, "0.3.2: without edges, the given nodes and is_undirected are lost"),
    ("from_edge_list_no_ids", "empty_u"): "0.3.2: without edges, is_undirected is lost",
    ("invalid_mode", "path3_d"): "0.3.2: an unknown mode is taken for the out-degree",
    ("caller_data", "toy_d"): "0.3.2: the constructor sorts the edges in the Data object of the caller",
    ("unprefixed_values", "toy_d"): "0.3.2: edge values without the prefix edge_ end up on the wrong edges",
    ("temporal_time_length", "t_chain"): "0.3.2: any number of time stamps is accepted",
    # ---- wait for 0.3.3
    **{(measure, name): EMPTY for measure in EMPTY_MEASURES for name in ("empty_d", "empty_u")},
    ("from_edge_list", "empty_u"): f"{EMPTY}; it hides that is_undirected is lost (0.3.2)",
    ("merged_directedness", "empty_u"): f"{EMPTY}; it hides that is_undirected is lost (0.3.2)",
    **failing(
        "from_edge_index", ("empty_d", "empty_u"), f"{EMPTY}; it hides the RuntimeError for num_nodes=0 (block 1)"
    ),
    **failing(
        "from_edge_index_no_ids",
        ("empty_d", "empty_u"),
        "0.3.3 block 1: from_edge_index() with num_nodes=0 raises a RuntimeError",
    ),
    **failing(
        "to_undirected_values",
        ("parallel_d", "bidirectional_d"),
        "0.3.3 block 1: keeps the value of the first of several merged edges (the rule is not decided)",
    ),
    ("get_edge_value", "parallel_d"): "0.3.3 block 1: returns the last of several parallel edges",
    ("get_edge_value", "parallel_u"): "0.3.3 block 1: returns the last of several parallel edges",
    ("set_edge_value", "parallel_d"): "0.3.3 block 1: changes only the last of several parallel edges",
    ("set_edge_value", "parallel_u"): "0.3.3 block 1: changes only the last of several parallel edges",
    ("from_generator", "path3_d"): "0.3.3 block 1: from_edge_list() raises a TypeError for a generator",
    ("sum_one_sided", "path3_d"): "0.3.3 block 1: AttributeError if only one of the graphs has an attribute",
    ("missing_neighbour_index", "path3_d"): "0.3.3 block 1: an index out of range gives a tensor of floats",
    ("largest_temporal", "t_chain"): "0.3.3 block 1: a temporal graph becomes a static graph without time stamps",
    **failing(
        "sum_with_itself", EDGELESS, "0.3.3 block 2: IndexMap maps no edges to floats, so the sum raises a ValueError"
    ),
    **failing("sum", EDGELESS, "0.3.3 block 2: IndexMap maps no edges to floats, so the sum raises a ValueError"),
    **failing(
        "average_path_length",
        NOT_CONNECTED,
        "0.3.3 block 3: infinite if some pair of nodes has no path (the definition is not decided)",
    ),
    **failing(
        "average_path_length",
        ("one_node_d", "one_node_u"),
        "0.3.3 block 3: 0 / 0 gives nan, networkx gives 0 (the definition is not decided)",
    ),
}

#: Every (measure, zoo entry) that a test of this module runs, filled by `known_cases`.
USED: list[tuple[str, str]] = []

#: pathpyG computes some results in single precision.
SINGLE = 1e-6


def known_cases(measure, specs):
    specs = list(specs)
    USED.extend((measure, spec.name) for spec in specs)
    return cases(measure, specs, KNOWN_FAILURES)


def without(specs, *names):
    return [spec for spec in specs if spec.name not in names]


def partner(spec):
    """Return a second graph of the same kind that shares the node "b" or 20 with most zoo entries."""
    x, y, z = (5, 20, 50) if isinstance(next(iter(spec.nodes), "a"), int) else ("Z", "b", "m")
    return zoo.GraphSpec("partner", (x, y, z), ((z, y), (y, x)), spec.directed)


def is_same(value, expected, tol=1e-9):
    try:
        assert_same(value, expected, tol)
    except AssertionError:
        return False
    return True


def assert_same_as_one_of(value, accepted, tol=1e-9):
    """Compare with several accepted results, for a definition that is not decided."""
    if not any(is_same(value, expected, tol) for expected in accepted[1:]):
        assert_same(value, accepted[0], tol)


########################################################################################
# Structure
########################################################################################


@pytest.mark.parametrize("spec", known_cases("nodes", zoo.static()))
def test_nodes(spec):
    assert_same(adapter_graph.graph_nodes(spec), list(spec.nodes))


@pytest.mark.parametrize("spec", known_cases("edges", zoo.static()))
def test_edges(spec):
    assert_same(adapter_graph.graph_edges(spec), oracle_graph.entries(spec))


@pytest.mark.parametrize("spec", known_cases("counts", zoo.static()))
def test_counts(spec):
    assert_same(adapter_graph.graph_counts(spec), oracle_graph.counts(spec))


@pytest.mark.parametrize("spec", known_cases("is_edge", zoo.static()))
def test_is_edge(spec):
    assert_same(adapter_graph.graph_is_edge(spec), oracle_graph.is_edge(spec))


@pytest.mark.parametrize("spec", known_cases("successors", zoo.static()))
def test_successors(spec):
    assert_same(adapter_graph.graph_successors(spec), oracle_graph.successors(spec))


@pytest.mark.parametrize("spec", known_cases("predecessors", zoo.static()))
def test_predecessors(spec):
    assert_same(adapter_graph.graph_predecessors(spec), oracle_graph.predecessors(spec))


@pytest.mark.parametrize("spec", known_cases("neighbour_indices", zoo.static(min_nodes=1)))
def test_neighbours_by_index(spec):
    assert_same(adapter_graph.graph_neighbour_indices(spec), oracle_graph.neighbour_indices(spec))


@pytest.mark.parametrize("spec", known_cases("missing_neighbour_index", [zoo.by_name("path3_d")]))
def test_neighbours_of_an_index_out_of_range(spec):
    # not decided: an IndexError (None) and an empty result that can be used as indices are both right
    for result in adapter_graph.graph_neighbours_of_missing_index(spec):
        assert result in (None, (0, True))


########################################################################################
# Constructors
########################################################################################


def edge_list_result(spec):
    counts = oracle_graph.counts(spec)
    return {
        "nodes": list(spec.nodes),
        "edges": oracle_graph.entries(spec),
        "directed": counts["directed"],
        "m": counts["m"],
    }


@pytest.mark.parametrize("spec", known_cases("from_edge_list", zoo.static()))
def test_from_edge_list_with_ids(spec):
    assert_same(adapter_graph.edge_list_graph(spec, with_ids=True), edge_list_result(spec))


NUMERIC_TEXT = zoo.GraphSpec("numeric_text_d", ("2", "3", "10"), (("10", "2"), ("2", "3")), True)
WITHOUT_ISOLATED = [spec for spec in zoo.static() if {node for edge in spec.edges for node in edge} == set(spec.nodes)]


@pytest.mark.parametrize("spec", known_cases("from_edge_list_no_ids", [*WITHOUT_ISOLATED, NUMERIC_TEXT]))
def test_from_edge_list_without_ids(spec):
    # the IDs are then in alphabetical or numerical order, which is the order in all of these entries
    assert_same(adapter_graph.edge_list_graph(spec, with_ids=False), edge_list_result(spec))


@pytest.mark.parametrize("spec", known_cases("from_generator", [zoo.by_name("path3_d")]))
def test_from_edge_list_accepts_any_iterable(spec):
    expected = {"nodes": list(spec.nodes), "edges": oracle_graph.entries(spec)}
    assert_same(adapter_graph.edge_generator_graph(spec), expected)


@pytest.mark.parametrize("spec", known_cases("from_edge_index", zoo.static()))
def test_from_edge_index_with_ids(spec):
    expected = {"nodes": sorted(spec.nodes), "edges": oracle_graph.entries(spec)}
    assert_same(adapter_graph.edge_index_graph(spec, with_ids=True), expected)


@pytest.mark.parametrize("spec", known_cases("from_edge_index_no_ids", zoo.static()))
def test_from_edge_index_without_ids(spec):
    index = spec.nodes.index
    expected = {
        "nodes": list(range(len(spec.nodes))),
        "edges": sorted((index(u), index(v)) for u, v in oracle_graph.entries(spec)),
    }
    assert_same(adapter_graph.edge_index_graph(spec, with_ids=False), expected)


@pytest.mark.parametrize("spec", known_cases("caller_data", [zoo.by_name("path3_d"), zoo.by_name("toy_d")]))
def test_constructor_leaves_the_data_of_the_caller_unchanged(spec):
    values = edge_values(spec)
    expected = [(*edge, value) for edge, value in zip(spec.edges, values)]
    assert_same(adapter_graph.caller_edges_after_construction(spec, values), expected)


@pytest.mark.parametrize("spec", known_cases("unprefixed_values", [zoo.by_name("path3_d"), zoo.by_name("toy_d")]))
def test_edge_values_without_prefix_stay_on_their_edges(spec):
    # a ValueError that refuses the name is right as well
    value = adapter_graph.unprefixed_edge_values(spec, edge_values(spec))
    if value is not None:
        assert_same(value, oracle_graph.valued_entries(spec, edge_values(spec)))


########################################################################################
# Degrees and matrices
########################################################################################


@pytest.mark.parametrize("mode", ["in", "out"])
@pytest.mark.parametrize("spec", known_cases("weighted_degrees", zoo.static()))
def test_weighted_degrees(spec, mode):
    values = edge_values(spec)
    assert_same(adapter_graph.weighted_degrees(spec, values, mode), oracle_graph.weighted_degrees(spec, values, mode))


@pytest.mark.parametrize("mode", ["in", "out"])
@pytest.mark.parametrize("spec", known_cases("degree_tensor", zoo.static()))
def test_degree_tensor(spec, mode):
    ones = [1.0] * len(spec.edges)
    assert_same(adapter_graph.degree_tensor(spec, mode), oracle_graph.weighted_degrees(spec, ones, mode))


@pytest.mark.parametrize("spec", known_cases("degree_properties", zoo.static()))
def test_degree_properties(spec):
    ones = [1.0] * len(spec.edges)
    expected = {mode: oracle_graph.weighted_degrees(spec, ones, mode) for mode in ("in", "out")}
    assert_same(adapter_graph.degree_properties(spec), expected)


@pytest.mark.parametrize("spec", known_cases("invalid_mode", [zoo.by_name("path3_d")]))
def test_degrees_refuse_an_unknown_mode(spec):
    with pytest.raises(ValueError):
        adapter_graph.degree_tensor(spec, "bogus")


@pytest.mark.parametrize("spec", known_cases("adjacency", zoo.static()))
def test_adjacency(spec):
    assert_same(adapter_graph.adjacency_matrix(spec), oracle_graph.adjacency(spec))


@pytest.mark.parametrize("spec", known_cases("weighted_adjacency", zoo.static()))
def test_weighted_adjacency(spec):
    values = edge_values(spec)
    assert_same(adapter_graph.adjacency_matrix(spec, values), oracle_graph.adjacency(spec, values))


def accepted_laplacians(spec, normalization, values=None):
    # not decided: a node without outgoing edges has 1 (PyG) or 0 (networkx) on the diagonal of a normalised
    # Laplacian. Where pathpyG drops such nodes today, both are right; elsewhere its value of today is kept.
    diagonals = (1.0, 0.0) if spec.name in LAST_ISOLATED else (1.0,)
    return [oracle_graph.laplacian(spec, normalization, values, sink_diagonal=diagonal) for diagonal in diagonals]


@pytest.mark.parametrize("normalization", [None, "sym", "rw"])
@pytest.mark.parametrize("spec", known_cases("laplacian", zoo.static()))
def test_laplacian(spec, normalization):
    value = adapter_graph.laplacian_matrix(spec, normalization)
    assert_same_as_one_of(value, accepted_laplacians(spec, normalization), SINGLE)


@pytest.mark.parametrize("normalization", [None, "sym", "rw"])
@pytest.mark.parametrize("spec", known_cases("weighted_laplacian", zoo.static()))
def test_weighted_laplacian(spec, normalization):
    values = edge_values(spec)
    value = adapter_graph.laplacian_matrix(spec, normalization, values)
    assert_same_as_one_of(value, accepted_laplacians(spec, normalization, values), SINGLE)


def test_laplacian_refuses_an_unknown_normalization():
    with pytest.raises((AssertionError, ValueError)):
        adapter_graph.laplacian_matrix(zoo.by_name("path3_u"), "bogus")


@pytest.mark.parametrize("spec", known_cases("transition_probabilities", zoo.static()))
def test_transition_probabilities(spec):
    assert_same(adapter_graph.edge_transition_probabilities(spec), oracle_graph.transition_probabilities(spec), SINGLE)


@pytest.mark.parametrize("spec", known_cases("weighted_transition_probabilities", zoo.static()))
def test_weighted_transition_probabilities(spec):
    values = edge_values(spec)
    assert_same(
        adapter_graph.edge_transition_probabilities(spec, values),
        oracle_graph.transition_probabilities(spec, values),
        SINGLE,
    )


########################################################################################
# Sum of two graphs
########################################################################################


@pytest.mark.parametrize("spec", known_cases("sum_with_itself", zoo.static()))
def test_sum_with_itself(spec):
    assert_same(adapter_graph.sum_structure(spec, spec), oracle_graph.sum_structure(spec, spec))


@pytest.mark.parametrize("spec", known_cases("sum", zoo.static()))
def test_sum_with_overlapping_ids(spec):
    other = partner(spec)
    assert_same(adapter_graph.sum_structure(spec, other), oracle_graph.sum_structure(spec, other))
    assert_same(adapter_graph.sum_structure(other, spec), oracle_graph.sum_structure(other, spec))


@pytest.mark.parametrize("spec", known_cases("sum_kind", zoo.static(min_edges=1)))
def test_sum_keeps_directedness_and_adds_edge_counts(spec):
    assert_same(adapter_graph.sum_kind(spec, spec), oracle_graph.sum_kind(spec, spec))
    other = partner(spec)
    assert_same(adapter_graph.sum_kind(spec, other), oracle_graph.sum_kind(spec, other))


@pytest.mark.parametrize("spec", known_cases("sum_of_different_kinds", zoo.static(directed=True, min_edges=1)))
def test_sum_of_a_directed_and_an_undirected_graph(spec):
    # refusing the sum is right as well, but it must not lose edges or invent the opposite direction of one
    other = replace(partner(spec), directed=False)
    for first, second in ((spec, other), (other, spec)):
        value = adapter_graph.sum_of_different_kinds(first, second)
        if value is not None:
            assert_same(value, oracle_graph.sum_of_different_kinds(first, second))


@pytest.mark.parametrize("reduce", ["sum", "mean", "mul", "min", "max"])
@pytest.mark.parametrize("spec", known_cases("sum_values", zoo.static(min_edges=1)))
def test_sum_of_attributes(spec, reduce):
    other = partner(spec)
    first = (spec, edge_values(spec), node_values(spec))
    second = (other, [100.0, 200.0], [7.0, 11.0, 13.0])
    assert_same(adapter_graph.sum_values(first, second, reduce), oracle_graph.sum_values(first, second, reduce), SINGLE)


@pytest.mark.parametrize("spec", known_cases("sum_one_sided", [zoo.by_name("path3_d")]))
def test_sum_if_only_one_graph_has_attributes(spec):
    # what the other nodes and edges get is not documented, and a ValueError that explains it is right as well;
    # but the values that exist must not disappear
    other = partner(spec)
    for swap in (False, True):
        value = adapter_graph.sum_one_sided(spec, edge_values(spec), node_values(spec), other, swap)
        if value is None:
            continue
        assert_same(value["structure"], oracle_graph.sum_structure(spec, other))
        for node, expected in zip(spec.nodes, node_values(spec)):
            if node not in other.nodes:
                assert_same(value["values"]["nodes"][node], expected)
        # the two graphs have no edge in common
        found = [row for row in value["values"]["edges"] if tuple(row[:2]) in spec.edges]
        assert_same(found, oracle_graph.valued_entries(spec, edge_values(spec)))


def test_sum_without_ids():
    # by hand, the first example in the documentation of the operation
    value = adapter_graph.sum_without_ids([(0, 1), (1, 2), (1, 3)], [(0, 3), (2, 2), (3, 1)])
    assert_same(value, {"nodes": [0, 1, 2, 3], "edges": [(0, 1), (0, 3), (1, 2), (1, 3), (2, 2), (3, 1)]})


########################################################################################
# Undirected version, merged parallel edges
########################################################################################


@pytest.mark.parametrize("spec", known_cases("to_undirected", zoo.static()))
def test_to_undirected(spec):
    # not decided: parallel edges may be merged or kept
    assert_same_as_one_of(adapter_graph.undirected_graph_structure(spec), oracle_graph.undirected_structures(spec))


@pytest.mark.parametrize("spec", known_cases("to_undirected_values", zoo.static(directed=True, min_edges=1)))
def test_to_undirected_keeps_attributes(spec):
    # not decided: how the values of merged edges are combined. Any one rule is right if it holds for ascending and
    # for descending values; the first or last value is no such rule, it is the minimum once and the maximum once.
    # A graph in which edges have to be merged may be refused.
    rules = []
    for values in (edge_values(spec), edge_values(spec)[::-1]):
        value = adapter_graph.undirected_graph_values(spec, values, node_values(spec))
        accepted = oracle_graph.undirected_values(spec, values, node_values(spec))
        if value is None and oracle_graph.merges_when_undirected(spec):
            rules.append({"refused"})
            continue
        assert_same_as_one_of(value, list(accepted.values()))
        rules.append({rule for rule, expected in accepted.items() if is_same(value, expected)})
    assert rules[0] & rules[1], f"no rule holds for both orders of the values: {rules}"


@pytest.mark.parametrize("spec", known_cases("merged_edges", zoo.static()))
def test_to_weighted_graph_counts_parallel_edges(spec):
    assert_same(adapter_graph.merged_edges(spec), oracle_graph.merged_edges(spec))


@pytest.mark.parametrize("spec", known_cases("merged_directedness", zoo.static()))
def test_to_weighted_graph_keeps_directedness(spec):
    assert_same(adapter_graph.merged_directedness(spec), spec.directed)


########################################################################################
# Attributes
########################################################################################


@pytest.mark.parametrize("spec", known_cases("attributes", zoo.static(min_edges=1)))
def test_attributes_after_construction(spec):
    values = edge_values(spec), node_values(spec)
    assert_same(adapter_graph.attribute_names(spec, *values), {"nodes": ["node_x"], "edges": ["edge_weight"]})
    expected = {
        "nodes": dict(zip(spec.nodes, node_values(spec))),
        "edges": oracle_graph.valued_entries(spec, edge_values(spec)),
    }
    assert_same(adapter_graph.all_attribute_values(spec, *values), expected)


@pytest.mark.parametrize("spec", known_cases("get_node_value", zoo.static()))
def test_get_attribute_of_one_node(spec):
    expected = dict(zip(spec.nodes, node_values(spec)))
    assert_same(adapter_graph.node_attribute_lookup(spec, node_values(spec)), expected)


@pytest.mark.parametrize("spec", known_cases("set_node_value", zoo.static(min_nodes=1)))
def test_set_attribute_of_one_node(spec):
    for node in spec.nodes:
        expected = {**dict(zip(spec.nodes, node_values(spec))), node: 99.0}
        assert_same(adapter_graph.node_attribute_assignment(spec, node_values(spec), node, 99.0), expected)


@pytest.mark.parametrize("spec", known_cases("get_edge_value", zoo.static(min_edges=1)))
def test_get_attribute_of_one_edge(spec):
    for source, target in oracle_graph.entries(spec):
        value = adapter_graph.edge_attribute_lookup(spec, edge_values(spec), source, target)
        expected = oracle_graph.edge_attribute(spec, edge_values(spec), source, target)
        # with parallel edges the lookup may be refused, but it must not hide that there are several values
        if value is not None or len(expected) == 1:
            assert_same(value, expected)


@pytest.mark.parametrize("spec", known_cases("set_edge_value", zoo.static(min_edges=1)))
def test_set_attribute_of_one_edge(spec):
    for source, target in oracle_graph.entries(spec):
        value = adapter_graph.edge_attribute_assignment(spec, edge_values(spec), source, target, 99.0)
        expected = oracle_graph.edge_attribute_after_assignment(spec, edge_values(spec), source, target, 99.0)
        is_parallel = len(oracle_graph.edge_attribute(spec, edge_values(spec), source, target)) > 1
        # with parallel edges the assignment may be refused, but it must not change only one of them
        if value is not None or not is_parallel:
            assert_same(value, expected)


@pytest.mark.parametrize("spec", known_cases("new_node_attribute", zoo.static(min_nodes=1)))
def test_set_attribute_of_all_nodes(spec):
    values = node_values(spec)
    assert_same(adapter_graph.assign_new_node_attribute(spec, values), dict(zip(spec.nodes, values)))
    for wrong in (values[:-1], [*values, 0.0]):
        with pytest.raises(ValueError):
            adapter_graph.assign_new_node_attribute(spec, wrong)


@pytest.mark.parametrize("spec", known_cases("new_edge_attribute", zoo.static(min_edges=1)))
def test_set_attribute_of_all_edges(spec):
    values = [float(position) for position in range(len(oracle_graph.entries(spec)))]
    assert_same(adapter_graph.assign_new_edge_attribute(spec, values), values)


@pytest.mark.parametrize("spec", known_cases("wrong_edge_attribute", zoo.static(min_edges=1)))
def test_edge_attribute_of_wrong_length_is_refused(spec):
    size = len(oracle_graph.entries(spec))
    # for an undirected graph, m values are too few: the graph stores every edge in both directions
    for wrong in {size - 1, size + 1, 2 * size, len(spec.edges)} - {size}:
        with pytest.raises(ValueError):
            adapter_graph.assign_new_edge_attribute(spec, [1.0] * wrong)


@pytest.mark.parametrize("spec", known_cases("temporal_time_length", [zoo.by_name("t_chain")]))
def test_time_stamps_of_wrong_length_are_refused(spec):
    with pytest.raises(ValueError):
        adapter_graph.assign_times_of_wrong_length(spec)


def test_attribute_access_refuses_what_does_not_exist():
    spec = zoo.by_name("path3_d")
    for key in ("absent", ("node_absent", "a"), ("edge_absent", "a", "b")):
        with pytest.raises(KeyError):
            adapter_graph.read_graph_attribute(spec, *([key] if isinstance(key, str) else key))
    for key in (("node_absent", "a"), ("edge_absent", "a", "b"), ("absent", "a")):
        with pytest.raises(KeyError):
            adapter_graph.assign_to_missing_attribute(spec, *key)
    with pytest.raises(KeyError):  # the graph has the edge (a, b), but not (b, a)
        adapter_graph.edge_attribute_lookup(spec, edge_values(spec), "b", "a")
    with pytest.raises(KeyError):
        adapter_graph.edge_attribute_assignment(spec, edge_values(spec), "b", "a", 1.0)


########################################################################################
# Connected components
########################################################################################


@pytest.mark.parametrize("connection", ["weak", "strong"])
@pytest.mark.parametrize("spec", known_cases("components", zoo.static()))
def test_connected_components(spec, connection):
    expected = oracle_graph.components(spec, connection)
    assert_same(adapter_graph.component_partition(spec, connection), {"count": len(expected), "components": expected})


def check_largest_component(spec, connection):
    value = adapter_graph.largest_component_structure(spec, connection)
    candidates = oracle_graph.largest_components(spec, connection)
    assert value["nodes"] in candidates, f"{value['nodes']} is none of the largest components {candidates}"
    assert_same(value, oracle_graph.induced_subgraph(spec, value["nodes"]))


@pytest.mark.parametrize("spec", known_cases("largest_weak", zoo.static(min_nodes=1)))
def test_largest_weakly_connected_component(spec):
    check_largest_component(spec, "weak")


@pytest.mark.parametrize("spec", known_cases("largest_strong", zoo.static(min_nodes=1)))
def test_largest_strongly_connected_component(spec):
    check_largest_component(spec, "strong")


@pytest.mark.parametrize("spec", known_cases("largest_values", zoo.static(min_edges=1)))
def test_largest_component_keeps_attributes(spec):
    values = edge_values(spec), node_values(spec)
    # with edges, the largest weak component of every zoo entry is unique
    [nodes] = oracle_graph.largest_components(spec, "weak")
    assert_same(
        adapter_graph.largest_component_values(spec, *values), oracle_graph.induced_values(spec, nodes, *values)
    )


@pytest.mark.parametrize("spec", known_cases("largest_temporal", [zoo.by_name("t_chain")]))
def test_largest_component_of_a_temporal_graph_keeps_the_times_or_is_refused(spec):
    value = adapter_graph.largest_component_events(spec)
    if value is not None:
        assert_same(value, sorted(spec.events))


def test_components_refuse_an_unknown_connection():
    for function in (adapter_graph.component_partition, adapter_graph.largest_component_structure):
        with pytest.raises(ValueError):
            function(zoo.by_name("path3_d"), "bogus")


########################################################################################
# Shortest paths
########################################################################################


@pytest.mark.parametrize("spec", known_cases("distances", zoo.static()))
def test_distances(spec):
    assert_same(adapter_graph.distance_matrix(spec), oracle_graph.distances(spec))


@pytest.mark.parametrize("spec", known_cases("path_predecessors", zoo.static()))
def test_predecessors_on_shortest_paths(spec):
    value, allowed = adapter_graph.predecessor_matrix(spec), oracle_graph.last_steps(spec)
    for source in spec.nodes:
        for target in spec.nodes:
            assert value[source][target] in (allowed[source][target] or {None}), (source, target)


@pytest.mark.parametrize("spec", known_cases("diameter", zoo.static(min_nodes=1)))
def test_diameter(spec):
    assert_same(adapter_graph.graph_diameter(spec), oracle_graph.diameter(spec))


@pytest.mark.parametrize(
    "spec", known_cases("average_path_length", without(zoo.static(min_nodes=1), "two_isolated_d", "two_isolated_u"))
)
def test_average_path_length(spec):
    # not decided: the value if some pair of nodes has no path, or if there is only one node. A ValueError and the
    # means that the oracle lists are accepted. If the decision is to keep infinity, the oracle has to change.
    value = adapter_graph.average_path_length(spec)
    may_be_refused = len(spec.nodes) == 1 or not oracle_graph.is_connected(spec)
    if value is not None or not may_be_refused:
        assert_same_as_one_of(value, oracle_graph.average_path_lengths(spec))


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, USED)
