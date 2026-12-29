"""Degree statistics and clustering of static graphs against counts, formulas and networkx."""

from __future__ import annotations

import math
from itertools import product
from types import SimpleNamespace

import networkx as nx
import pytest

from . import adapter_statistics, oracle_statistics, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases
from .oracle_statistics import BACKLINK_READINGS, CLUSTERING_READINGS, COUNTING_READINGS


def known(reason: str, measures: str, names: str) -> dict[tuple[str, str], str]:
    """Return one entry per measure (separated by commas) and per name (separated by blanks)."""
    return {(measure.strip(), name): reason for measure in measures.split(",") for name in names.split()}


NO_GRAPH = "0.3.3 block 2: IndexMap([]) raises an IndexError, so a graph without nodes cannot be built from its IDs"
OUT_OF_RANGE = "0.3.2: the formula for undirected graphs is applied to a directed graph (results down to -9.5)"
TOTAL_DEFINITION = (
    "0.3.3 block 3: results down to -6.4 for the total degree of a directed graph (a definition is needed: "
    "along the edges, or every edge in both directions)"
)
NO_VARIANCE = (
    "0.3.3 block 3: ZeroDivisionError if all degrees are equal or there is no edge (the result is to be decided)"
)
SINGLE_PRECISION = "0.3.2: sums in single precision cancel, 0.0320 instead of 0.0129"
NO_EDGE = "0.3.3 block 3: ZeroDivisionError for a graph without edges (the result is to be decided)"
OVERFLOW = "0.3.2: the product of two degrees overflows 32 bits, -17949.2 instead of 25000.5"
NO_BACKLINK = "0.3.2: 1 is subtracted from the out-degree for every edge, also if no edge leads back (results below 0)"
BACKLINK_DEFINITION = (
    "0.3.3 block 3: the results fit no reading of 'exclude the backlink' (a definition is needed: "
    "the edge back, or the edge of arrival)"
)
SELF_LOOP = "0.3.2: a self-loop counts as a neighbour and closes triads (coefficients up to 1.5)"
PARALLEL = "0.3.2: parallel edges count in the degree but not in the triads, 1/3 instead of 1"
INTEGER = "0.3.3 block 3: TypeError for an integer x, although 1.0 is accepted"
INVALID_MODE = "0.3.2: an invalid mode silently becomes the out-degree, instead of a ValueError"

KNOWN_FAILURES: KnownFailures = {
    **known(NO_GRAPH, "sequence in, sequence out, sequence total", "empty_d empty_u"),
    # degree assortativity
    **known(OUT_OF_RANGE, "assortativity in", "diamond_d complete4_d parallel_d toy_d int_ids_d"),
    **known(
        OUT_OF_RANGE,
        "assortativity out",
        "diamond_d complete4_d self_loop_d parallel_d toy_d int_ids_d bidirectional_d cycle_tail_d",
    ),
    **known(
        OUT_OF_RANGE,
        "assortativity total",
        "path3_d isolated_last_d isolated_first_d two_components_d toy_d",
    ),
    # the two readings of the mode "total" differ here, and today's values fit neither
    **known(
        TOTAL_DEFINITION,
        "assortativity total",
        "star_d self_loop_d parallel_d int_ids_d bidirectional_d two_sources_d cycle_tail_d",
    ),
    **known(
        NO_VARIANCE,
        "assortativity in, assortativity out, assortativity total",
        "one_node_d one_node_u two_isolated_d two_isolated_u edge_d edge_u triangle_d triangle_u diamond_u complete4_u "
        "reciprocal_triangle_d",
    ),
    **known(
        NO_VARIANCE,
        "assortativity in, assortativity out",
        "path3_d star_d isolated_last_d isolated_first_d two_components_d two_sources_d",
    ),
    **known(NO_VARIANCE, "assortativity in", "self_loop_d bidirectional_d cycle_tail_d"),
    **known(NO_VARIANCE, "assortativity total", "diamond_d complete4_d"),
    **known(SINGLE_PRECISION, "assortativity in, assortativity out, assortativity total", "nearly_regular_u"),
    # mean neighbour degree
    **known(
        NO_EDGE,
        "neighbor degree in, neighbor degree out, neighbor degree total, neighbor degree without backlink in, "
        "neighbor degree without backlink out, neighbor degree without backlink total",
        "one_node_d one_node_u two_isolated_d two_isolated_u",
    ),
    **known(
        OVERFLOW,
        "neighbor degree in, neighbor degree out, neighbor degree total, neighbor degree without backlink in, "
        "neighbor degree without backlink out, neighbor degree without backlink total",
        "large_hub_u",
    ),
    # Both readings of the backlink agree on these graphs. A fix has to choose one, though, and then also removes
    # the entries of BACKLINK_DEFINITION; the same holds for the mode "total" of the assortativity above.
    **known(
        NO_BACKLINK,
        "neighbor degree without backlink out",
        "edge_d path3_d triangle_d star_d diamond_d complete4_d isolated_last_d isolated_first_d two_components_d "
        "parallel_d toy_d int_ids_d two_sources_d cycle_tail_d",
    ),
    # the readings differ here, and today's values fit none of them
    **known(BACKLINK_DEFINITION, "neighbor degree without backlink out", "self_loop_d bidirectional_d"),
    **known(BACKLINK_DEFINITION, "one reading", "backlink"),
    # generating function
    **known(INTEGER, "integer argument", "0 1 2"),
    # clustering
    **known(
        SELF_LOOP,
        "local clustering, average clustering, closed triads",
        "self_loop_d self_loop_u loop_triangle_u loop_triangle_d",
    ),
    **known(PARALLEL, "local clustering, average clustering", "parallel_triangle_u parallel_triangle_d"),
    # modes
    **known(
        INVALID_MODE,
        "invalid mode",
        "degree_sequence degree_distribution degree_raw_moment degree_central_moment mean_degree "
        "degree_generating_function degree_assortativity mean_neighbor_degree",
    ),
}

MODES = ("in", "out", "total")

#: pathpyG computes distributions, moments and averages in single precision.
SINGLE = 1e-6

#: Means over the nodes are not defined for the empty graph.
WITH_NODES = zoo.static(min_nodes=1)

#: The zoo has no triangle with a parallel edge or a self-loop.
PARALLEL_TRIANGLE = zoo.GraphSpec(
    "parallel_triangle_u", tuple("abc"), (("a", "b"), ("a", "b"), ("b", "c"), ("c", "a")), False
)
LOOP_TRIANGLE = zoo.GraphSpec(
    "loop_triangle_u", tuple("abcd"), (("a", "a"), ("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")), False
)
#: Directed triangles in which a has two successors that are linked, again with a parallel edge or a self-loop.
PARALLEL_TRIANGLE_D = zoo.GraphSpec(
    "parallel_triangle_d", tuple("abc"), (("a", "b"), ("a", "b"), ("b", "c"), ("a", "c")), True
)
LOOP_TRIANGLE_D = zoo.GraphSpec("loop_triangle_d", tuple("abc"), (("a", "a"), ("a", "b"), ("b", "c"), ("a", "c")), True)
#: Every edge has a reverse edge: the directed measures must agree with those of the undirected triangle.
RECIPROCAL_TRIANGLE = zoo.GraphSpec(
    "reciprocal_triangle_d",
    tuple("abc"),
    (("a", "b"), ("b", "a"), ("b", "c"), ("c", "b"), ("c", "a"), ("a", "c")),
    True,
)
#: The square of the largest degree does not fit into 32 bits.
LARGE_HUB = zoo.GraphSpec("large_hub_u", tuple(range(50_001)), tuple((0, leaf) for leaf in range(1, 50_001)), False)
#: Every node has degree 50, except two with degree 51: the variance is tiny compared with the mean.
NEARLY_REGULAR = zoo.GraphSpec(
    "nearly_regular_u",
    tuple(range(300)),
    (*((node, (node + step) % 300) for node in range(300) for step in range(1, 26)), (0, 150)),
    False,
)

DEGREE_GRAPHS = [*WITH_NODES, RECIPROCAL_TRIANGLE]
CLUSTERING_GRAPHS = [
    *WITH_NODES,
    PARALLEL_TRIANGLE,
    LOOP_TRIANGLE,
    PARALLEL_TRIANGLE_D,
    LOOP_TRIANGLE_D,
    RECIPROCAL_TRIANGLE,
]

USED: list[tuple[str, str]] = []


def used_cases(measure, specs):
    """Return the cases of a measure and note them for the check of the known failures."""
    USED.extend((measure, spec.name) for spec in specs)
    return cases(measure, specs, KNOWN_FAILURES)


def mode_cases(measure, specs):
    """Return the cases (mode, spec) of a measure; an entry of the known failures names "<measure> <mode>"."""
    return [
        pytest.param(mode, *case.values, id=f"{mode}-{case.id}", marks=case.marks)
        for mode in MODES
        for case in used_cases(f"{measure} {mode}", specs)
    ]


def fits(value, expected, tol):
    """Return whether a result agrees with one expected result."""
    try:
        assert_same(value, expected, tol)
    except AssertionError:
        return False
    return True


def assert_one_of(call, accepted, tol=1e-9):
    """Check that a call returns one of the accepted results, for a definition that is not decided yet.

    An expected NaN stands for "undefined" (0 / 0). It is not decided how pathpyG reports that, so
    NaN, 0 and a ValueError are accepted then. A ZeroDivisionError is not.
    """
    accepted = list(accepted)
    undefined = any(isinstance(expected, float) and math.isnan(expected) for expected in accepted)
    try:
        value = call()
    except ValueError:
        if undefined:
            return
        raise
    if undefined:
        accepted.append(0.0)
    assert any(fits(value, expected, tol) for expected in accepted), f"{value!r} is none of {accepted}"


########################################################################################
# Degree sequence, distribution and moments
########################################################################################


@pytest.mark.parametrize("mode, spec", mode_cases("sequence", zoo.static()))
def test_degree_sequence(mode, spec):
    assert_same(adapter_statistics.degree_sequence(spec, mode), oracle_statistics.degree_sequence(spec, mode))


@pytest.mark.parametrize("mode, spec", mode_cases("distribution", WITH_NODES))
def test_degree_distribution(mode, spec):
    value = adapter_statistics.degree_distribution(spec, mode)
    assert_same(value, oracle_statistics.degree_distribution(spec, mode), SINGLE)


@pytest.mark.parametrize("mode, spec", mode_cases("mean", WITH_NODES))
def test_mean_degree(mode, spec):
    assert_same(adapter_statistics.mean_degree(spec, mode), oracle_statistics.mean_degree(spec, mode), SINGLE)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("mode, spec", mode_cases("raw moment", WITH_NODES))
def test_degree_raw_moment(mode, spec, k):
    value = adapter_statistics.degree_raw_moment(spec, k, mode)
    assert_same(value, oracle_statistics.degree_raw_moment(spec, k, mode), SINGLE)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("mode, spec", mode_cases("central moment", WITH_NODES))
def test_degree_central_moment(mode, spec, k):
    value = adapter_statistics.degree_central_moment(spec, k, mode)
    assert_same(value, oracle_statistics.degree_central_moment(spec, k, mode), SINGLE)


########################################################################################
# Generating function
########################################################################################


@pytest.mark.parametrize("x", [0.0, 0.3, 1.0, 2.0])
@pytest.mark.parametrize("mode, spec", mode_cases("generating function", WITH_NODES))
def test_degree_generating_function(mode, spec, x):
    value = adapter_statistics.degree_generating_function(spec, x, mode)
    assert_same(value, oracle_statistics.degree_generating_function(spec, x, mode), SINGLE)


@pytest.mark.parametrize("container", ["list", "array", "tensor"])
def test_degree_generating_function_of_many_values(container):
    spec, points = zoo.by_name("toy_d"), [0.0, 0.3, 1.0]
    value = adapter_statistics.degree_generating_function(spec, points, "total", container)
    assert_same(value, [oracle_statistics.degree_generating_function(spec, x, "total") for x in points], SINGLE)


@pytest.mark.parametrize("container", ["list", "array", "tensor"])
def test_degree_generating_function_of_many_integers(container):
    spec, points = zoo.by_name("toy_d"), [0, 1, 2]
    value = adapter_statistics.degree_generating_function(spec, points, "total", container)
    assert_same(value, [oracle_statistics.degree_generating_function(spec, x, "total") for x in points], SINGLE)


@pytest.mark.parametrize("x", used_cases("integer argument", [SimpleNamespace(name=name) for name in "012"]))
def test_degree_generating_function_of_an_integer(x):
    spec, x = zoo.by_name("toy_d"), int(x.name)
    value = adapter_statistics.degree_generating_function(spec, x, "total")
    assert_same(value, oracle_statistics.degree_generating_function(spec, x, "total"), SINGLE)


def test_degree_generating_function_rejects_text():
    with pytest.raises(TypeError):
        adapter_statistics.degree_generating_function(zoo.by_name("toy_u"), "0.5", "total")


########################################################################################
# Degrees of neighbours
########################################################################################


@pytest.mark.parametrize("mode, spec", mode_cases("assortativity", [*DEGREE_GRAPHS, NEARLY_REGULAR]))
def test_degree_assortativity(mode, spec):
    # For the mode "total" of a directed graph it is not decided whether an edge counts in one or both directions.
    readings = (False, True) if mode == "total" else (False,)
    assert_one_of(
        lambda: adapter_statistics.degree_assortativity(spec, mode),
        [oracle_statistics.degree_assortativity(spec, mode, both_ways) for both_ways in readings],
        SINGLE,
    )


def neighbor_degrees(spec, mode, backlinks):
    """Return the mean neighbour degree in every reading that is not ruled out by a decision."""
    return [
        oracle_statistics.mean_neighbor_degree(spec, mode, backlink, counting)
        for backlink, counting in product(backlinks, COUNTING_READINGS)
    ]


# It is not decided whether the measure refers to every edge or to the simple graph, nor what an undirected
# self-loop adds to the denominator. All readings agree on the simple graphs.
@pytest.mark.parametrize("mode, spec", mode_cases("neighbor degree", [*DEGREE_GRAPHS, LARGE_HUB]))
def test_mean_neighbor_degree(mode, spec):
    assert_one_of(
        lambda: adapter_statistics.mean_neighbor_degree(spec, mode, exclude_backlink=False),
        neighbor_degrees(spec, mode, [None]),
    )


# It is not decided which edge is the backlink in a directed graph. In the modes "in" and "total" pathpyG
# returns today what the reading "end of arrival" gives, so only the mode "out" is certainly wrong.
@pytest.mark.parametrize("mode, spec", mode_cases("neighbor degree without backlink", [*DEGREE_GRAPHS, LARGE_HUB]))
def test_mean_neighbor_degree_without_backlink(mode, spec):
    assert_one_of(
        lambda: adapter_statistics.mean_neighbor_degree(spec, mode, exclude_backlink=True),
        neighbor_degrees(spec, mode, BACKLINK_READINGS),
    )


# The tests above accept every reading for each graph alone. Whatever is decided, one reading has to explain
# the results for all graphs and all modes.
@pytest.mark.parametrize(
    "option", used_cases("one reading", [SimpleNamespace(name="all"), SimpleNamespace(name="backlink")])
)
def test_mean_neighbor_degree_has_one_reading(option):
    exclude = option.name == "backlink"
    calls = [(spec, mode) for spec in DEGREE_GRAPHS if spec.edges for mode in MODES]
    values = [adapter_statistics.mean_neighbor_degree(spec, mode, exclude) for spec, mode in calls]
    readings = list(product(BACKLINK_READINGS if exclude else [None], COUNTING_READINGS))
    assert any(
        fits(values, [oracle_statistics.mean_neighbor_degree(spec, mode, *reading) for spec, mode in calls], 1e-9)
        for reading in readings
    ), f"no reading among {readings} explains all results"


########################################################################################
# Clustering
########################################################################################

# It is not decided whether the neighbours in a directed graph are the successors (pathpyG today) or the nodes
# linked in any orientation (Fagiolo, networkx). The readings agree on undirected graphs.


@pytest.mark.parametrize("spec", used_cases("local clustering", CLUSTERING_GRAPHS))
def test_local_clustering(spec):
    assert_one_of(
        lambda: adapter_statistics.local_clustering(spec),
        [oracle_statistics.local_clustering(spec, reading) for reading in CLUSTERING_READINGS],
    )


@pytest.mark.parametrize("spec", used_cases("average clustering", CLUSTERING_GRAPHS))
def test_average_clustering(spec):
    assert_one_of(
        lambda: adapter_statistics.average_clustering(spec),
        [oracle_statistics.average_clustering(spec, reading) for reading in CLUSTERING_READINGS],
        SINGLE,
    )


@pytest.mark.parametrize("spec", used_cases("closed triads", CLUSTERING_GRAPHS))
def test_closed_triads(spec):
    assert_one_of(
        lambda: adapter_statistics.closed_triads(spec),
        [oracle_statistics.closed_triads(spec, reading) for reading in CLUSTERING_READINGS],
    )


def test_directed_clustering_has_one_reading():
    """Whatever is decided, the three functions must follow the same reading on all graphs."""
    specs = [*zoo.static(directed=True, simple=True, min_nodes=1), RECIPROCAL_TRIANGLE]
    functions = ("local_clustering", "average_clustering", "closed_triads")
    values = [getattr(adapter_statistics, function)(spec) for function in functions for spec in specs]
    assert any(
        fits(
            values,
            [getattr(oracle_statistics, function)(spec, reading) for function in functions for spec in specs],
            SINGLE,
        )
        for reading in CLUSTERING_READINGS
    ), "the functions follow different readings"


@pytest.mark.parametrize("function", ["local_clustering_of_node", "closed_triads_of_node"])
def test_clustering_rejects_unknown_node(function):
    # no exception type is documented, so a clearer error than today's KeyError is accepted
    with pytest.raises((KeyError, ValueError)):
        getattr(adapter_statistics, function)(zoo.by_name("toy_u"), "unknown")


########################################################################################
# Invalid modes
########################################################################################

#: The mode is ignored for undirected graphs, so only a directed graph has to refuse an invalid one.
CALLS_WITH_MODE = {
    "degree_sequence": lambda spec, mode: adapter_statistics.degree_sequence(spec, mode),
    "degree_distribution": lambda spec, mode: adapter_statistics.degree_distribution(spec, mode),
    "degree_raw_moment": lambda spec, mode: adapter_statistics.degree_raw_moment(spec, 1, mode),
    "degree_central_moment": lambda spec, mode: adapter_statistics.degree_central_moment(spec, 1, mode),
    "mean_degree": lambda spec, mode: adapter_statistics.mean_degree(spec, mode),
    "degree_generating_function": lambda spec, mode: adapter_statistics.degree_generating_function(spec, 0.5, mode),
    "degree_assortativity": lambda spec, mode: adapter_statistics.degree_assortativity(spec, mode),
    "mean_neighbor_degree": lambda spec, mode: adapter_statistics.mean_neighbor_degree(spec, mode, False),
}


@pytest.mark.parametrize(
    "function", used_cases("invalid mode", [SimpleNamespace(name=name) for name in CALLS_WITH_MODE])
)
def test_invalid_mode_is_rejected(function):
    with pytest.raises(ValueError):
        CALLS_WITH_MODE[function.name](zoo.by_name("toy_d"), "bogus")


########################################################################################
# The oracles against networkx, and the list of known failures
########################################################################################


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("spec", [*zoo.static(min_edges=1), RECIPROCAL_TRIANGLE, NEARLY_REGULAR], ids=str)
def test_oracle_of_assortativity_matches_networkx(spec, mode):
    graph = nx.MultiDiGraph() if spec.directed else nx.MultiGraph()
    graph.add_edges_from(spec.edges)
    nx.set_node_attributes(graph, oracle_statistics.degree_sequence(spec, mode), "degree")
    expected = nx.numeric_assortativity_coefficient(graph, "degree")
    assert_same(oracle_statistics.degree_assortativity(spec, mode), expected)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("spec", zoo.static(simple=True, min_edges=1), ids=str)
def test_oracle_of_mean_neighbor_degree_matches_networkx(spec, mode):
    graph = nx.DiGraph() if spec.directed else nx.Graph()
    graph.add_edges_from(spec.edges)
    options = {"source": "out", "target": {"total": "in+out"}.get(mode, mode)} if spec.directed else {}
    per_node = nx.average_neighbor_degree(graph, **options)
    weights = dict(graph.out_degree() if spec.directed else graph.degree())
    expected = sum(per_node[node] * weights[node] for node in graph) / sum(weights.values())
    assert_same(oracle_statistics.mean_neighbor_degree(spec, mode), expected)


@pytest.mark.parametrize("spec", [*CLUSTERING_GRAPHS], ids=str)
def test_oracle_of_closed_triads_matches_networkx(spec):
    """Every edge between two neighbours belongs to the triads that networkx counts for the coefficient."""
    graph = nx.DiGraph() if spec.directed else nx.Graph()
    graph.add_nodes_from(spec.nodes)
    graph.add_edges_from((source, target) for source, target in spec.edges if source != target)
    triads = oracle_statistics.closed_triads(spec, "any orientation")
    for node in spec.nodes:
        neighbors = set(nx.all_neighbors(graph, node))
        links = graph.subgraph(neighbors).number_of_edges()
        assert len(triads[node]) == (links if spec.directed else 2 * links)


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, USED)
