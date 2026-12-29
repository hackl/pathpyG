"""Random graph models: properties of every draw, frequencies over many draws, and exact formulas.

The cases of each measure are listed in `CASES`. The random models run with the fixed seeds `SEEDS`, and
a case fails if any of the draws has a wrong property.
"""

from __future__ import annotations

import math
import signal
from collections import Counter
from contextlib import contextmanager
from itertools import combinations_with_replacement
from types import SimpleNamespace as Case

import networkx as nx
import pytest
import scipy.stats

from . import adapter_generative, oracle_degrees, oracle_generative, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases

# where each error is fixed and what is wrong
NO_NODES = "0.3.3 block 2: a graph without nodes cannot be constructed, IndexMap([]) raises IndexError"
NO_NODES_NO_EDGE = "0.3.3 block 3: division by zero possible edges, once IndexMap([]) no longer raises IndexError"
EDGELESS = "0.3.2: a graph without edges, or in Molloy-Reed a node without edges, loses its nodes"
MULTI_EDGES = "0.3.2: multi_edges=True collapses parallel edges, so that edges are missing"
P_TO_THE_N = "0.3.2: the likelihood uses p**n instead of p**m"
LOG10 = "0.3.2: the log-likelihood uses log10 instead of the natural logarithm"
GRAPHIC = "0.3.2: is_graphic_erdos_gallai accepts [2] and negative degrees; Molloy-Reed then never ends or ignores them"
NODE_ORDER = "0.3.2: Molloy-Reed sorts the nodes instead of keeping the given order"
NODE_IDS = "0.3.2: node_ids of the wrong length are discarded without an error"
WS_FLIPS = "0.3.2: the directed model flips replacement edges, so that out-degrees differ from s"
WS_FLIPS_ENDLESS = "0.3.2: the directed model flips replacement edges until a node has no free target, and never ends"
DEFAULT_IDS = "0.3.3 block 3: the default node IDs are the strings '0', '1', ... instead of integers"
ONE_NODE = "0.3.3 block 3: ZeroDivisionError for a graph with one node, which has no possible edge"
WS_NO_EDGES = "0.3.3 block 3: s = 0 crashes (RuntimeError) instead of returning a graph without edges"
WS_CAPACITY = "0.3.3 block 3: too many edges for an undirected graph are not refused, and the call never ends"
WS_DENSE = "0.3.3 block 3: the call never ends once the kept end of a replacement edge is linked to every node"
IMPOSSIBLE = "0.3.3 block 3: a distribution without any graphic sequence is not refused, and the call never ends"
MULTIEDGE = "0.3.2: multiedge=True of Molloy-Reed merges parallel edges, so that degrees are too small"
LOG_NAN = "0.3.2: the log-likelihood is nan instead of 0 where the likelihood is 1 (p = 0 or p = 1)"
WS_LOSES_EDGE = (
    "0.3.3 block 3: a replacement edge keeps its smaller end, not the node it belongs to, which can fall below s"
)
LARGE_N = "0.3.2: the number of undirected edges is rounded, because it is computed as a float"

#: One line per error and measure: the reason, the measure and the names of the cases.
KNOWN_FAILURES: KnownFailures = {
    (measure, name): reason
    for reason, measure, names in (
        (NO_NODES, "gnm", "no_nodes_d no_nodes_u"),
        (NO_NODES, "gnm_randomize", "empty_d empty_u"),
        (NO_NODES, "gnp", "no_nodes_d no_nodes_u"),
        (NO_NODES_NO_EDGE, "gnp_randomize", "empty_d empty_u"),
        (NO_NODES, "gnp_likelihood", "empty_u"),
        (NO_NODES, "gnp_log_likelihood", "empty_u"),
        (NO_NODES, "block_model", "no_nodes"),
        (NO_NODES, "molloy_reed_randomize", "empty_u"),
        (EDGELESS, "gnm", "one_node_d one_node_u no_edges_d no_edges_u"),
        (EDGELESS, "gnm_randomize", "one_node_d one_node_u two_isolated_d two_isolated_u"),
        (EDGELESS, "gnp", "one_node_d one_node_u sparse_d sparse_u"),
        (EDGELESS, "gnp_certain", "p_zero_d p_zero_u"),
        # with the entries below, at least one of the draws has no edge
        (EDGELESS, "gnp_randomize", "two_isolated_d two_isolated_u edge_d path3_d path3_u diamond_d int_ids_d"),
        (EDGELESS, "gnp_randomize", "isolated_last_d isolated_last_u isolated_first_d isolated_first_u"),
        (EDGELESS, "gnp_randomize", "two_components_d two_components_u two_sources_d cycle_tail_d"),
        (EDGELESS, "block_model", "no_edges one_node"),
        (EDGELESS, "molloy_reed", "degree_zero only_zeros"),
        (EDGELESS, "molloy_reed_relax", "degree_zero only_zeros"),
        (EDGELESS, "molloy_reed_randomize", "one_node_u two_isolated_u isolated_last_u isolated_first_u"),
        (EDGELESS, "k_regular", "k_0"),
        (MULTI_EDGES, "gnm", "multi_d multi_u multi_loops_d multi_loops_u"),
        (MULTI_EDGES, "gnm_randomize_multi", "toy_d toy_u"),
        # the entries of the zoo that are missing here have as many nodes as edges
        (P_TO_THE_N, "gnp_likelihood", "one_node_u two_isolated_u edge_u path3_u star_u complete4_u"),
        (P_TO_THE_N, "gnp_likelihood", "isolated_last_u isolated_first_u two_components_u toy_u"),
        (LOG10, "gnp_log_likelihood", "two_isolated_u edge_u path3_u triangle_u star_u diamond_u complete4_u"),
        (LOG10, "gnp_log_likelihood", "isolated_last_u isolated_first_u two_components_u toy_u int_ids_u"),
        (LOG_NAN, "gnp_log_likelihood_certain", "two_isolated_u edge_u"),
        (GRAPHIC, "is_graphic", "one_node negative"),
        (GRAPHIC, "is_graphic_exhaustive", "n_1"),
        (GRAPHIC, "degree_sequence", "one_node negative_draws"),
        (GRAPHIC, "refused", "molloy_reed_one_node molloy_reed_negative k_regular_one_node"),
        (NODE_ORDER, "molloy_reed", "unsorted_ids unsorted_int_ids"),
        (NODE_ORDER, "molloy_reed_relax", "unsorted_ids unsorted_int_ids"),
        (NODE_ORDER, "molloy_reed_randomize", "unsorted_star_u"),
        (NODE_ORDER, "k_regular", "unsorted_ids"),
        (NODE_IDS, "refused", "molloy_reed_ids_length k_regular_ids_length"),
        (MULTIEDGE, "molloy_reed_multi", "four_of_degree_2 six_of_degree_4"),
        (WS_FLIPS, "ws_own_edges", "no_parallel no_loops simple"),
        (WS_FLIPS_ENDLESS, "ws_dense", "n_5_s_4_d"),
        (WS_LOSES_EDGE, "ws_own_edges_undirected", "simple"),
        (WS_DENSE, "ws_dense", "n_5_s_2_u n_6_s_2_u n_8_s_3_u"),
        (WS_NO_EDGES, "ws_ring", "s_0_d s_0_u"),
        (WS_CAPACITY, "refused", "ws_too_many_u"),
        (ONE_NODE, "gnp_randomize", "one_node_d one_node_u"),
        (IMPOSSIBLE, "refused", "degree_sequence_impossible"),
        (DEFAULT_IDS, "default_ids", "gnm gnp block_model"),
        (LARGE_N, "max_edges", "n_200000003"),
    )
    for name in names.split()
}

SEEDS = range(50)
IDS = "zabcdefghijklmnopqrst"  # not in alphabetical order, so that sorted nodes are noticed

#: A graph the zoo lacks: the node IDs are not in alphabetical order.
UNSORTED_STAR = zoo.GraphSpec("unsorted_star_u", tuple("zabc"), (("z", "a"), ("z", "b"), ("z", "c")), False)

UNDIRECTED_SIMPLE = zoo.static(directed=False, simple=True)


def _gnm(name: str, n: int, m: int, **options) -> list[Case]:
    """Return a case of G(n,m) for directed and for undirected graphs."""
    return [
        Case(name=f"{name}_{suffix}", ids=IDS[:n], m=m, options={"directed": directed, **options})
        for suffix, directed in (("d", True), ("u", False))
    ]


def _gnp(name: str, n: int, p: float, **options) -> list[Case]:
    """Return a case of G(n,p) for directed and for undirected graphs."""
    return [
        Case(name=f"{name}_{suffix}", ids=IDS[:n], p=p, options={"directed": directed, **options})
        for suffix, directed in (("d", True), ("u", False))
    ]


def _ws(name: str, n: int, s: int, p: float = 0.5, **options) -> list[Case]:
    """Return a case of the Watts-Strogatz model for directed and for undirected graphs."""
    return [
        Case(name=f"{name}_{suffix}", ids=IDS[:n], s=s, p=p, options={"directed": directed, **options})
        for suffix, directed in (("d", True), ("u", False))
    ]


SIMPLE = {"parallel_edges": False, "self_loops": False}

SEQUENCES = [
    Case(name="edge", degrees=[1, 1], ids="ab"),
    Case(name="triangle", degrees=[2, 2, 2], ids="abc"),
    Case(name="mixed", degrees=[4, 3, 3, 2, 2, 2], ids="abcdef"),
    Case(name="complete5", degrees=[4, 4, 4, 4, 4], ids="abcde"),
    Case(name="int_ids", degrees=[1, 2, 2, 1], ids=(10, 20, 30, 40)),
    Case(name="unsorted_ids", degrees=[3, 1, 1, 1], ids="zabc"),
    Case(name="unsorted_int_ids", degrees=[3, 1, 1, 1], ids=(40, 10, 30, 20)),
    Case(name="degree_zero", degrees=[0, 2, 2, 2, 0], ids="abcde"),
    Case(name="only_zeros", degrees=[0, 0, 0], ids="abc"),
    Case(name="no_nodes", degrees=[], ids=""),
]

#: Calls that must raise: the exception and the call.
REFUSED = [
    Case(name="gnm_too_many_u", error=ValueError, call=lambda: adapter_generative.gnm_graph(0, 4, 7)),
    Case(name="gnm_too_many_d", error=ValueError, call=lambda: adapter_generative.gnm_graph(0, 4, 13, directed=True)),
    Case(
        name="gnm_too_many_loops_u",
        error=ValueError,
        call=lambda: adapter_generative.gnm_graph(0, 4, 11, self_loops=True),
    ),
    Case(
        name="ws_too_many_d",
        error=ValueError,
        call=lambda: adapter_generative.watts_strogatz_graph(0, 5, 5, 0.0, directed=True, **SIMPLE),
    ),
    # 15 edges, but only 10 pairs of nodes
    Case(
        name="ws_too_many_u",
        error=ValueError,
        call=lambda: adapter_generative.watts_strogatz_graph(0, 5, 3, 0.0, **SIMPLE),
    ),
    Case(name="molloy_reed_odd", error=ValueError, call=lambda: adapter_generative.molloy_reed_graph(0, [1, 0])),
    Case(name="molloy_reed_too_large", error=ValueError, call=lambda: adapter_generative.molloy_reed_graph(0, [3, 1])),
    Case(name="molloy_reed_one_node", error=ValueError, call=lambda: adapter_generative.molloy_reed_graph(0, [2])),
    Case(
        name="molloy_reed_negative",
        error=ValueError,
        call=lambda: adapter_generative.molloy_reed_graph(0, [2, 2, 2, 2, 2, -2]),
    ),
    Case(
        name="molloy_reed_ids_length",
        error=ValueError,
        call=lambda: adapter_generative.molloy_reed_graph(0, [2, 2, 2, 2], ids="abc"),
    ),
    # neither graph has a simple counterpart with the same degrees, whether a loop counts once or twice
    Case(
        name="molloy_reed_randomize_loop",
        error=ValueError,
        call=lambda: adapter_generative.molloy_reed_randomized_graph(0, zoo.by_name("self_loop_u")),
    ),
    Case(
        name="molloy_reed_randomize_parallel",
        error=ValueError,
        call=lambda: adapter_generative.molloy_reed_randomized_graph(0, zoo.by_name("parallel_u")),
    ),
    Case(name="k_regular_negative", error=ValueError, call=lambda: adapter_generative.k_regular_graph(0, -1, 4)),
    Case(name="k_regular_odd", error=ValueError, call=lambda: adapter_generative.k_regular_graph(0, 3, 5)),
    Case(name="k_regular_too_large", error=ValueError, call=lambda: adapter_generative.k_regular_graph(0, 4, 4)),
    Case(name="k_regular_one_node", error=ValueError, call=lambda: adapter_generative.k_regular_graph(0, 2, 1)),
    Case(name="k_regular_no_size", error=ValueError, call=lambda: adapter_generative.k_regular_graph(0, 2)),
    Case(
        name="k_regular_ids_length",
        error=ValueError,
        call=lambda: adapter_generative.k_regular_graph(0, 2, 5, ids="abcd"),
    ),
    Case(
        name="degree_sequence_no_distribution",
        error=NotImplementedError,
        call=lambda: adapter_generative.drawn_degree_sequence(0, 3, [1, 2]),
    ),
    # three nodes of degree 1 have an odd sum in every draw
    Case(
        name="degree_sequence_impossible",
        error=(ValueError, RuntimeError),
        call=lambda: adapter_generative.drawn_degree_sequence(0, 3, {1: 1.0}),
    ),
]

CASES = {
    "max_edges": [Case(name=f"n_{n}", n=n) for n in (0, 1, 2, 3, 6, 100, 200_000_003)],
    "gnm": [
        *_gnm("no_nodes", 0, 0),
        *_gnm("one_node", 1, 0),
        *_gnm("no_edges", 5, 0),
        *_gnm("one_edge", 5, 1),
        *_gnm("some", 6, 7),
        *_gnm("loops", 4, 7, self_loops=True),
        *_gnm("one_node_loop", 1, 1, self_loops=True),
        # more edges than pairs of nodes, so that parallel edges must occur
        *_gnm("multi", 3, 20, multi_edges=True),
        *_gnm("multi_loops", 3, 20, multi_edges=True, self_loops=True),
        Case(name="complete_d", ids=IDS[:4], m=12, options={"directed": True}),
        Case(name="complete_u", ids=IDS[:4], m=6, options={"directed": False}),
        Case(name="complete_loops_d", ids=IDS[:4], m=16, options={"directed": True, "self_loops": True}),
        Case(name="complete_loops_u", ids=IDS[:4], m=10, options={"directed": False, "self_loops": True}),
        Case(name="int_ids_u", ids=(40, 10, 30, 20), m=4, options={"directed": False}),
    ],
    "gnm_randomize": [*zoo.static(), UNSORTED_STAR],
    "gnm_randomize_multi": [zoo.by_name("toy_d"), zoo.by_name("toy_u")],
    "gnp": [
        *_gnp("no_nodes", 0, 0.5),
        *_gnp("one_node", 1, 0.5),
        *_gnp("sparse", 5, 0.05),
        *_gnp("half", 6, 0.5),
        *_gnp("half_loops", 6, 0.5, self_loops=True),
        Case(name="int_ids_u", ids=(40, 10, 30, 20, 50, 60), p=0.5, options={"directed": False}),
    ],
    "gnp_certain": [
        *_gnp("p_zero", 4, 0.0),
        *_gnp("p_one", 4, 1.0),
        *_gnp("p_one_loops", 4, 1.0, self_loops=True),
    ],
    "gnp_randomize": [*zoo.static(), UNSORTED_STAR],
    "gnp_likelihood": UNDIRECTED_SIMPLE,
    "gnp_log_likelihood": UNDIRECTED_SIMPLE,
    "gnp_log_likelihood_certain": [zoo.by_name("two_isolated_u"), zoo.by_name("edge_u"), zoo.by_name("path3_u")],
    "gnp_mle": [spec for spec in UNDIRECTED_SIMPLE if len(spec.nodes) >= 2],
    "gnp_directed_refused": zoo.static(directed=True, min_nodes=1),
    "ws_ring": [
        *_ws("s_0", 5, 0),
        *_ws("s_1", 5, 1),
        *_ws("s_2", 6, 2),
        *_ws("s_2_simple", 6, 2, **SIMPLE),
        # s = n - 1 connects every ordered pair of nodes; the undirected ring then merges parallel edges
        *_ws("complete", 5, 4),
    ],
    "ws_simple": [*_ws("n_12", 12, 2, **SIMPLE), *_ws("rewire_all", 12, 2, 1.0, **SIMPLE)],
    "ws_no_parallel": _ws("n_12", 12, 2, parallel_edges=False),
    "ws_no_loops": _ws("n_12", 12, 2, self_loops=False),
    "ws_defaults": _ws("n_12", 12, 2),
    "ws_own_edges": [
        Case(name=name, ids=IDS[:12], s=2, p=0.5, options={"directed": True, **options})
        for name, options in (
            ("defaults", {}),
            ("no_parallel", {"parallel_edges": False}),
            ("no_loops", {"self_loops": False}),
            ("simple", SIMPLE),
        )
    ],
    "ws_own_edges_undirected": [Case(name="simple", ids=IDS[:12], s=2, p=1.0, options={"directed": False, **SIMPLE})],
    "ws_dense": [
        Case(name=name, ids=IDS[:n], s=s, p=0.5, options={"directed": directed, **SIMPLE})
        for name, n, s, directed in (
            ("n_5_s_4_d", 5, 4, True),
            # passes although the error WS_FLIPS_ENDLESS can occur here too (1 of 400 seeds, none of those
            # used): a timeout of this case before that error is repaired has the same cause
            ("n_8_s_3_d", 8, 3, True),
            ("n_5_s_2_u", 5, 2, False),
            ("n_6_s_2_u", 6, 2, False),
            ("n_8_s_3_u", 8, 3, False),
        )
    ],
    "block_model": [
        Case(name="two_blocks", ids="zabcd", blocks=[0, 0, 1, 1, 1], matrix=[[1, 0], [0, 1]]),
        Case(name="bipartite", ids="zabcd", blocks=[0, 1, 0, 1, 1], matrix=[[0, 1], [1, 0]]),
        Case(name="int_ids", ids=(40, 10, 30, 20), blocks=[1, 0, 1, 0], matrix=[[1, 0], [0, 1]]),
        Case(name="isolated_block", ids="zabcd", blocks=[0, 0, 0, 1, 1], matrix=[[1, 0], [0, 0]]),
        Case(name="no_edges", ids="zabc", blocks=[0, 0, 1, 1], matrix=[[0, 0], [0, 0]]),
        Case(name="one_node", ids="a", blocks=[0], matrix=[[1]]),
        Case(name="no_nodes", ids="", blocks=[], matrix=[[1]]),
    ],
    "is_graphic": [
        Case(name="empty", degrees=[]),
        Case(name="zero", degrees=[0]),
        Case(name="odd_sum", degrees=[1, 0]),
        Case(name="unsorted", degrees=[1, 3, 1, 1]),
        Case(name="even_sum_not_graphic", degrees=[3, 3, 1, 1]),
        Case(name="petersen", degrees=[3] * 10),
        Case(name="long_not_graphic", degrees=[7, 7, 7, 1, 1, 1, 1, 1]),
        Case(name="one_node", degrees=[2]),
        Case(name="negative", degrees=[2, 2, 2, 2, 2, -2]),
        Case(name="negative_pair", degrees=[1, -1]),
    ],
    "is_graphic_exhaustive": [Case(name=f"n_{n}", n=n) for n in range(1, 6)],
    "degree_sequence": [
        Case(name="dictionary", n=6, distribution={1: 0.25, 2: 0.25, 5: 0.5}, arguments={}, support={1, 2, 5}),
        Case(name="constant", n=5, distribution={2: 1.0}, arguments={}, support={2}),
        Case(name="discrete", n=8, distribution=scipy.stats.binom(n=5, p=0.5), arguments={}, support=set(range(6))),
        Case(
            name="arguments", n=8, distribution=scipy.stats.randint, arguments={"low": 1, "high": 4}, support={1, 2, 3}
        ),
        Case(
            name="continuous",
            n=8,
            distribution=scipy.stats.uniform(loc=0.6, scale=2.8),
            arguments={},
            support={1, 2, 3},
        ),
        # one node can only have degree 0
        Case(name="one_node", n=1, distribution={0: 0.5, 2: 0.5}, arguments={}, support={0}),
        # about one sequence in 20 has a negative degree and is not graphic
        Case(name="negative_draws", n=8, distribution=scipy.stats.norm(2, 1), arguments={}, support=set(range(8))),
    ],
    "molloy_reed": SEQUENCES,
    "molloy_reed_relax": SEQUENCES,
    "molloy_reed_multi": [
        Case(name="four_of_degree_2", degrees=[2, 2, 2, 2], ids="abcd"),
        Case(name="six_of_degree_4", degrees=[4] * 6, ids="abcdef"),
    ],
    "molloy_reed_randomize": [*UNDIRECTED_SIMPLE, UNSORTED_STAR],
    "molloy_reed_directed_refused": zoo.static(directed=True, min_nodes=1),
    "k_regular": [
        Case(name="k_0", k=0, n=3, ids="abc"),
        Case(name="k_1", k=1, n=6, ids="abcdef"),
        Case(name="k_2", k=2, n=6, ids="abcdef"),
        Case(name="complete4", k=3, n=4, ids="abcd"),
        Case(name="n_from_ids", k=2, n=None, ids="abcde"),
        Case(name="unsorted_ids", k=2, n=None, ids="dcba"),
    ],
    "default_ids": [
        Case(name="gnm", call=lambda: adapter_generative.gnm_graph(0, 12, 20)),
        Case(name="gnp", call=lambda: adapter_generative.gnp_graph(0, 12, 0.5)),
        Case(name="watts_strogatz", call=lambda: adapter_generative.watts_strogatz_graph(0, 12, 2, 0.5)),
        Case(name="block_model", call=lambda: adapter_generative.block_model_graph(0, [[1]], [0] * 12)),
        Case(name="molloy_reed", call=lambda: adapter_generative.molloy_reed_graph(0, [2] * 12)),
        Case(name="k_regular", call=lambda: adapter_generative.k_regular_graph(0, 2, 12)),
    ],
    "refused": REFUSED,
}


def over(measure: str) -> pytest.MarkDecorator:
    """Run a test over the cases of a measure."""
    return pytest.mark.parametrize("spec", cases(measure, CASES[measure], KNOWN_FAILURES))


@contextmanager
def time_limit(seconds: float):
    """Raise a TimeoutError in the block after some seconds, because some calls of pathpyG never end.

    Also used as a decorator of a test. Blocks must not be nested, because there is only one timer. The
    test is skipped on a platform without this timer (Windows), where an endless call would block the run.
    """
    if not hasattr(signal, "SIGALRM"):
        pytest.skip("needs signal.SIGALRM to stop a call that never ends")

    def stop(*_):
        raise TimeoutError(f"no result after {seconds} seconds")

    previous = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def assert_structure(graph, nodes, directed, **allowed):
    """Assert the properties that every draw of a model has, see `oracle_generative.structure_errors`."""
    errors = oracle_generative.structure_errors(graph, nodes, directed, **allowed)
    assert not errors, errors


def assert_frequency(count: int, trials: int, probability: float):
    """Assert that a binomial count lies within six standard deviations of its mean (error rate 2e-9)."""
    deviation = 6 * math.sqrt(trials * probability * (1 - probability))
    assert abs(count - trials * probability) <= deviation, f"{count} of {trials}, expected {trials * probability}"


########################################################################################
# The oracles agree with a second, independent calculation
########################################################################################


def test_oracle_max_edges():
    for n in range(7):
        for directed in (True, False):
            for self_loops in (True, False):
                edges = oracle_generative.possible_edges(range(n), directed, self_loops)
                assert oracle_generative.max_edges(n, directed, self_loops) == len(edges)


@pytest.mark.parametrize("spec", UNDIRECTED_SIMPLE, ids=str)
def test_oracle_likelihood(spec):
    grid = [step / 20 for step in range(21)]
    for p in grid:
        likelihood = oracle_generative.gnp_likelihood(spec, p)
        assert_same(likelihood, oracle_generative.gnp_likelihood_by_pairs(spec, p))
        assert_same(math.exp(oracle_generative.gnp_log_likelihood(spec, p)), likelihood)
        if len(spec.nodes) >= 2:
            best = oracle_generative.gnp_estimated_probability(spec)
            assert oracle_generative.gnp_likelihood(spec, best) >= likelihood


def test_oracle_ring_lattice():
    for n, s in ((5, 1), (6, 2), (9, 3)):
        ring = nx.watts_strogatz_graph(n, 2 * s, 0)
        assert oracle_generative.ring_lattice(range(n), s, directed=False) == {frozenset(edge) for edge in ring.edges}


########################################################################################
# G(n,m)
########################################################################################


@over("max_edges")
def test_max_edges(spec):
    for directed in (True, False):
        for self_loops in (True, False):
            expected = oracle_generative.max_edges(spec.n, directed, self_loops)
            # exact comparison: the number of edges is an integer
            assert adapter_generative.max_edges(spec.n, directed, self_loops, multi_edges=False) == expected
            assert adapter_generative.max_edges(spec.n, directed, self_loops, multi_edges=True) == math.inf


@over("gnm")
def test_gnm(spec):
    self_loops, parallel_edges = spec.options.get("self_loops", False), spec.options.get("multi_edges", False)
    for seed in SEEDS:
        graph = adapter_generative.gnm_graph(seed, len(spec.ids), spec.m, ids=spec.ids, **spec.options)
        assert_structure(
            graph, spec.ids, spec.options["directed"], self_loops=self_loops, parallel_edges=parallel_edges
        )
        assert_same(graph["m"], spec.m)


@pytest.mark.parametrize("directed", [True, False], ids=["d", "u"])
def test_gnm_self_loops_occur(directed):
    graphs = [adapter_generative.gnm_graph(seed, 4, 5, directed=directed, self_loops=True) for seed in SEEDS]
    assert any(source == target for graph in graphs for source, target in graph["edges"])


@pytest.mark.parametrize("directed, m", [(True, 2), (False, 2), (False, 3)], ids=["d_2", "u_2", "u_3"])
def test_gnm_is_uniform(directed, m):
    """Every graph with n nodes and m edges is equally likely: a chi-squared test over all of them."""
    possible = oracle_generative.possible_edges("abcd", directed, self_loops=False)
    number_of_graphs = math.comb(len(possible), m)
    draws = 40 * number_of_graphs
    count = Counter(
        frozenset(oracle_generative.distinct_edges(adapter_generative.gnm_graph(seed, 4, m, "abcd", directed)))
        for seed in range(draws)
    )
    assert len(count) == number_of_graphs
    assert scipy.stats.chisquare(list(count.values())).pvalue > 1e-9


@over("gnm_randomize")
def test_gnm_randomize(spec):
    for seed in SEEDS:
        graph = adapter_generative.gnm_randomized_graph(seed, spec)
        assert_structure(graph, spec.nodes, spec.directed)
        assert_same(graph["m"], len(spec.edges))


@over("gnm_randomize_multi")
def test_gnm_randomize_multi(spec):
    for seed in SEEDS:
        graph = adapter_generative.gnm_randomized_graph(seed, spec, self_loops=True, multi_edges=True)
        assert_structure(graph, spec.nodes, spec.directed, self_loops=True, parallel_edges=True)
        assert_same(graph["m"], len(spec.edges))


########################################################################################
# G(n,p)
########################################################################################


@over("gnp")
def test_gnp(spec):
    for seed in SEEDS:
        graph = adapter_generative.gnp_graph(seed, len(spec.ids), spec.p, ids=spec.ids, **spec.options)
        assert_structure(graph, spec.ids, spec.options["directed"], self_loops=spec.options.get("self_loops", False))


@over("gnp_certain")
def test_gnp_with_certain_result(spec):
    """No edge with p = 0, every possible edge with p = 1."""
    directed, self_loops = spec.options["directed"], spec.options.get("self_loops", False)
    graph = adapter_generative.gnp_graph(0, len(spec.ids), spec.p, ids=spec.ids, **spec.options)
    assert_structure(graph, spec.ids, directed, self_loops=self_loops)
    expected = oracle_generative.possible_edges(spec.ids, directed, self_loops) if spec.p == 1 else []
    assert set(oracle_generative.distinct_edges(graph)) == set(expected)


@pytest.mark.parametrize("self_loops", [True, False], ids=["loops", "no_loops"])
@pytest.mark.parametrize("directed", [True, False], ids=["d", "u"])
def test_gnp_frequency_of_every_edge(directed, self_loops):
    draws, p = 1000, 0.3
    count = Counter()
    for seed in range(draws):
        graph = adapter_generative.gnp_graph(seed, 4, p, "abcd", directed, self_loops)
        count.update(set(oracle_generative.distinct_edges(graph)))
    for edge in oracle_generative.possible_edges("abcd", directed, self_loops):
        assert_frequency(count[edge], draws, p)


@over("gnp_randomize")
def test_gnp_randomize(spec):
    for seed in SEEDS:
        assert_structure(adapter_generative.gnp_randomized_graph(seed, spec), spec.nodes, spec.directed)


@pytest.mark.parametrize("self_loops", [True, False], ids=["loops", "no_loops"])
@pytest.mark.parametrize("name", ["toy_d", "toy_u"])
def test_gnp_randomize_expected_number_of_edges(name, self_loops):
    """The number of edges is that of the given graph on average."""
    spec, draws = zoo.by_name(name), 400
    total = sum(adapter_generative.gnp_randomized_graph(seed, spec, self_loops)["m"] for seed in range(draws))
    possible = oracle_generative.max_edges(len(spec.nodes), spec.directed, self_loops)
    assert_frequency(total, draws * possible, len(spec.edges) / possible)


@over("gnp_likelihood")
def test_gnp_likelihood(spec):
    for p in (0.0, 0.1, 0.3, 0.5, 1.0):
        assert_same(adapter_generative.gnp_likelihood(spec, p), oracle_generative.gnp_likelihood(spec, p))


@over("gnp_log_likelihood")
def test_gnp_log_likelihood(spec):
    for p in (0.1, 0.3, 0.5):
        assert_same(adapter_generative.gnp_log_likelihood(spec, p), oracle_generative.gnp_log_likelihood(spec, p))


@over("gnp_log_likelihood_certain")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_gnp_log_likelihood_at_zero_and_one(spec):
    for p in (0.0, 1.0):
        assert_same(adapter_generative.gnp_log_likelihood(spec, p), oracle_generative.gnp_log_likelihood(spec, p))


@over("gnp_mle")
def test_gnp_mle(spec):
    assert_same(adapter_generative.gnp_estimated_probability(spec), oracle_generative.gnp_estimated_probability(spec))


@over("gnp_directed_refused")
def test_gnp_likelihood_refuses_directed_graphs(spec):
    with pytest.raises(NotImplementedError):
        adapter_generative.gnp_likelihood(spec, 0.3)
    with pytest.raises(NotImplementedError):
        adapter_generative.gnp_log_likelihood(spec, 0.3)
    with pytest.raises(NotImplementedError):
        adapter_generative.gnp_estimated_probability(spec)


########################################################################################
# Watts-Strogatz
########################################################################################


def draw_watts_strogatz(spec: Case, seed: int):
    """Return one draw for a case of the Watts-Strogatz model."""
    return adapter_generative.watts_strogatz_graph(seed, len(spec.ids), spec.s, spec.p, ids=spec.ids, **spec.options)


@over("ws_ring")
@time_limit(30)
def test_watts_strogatz_without_rewiring(spec):
    directed = spec.options["directed"]
    graph = adapter_generative.watts_strogatz_graph(0, len(spec.ids), spec.s, 0.0, ids=spec.ids, **spec.options)
    assert_structure(graph, spec.ids, directed)
    assert set(oracle_generative.distinct_edges(graph)) == oracle_generative.ring_lattice(spec.ids, spec.s, directed)


@over("ws_simple")
@time_limit(30)
def test_watts_strogatz_simple(spec):
    for seed in SEEDS:
        graph = draw_watts_strogatz(spec, seed)
        assert_structure(graph, spec.ids, spec.options["directed"])
        assert_same(graph["m"], len(spec.ids) * spec.s)


@over("ws_no_parallel")
@time_limit(30)
def test_watts_strogatz_without_parallel_edges(spec):
    graphs = [draw_watts_strogatz(spec, seed) for seed in SEEDS]
    for graph in graphs:
        assert_structure(graph, spec.ids, spec.options["directed"], self_loops=True)
        assert_same(graph["m"], len(spec.ids) * spec.s)
    assert any(source == target for graph in graphs for source, target in graph["edges"])


def assert_number_of_edges_with_duplicates(graph, spec):
    """Assert n*s edges, or at most that many if undirected, where parallel edges are merged."""
    if spec.options["directed"]:
        assert_same(graph["m"], len(spec.ids) * spec.s)
    else:
        assert graph["m"] <= len(spec.ids) * spec.s


@over("ws_no_loops")
@time_limit(30)
def test_watts_strogatz_without_self_loops(spec):
    for seed in SEEDS:
        graph = draw_watts_strogatz(spec, seed)
        assert_structure(graph, spec.ids, spec.options["directed"], parallel_edges=spec.options["directed"])
        assert_number_of_edges_with_duplicates(graph, spec)


@over("ws_defaults")
@time_limit(30)
def test_watts_strogatz_defaults(spec):
    directed = spec.options["directed"]
    graphs = [draw_watts_strogatz(spec, seed) for seed in SEEDS]
    for graph in graphs:
        assert_structure(graph, spec.ids, directed, self_loops=True, parallel_edges=directed)
        assert_number_of_edges_with_duplicates(graph, spec)
    assert any(source == target for graph in graphs for source, target in graph["edges"])


@over("ws_own_edges")
@time_limit(30)
def test_watts_strogatz_out_degrees(spec):
    """Rewiring changes the target of an edge, so every node keeps the out-degree s."""
    for seed in SEEDS:
        graph = draw_watts_strogatz(spec, seed)
        assert_same(oracle_generative.degrees_of(graph), {node: spec.s for node in spec.ids})


@over("ws_own_edges_undirected")
@time_limit(30)
def test_watts_strogatz_least_degree(spec):
    """Rewiring moves one end of an edge, so every node keeps the s edges that start at it.

    pathpyG violates this in about one of 20 draws, so 1000 draws find the error whatever the seeds are.
    """
    for seed in range(1000):
        assert min(oracle_generative.degrees_of(draw_watts_strogatz(spec, seed)).values()) >= spec.s


@over("ws_dense")
def test_watts_strogatz_dense(spec):
    """There are enough pairs of nodes for all edges, so a simple graph exists and has to be found."""
    for seed in range(20):
        with time_limit(1):
            graph = draw_watts_strogatz(spec, seed)
        assert_structure(graph, spec.ids, spec.options["directed"])
        assert_same(graph["m"], len(spec.ids) * spec.s)


@pytest.mark.parametrize("options", [{}, SIMPLE], ids=["defaults", "simple"])
@pytest.mark.parametrize("directed", [True, False], ids=["d", "u"])
@time_limit(30)
def test_watts_strogatz_rewiring_probability(directed, options):
    """An edge leaves the ring with probability p.

    A rewired edge can lie on the ring again (probability about 2s/n), which is far below the tolerance.
    """
    n, s, p = 1000, 2, 0.3
    graph = adapter_generative.watts_strogatz_graph(0, n, s, p, directed=directed, **options)
    ring = oracle_generative.ring_lattice(graph["nodes"], s, directed)
    assert len(ring) == n * s
    assert_frequency(len(ring - set(oracle_generative.distinct_edges(graph))), n * s, p)


########################################################################################
# Stochastic block model
########################################################################################


@over("block_model")
def test_block_model_with_certain_result(spec):
    """With the probabilities 0 and 1 the blocks determine every edge."""
    graph = adapter_generative.block_model_graph(0, spec.matrix, spec.blocks, ids=spec.ids)
    assert_structure(graph, spec.ids, directed=False)
    block = dict(zip(spec.ids, spec.blocks))
    expected = {
        frozenset((u, v)) for u in spec.ids for v in spec.ids if u != v and spec.matrix[block[u]][block[v]] == 1
    }
    assert set(oracle_generative.distinct_edges(graph)) == expected


def test_block_model_frequency_of_every_edge():
    draws, ids, blocks, matrix = 1000, "zabcd", [0, 1, 0, 1, 1], [[0.8, 0.2], [0.2, 0.5]]
    count = Counter()
    for seed in range(draws):
        count.update(
            set(oracle_generative.distinct_edges(adapter_generative.block_model_graph(seed, matrix, blocks, ids)))
        )
    block = dict(zip(ids, blocks))
    for edge in oracle_generative.possible_edges(ids, directed=False, self_loops=False):
        u, v = edge
        assert_frequency(count[edge], draws, matrix[block[u]][block[v]])


########################################################################################
# Degree sequences
########################################################################################


@over("is_graphic")
def test_is_graphic(spec):
    assert_same(adapter_generative.is_graphic(spec.degrees), oracle_generative.is_graphic(spec.degrees))


@over("is_graphic_exhaustive")
def test_is_graphic_for_all_short_sequences(spec):
    """All sequences with degrees from 0 to n+1 against the degrees of all graphs with n nodes, and networkx."""
    graphic = oracle_generative.graphic_sequences(spec.n)
    for ascending in combinations_with_replacement(range(spec.n + 2), spec.n):
        degrees = ascending[::-1]
        assert oracle_generative.is_graphic(degrees) == (degrees in graphic)
        assert_same(adapter_generative.is_graphic(degrees), degrees in graphic, where=str(degrees))


@over("degree_sequence")
def test_generate_degree_sequence(spec):
    for seed in SEEDS:
        with time_limit(5):
            degrees = adapter_generative.drawn_degree_sequence(seed, spec.n, spec.distribution, **spec.arguments)
        assert len(degrees) == spec.n
        assert set(degrees) <= spec.support, f"{degrees} for seed {seed}"
        assert oracle_generative.is_graphic([int(degree) for degree in degrees]), f"{degrees} for seed {seed}"


def test_generate_degree_sequence_frequencies():
    """Every graphic sequence occurs as often as the distribution says, given that the sequence is graphic."""
    draws, distribution = 2000, {0: 0.2, 1: 0.5, 2: 0.3}
    expected = oracle_generative.graphic_sequence_probabilities(3, distribution)
    with time_limit(30):
        count = Counter(tuple(adapter_generative.drawn_degree_sequence(seed, 3, distribution)) for seed in range(draws))
    assert set(count) <= set(expected)
    for sequence, probability in expected.items():
        assert_frequency(count[sequence], draws, probability)


@over("molloy_reed")
@time_limit(30)
def test_molloy_reed(spec):
    for seed in SEEDS:
        graph = adapter_generative.molloy_reed_graph(seed, spec.degrees, ids=spec.ids)
        assert_structure(graph, spec.ids, directed=False)
        assert_same(oracle_generative.degrees_of(graph), dict(zip(spec.ids, spec.degrees)))


@over("molloy_reed_relax")
@time_limit(30)
def test_molloy_reed_relax(spec):
    """Edges may be missing, but the graph is simple and no node exceeds its degree.

    Only self-loops and repeated edges may be dropped. If the stubs are paired at random and all of these
    are dropped, as the documentation says, at least 60 percent of the edges remain on average for the
    sequences used here (pathpyG replaces self-loops, so it keeps more). The bound of 40 percent leaves
    room for chance.
    """
    number_of_edges = 0
    for seed in SEEDS:
        graph = adapter_generative.molloy_reed_graph(seed, spec.degrees, ids=spec.ids, relax=True)
        assert_structure(graph, spec.ids, directed=False)
        degrees = oracle_generative.degrees_of(graph)
        assert all(degrees[node] <= degree for node, degree in zip(spec.ids, spec.degrees))
        number_of_edges += graph["m"]
    assert number_of_edges >= 0.4 * len(SEEDS) * sum(spec.degrees) / 2


@over("molloy_reed_multi")
@time_limit(30)
def test_molloy_reed_multi(spec):
    """The degrees are exact, parallel edges counted, and parallel edges occur in some of the draws."""
    graphs = [
        adapter_generative.molloy_reed_graph(seed, spec.degrees, ids=spec.ids, parallel_edges=True) for seed in SEEDS
    ]
    for graph in graphs:
        assert_structure(graph, spec.ids, directed=False, parallel_edges=True)
        assert_same(oracle_generative.degrees_of(graph), dict(zip(spec.ids, spec.degrees)))
    assert any(max(oracle_generative.distinct_edges(graph).values()) > 1 for graph in graphs)


@over("molloy_reed_randomize")
@time_limit(30)
def test_molloy_reed_randomize(spec):
    for seed in SEEDS:
        graph = adapter_generative.molloy_reed_randomized_graph(seed, spec)
        assert_structure(graph, spec.nodes, directed=False)
        assert_same(oracle_generative.degrees_of(graph), oracle_degrees.degrees(spec, "out"))


@over("molloy_reed_directed_refused")
@time_limit(30)
def test_molloy_reed_randomize_refuses_directed_graphs(spec):
    with pytest.raises(NotImplementedError):
        adapter_generative.molloy_reed_randomized_graph(0, spec)


@over("k_regular")
@time_limit(30)
def test_k_regular(spec):
    for seed in SEEDS:
        graph = adapter_generative.k_regular_graph(seed, spec.k, spec.n, ids=spec.ids)
        assert_structure(graph, spec.ids, directed=False)
        assert_same(oracle_generative.degrees_of(graph), {node: spec.k for node in spec.ids})


@pytest.mark.parametrize(
    "draw, number_of_graphs",
    [
        # the three perfect matchings of four nodes
        (lambda seed: adapter_generative.molloy_reed_graph(seed, [1, 1, 1, 1], ids="abcd"), 3),
        (lambda seed: adapter_generative.k_regular_graph(seed, 1, 4, ids="abcd"), 3),
        # b is linked to two of the four other nodes, and the remaining two to each other
        (lambda seed: adapter_generative.molloy_reed_randomized_graph(seed, zoo.by_name("two_components_u")), 6),
    ],
    ids=["molloy_reed", "k_regular", "molloy_reed_randomize"],
)
@time_limit(30)
def test_degree_models_are_random(draw, number_of_graphs):
    """Every possible graph is equally likely.

    The possible graphs differ only by an exchange of nodes with the same degree. Origin: by hand, symmetry.
    """
    draws = 600
    count = Counter(frozenset(oracle_generative.distinct_edges(draw(seed))) for seed in range(draws))
    assert len(count) == number_of_graphs
    for frequency in count.values():
        assert_frequency(frequency, draws, 1 / number_of_graphs)


########################################################################################
# All models
########################################################################################


@over("default_ids")
@time_limit(30)
def test_default_node_ids(spec):
    """Without given IDs the nodes are the integers 0, ..., n-1."""
    assert_same(spec.call()["nodes"], list(range(12)))


@over("refused")
def test_refused(spec):
    with time_limit(2), pytest.raises(spec.error):
        spec.call()


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, [(measure, spec.name) for measure in CASES for spec in CASES[measure]])
