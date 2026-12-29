"""Node similarities of the zoo graphs against set arithmetic, networkx and sums over walks.

Where a definition divides by zero for some pairs of nodes, these pairs have a test of their own
(`overlap_no_neighbours`, `jaccard_no_neighbours`, `cosine_no_neighbours`, `adamic_adar_low_degree`),
so that an error there does not hide the result for the other pairs.

Some right results are not decided yet. The tests of such cases accept every defensible outcome, and
a comment names them; `REFUSED` stands for a ValueError.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from . import adapter_similarities, zoo
from . import oracle_similarities as oracle
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases


def _known(measures: str, specs: str, reason: str) -> dict[tuple[str, str], str]:
    """Return one entry per measure and zoo entry; both are given as names separated by blanks."""
    return {(measure, spec): reason for measure in measures.split() for spec in specs.split()}


_TOO_SMALL = "0.3.3 block 3: TypeError for graphs with fewer than four nodes (asks scipy's eigs for two eigenvalues)"

KNOWN_FAILURES: KnownFailures = {
    **_known(
        "inverse_path_length common_neighbors overlap jaccard adamic_adar cosine katz",
        "empty_d empty_u",
        "0.3.3 block 2: IndexMap([]) raises an IndexError, so a graph without nodes cannot be built from its IDs",
    ),
    **_known(
        "cosine",
        "edge_d path3_d star_d diamond_d complete4_d isolated_last_d isolated_first_d two_components_d parallel_d "
        "int_ids_d two_sources_d",
        "0.3.2: 0 if a node has no incoming edge, although the rows compared hold the outgoing edges",
    ),
    **_known(
        "cosine_no_neighbours",
        "edge_d path3_d star_d diamond_d complete4_d isolated_last_d isolated_first_d two_components_d self_loop_d "
        "parallel_d int_ids_d bidirectional_d two_sources_d cycle_tail_d",
        "0.3.2: nan (0 / 0) if a node has incoming edges but no outgoing edge, 0 if it has neither",
    ),
    **_known(
        "adamic_adar_low_degree",
        "edge_u path3_d path3_u triangle_d star_u diamond_d complete4_d isolated_last_d isolated_last_u "
        "isolated_first_d isolated_first_u two_components_d two_components_u self_loop_d self_loop_u parallel_d "
        "parallel_u toy_d int_ids_d int_ids_u bidirectional_d cycle_tail_d",
        "0.3.3 block 3: infinite (1 / log 1) if a common neighbour has one neighbour; the right value is not decided",
    ),
    **_known(
        "katz_divergent",
        "edge_u path3_u triangle_d triangle_u star_u diamond_u complete4_u isolated_last_u isolated_first_u "
        "two_components_u self_loop_d self_loop_u parallel_u toy_d toy_u int_ids_u bidirectional_d cycle_tail_d",
        "0.3.2: returns a number for a beta above 1 / spectral radius, where the series diverges",
    ),
    ("adamic_adar", "parallel_u"): "0.3.2: log of the number of edges at the common neighbour, not of |N(u)|",
    **_known(
        "overlap_no_neighbours",
        "one_node_d one_node_u two_isolated_d two_isolated_u edge_d path3_d star_d diamond_d complete4_d "
        "isolated_last_d isolated_last_u isolated_first_d isolated_first_u two_components_d self_loop_d parallel_d "
        "int_ids_d bidirectional_d two_sources_d cycle_tail_d",
        "0.3.3 block 3: ZeroDivisionError if a node has no neighbour",
    ),
    **_known(
        "leicht_holme_newman",
        "isolated_last_u isolated_first_u",
        "0.3.3 block 3: RuntimeError (singular degree matrix) for every pair if one node is isolated",
    ),
    **_known(
        "leicht_holme_newman",
        "edge_u path3_u triangle_u self_loop_u parallel_u",
        _TOO_SMALL,
    ),
    **_known("leicht_holme_newman_directed", "triangle_d self_loop_d bidirectional_d", _TOO_SMALL),
    **_known(
        "leicht_holme_newman_divergent",
        "star_u diamond_u two_components_u toy_u int_ids_u",
        "0.3.3 block 3: returns a number for an alpha above 1, where the series diverges",
    ),
    **_known(
        "leicht_holme_newman_acyclic",
        "star_d diamond_d complete4_d two_components_d int_ids_d",
        "0.3.2: random numbers instead of an error (divides by a spectral radius of 0)",
    ),
    **_known(
        "leicht_holme_newman_acyclic",
        "edge_d path3_d isolated_last_d isolated_first_d parallel_d two_sources_d",
        "0.3.2: crash without a clear error; the check that stops the random numbers of larger graphs removes it",
    ),
}

#: Tolerance for the measures that pathpyG derives from its adjacency matrix in single precision.
SINGLE = 1e-5
#: The Leicht-Holme-Newman index divides by 1 - alpha, which enlarges the error of the eigenvalue.
SINGLE_EIGENVALUE = 1e-4

EMPTY = [spec for spec in zoo.static() if not spec.nodes]
NOT_EMPTY = zoo.static(min_nodes=1)
CYCLIC = [spec for spec in NOT_EMPTY if oracle.spectral_radius(spec) > 0]
ACYCLIC = [spec for spec in NOT_EMPTY if oracle.spectral_radius(spec) == 0]


#: Two pairs of different nodes that share successors, each with two or three successors. In the
#: directed graphs of the zoo, most common neighbours have fewer than two.
SHARED_SUCCESSORS = zoo.GraphSpec(
    "shared_successors_d",
    tuple("abcd"),
    (("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "a"), ("c", "b"), ("d", "a"), ("d", "b"), ("d", "c")),
    True,
)

#: pathpyG fails at random on these two: scipy's eigs starts from a random vector that cannot be
#: seeded from outside and often returns the eigenvalues 0 and 0. The share of failing calls may
#: differ between platforms, so a strict expected failure is not possible. Add them with the fix.
LEICHT_HOLME_NEWMAN_RANDOM = {"complete4_u", "cycle_tail_d"}
LEICHT_HOLME_NEWMAN = [spec for spec in CYCLIC if spec.name not in LEICHT_HOLME_NEWMAN_RANDOM]

#: The outcome of a call that raises a ValueError.
REFUSED = "ValueError"


def _outcomes(function, spec, pairs, **options):
    """Call an adapter function for one pair at a time and return the value or `REFUSED` for each."""
    result = {}
    for pair in pairs:
        try:
            result[pair] = function(spec, [pair], **options)[pair]
        except np.linalg.LinAlgError:  # a ValueError, but a crash and not a refusal
            raise
        except ValueError:
            result[pair] = REFUSED
    return result


def _assert_one_of(value, alternatives, tol=1e-9):
    """Compare `value` with several defensible results; one of them has to agree as a whole."""
    messages = []
    for expected in alternatives:
        try:
            return assert_same(value, expected, tol)
        except AssertionError as error:
            messages.append(str(error))
    raise AssertionError("no defensible result agrees: " + "; ".join(messages))


def _assert_no_number_for_a_divergent_series(value, expected, tol):
    """Require the exact sum, which is infinite if the series diverges, or else nan or a refusal."""
    assert math.inf in expected.values()
    for pair, number in expected.items():
        _assert_one_of(value[pair], (number, math.nan, REFUSED), tol)


def _other_pairs(spec, pairs):
    """Return the pairs of nodes that are not in `pairs`."""
    return [pair for pair in oracle.all_pairs(spec) if pair not in set(pairs)]


#: The zoo entries on which each measure is tested.
SPECS = {
    "inverse_path_length": zoo.static(),
    "common_neighbors": zoo.static(),
    "overlap": EMPTY + [spec for spec in NOT_EMPTY if oracle.pairs_with_neighbours(spec)],
    "overlap_no_neighbours": [s for s in NOT_EMPTY if _other_pairs(s, oracle.pairs_with_neighbours(s))],
    "jaccard": EMPTY + [spec for spec in NOT_EMPTY if spec.edges],
    "jaccard_no_neighbours": [spec for spec in NOT_EMPTY if oracle.pairs_without_any_neighbour(spec)],
    "jaccard_networkx": zoo.static(directed=False, simple=True, min_edges=1),
    "adamic_adar": EMPTY
    + [spec for spec in NOT_EMPTY if oracle.pairs_without_degree_one_neighbour(spec)]
    + [SHARED_SUCCESSORS],
    "adamic_adar_low_degree": [s for s in NOT_EMPTY if oracle.pairs_with_degree_one_neighbour(s)],
    "adamic_adar_networkx": zoo.static(directed=False, simple=True, min_edges=1),
    "cosine": EMPTY + [spec for spec in NOT_EMPTY if oracle.pairs_with_neighbours(spec)],
    "cosine_no_neighbours": [s for s in NOT_EMPTY if _other_pairs(s, oracle.pairs_with_neighbours(s))],
    "katz": zoo.static(),
    "katz_near_limit": CYCLIC,
    "katz_acyclic": ACYCLIC,
    "katz_divergent": CYCLIC,
    "leicht_holme_newman": [spec for spec in LEICHT_HOLME_NEWMAN if not spec.directed],
    "leicht_holme_newman_directed": [spec for spec in LEICHT_HOLME_NEWMAN if spec.directed],
    # The undirected graphs on which pathpyG returns the index for a valid alpha today.
    "leicht_holme_newman_divergent": [
        zoo.by_name(name) for name in ("star_u", "diamond_u", "two_components_u", "toy_u", "int_ids_u")
    ],
    # The index is not defined without a closed walk.
    "leicht_holme_newman_acyclic": [spec for spec in ACYCLIC if spec.edges],
}


def _specs(measure):
    return pytest.mark.parametrize("spec", cases(measure, SPECS[measure], KNOWN_FAILURES))


@_specs("inverse_path_length")
def test_inverse_path_length(spec):
    pairs = oracle.all_pairs(spec)
    value = adapter_similarities.similarity_inverse_path_length(spec, pairs)
    assert_same(value, oracle.inverse_path_length(spec, pairs))


@_specs("common_neighbors")
def test_common_neighbors(spec):
    pairs = oracle.all_pairs(spec)
    assert_same(adapter_similarities.similarity_common_neighbors(spec, pairs), oracle.common_neighbors(spec, pairs))


@_specs("overlap")
def test_overlap(spec):
    pairs = oracle.pairs_with_neighbours(spec)
    assert_same(adapter_similarities.similarity_overlap(spec, pairs), oracle.overlap(spec, pairs))


@_specs("overlap_no_neighbours")
def test_overlap_of_a_node_without_neighbours(spec):
    # 0 / 0 is not decided. Accepted: 0, nan or a ValueError, and also 1 if both nodes have no
    # neighbour (equal sets, as in the Jaccard similarity), but the same outcome for all such pairs.
    both = oracle.pairs_without_any_neighbour(spec)
    one = [pair for pair in _other_pairs(spec, oracle.pairs_with_neighbours(spec)) if pair not in both]
    value = _outcomes(adapter_similarities.similarity_overlap, spec, one + both)
    choices = itertools.product((0.0, math.nan, REFUSED), (0.0, 1.0, math.nan, REFUSED))
    _assert_one_of(value, [{**dict.fromkeys(one, x), **dict.fromkeys(both, y)} for x, y in choices])


@_specs("jaccard")
def test_jaccard(spec):
    pairs = _other_pairs(spec, oracle.pairs_without_any_neighbour(spec))
    assert_same(adapter_similarities.similarity_jaccard(spec, pairs), oracle.jaccard(spec, pairs))


@_specs("jaccard_no_neighbours")
def test_jaccard_of_two_nodes_without_neighbours(spec):
    # 0 / 0 is not decided. The test holds the value 1 that pathpyG has today; networkx returns 0.
    pairs = oracle.pairs_without_any_neighbour(spec)
    assert_same(adapter_similarities.similarity_jaccard(spec, pairs), oracle.jaccard(spec, pairs))


@_specs("jaccard_networkx")
def test_jaccard_against_networkx(spec):
    expected = oracle.networkx_link_prediction(spec, "jaccard_coefficient")
    assert_same(adapter_similarities.similarity_jaccard(spec, expected), expected)


@_specs("adamic_adar")
def test_adamic_adar(spec):
    pairs = oracle.pairs_without_degree_one_neighbour(spec)
    assert_same(adapter_similarities.similarity_adamic_adar(spec, pairs), oracle.adamic_adar(spec, pairs))


@_specs("adamic_adar_low_degree")
def test_adamic_adar_with_a_common_neighbour_of_degree_one(spec):
    # 1 / log 1 is not decided. Accepted: such a neighbour adds 0, or a ValueError for all these
    # pairs. If the infinite value of today is kept on purpose, this test and its entries go.
    pairs = oracle.pairs_with_degree_one_neighbour(spec)
    value = _outcomes(adapter_similarities.similarity_adamic_adar, spec, pairs)
    _assert_one_of(value, [oracle.adamic_adar(spec, pairs), dict.fromkeys(pairs, REFUSED)])


@_specs("adamic_adar_networkx")
def test_adamic_adar_against_networkx(spec):
    expected = oracle.networkx_link_prediction(spec, "adamic_adar_index")
    assert_same(adapter_similarities.similarity_adamic_adar(spec, expected), expected)


@_specs("cosine")
def test_cosine(spec):
    pairs = oracle.pairs_with_neighbours(spec)
    assert_same(adapter_similarities.similarity_cosine(spec, pairs), oracle.cosine(spec, pairs), SINGLE)


@_specs("cosine_no_neighbours")
def test_cosine_of_a_node_without_neighbours(spec):
    # 0 / 0 is not decided. Accepted: 0, nan or a ValueError, but the same outcome for every row of
    # zeros, whether or not the node has incoming edges. The pair of isolated nodes is the reference.
    pairs = _other_pairs(spec, oracle.pairs_with_neighbours(spec))
    value = _outcomes(adapter_similarities.similarity_cosine, spec, pairs)
    isolated = _outcomes(adapter_similarities.similarity_cosine, zoo.by_name("two_isolated_d"), [("a", "b")])
    value["isolated nodes"] = isolated["a", "b"]
    _assert_one_of(value, [dict.fromkeys(value, outcome) for outcome in (0.0, math.nan, REFUSED)])


@_specs("katz")
def test_katz(spec):
    pairs, beta = oracle.all_pairs(spec), 0.2  # the largest spectral radius in the zoo is 3
    assert_same(adapter_similarities.similarity_katz(spec, pairs, beta), oracle.katz(spec, pairs, beta), SINGLE)


@_specs("katz_near_limit")
def test_katz_close_to_the_largest_beta(spec):
    pairs, beta = oracle.all_pairs(spec), 0.9 / oracle.spectral_radius(spec)
    assert_same(adapter_similarities.similarity_katz(spec, pairs, beta), oracle.katz(spec, pairs, beta), SINGLE)


@_specs("katz_acyclic")
def test_katz_without_closed_walks_allows_every_beta(spec):
    pairs, beta = oracle.all_pairs(spec), 2.0
    assert_same(adapter_similarities.similarity_katz(spec, pairs, beta), oracle.katz(spec, pairs, beta), SINGLE)


@_specs("katz_divergent")
def test_katz_refuses_beta_for_which_the_series_diverges(spec):
    # How to refuse is not decided. Accepted for a pair whose series diverges: a ValueError, nan or
    # infinity, but no number. For the other pairs, the right value is accepted as well.
    pairs, beta = oracle.all_pairs(spec), 2 / oracle.spectral_radius(spec)
    value = _outcomes(adapter_similarities.similarity_katz, spec, pairs, beta=beta)
    _assert_no_number_for_a_divergent_series(value, oracle.katz(spec, pairs, beta), SINGLE)


@_specs("leicht_holme_newman")
def test_leicht_holme_newman(spec):
    # Whether parallel edges count is not decided, so both results are accepted (parallel_u only).
    pairs = oracle.pairs_with_edges(spec)
    for alpha in (0.2, 0.9):
        value = adapter_similarities.similarity_leicht_holme_newman(spec, pairs, alpha)
        graphs = [spec, oracle.without_parallel_edges(spec)] if spec.has_parallel_edges else [spec]
        _assert_one_of(value, [oracle.leicht_holme_newman(s, pairs, alpha) for s in graphs], SINGLE_EIGENVALUE)


@_specs("leicht_holme_newman_directed")
def test_leicht_holme_newman_of_a_directed_graph(spec):
    # The degree is not decided. Accepted: in-degree plus out-degree (today), the out-degree of the
    # first and the in-degree of the second node where both are positive, or a ValueError.
    pairs = oracle.pairs_with_edges(spec)
    for alpha in (0.2, 0.9):
        value = _outcomes(adapter_similarities.similarity_leicht_holme_newman, spec, pairs, alpha=alpha)
        total = oracle.leicht_holme_newman(spec, pairs, alpha)
        out_and_in = oracle.leicht_holme_newman(spec, pairs, alpha, out_and_in=True)
        undefined = {pair: value[pair] for pair in pairs if pair not in out_and_in}
        _assert_one_of(value, [total, {**out_and_in, **undefined}, dict.fromkeys(pairs, REFUSED)], SINGLE_EIGENVALUE)


@_specs("leicht_holme_newman_divergent")
def test_leicht_holme_newman_refuses_alpha_for_which_the_series_diverges(spec):
    # The same choices as for the Katz index. The paper derives the index from the series; pathpyG
    # documents only the inverse matrix and no range of alpha.
    pairs, alpha = oracle.pairs_with_edges(spec), 1.5
    value = _outcomes(adapter_similarities.similarity_leicht_holme_newman, spec, pairs, alpha=alpha)
    expected = oracle.leicht_holme_newman(spec, pairs, alpha)
    _assert_no_number_for_a_divergent_series(value, expected, SINGLE_EIGENVALUE)


@_specs("leicht_holme_newman_acyclic")
def test_leicht_holme_newman_refuses_a_graph_without_closed_walks(spec):
    pairs = oracle.pairs_with_edges(spec)
    value = _outcomes(adapter_similarities.similarity_leicht_holme_newman, spec, pairs, alpha=0.5)
    assert_same(value, dict.fromkeys(pairs, REFUSED))


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, [(measure, spec.name) for measure in SPECS for spec in SPECS[measure]])
