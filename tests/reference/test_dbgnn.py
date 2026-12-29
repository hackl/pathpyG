"""The De Bruijn graph neural network and its inputs against a brute-force count and a numpy formula."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from . import adapter_dbgnn, oracle_dbgnn, record_dbgnn, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases
from .oracle_dbgnn import WalksSpec

ORDERS = (1, 2, 3, 4)
MAPPINGS = ("last", "first", "both")
DELTAS = (1, 4)
#: One and two graph convolutions per order, each followed by the bipartite layer.
HIDDEN_DIMS = ([4, 3], [5, 4, 3])
NUM_CLASSES = 2

WALKS = (
    record_dbgnn.SIX_NODES,
    # integer IDs that differ from the node indices, an isolated first node, a walk of a single node
    WalksSpec("int_ids_isolated_first", (10, 20, 30, 40), (((20, 30, 20, 30, 40), 2.0), ((40,), 1.0))),
    # no walk is long enough for a node of order 3
    WalksSpec("short_walks", tuple("abc"), ((("a", "b"), 1.0), (("a", "b"), 2.5), (("b", "c"), 1.0))),
)

MIXED_TIMES = "0.3.3 block 1: an integer first time stamp followed by a decimal one raises ValueError"
NO_IDS = "0.3.3 block 2: an index map cannot be constructed from an empty list of IDs (IndexError)"

KNOWN_FAILURES: KnownFailures = {
    # every test that builds this temporal graph
    **{
        (f"{subject}, order {order}, delta {delta}", "t_int_then_float"): MIXED_TIMES
        for subject in ("inputs", "bipartite", "output")
        for order in ORDERS
        for delta in DELTAS
    },
    # every test that builds path data without nodes
    **{
        (f"{subject}, order {order}, delta None", name): NO_IDS
        for subject in ("inputs", "bipartite", "output")
        for order in (1, 2)
        for name in ("empty_d", "empty_u")
    },
    ("static bipartite", "empty_d"): NO_IDS,
    ("static bipartite", "empty_u"): NO_IDS,
    ("one hidden dimension", "six_nodes"): "0.3.3 block 4: a list of one hidden dimension raises IndexError",
}

#: Every (measure, name of the entry) that a test runs; filled by `data_cases` and `named_cases`.
USED: set[tuple[str, str]] = set()


def named_cases(measure, specs):
    """Return the cases of one measure and remember that they are used."""
    USED.update((measure, spec.name) for spec in specs)
    return cases(measure, specs, KNOWN_FAILURES)


def data_cases(subject):
    """Return (order, delta, spec): walks and temporal graphs at every order, static edges as walks at 1 and 2.

    A walk along one edge has no path of three nodes, so higher orders would only repeat `short_walks`.
    Temporal graphs with identical events are left to `test_identical_events`.
    """
    static = [oracle_dbgnn.edges_as_walks(spec) for spec in zoo.static()]
    groups = [(order, None, [*WALKS, *(static if order <= 2 else [])]) for order in ORDERS]
    groups += [(order, delta, zoo.temporal(duplicates=False)) for order in ORDERS for delta in DELTAS]
    return [
        pytest.param(order, delta, *case.values, id=f"{case.id}-order{order}-delta{delta}", marks=case.marks)
        for order, delta, specs in groups
        for case in named_cases(f"{subject}, order {order}, delta {delta}", specs)
    ]


def weights_by_path(paths, edges, weights):
    """Turn index pairs and weights into a dictionary keyed by (source path, target path)."""
    keys = [(tuple(paths[source]), tuple(paths[target])) for source, target in edges]
    assert len(set(keys)) == len(keys), "an edge is listed twice"
    return dict(zip(keys, weights, strict=True))


def bipartite_pairs(inputs):
    """Turn index pairs into the number of times each (path, first-order node) occurs."""
    # the order of the pairs carries no meaning, their multiplicity does
    return Counter(
        (tuple(inputs["higher_order_nodes"][path]), inputs["nodes"][node]) for path, node in inputs["bipartite_edges"]
    )


def assert_same_as_one_of(value, accepted, where):
    """Compare with every accepted value; if none agrees, fail with the difference from the first one."""
    failures = []
    for expected in accepted:
        try:
            assert_same(value, expected, where=where)
        except AssertionError as failure:
            failures.append(failure)
        else:
            return
    raise failures[0]


def closed_path_readings(mapping):
    """Return the accepted values of `closed_twice`.

    It is not decided whether "both" connects a closed path once or twice with its node, so both readings
    are right here. `test_recorded_both_mapping` holds what pathpyG does today.
    """
    return (True, False) if mapping == "both" else (True,)


def assert_inputs(inputs, spec, order, delta):
    """Compare the nodes, edges and weights of both orders with the brute-force count."""
    assert_same(inputs["nodes"], list(spec.nodes))
    # the index order of the paths carries no meaning
    assert_same(
        Counter(tuple(path) for path in inputs["higher_order_nodes"]),
        Counter(oracle_dbgnn.de_bruijn_nodes(spec, order, delta)),
    )
    assert_same(
        weights_by_path([[node] for node in inputs["nodes"]], inputs["edges"], inputs["weights"]),
        oracle_dbgnn.de_bruijn_edges(spec, 1, delta),
    )
    assert_same(
        weights_by_path(inputs["higher_order_nodes"], inputs["higher_order_edges"], inputs["higher_order_weights"]),
        oracle_dbgnn.de_bruijn_edges(spec, order, delta),
    )


def network_arguments(spec, order, delta, hidden_dims):
    """Return the parameters of the network and the order of its one-hot features."""
    paths = oracle_dbgnn.de_bruijn_nodes(spec, order, delta)
    layout = oracle_dbgnn.parameter_layout(len(spec.nodes), len(paths), hidden_dims, NUM_CLASSES)
    return oracle_dbgnn.parameter_values([entry["shape"] for entry in layout]), paths


def one_hot(size):
    """Return the identity matrix as nested lists."""
    return [[float(row == column) for column in range(size)] for row in range(size)]


########################################################################################
# The inputs of the network
########################################################################################


@pytest.mark.parametrize(("order", "delta", "spec"), data_cases("inputs"))
def test_inputs(order, delta, spec):
    assert_inputs(adapter_dbgnn.dbgnn_inputs(spec, order, delta), spec, order, delta)


@pytest.mark.parametrize(("order", "delta", "spec"), data_cases("bipartite"))
def test_bipartite_edges(order, delta, spec):
    paths = oracle_dbgnn.de_bruijn_nodes(spec, order, delta)
    for mapping in MAPPINGS:
        accepted = [
            Counter(oracle_dbgnn.bipartite_edges(paths, mapping, twice)) for twice in closed_path_readings(mapping)
        ]
        pairs = Counter(adapter_dbgnn.layer_bipartite_edges(spec, order, delta, mapping))
        assert_same_as_one_of(pairs, accepted, where=mapping)
        # the network gets what the layer gives
        assert_same(bipartite_pairs(adapter_dbgnn.dbgnn_inputs(spec, order, delta, mapping)), pairs, where=mapping)


@pytest.mark.parametrize("spec", named_cases("static bipartite", zoo.static()))
def test_static_bipartite_edges(spec):
    paths = [(node,) for node in spec.nodes]
    for mapping in MAPPINGS:
        assert_same_as_one_of(
            Counter(adapter_dbgnn.static_bipartite_edges(spec, mapping)),
            [Counter(oracle_dbgnn.bipartite_edges(paths, mapping, twice)) for twice in closed_path_readings(mapping)],
            where=mapping,
        )


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize(
    ("spec", "delta"), [(record_dbgnn.SIX_NODES, None), (zoo.by_name("t_dense"), 4), (zoo.by_name("t_toy"), 4)], ids=str
)
def test_order_below_the_highest_of_the_model(spec, delta, order):
    # In a temporal model, the statistic for model selection differs from the number of walks at these
    # orders. The weights of the network are numbers of walks.
    assert_inputs(adapter_dbgnn.dbgnn_inputs(spec, order, delta, model_order=4), spec, order, delta)


@pytest.mark.parametrize("delta", DELTAS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("spec", zoo.temporal(duplicates=True), ids=str)
def test_identical_events(spec, order, delta):
    # It is not decided whether identical events count one by one (as today), count as one event, or are
    # refused with a ValueError as by the constructor of the event graph.
    try:
        inputs = adapter_dbgnn.dbgnn_inputs(spec, order, delta)
    except ValueError:
        return
    readings = (spec, oracle_dbgnn.without_repeated_events(spec))
    first_order = weights_by_path([[node] for node in inputs["nodes"]], inputs["edges"], inputs["weights"])
    assert_same_as_one_of(
        first_order, [oracle_dbgnn.de_bruijn_edges(reading, 1, delta) for reading in readings], where="weights"
    )
    # the rest has to follow the same reading
    reading = next(r for r in readings if first_order == oracle_dbgnn.de_bruijn_edges(r, 1, delta))
    assert_inputs(inputs, reading, order, delta)
    paths = oracle_dbgnn.de_bruijn_nodes(reading, order, delta)
    assert_same(bipartite_pairs(inputs), Counter(oracle_dbgnn.bipartite_edges(paths, "last")))
    for hidden_dims in HIDDEN_DIMS:
        assert_same(
            adapter_dbgnn.dbgnn_output(
                spec,
                order,
                delta,
                "last",
                hidden_dims,
                NUM_CLASSES,
                *network_arguments(reading, order, delta, hidden_dims),
            ),
            oracle_dbgnn.network_output(reading, order, delta, "last", hidden_dims, NUM_CLASSES),
        )


def test_default_features_today():
    # Today's behaviour, not a reference: without features from the user, pathpyG supplies identity
    # matrices. It is planned to replace them; only this test depends on them.
    spec = record_dbgnn.SIX_NODES
    features, higher_order_features = adapter_dbgnn.default_features(spec, 2, None)
    assert_same(features, one_hot(len(spec.nodes)))
    assert_same(higher_order_features, one_hot(len(oracle_dbgnn.de_bruijn_nodes(spec, 2))))


def test_supplied_features_and_labels():
    spec = record_dbgnn.SIX_NODES
    features = [[index + 0.5, -2.0 * index] for index in range(len(spec.nodes))]
    labels = [2, 0, 1, 1, 0, 2]
    for order in (1, 2):
        result = adapter_dbgnn.supplied_features_and_labels(spec, order, None, features, labels)
        assert_same(result, [features, labels], where=f"order {order}")


@pytest.mark.parametrize("order", [0, 4], ids=["order_zero", "order_not_in_the_model"])
def test_refuses_order(order):
    with pytest.raises(ValueError, match="order"):
        adapter_dbgnn.dbgnn_inputs(record_dbgnn.SIX_NODES, order, None, model_order=3)


def test_refuses_unknown_mapping():
    with pytest.raises(ValueError, match="middle"):
        adapter_dbgnn.dbgnn_inputs(record_dbgnn.SIX_NODES, 2, None, "middle")
    with pytest.raises(ValueError, match="middle"):
        adapter_dbgnn.layer_bipartite_edges(record_dbgnn.SIX_NODES, 2, None, "middle")


def test_order_zero_has_no_bipartite_edges():
    with pytest.raises(ValueError, match="order-0"):
        adapter_dbgnn.layer_bipartite_edges(record_dbgnn.SIX_NODES, 0, None, "last")


########################################################################################
# The network
########################################################################################


@pytest.mark.parametrize("hidden_dims", HIDDEN_DIMS, ids=str)
def test_parameter_shapes(hidden_dims):
    layout = oracle_dbgnn.parameter_layout(6, 9, hidden_dims, NUM_CLASSES)
    assert_same(
        adapter_dbgnn.dbgnn_parameter_shapes(6, 9, hidden_dims, NUM_CLASSES), [entry["shape"] for entry in layout]
    )


@pytest.mark.parametrize(("order", "delta", "spec"), data_cases("output"))
def test_output(order, delta, spec):
    for hidden_dims in HIDDEN_DIMS:
        arguments = network_arguments(spec, order, delta, hidden_dims)
        for mapping in MAPPINGS:
            assert_same_as_one_of(
                adapter_dbgnn.dbgnn_output(spec, order, delta, mapping, hidden_dims, NUM_CLASSES, *arguments),
                [
                    oracle_dbgnn.network_output(
                        spec, order, delta, mapping, hidden_dims, NUM_CLASSES, closed_twice=twice
                    )
                    for twice in closed_path_readings(mapping)
                ],
                where=f"{mapping}, {hidden_dims}",
            )


@pytest.mark.parametrize("hidden_dims", HIDDEN_DIMS, ids=str)
@pytest.mark.parametrize(("spec", "delta"), record_dbgnn.INPUTS, ids=str)
def test_gradients(spec, delta, hidden_dims):
    # different weights for all outputs, so that no two contributions cancel by symmetry
    loss_weights = [[1.0 + row, -0.5 - 2.0 * row] for row in range(len(spec.nodes))]
    arguments = network_arguments(spec, 2, delta, hidden_dims)
    assert_same(
        adapter_dbgnn.dbgnn_gradients(spec, 2, delta, "last", hidden_dims, NUM_CLASSES, *arguments, loss_weights),
        oracle_dbgnn.network_gradients(spec, 2, delta, "last", hidden_dims, NUM_CLASSES, loss_weights),
        tol=1e-6,
    )


@pytest.mark.parametrize("hidden_dims", HIDDEN_DIMS, ids=str)
def test_dropout_in_training_mode(hidden_dims):
    # Dropout with probability 1 involves no chance: everything that enters the last layer is 0, so only
    # its bias is left. With probability 0, training mode and evaluation mode agree.
    spec = record_dbgnn.SIX_NODES
    parameters, paths = network_arguments(spec, 2, None, hidden_dims)
    bias = parameters[-1]
    arguments = (spec, 2, None, "last", hidden_dims, NUM_CLASSES, parameters, paths)
    assert_same(adapter_dbgnn.dbgnn_output(*arguments, training_dropout=1.0), {node: bias for node in spec.nodes})
    assert_same(
        adapter_dbgnn.dbgnn_output(*arguments, training_dropout=0.0),
        oracle_dbgnn.network_output(spec, 2, None, "last", hidden_dims, NUM_CLASSES),
    )


@pytest.mark.parametrize("spec", named_cases("one hidden dimension", [record_dbgnn.SIX_NODES]))
def test_one_hidden_dimension(spec):
    # the documentation does not exclude it: either a ValueError says so, or the network has to exist
    try:
        shapes = adapter_dbgnn.dbgnn_parameter_shapes(len(spec.nodes), 9, [3], NUM_CLASSES)
    except ValueError:
        return
    assert [NUM_CLASSES, 3] in shapes


########################################################################################
# Recorded results
########################################################################################

RECORDED = json.loads(record_dbgnn.FILE.read_text(encoding="utf-8"))
RECORDED_CASES = [
    pytest.param(spec, delta, order, id=f"{spec.name}-order{order}")
    for spec, delta in record_dbgnn.INPUTS
    for order in record_dbgnn.ORDERS
]


def by_path(spec, result):
    """Turn the positions in a recorded result into node IDs; the order of paths and edges carries no meaning."""
    first, higher = [[node] for node in spec.nodes], result["higher_order_nodes"]
    return {
        "paths": Counter(tuple(path) for path in higher),
        "weights": weights_by_path(first, result["edges"], result["weights"]),
        "higher_order_weights": weights_by_path(higher, result["higher_order_edges"], result["higher_order_weights"]),
        "parameters": result["parameters"],
        "bipartite": {
            mapping: Counter((tuple(higher[path]), spec.nodes[node]) for path, node in pairs)
            for mapping, pairs in result["bipartite_edges"].items()
        },
        "output": dict(result["output"]),
    }


@pytest.mark.parametrize(("spec", "delta", "order"), RECORDED_CASES)
def test_recorded_results(spec, delta, order):
    # The network runs in double precision and the file has 12 decimals, so 1e-9 is far above rounding.
    # The weights are small multiples of 0.5, which are exact.
    recorded = RECORDED["inputs"][spec.name]
    assert_same(record_dbgnn.describe_input(spec, delta), {k: v for k, v in recorded.items() if k != "orders"})
    today = by_path(spec, record_dbgnn.results(spec, delta, order))
    expected = by_path(spec, recorded["orders"][str(order)])
    for result in (today, expected):  # see test_recorded_both_mapping
        del result["bipartite"]["both"], result["output"]["both"]
    assert_same(today, expected)


def test_recorded_both_mapping():
    # Today's behaviour, not a reference: under "both", a closed path is connected twice with its node.
    # Whether that is right is not decided; only this test and the recorded numbers depend on it.
    for spec, delta in record_dbgnn.INPUTS:
        for order in record_dbgnn.ORDERS:
            today = by_path(spec, record_dbgnn.results(spec, delta, order))
            expected = by_path(spec, RECORDED["inputs"][spec.name]["orders"][str(order)])
            for key in ("bipartite", "output"):
                assert_same(today[key]["both"], expected[key]["both"], where=f"{spec}, order {order}, {key}")


@pytest.mark.parametrize(("spec", "delta", "order"), RECORDED_CASES)
def test_recorded_output_is_right(spec, delta, order):
    for mapping in MAPPINGS:
        expected = oracle_dbgnn.network_output(
            spec, order, delta, mapping, record_dbgnn.HIDDEN_DIMS, record_dbgnn.NUM_CLASSES
        )
        recorded = RECORDED["inputs"][spec.name]["orders"][str(order)]["output"][mapping]
        assert_same(dict(zip(spec.nodes, recorded, strict=True)), expected, where=mapping)


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, USED)
