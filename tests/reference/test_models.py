"""Higher-order graphs and multi-order models against enumerated walks, formulas and recorded results.

Each case of a zoo entry covers every order and the settings listed at the top of this file.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import pytest

from . import adapter_models, oracle_models, record_models, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases

########################################################################################
# Known failures
########################################################################################

_SHUFFLED = "0.3.2: after shuffle_time() the model combines the wrong events"
_EVENT_WEIGHT = "0.3.3 block 2: the `weight` of the events is ignored"
_NO_EVENTS = "0.3.3 block 2: the model of a temporal graph without events crashes (RuntimeError)"
_NO_EVENTS_EVENT_GRAPH = (
    "0.3.3 block 2: IndexMap([]) raises IndexError for the IDs of no events, and the model without events crashes too"
)
_NO_IDS = "0.3.3 block 2: IndexMap([]) raises IndexError"
_NO_IDS_NO_EVENTS = f"{_NO_IDS}, and the model of a temporal graph without events crashes as well (RuntimeError)"
_NO_PROBABILITY = "0.3.2: the log-likelihood is NaN, not -inf, if a history has only transitions of weight zero"
_MIXED_TIMES = "0.3.3 block 1: decimal time stamps after an integer one crash (ValueError)"
_ADD_EMPTY = "0.3.3 block 2: adding higher-order graphs crashes if one has no nodes or no edges (ValueError)"
_NOT_A_NUMBER = (
    "0.3.3 block 2 (value to be decided): the p-value is NaN if the higher order has no additional parameter"
)
_NEVER_REJECTED = (
    "0.3.3 block 2 (value to be decided): a NaN decides whether an order without additional parameters is selected"
)

KNOWN_FAILURES: KnownFailures = {
    # The time stamps were shuffled. Entries that are not listed are right today, for example because the
    # events are not sorted again if there are as many of them as nodes.
    **{
        ("shuffled", name): _SHUFFLED
        for name in (
            "t_chain", "t_revisit", "t_unsorted", "t_toy", "t_dense", "t_chain_u", "t_toy_u", "t_int_ids",
            "t_isolated_first",
        )
    },
    **{
        ("shuffled, from event graph", name): _SHUFFLED
        for name in (
            "t_chain", "t_same_time", "t_branch", "t_revisit", "t_self_loop", "t_float_times", "t_unsorted", "t_toy",
            "t_dense", "t_chain_u", "t_toy_u", "t_int_ids", "t_isolated_first",
        )
    },
    # the weights of the events
    **{
        ("event weights, order 1", name): _EVENT_WEIGHT
        for name in ("t_chain", "t_branch", "t_revisit", "t_duplicate", "t_dense")
    },
    # crashes on temporal graphs
    ("temporal layers", "t_no_events"): _NO_EVENTS,
    ("temporal layers", "t_empty"): _NO_IDS_NO_EVENTS,
    ("temporal layers", "t_int_then_float"): _MIXED_TIMES,
    ("temporal layers, event graph passed along", "t_no_events"): _NO_EVENTS,
    ("temporal layers, event graph passed along", "t_empty"): _NO_IDS_NO_EVENTS,
    ("temporal layers, event graph passed along", "t_int_then_float"): _MIXED_TIMES,
    ("temporal layers from event graph", "t_no_events"): _NO_EVENTS_EVENT_GRAPH,
    ("temporal layers from event graph", "t_empty"): _NO_IDS_NO_EVENTS,
    ("temporal layers from event graph", "t_int_then_float"): _MIXED_TIMES,
    ("single temporal layer", "t_no_events"): _NO_EVENTS,
    ("single temporal layer", "t_empty"): _NO_IDS_NO_EVENTS,
    ("single temporal layer", "t_int_then_float"): _MIXED_TIMES,
    ("single layer from event graph", "t_no_events"): _NO_EVENTS_EVENT_GRAPH,
    ("single layer from event graph", "t_empty"): _NO_IDS_NO_EVENTS,
    ("single layer from event graph", "t_int_then_float"): _MIXED_TIMES,
    # crashes on static graphs and on sums
    **{(f"{kind}static graph", name): _NO_IDS for kind in ("", "weighted ") for name in ("empty_d", "empty_u")},
    **{("sum of layers", name): _ADD_EMPTY for name in ("p_memoryless", "p_single_nodes", "p_one_node", "p_no_walks")},
    # wrong numbers
    **{("log-likelihood of another walk length", name): _NO_PROBABILITY for name in ("t_toy", "t_toy_u")},
    # The right number is not in dispute, but the repair changes the numerical type of the weights that are returned.
    ("layers", "p_large_weight"): "0.3.3 block 2: path weights are kept in single precision, 2^24 + 1 becomes 2^24",
    **{
        ("test without additional parameters", name): _NOT_A_NUMBER
        for name in ("p_chain", "p_repeated", "p_single_nodes", "t_one_event", "t_chain", "t_duplicate")
    },
    **{
        ("order without additional parameters", name): _NEVER_REJECTED
        for name in ("p_chain", "p_repeated", "t_one_event", "t_chain", "t_duplicate")
    },
    ("order with equal evidence", "p_equal_evidence"): (
        "0.3.3 block 2 (tolerance to be decided): rounding decides between orders of equal evidence"
    ),
}  # fmt: skip

########################################################################################
# Inputs
########################################################################################


@dataclass(frozen=True)
class PathSpec:
    """Observed walks: all node IDs in index order and the walks as pairs (nodes, weight)."""

    name: str
    nodes: tuple[Any, ...]
    walks: tuple[tuple[tuple, float], ...]

    def __str__(self) -> str:
        """Return the name, which pytest shows as the ID of a test case."""
        return self.name


def _walks(*walks: tuple[str, float]) -> tuple[tuple[tuple, float], ...]:
    """Return walks whose node IDs are single letters."""
    return tuple((tuple(nodes), weight) for nodes, weight in walks)


PATHS = (
    PathSpec("p_chain", tuple("abc"), _walks(("abc", 4))),
    # the two examples of the documentation: the memory of c pays off with weight 4, not with 3
    PathSpec("p_second_order", tuple("abcde"), _walks(("acd", 4), ("bce", 4))),
    PathSpec("p_first_order", tuple("abcde"), _walks(("acd", 3), ("bce", 3))),
    PathSpec("p_third_order", tuple("abxycd"), _walks(("axyc", 20), ("bxyd", 20))),
    PathSpec("p_memoryless", tuple("ab"), _walks(("aa", 5), ("ab", 5), ("ba", 5), ("bb", 5))),
    # walks shorter than the order of the model, some of a single node
    PathSpec("p_mixed_lengths", tuple("abcde"), _walks(("acd", 2), ("bce", 1), ("cd", 3), ("e", 2), ("aceacd", 1))),
    PathSpec("p_revisit", tuple("abc"), _walks(("ababc", 2), ("bab", 1), ("cba", 3))),
    PathSpec("p_self_loop", tuple("abc"), _walks(("aaab", 2), ("abbc", 1))),
    # the same walk is listed twice
    PathSpec("p_repeated", tuple("abc"), _walks(("abc", 2), ("ab", 1), ("abc", 3))),
    PathSpec("p_fractions", tuple("abcd"), _walks(("abcd", 0.5), ("abd", 1.25), ("cbd", 2.0))),
    PathSpec("p_isolated_first", tuple("abc"), _walks(("bcb", 1), ("bc", 2))),
    PathSpec("p_isolated_last", tuple("abc"), _walks(("aba", 1), ("ab", 2))),
    # the index order of the nodes is not alphabetical
    PathSpec("p_node_order", tuple("dbca"), _walks(("abcd", 2), ("dbca", 3), ("abca", 1))),
    PathSpec("p_int_ids", (10, 20, 30, 40), (((10, 20, 30), 2), ((40, 20, 10, 20), 3))),
    PathSpec("p_single_nodes", tuple("abc"), _walks(("a", 3), ("b", 1))),
    PathSpec("p_one_node", ("a",), _walks(("a", 2))),
    PathSpec("p_no_walks", tuple("ab"), ()),
)
#: Its first weight is the smallest whole number that single precision cannot hold.
LARGE_WEIGHT = PathSpec("p_large_weight", tuple("abc"), _walks(("abc", 2**24 + 1), ("ab", 1)))

TEMPORAL = (
    *zoo.TEMPORAL,
    zoo.TemporalSpec("t_int_ids", (30, 10, 20), ((10, 20, 1), (20, 30, 2), (30, 10, 3), (10, 20, 4)), True),
    zoo.TemporalSpec("t_one_node", ("a",), (("a", "a", 1), ("a", "a", 2), ("a", "a", 4)), True),
    zoo.TemporalSpec("t_isolated_first", tuple("abc"), (("b", "c", 1), ("c", "b", 2)), True),
    zoo.TemporalSpec("t_no_events", tuple("ab"), (), True),
    zoo.TemporalSpec("t_empty", (), (), True),
)

MAX_ORDER = 4
#: Settings of the layers that are compared for a temporal graph.
LAYER_SETTINGS = tuple(
    {"delta": delta, "max_order": max_order, "walk_length": walk_length}
    for delta in (1, 2, 4)
    for max_order, walk_length in ((0, 1), (1, 1), (1, 3), (3, 3), (2, 4))
)
#: Settings of everything that is computed from a finished model of a temporal graph.
STATISTICS_SETTINGS = (
    {"delta": 1, "max_order": 1, "walk_length": 1},
    {"delta": 4, "max_order": 2, "walk_length": 2},
    {"delta": 2, "max_order": 3, "walk_length": 3},
    {"delta": 2, "max_order": 2, "walk_length": 4},
)
#: Path weights are kept in single precision, so transition frequencies are off by up to about 1e-7.
SINGLE = 1e-6

_used: set[tuple[str, str]] = set()


def known(measure: str, specs: Iterable[Any]) -> list[Any]:
    """Return `checks.cases` and remember which cases exist."""
    specs = list(specs)
    _used.update((measure, spec.name) for spec in specs)
    return cases(measure, specs, KNOWN_FAILURES)


class Setting:
    """A zoo entry with one setting of the model: the arguments of the adapter and the right answers."""

    def __init__(self, spec: PathSpec | zoo.TemporalSpec, **options: Any):
        """Enumerate the observations; `options` holds at least `max_order`, as in `LAYER_SETTINGS`."""
        self.nodes = spec.nodes
        self.options = options
        self.max_order = options["max_order"]
        self.is_temporal = isinstance(spec, zoo.TemporalSpec)
        self.tol = 1e-9 if self.is_temporal else SINGLE
        if self.is_temporal:
            self.events = oracle_models.stored_events(spec)
            self.walks = oracle_models.temporal_observations(self.events, options["delta"], options["walk_length"])
        else:
            self.walks = spec.walks
        self.transitions = list(self.layer(1)["edges"])

    @property
    def orders(self) -> range:
        """All orders of the model."""
        return range(self.max_order + 1)

    @property
    def data_options(self) -> dict[str, Any]:
        """The options without the maximum order."""
        return {name: value for name, value in self.options.items() if name != "max_order"}

    def layer(self, order: int) -> dict[str, Any]:
        """Return the layer of the given order."""
        if self.is_temporal:
            return oracle_models.temporal_layer(self.nodes, self.events, self.options["delta"], order, self.walks)
        return oracle_models.path_layer(self.nodes, self.walks, order)

    def log_likelihoods(self) -> list[float]:
        """Return the log-likelihood of every order."""
        return [oracle_models.log_likelihood(self.walks, order) for order in self.orders]

    def log_evidences(self, prior: float, constraint: zoo.GraphSpec | None = None) -> list[float]:
        """Return the log evidence of every order."""
        transitions = constraint.edges if constraint else self.transitions
        return [oracle_models.log_evidence(self.nodes, self.walks, transitions, k, prior) for k in self.orders]

    def parameters(self, per_history: bool, constraint: zoo.GraphSpec | None = None) -> list[int]:
        """Return the degrees of freedom of every order."""
        transitions = constraint.edges if constraint else self.transitions
        return [oracle_models.degrees_of_freedom(self.nodes, transitions, k, per_history) for k in self.orders]


def settings(spec: PathSpec | zoo.TemporalSpec) -> list[Setting]:
    """Return the settings for which the entry has at least one observation."""
    options = STATISTICS_SETTINGS if isinstance(spec, zoo.TemporalSpec) else ({"max_order": MAX_ORDER},)
    return [setting for setting in (Setting(spec, **each) for each in options) if setting.walks]


def complete_graph(spec: PathSpec | zoo.TemporalSpec) -> zoo.GraphSpec:
    """Return the graph with every possible transition; its nodes are indexed in the opposite order."""
    return zoo.GraphSpec("complete", tuple(reversed(spec.nodes)), tuple(itertools.product(spec.nodes, repeat=2)), True)


#: The entries with observations. Without any, a model has no likelihood, see "Refused inputs". The
#: temporal graph of t_int_then_float cannot be built, which the tests of the layers show.
OBSERVED = [spec for spec in (*PATHS, *TEMPORAL) if settings(spec) and spec.name != "t_int_then_float"]


def test_entries_without_statistics_are_listed():
    assert {spec.name for spec in (*PATHS, *TEMPORAL)} - {spec.name for spec in OBSERVED} == {
        "p_no_walks",
        "t_no_events",
        "t_empty",
        "t_int_then_float",
    }


########################################################################################
# Layers
########################################################################################


@pytest.mark.parametrize("spec", known("layers", (*PATHS, LARGE_WEIGHT)))
def test_layers_of_walks(spec):
    expected = {order: oracle_models.path_layer(spec.nodes, spec.walks, order) for order in range(MAX_ORDER + 1)}
    assert_same(adapter_models.model_layers(spec, max_order=MAX_ORDER), expected)
    assert_same(adapter_models.model_num_observations(spec, max_order=1), sum(weight for _, weight in spec.walks))


def check_temporal_layers(spec: zoo.TemporalSpec, route: str) -> None:
    """Compare every layer of a temporal graph for every setting."""
    for options in LAYER_SETTINGS:
        setting = Setting(spec, **options)
        layers = adapter_models.model_layers(spec, route=route, **options)
        assert_same(layers, {order: setting.layer(order) for order in setting.orders}, where=str(options))
        observations = adapter_models.model_num_observations(spec, route=route, **options)
        assert_same(observations, sum(weight for _, weight in setting.walks), where=str(options))


@pytest.mark.parametrize("spec", known("temporal layers", TEMPORAL))
def test_layers_of_temporal_graph(spec):
    check_temporal_layers(spec, "temporal_graph")


@pytest.mark.parametrize("spec", known("temporal layers, event graph passed along", TEMPORAL))
def test_layers_of_temporal_graph_with_precomputed_event_graph(spec):
    check_temporal_layers(spec, "precomputed")


#: The entries for which an event graph can be built, see `test_event_graph_refuses_duplicate_events`.
WITHOUT_DUPLICATES = [spec for spec in TEMPORAL if not spec.has_duplicate_events]


@pytest.mark.parametrize("spec", known("temporal layers from event graph", WITHOUT_DUPLICATES))
def test_layers_of_event_graph(spec):
    check_temporal_layers(spec, "event_graph")


@pytest.mark.parametrize("spec", known("uncached layers", OBSERVED))
def test_layers_without_the_orders_in_between(spec):
    for setting in settings(spec):
        layers = adapter_models.model_layers(spec, cached=False, **setting.options)
        assert_same(layers, {order: setting.layer(order) for order in {0, 1, setting.max_order}})


def test_default_number_of_events_per_observation():
    spec = zoo.by_name("t_dense")
    for max_order in (0, 1, 3):
        setting = Setting(spec, delta=2, max_order=max_order, walk_length=max(max_order, 1))
        layers = adapter_models.model_layers(spec, delta=2, max_order=max_order)
        assert_same(layers, {order: setting.layer(order) for order in setting.orders})


@pytest.mark.parametrize("spec", known("node IDs by index", OBSERVED))
def test_path_of_every_node(spec):
    for setting in settings(spec):
        for order in setting.orders:
            paths = adapter_models.layer_paths_by_index(spec, order, **setting.data_options)
            assert_same(paths, setting.layer(order)["nodes"])


def check_single_layers(spec: zoo.TemporalSpec, route: str) -> None:
    """Compare the higher-order graph of every order with the walks of a temporal graph.

    Its observations are the walks of as many events as the order says, but at least one.
    """
    for delta, order in itertools.product((1, 2), range(MAX_ORDER + 1)):
        setting = Setting(spec, delta=delta, max_order=order, walk_length=max(order, 1))
        layer = adapter_models.single_layer(spec, order, delta, route)
        assert_same(layer, setting.layer(order), where=f"delta={delta}, order={order}")


@pytest.mark.parametrize("spec", known("single layer", PATHS))
def test_higher_order_graph_of_walks(spec):
    for order in range(MAX_ORDER + 1):
        layer = adapter_models.single_layer(spec, order)
        assert_same(layer, oracle_models.path_layer(spec.nodes, spec.walks, order), where=f"order={order}")


@pytest.mark.parametrize("spec", known("single temporal layer", TEMPORAL))
def test_higher_order_graph_of_temporal_graph(spec):
    check_single_layers(spec, "temporal_graph")


@pytest.mark.parametrize("spec", known("single layer from event graph", WITHOUT_DUPLICATES))
def test_higher_order_graph_of_event_graph(spec):
    check_single_layers(spec, "event_graph")


def test_event_graph_refuses_duplicate_events():
    # Intended: the nodes of an event graph are the events, so no event may occur twice. The model of
    # the temporal graph itself counts both events, see test_layers_of_temporal_graph.
    spec = zoo.by_name("t_duplicate")
    with pytest.raises(ValueError):
        adapter_models.single_layer(spec, 2, 1, "event_graph")
    with pytest.raises(ValueError):
        adapter_models.model_layers(spec, max_order=2, route="event_graph")


########################################################################################
# Layers after the time stamps were shuffled
########################################################################################


def check_shuffled(spec: zoo.TemporalSpec, route: str) -> None:
    """Compare the model of a graph with shuffled time stamps with the walks of its new events."""
    for seed in range(20):
        events = tuple(adapter_models.shuffled_events(spec, seed))
        shuffled = zoo.TemporalSpec(f"{spec.name}, seed {seed}", spec.nodes, events, directed=True)
        if route == "event_graph" and shuffled.has_duplicate_events:
            continue  # refused on purpose, see test_event_graph_refuses_duplicate_events
        options = {"delta": 2, "max_order": 3, "walk_length": 3}
        setting = Setting(shuffled, **options)
        layers = adapter_models.model_layers_after_shuffle(spec, seed, route=route, **options)
        assert_same(layers, {order: setting.layer(order) for order in setting.orders}, where=str(shuffled))


SHUFFLED = [spec for spec in TEMPORAL if spec.events and spec.name != "t_int_then_float"]


@pytest.mark.parametrize("spec", known("shuffled", SHUFFLED))
def test_layers_after_shuffle(spec):
    check_shuffled(spec, "temporal_graph")


@pytest.mark.parametrize(
    "spec", known("shuffled, from event graph", [spec for spec in SHUFFLED if not spec.has_duplicate_events])
)
def test_layers_of_event_graph_after_shuffle(spec):
    check_shuffled(spec, "event_graph")


########################################################################################
# Weights of events
########################################################################################

WEIGHTED_EVENTS = [zoo.by_name(name) for name in ("t_chain", "t_branch", "t_revisit", "t_duplicate", "t_dense")]


def event_weights(spec: zoo.TemporalSpec) -> list[float]:
    """Return a different weight for every event, none of them 1."""
    return [5.0 + 2 * position for position in range(len(spec.events))]


@pytest.mark.parametrize("spec", known("event weights, order 1", WEIGHTED_EVENTS))
def test_first_order_graph_adds_event_weights(spec):
    # The documentation calls order 1 "simply the weighted static graph". What the weights mean for
    # higher orders and for the statistics of a model is undecided, so no test states a value for them.
    weights = event_weights(spec)
    static = zoo.GraphSpec(spec.name, spec.nodes, tuple(event[:2] for event in spec.events), True)
    layer = adapter_models.layer_of_weighted_events(spec.nodes, spec.events, weights, order=1, delta=1)
    assert_same(layer["edges"], oracle_models.graph_layer(static, weights)["edges"])


@pytest.mark.parametrize("spec", known("event weights and topology", WEIGHTED_EVENTS))
def test_event_weights_do_not_change_the_topology(spec):
    # Whatever the weights mean, positive ones neither add nor remove a walk.
    setting = Setting(spec, delta=2, max_order=3, walk_length=3)
    layers = adapter_models.model_layers_of_weighted_events(
        spec.nodes, spec.events, event_weights(spec), max_order=3, delta=2
    )
    assert set(layers) == set(setting.orders)
    for order in setting.orders:
        expected = setting.layer(order)
        assert_same(layers[order]["nodes"], expected["nodes"], where=f"order {order}")
        assert set(layers[order]["edges"]) == set(expected["edges"]), f"order {order}"


########################################################################################
# Other ways to build a layer, and views of a layer
########################################################################################


@pytest.mark.parametrize("spec", known("static graph", zoo.static()))
def test_layer_of_static_graph(spec):
    assert_same(adapter_models.layer_of_static_graph(spec), oracle_models.graph_layer(spec, [1] * len(spec.edges)))


@pytest.mark.parametrize("spec", known("weighted static graph", zoo.static()))
def test_layer_of_weighted_static_graph(spec):
    weights = [0.5 + position for position in range(len(spec.edges))]
    assert_same(adapter_models.layer_of_static_graph(spec, weights), oracle_models.graph_layer(spec, weights))


def test_layer_of_node_weights():
    layer = adapter_models.layer_of_node_weights("cab", [3.0, 0.0, 1.5])
    assert_same(layer, {"nodes": [()], "edges": {("c",): 3.0, ("a",): 0.0, ("b",): 1.5}})
    with pytest.raises(ValueError):
        adapter_models.layer_of_node_weights("cab", [3.0, 0.0])


@pytest.mark.parametrize("spec", known("transition probabilities", OBSERVED))
def test_transition_probabilities(spec):
    for setting in settings(spec):
        for order, weighted in itertools.product(setting.orders, (True, False)):
            layer = setting.layer(order)
            values = adapter_models.layer_transition_probabilities(spec, order, weighted, **setting.data_options)
            expected = oracle_models.transition_probabilities(layer, weighted)
            where = f"{setting.options}, order={order}, weighted={weighted}"
            assert set(values) == set(layer["edges"]), where
            assert_same({path: values[path] for path in expected}, expected, SINGLE, where)
            # Undecided: the value for a node whose edges all have weight zero, for example NaN or 0.
            undefined = [value for path, value in values.items() if path not in expected]
            assert all(math.isnan(value) or 0 <= value <= 1 for value in undefined), where


@pytest.mark.parametrize("spec", known("projection", OBSERVED))
def test_projection_onto_first_order_nodes(spec):
    for setting in settings(spec):
        for order, mode in itertools.product(setting.orders[1:], ("last", "first")):
            projection = adapter_models.layer_first_order_projection(spec, order, mode, **setting.data_options)
            expected = oracle_models.first_order_projection(setting.nodes, setting.layer(order), mode)
            assert_same(projection, expected, where=f"{setting.options}, order={order}, mode={mode}")


@pytest.mark.parametrize("spec", known("bipartite pairs", OBSERVED))
def test_bipartite_pairs(spec):
    for setting in settings(spec):
        for order, mode in itertools.product(setting.orders[1:], ("last", "first", "both")):
            pairs = adapter_models.layer_bipartite_pairs(spec, order, mode, **setting.data_options)
            assert_same(pairs, oracle_models.bipartite_pairs(setting.layer(order), mode), where=f"{order}, {mode}")


@pytest.mark.parametrize("spec", known("neural network input", OBSERVED))
def test_neural_network_input(spec):
    # The weights are the numbers of distinct walks for a temporal graph and the edge weights for walks.
    def identity(size: int) -> list[list[int]]:
        return [[int(row == column) for column in range(size)] for row in range(size)]

    for setting in settings(spec):
        order, first, highest = setting.max_order, setting.layer(1), setting.layer(setting.max_order)
        attribute = "distinct_walks" if setting.is_temporal else "edges"
        for mode in ("last", "first", "both"):
            expected = {
                "edges": first[attribute],
                "higher_order_edges": highest[attribute],
                "pairs": oracle_models.bipartite_pairs(highest, mode),
                "features": identity(len(first["nodes"])),
                "higher_order_features": identity(len(highest["nodes"])),
            }
            assert_same(adapter_models.neural_network_input(spec, order, mode, **setting.data_options), expected)


#: Walks over some nodes that the other entries have and some that they lack.
OTHER_WALKS = PathSpec("p_other", tuple("bcxz"), _walks(("bcx", 2), ("zbc", 1), ("cb", 4)))
TEXT_PATHS = [spec for spec in PATHS if all(isinstance(node, str) for node in spec.nodes)]


@pytest.mark.parametrize("spec", known("sum of layers", TEXT_PATHS))
def test_sum_of_higher_order_graphs(spec):
    # Adding the graphs of two sets of walks gives the graph of all walks together.
    nodes, walks = sorted({*spec.nodes, *OTHER_WALKS.nodes}), (*spec.walks, *OTHER_WALKS.walks)
    for order in range(4):
        total = adapter_models.sum_of_layers(spec, OTHER_WALKS, order)
        assert_same(total, oracle_models.path_layer(nodes, walks, order), where=f"order {order}")


#: Entries with a walk of three events for delta = 2, so that no layer up to order 3 is empty.
LONG_WALKS = [zoo.by_name(name) for name in ("t_chain", "t_branch", "t_revisit", "t_self_loop", "t_dense", "t_toy_u")]


@pytest.mark.parametrize("spec", known("sum of temporal layers", LONG_WALKS))
def test_sum_of_layers_of_temporal_graphs(spec):
    # The observations are longer than the lower orders, so weights and numbers of distinct walks differ.
    other, options = zoo.by_name("t_toy"), {"delta": 2, "max_order": 3, "walk_length": 3}
    setting, other_setting = Setting(spec, **options), Setting(other, **options)
    for order, (name, reduce) in itertools.product((1, 2, 3), (("sum", sum), ("max", max))):
        expected = oracle_models.sum_of_layers(setting.layer(order), other_setting.layer(order), reduce)
        total = adapter_models.sum_of_temporal_layers(spec, other, order, name, **options)
        assert_same(total, expected, where=f"order {order}, {name}")


########################################################################################
# Likelihood, evidence and degrees of freedom
########################################################################################


@pytest.mark.parametrize("spec", known("log-likelihood", OBSERVED))
def test_log_likelihood(spec):
    for setting in settings(spec):
        values = adapter_models.model_log_likelihoods(spec, **setting.options)
        assert_same(values, setting.log_likelihoods(), setting.tol, str(setting.options))


@pytest.mark.parametrize("spec", known("log-likelihood of other data", [spec for spec in PATHS if spec.walks]))
def test_log_likelihood_of_other_data(spec):
    # The first walk alone is always possible under the model of all walks, its reversal mostly not.
    walk, weight = spec.walks[0]
    for other_walk in (walk, walk[::-1]):
        other = PathSpec("other", tuple(reversed(spec.nodes)), ((other_walk, weight),))
        values = adapter_models.model_log_likelihoods_of_other_data(spec, other, MAX_ORDER)
        expected = [oracle_models.log_likelihood(other.walks, k, spec.walks) for k in range(MAX_ORDER + 1)]
        assert_same(values, expected, SINGLE)


@pytest.mark.parametrize(
    "spec",
    known("log-likelihood of another walk length", [spec for spec in OBSERVED if isinstance(spec, zoo.TemporalSpec)]),
)
def test_log_likelihood_of_another_walk_length(spec):
    # A model may be asked for the likelihood of longer or shorter walks than it was fitted on. It is
    # -inf if a transition does not occur in the walks of the model, for example at the end of the data.
    for delta, (length, other_length) in itertools.product((1, 2), ((3, 2), (2, 4), (2, 2))):
        setting = Setting(spec, delta=delta, max_order=2, walk_length=length)
        other = Setting(spec, delta=1, max_order=2, walk_length=other_length)
        if not setting.walks or not other.walks:
            continue
        values = adapter_models.model_log_likelihoods_of_other_walk_length(spec, setting.options, other.options)
        expected = [oracle_models.log_likelihood(other.walks, order, setting.walks) for order in range(3)]
        assert_same(values, expected, where=f"{other.options} under {setting.options}")


@pytest.mark.parametrize("spec", known("degrees of freedom", OBSERVED))
def test_degrees_of_freedom(spec):
    for setting, per_history in itertools.product(settings(spec), (True, False)):
        for constraint in (None, complete_graph(spec)):
            expected = setting.parameters(per_history, constraint)
            transitions = constraint.edges if constraint else setting.transitions
            assert expected == [
                oracle_models.degrees_of_freedom_by_matrix(spec.nodes, transitions, order, per_history)
                for order in setting.orders
            ], "the two oracles disagree"
            values = adapter_models.model_degrees_of_freedom(
                spec, per_history=per_history, constraint=constraint, **setting.options
            )
            assert_same(values, expected, where=f"{setting.options}, per_history={per_history}, {constraint}")


@pytest.mark.parametrize("spec", known("default degrees of freedom", OBSERVED))
def test_degrees_of_freedom_of_the_highest_order_by_default(spec):
    for setting in settings(spec):
        value = adapter_models.model_default_degrees_of_freedom(spec, **setting.options)
        assert_same(value, setting.parameters(per_history=True)[-1], where=str(setting.options))


def test_degrees_of_freedom_beyond_64_bits():
    # With n nodes and all n^2 transitions, order k adds n^(k + 1) - n^k, which sums up to n^(K + 1) - 1.
    spec = PathSpec("ten_nodes", tuple("abcdefghij"), _walks(("ab", 1)))
    values = adapter_models.model_degrees_of_freedom(
        spec, max_order=22, per_history=True, constraint=complete_graph(spec)
    )
    assert values == [10 ** (order + 1) - 1 for order in range(23)]


@pytest.mark.parametrize("spec", known("log evidence", OBSERVED))
def test_log_evidence(spec):
    for setting, prior in itertools.product(settings(spec), (1.0, 0.5)):
        for constraint in (None, complete_graph(spec)):
            expected = setting.log_evidences(prior, constraint)
            if all(weight == int(weight) for _, weight in setting.walks):
                transitions = constraint.edges if constraint else setting.transitions
                exact = [
                    oracle_models.evidence_by_urn(spec.nodes, setting.walks, transitions, order, prior)
                    for order in setting.orders
                ]
                logarithms = [math.log(value.numerator) - math.log(value.denominator) for value in exact]
                assert_same(expected, logarithms, where="the two oracles disagree")
            values = adapter_models.model_log_evidences(spec, prior=prior, constraint=constraint, **setting.options)
            assert_same(values, expected, where=f"{setting.options}, prior={prior}, {constraint}")


@pytest.mark.parametrize("spec", known("log Bayes factor", OBSERVED))
def test_log_bayes_factor(spec):
    for setting in settings(spec):
        for constraint, prior in ((None, 1.0), (complete_graph(spec), 0.5)):
            evidence = setting.log_evidences(prior, constraint)
            for low, high in itertools.combinations(setting.orders, 2):
                value = adapter_models.model_log_bayes_factor(
                    spec, low, high, prior, constraint, **setting.data_options
                )
                assert_same(value, evidence[high] - evidence[low], where=f"{setting.options}, {low} and {high}")


########################################################################################
# Selection of the order
########################################################################################


#: Significance thresholds. No p-value of these entries is close to one of them, which
#: `test_likelihood_ratio_test` checks; several are 1/2 up to rounding.
THRESHOLDS = (0.01, 0.3)


@pytest.mark.parametrize("spec", known("likelihood ratio test", OBSERVED))
def test_likelihood_ratio_test(spec):
    for setting in settings(spec):
        likelihood = setting.log_likelihoods()
        for per_history, constraint in ((True, None), (False, None), (True, complete_graph(spec))):
            parameters = setting.parameters(per_history, constraint)
            for low, high in itertools.combinations(setting.orders, 2):
                if parameters[low] == parameters[high]:
                    continue  # see test_likelihood_ratio_test_without_additional_parameters
                expected = oracle_models.p_value(likelihood, parameters, low, high)
                # At x = 0 the chi-squared distribution with one degree of freedom is steep: an error of
                # 1e-12 in x, a few units in the last place, moves the p-value by 1e-6.
                same_likelihood = abs(likelihood[low] - likelihood[high]) < 1e-9
                tol = 1e-5 if same_likelihood else setting.tol
                for threshold in THRESHOLDS:
                    assert abs(expected - threshold) > 1e-4, "rounding would decide"
                    result = adapter_models.model_likelihood_ratio_test(
                        spec, low, high, threshold, per_history, constraint, **setting.data_options
                    )
                    where = f"{setting.options}, orders {low} and {high}, {constraint}, per_history={per_history}"
                    assert_same(result, [expected < threshold, expected], tol, where)


#: Entries for which a higher order has no additional parameter, because every node has at most one
#: possible successor. For p_single_nodes the higher order also has the same likelihood.
DETERMINISTIC = [
    spec
    for spec in OBSERVED
    if spec.name in ("p_chain", "p_repeated", "p_single_nodes", "t_one_event", "t_chain", "t_duplicate")
]


REFUSED = "refused"


def without_parameters(setting: Setting) -> dict[str, dict[tuple[int, int], Any]]:
    """Return the acceptable results of all tests without additional parameters, by definition.

    Undecided: the p-value may be that of a constant, it may always be 1, or the test may be refused
    with a ValueError. NaN is none of them.
    """
    likelihood, pairs = setting.log_likelihoods(), list(itertools.combinations(setting.orders, 2))
    values = {pair: oracle_models.p_values_without_parameters(likelihood, *pair) for pair in pairs}
    names = next(iter(values.values()))
    accepted: dict[str, dict] = {
        name: {pair: [values[pair][name] < 0.01, values[pair][name]] for pair in pairs} for name in names
    }
    return {**accepted, REFUSED: dict.fromkeys(pairs, REFUSED)}


def definitions_in_use(spec: Any, setting: Setting) -> list[str]:
    """Return the definitions that agree with every test without additional parameters."""
    results: dict[tuple[int, int], Any] = {}
    for low, high in itertools.combinations(setting.orders, 2):
        try:
            results[low, high] = adapter_models.model_likelihood_ratio_test(spec, low, high, **setting.data_options)
        except ValueError:
            results[low, high] = REFUSED
    return [name for name, accepted in without_parameters(setting).items() if results == accepted]


@pytest.mark.parametrize("spec", known("test without additional parameters", DETERMINISTIC))
def test_likelihood_ratio_test_without_additional_parameters(spec):
    for setting in settings(spec):
        assert len(set(setting.parameters(per_history=True))) == 1
        assert definitions_in_use(spec, setting), f"{setting.options}: the results agree with no definition"


RULES = ("largest_significant", "dominates_all_lower_orders", "stop_at_first_insignificant")


def order_if_decided(beats: Callable[[int, int], bool | None], max_order: int, rule: str) -> int | None:
    """Return the selected order, or None if it depends on a comparison for which `beats` returns None.

    Accepting an order more never lowers the selected order, so it suffices to try both extremes.
    """
    lowest = oracle_models.selected_order(lambda low, high: beats(low, high) is True, max_order, rule)
    highest = oracle_models.selected_order(lambda low, high: beats(low, high) is not False, max_order, rule)
    return lowest if lowest == highest else None


@pytest.mark.parametrize("spec", known("order by likelihood ratio", OBSERVED))
def test_order_selected_by_likelihood_ratio(spec):
    for setting in settings(spec):
        likelihood = setting.log_likelihoods()
        choices = itertools.product((None, *RULES), (None, THRESHOLDS[1]), (None, False), (None, complete_graph(spec)))
        for rule, threshold, per_history, constraint in choices:
            parameters = setting.parameters(per_history is not False, constraint)

            def beats(low, high, parameters=parameters, limit=threshold or THRESHOLDS[0]):
                if parameters[low] == parameters[high]:
                    return None  # see test_order_selected_without_additional_parameters
                return oracle_models.p_value(likelihood, parameters, low, high) < limit

            expected = order_if_decided(beats, setting.max_order, rule or "largest_significant")
            if expected is None:
                continue
            given = {"rule": rule, "threshold": threshold, "per_history": per_history, "constraint": constraint}
            given = {name: value for name, value in given.items() if value is not None}
            try:
                order = adapter_models.model_selected_order(
                    spec, method="likelihood_ratio", arguments=given, **setting.options
                )
            except ValueError:
                if len(set(parameters)) == len(parameters):
                    raise
                continue  # undecided: a test without additional parameters may be refused
            assert_same(order, expected, where=f"{setting.options}, {given}")


@pytest.mark.parametrize("spec", known("order without additional parameters", DETERMINISTIC))
def test_order_selected_without_additional_parameters(spec):
    # Which order is right depends on the definition of the p-value, see `without_parameters`. The
    # order must be the one that follows from the p-values pathpyG reports.
    for setting in settings(spec):
        orders = {
            name: oracle_models.selected_order(
                lambda low, high, accepted=accepted: accepted[low, high][0], setting.max_order, "largest_significant"
            )
            for name, accepted in without_parameters(setting).items()
            if name != REFUSED
        }
        in_use = definitions_in_use(spec, setting)
        if len(set(orders.values())) > 1:
            assert in_use, f"{setting.options}: the results of the tests agree with no definition"
        try:
            order = adapter_models.model_selected_order(spec, method="likelihood_ratio", **setting.options)
        except ValueError:
            assert REFUSED in in_use, f"{setting.options}: the order is refused, but the tests are not"
            continue
        # If the tests are refused but an order is selected, it is one of those the definitions give.
        names = [name for name in in_use if name != REFUSED] or orders
        assert order in {orders[name] for name in names}, str(setting.options)


@pytest.mark.parametrize("spec", known("order up to a given one", OBSERVED))
def test_order_selected_up_to_a_given_order(spec):
    # The model may hold more orders than are considered.
    for setting in settings(spec):
        likelihood, evidence = setting.log_likelihoods(), setting.log_evidences(prior=1.0)
        parameters = setting.parameters(per_history=True)

        def significant(low, high):
            if parameters[low] == parameters[high]:
                return None  # see test_order_selected_without_additional_parameters
            return oracle_models.p_value(likelihood, parameters, low, high) < THRESHOLDS[0]

        def more_evidence(low, high):
            excess = evidence[high] - evidence[low]
            return None if abs(excess) < 1e-9 else excess > 0  # None: see test_order_with_equal_evidence

        for highest in range(1, setting.max_order):
            for method, beats, rule in (
                ("likelihood_ratio", significant, "largest_significant"),
                ("bayesian", more_evidence, "dominates_all_lower_orders"),
            ):
                expected = order_if_decided(beats, highest, rule)
                if expected is None:
                    continue
                try:
                    order = adapter_models.model_selected_order(
                        spec, method=method, arguments={"highest_order": highest}, **setting.options
                    )
                except ValueError:
                    if method == "bayesian" or len(set(parameters)) == len(parameters):
                        raise
                    continue  # undecided: a test without additional parameters may be refused
                assert_same(order, expected, where=f"{setting.options}, {method}, up to order {highest}")


@pytest.mark.parametrize("spec", known("order by evidence", OBSERVED))
def test_order_selected_by_evidence(spec):
    for setting in settings(spec):
        choices = itertools.product((None, *RULES), (None, 0.5), (None, 1.5), (None, complete_graph(spec)))
        for rule, prior, min_log_factor, constraint in choices:
            evidence = setting.log_evidences(prior or 1.0, constraint)

            def beats(low, high, evidence=evidence, limit=min_log_factor or 0.0):
                excess = evidence[high] - evidence[low] - limit
                return None if abs(excess) < 1e-9 else excess > 0  # None: see test_order_with_equal_evidence

            expected = order_if_decided(beats, setting.max_order, rule or "dominates_all_lower_orders")
            if expected is None:
                continue
            given = {"rule": rule, "prior": prior, "min_log_factor": min_log_factor, "constraint": constraint}
            given = {name: value for name, value in given.items() if value is not None}
            order = adapter_models.model_selected_order(spec, method="bayesian", arguments=given, **setting.options)
            assert_same(order, expected, where=f"{setting.options}, {given}")


#: Whatever the weights of these walks are, orders 2 and 3 describe them equally well.
EQUAL_EVIDENCE = PathSpec("p_equal_evidence", tuple("abcd"), _walks(("abcd", 1), ("abd", 1), ("cbd", 1)))


@pytest.mark.parametrize("spec", known("order with equal evidence", [EQUAL_EVIDENCE]))
def test_order_with_equal_evidence(spec):
    # An order is accepted if its evidence is larger, so of two orders with the same evidence the
    # lower one is selected. The evidences are compared as exact fractions here.
    for weights in itertools.product(range(1, 9), repeat=3):
        weighted = PathSpec(str(weights), spec.nodes, tuple((walk, w) for (walk, _), w in zip(spec.walks, weights)))
        setting = Setting(weighted, max_order=3)
        exact = [
            oracle_models.evidence_by_urn(spec.nodes, weighted.walks, setting.transitions, order, 1)
            for order in setting.orders
        ]
        assert exact[2] == exact[3], "the entry was chosen for this"
        expected = oracle_models.selected_order(
            lambda low, high: exact[high] > exact[low], setting.max_order, "dominates_all_lower_orders"
        )
        assert_same(adapter_models.model_selected_order(weighted, 3, "bayesian"), expected, where=str(weighted))


def test_selected_orders_by_hand():
    # Origin: by hand. In a-c-d and b-c-e, each with weight w, the first order leaves the step after c
    # to chance (1/2). The second order does not, at the price of two parameters: the statistic is
    # 4 w log 2, and for two degrees of freedom P(X > x) = exp(-x / 2), which gives 4^-w.
    second, first = PATHS[1], PATHS[2]
    for spec, weight, expected_order in ((second, 4, 2), (first, 3, 1)):
        assert spec.walks[0][1] == weight
        result = adapter_models.model_likelihood_ratio_test(spec, 1, 2)
        assert_same(result, [expected_order == 2, 4.0**-weight], SINGLE)
        assert adapter_models.model_selected_order(spec, 2, "likelihood_ratio") == expected_order


########################################################################################
# Refused inputs
########################################################################################

CHAIN = PATHS[0]
UNLIKE_CHAIN = PathSpec("other_nodes", tuple("abz"), _walks(("az", 1)))


@pytest.mark.parametrize("spec", known("no likelihood", [PATHS[-1], zoo.by_name("t_gap")]))
def test_no_likelihood_without_observations(spec):
    # The two events of t_gap do not follow each other within delta = 1.
    options = {} if isinstance(spec, PathSpec) else {"delta": 1}
    with pytest.raises(ValueError):
        adapter_models.model_log_likelihoods(spec, max_order=2, **options)
    with pytest.raises(ValueError):
        adapter_models.model_selected_order(spec, 2, "likelihood_ratio", **options)
    # The probability of no data is 1 under every model, so no order beats order 0.
    assert_same(adapter_models.model_log_evidences(spec, max_order=2, prior=1.0, **options), [0.0, 0.0, 0.0])
    assert adapter_models.model_selected_order(spec, 2, "bayesian", **options) == 0


@pytest.mark.parametrize(
    "arguments",
    [
        {"method": "unknown"},
        {"method": "bayesian", "arguments": {"rule": "unknown"}},
        {"method": "bayesian", "arguments": {"threshold": 0.05}},
        {"method": "bayesian", "arguments": {"per_history": True}},
        {"method": "bayesian", "arguments": {"prior": 0.0}},
        {"method": "likelihood_ratio", "arguments": {"prior": 1.0}},
        {"method": "likelihood_ratio", "arguments": {"min_log_factor": 0.0}},
        {"method": "likelihood_ratio", "max_order": 0},
        {"method": "likelihood_ratio", "arguments": {"highest_order": 0}},
        {"method": "likelihood_ratio", "arguments": {"highest_order": 3}},
        {"method": "bayesian", "arguments": {"highest_order": 3}},
        {"method": "likelihood_ratio", "max_order": 3, "cached": False},
        {"method": "likelihood_ratio", "arguments": {"constraint": zoo.by_name("edge_d")}},
        {"method": "likelihood_ratio", "arguments": {"constraint": zoo.by_name("two_sources_d")}},
    ],
    ids=str,
)
def test_order_selection_refuses(arguments):
    with pytest.raises(ValueError):
        adapter_models.model_selected_order(CHAIN, **{"max_order": 2, **arguments})


@pytest.mark.parametrize(
    "call",
    [
        lambda: adapter_models.model_layers(CHAIN, max_order=-1),
        lambda: adapter_models.model_layers(zoo.by_name("t_chain"), max_order=-1),
        lambda: adapter_models.model_layers(zoo.by_name("t_chain"), max_order=2, walk_length=1),
        lambda: adapter_models.model_layers(zoo.by_name("t_chain"), max_order=0, walk_length=0),
        lambda: adapter_models.single_layer(CHAIN, -1),
        lambda: adapter_models.single_layer(zoo.by_name("t_chain"), -1),
        lambda: adapter_models.model_likelihood_ratio_test(CHAIN, 1, 1),
        lambda: adapter_models.model_likelihood_ratio_test(CHAIN, 2, 1),
        lambda: adapter_models.model_log_evidences(CHAIN, max_order=1, prior=-1.0),
        lambda: adapter_models.model_log_likelihoods_of_other_data(CHAIN, UNLIKE_CHAIN, 1),
        lambda: adapter_models.layer_first_order_projection(CHAIN, 0, "last"),
        lambda: adapter_models.layer_first_order_projection(CHAIN, 1, "unknown"),
        lambda: adapter_models.layer_bipartite_pairs(CHAIN, 0, "last"),
        lambda: adapter_models.layer_bipartite_pairs(CHAIN, 1, "unknown"),
        lambda: adapter_models.neural_network_input(CHAIN, 0, "last"),
    ],
    ids=[
        "negative order of walks",
        "negative order of a temporal graph",
        "observations shorter than the order",
        "observations without events",
        "negative order of a single layer of walks",
        "negative order of a single layer of a temporal graph",
        "test of an order against itself",
        "test of an order against a lower one",
        "negative prior",
        "data with unknown nodes",
        "projection of order 0",
        "unknown projection",
        "pairs of order 0",
        "unknown pairs",
        "neural network input of order 0",
    ],
)
def test_refused(call):
    with pytest.raises(ValueError):
        call()


def test_too_many_walks_are_refused():
    # Ten self-loops at each of 160 time stamps have 10^160 walks of 160 events, whose products
    # exceed the range of double precision.
    events = tuple(("a", "a", time) for time in range(160) for _ in range(10))
    spec = zoo.TemporalSpec("many_walks", ("a",), events, True)
    with pytest.raises(ValueError):
        adapter_models.model_layers(spec, max_order=1, walk_length=160)


########################################################################################
# Recorded results of the data in docs/data
########################################################################################

RECORDED = json.loads(record_models.RECORDED.read_text())


@pytest.mark.parametrize("file", known("recorded", record_models.DATA_FILES))
def test_recorded_results(file):
    recorded = dict(RECORDED["data"][file.name])
    assert recorded.pop("settings") == {"delta": file.delta, "max_order": file.max_order}
    assert_same(record_models.results(file), recorded, file.tolerance)


@pytest.mark.parametrize("file", known("recorded, confirmed", record_models.DATA_FILES[1:3]))
def test_recorded_results_are_confirmed_by_the_oracles(file):
    # The script that records the results confirms those of the larger files as well.
    recorded = dict(RECORDED["data"][file.name])
    del recorded["settings"]
    assert_same(recorded, record_models.summary(record_models.expected_results(file)), file.tolerance)


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, _used)
