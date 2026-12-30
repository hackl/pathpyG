"""Functions for static graphs refuse a temporal graph.

The functions are found by their annotations, so a new function is tested as soon as it exists.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import typing

import pytest

import pathpyG as pp
from pathpyG.algorithms import centrality
from pathpyG.visualisations.network_plot import NetworkPlot

#: Parameters for a static graph that take a temporal graph as well, with the reason.
EXEMPT = {
    "pathpyG.visualisations.layout.layout": "the plots of temporal graphs pass the graph to it",
    "pathpyG.visualisations.plot_function.plot": "it chooses the kind of the plot by the class of the graph",
    "pathpyG.visualisations.network_plot.NetworkPlot.__init__": "it draws the events as edges for `plot`",
    "pathpyG.io.pandas.add_node_attributes": "the nodes of a temporal graph can have attributes",
    "pathpyG.io.pandas.add_edge_attributes": "it takes the times of the events from the table",
    "pathpyG.io.pandas.graph_to_df": "it writes the events without their times",
    "pathpyG.io.sql.write_sql": "it writes the events with their times",
    **dict.fromkeys(
        [
            f"pathpyG.core.multi_order_model.MultiOrderModel.{name}"
            for name in ("degrees_of_freedom", "likelihood_ratio_test", "log_evidence", "bayes_factor", "estimate_order")
        ],
        "`constraint_graph` is an option and no input; which of its edges repeat does not matter",
    ),
}
#: Names that parameters for a graph have. Such a parameter needs an annotation, or the search does not find it.
GRAPH_NAMES = {"g", "g1", "g2", "graph", "network", "temporal_graph", "static_graph"}


def _public_functions():
    """Yield the full name, the class or None, and the function for every public function and method."""
    for info in pkgutil.walk_packages(pp.__path__, "pathpyG."):
        # the backends of the plots are in private packages and get no graph
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        module = importlib.import_module(info.name)
        for name, member in vars(module).items():
            if name.startswith("_") or getattr(member, "__module__", None) != info.name:
                continue
            if inspect.isfunction(member):
                yield f"{info.name}.{name}", None, member
            elif inspect.isclass(member):
                for key, attribute in vars(member).items():
                    function = getattr(attribute, "__func__", attribute)
                    if inspect.isfunction(function) and (key == "__init__" or not key.startswith("_")):
                        yield f"{info.name}.{name}.{key}", member, function


def _is_static_graph(annotation) -> bool:
    """Return whether the annotation names `Graph`, alone or as one of several types, and no other kind of graph."""
    types = typing.get_args(annotation) or (annotation,)
    return pp.Graph in types and not {pp.TemporalGraph, pp.BaseGraph} & set(types)


def _parameters_for_static_graphs():
    # some modules import these names only for type checkers
    names = {"Self": typing.Any, "Graph": pp.Graph, "TemporalGraph": pp.TemporalGraph}
    return [
        (name, owner, function, parameter)
        for name, owner, function in _public_functions()
        for parameter, annotation in typing.get_type_hints(function, localns=names).items()
        if parameter != "return" and _is_static_graph(annotation)
    ]


FOUND = _parameters_for_static_graphs()


@pytest.fixture
def temporal_graph() -> pp.TemporalGraph:
    return pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3), ("a", "b", 4)])


def _assert_refused(function_name: str, call) -> None:
    with pytest.raises(TypeError) as error:
        call()
    text = str(error.value)
    assert text.startswith(f"{function_name}() needs a static graph and not a TemporalGraph")
    for part in ("to_time_aggregated_graph()", "one edge per pair of nodes", "edge_count holds the number of events"):
        assert part in text


@pytest.mark.parametrize(
    "name, owner, function, parameter",
    [pytest.param(*found, id=f"{found[0]}-{found[3]}") for found in FOUND if found[0] not in EXEMPT],
)
def test_temporal_graph_is_refused(name, owner, function, parameter, temporal_graph):
    # the graph is checked first, so the other arguments do not matter
    arguments = {
        key: None for key, value in inspect.signature(function).parameters.items() if value.default is value.empty
    }
    if owner is not None:
        first = next(iter(arguments))
        static_graph = pp.Graph.from_edge_list([("a", "b")])
        arguments[first] = {"cls": owner, "self": pp.HigherOrderGraph.from_graph(static_graph)}[first]
    arguments[parameter] = temporal_graph
    called = name.rsplit(".", 1)[-1] if owner is None else f"{owner.__name__}.{function.__name__}"
    _assert_refused(called, lambda: function(**arguments))


def test_search_finds_the_functions():
    """The search is not empty by mistake, and every exempt function exists."""
    names = {name for name, *_ in FOUND}
    assert set(EXEMPT) <= names
    assert {
        "pathpyG.algorithms.centrality.betweenness_centrality",
        "pathpyG.algorithms.components.connected_components",
        "pathpyG.algorithms.generative_models.erdos_renyi_gnp_likelihood",
        "pathpyG.algorithms.shortest_paths.diameter",
        "pathpyG.algorithms.weisfeiler_leman.WeisfeilerLeman_test",
        "pathpyG.core.higher_order_graph.HigherOrderGraph.from_graph",
        "pathpyG.core.higher_order_graph.HigherOrderGraph.bipartite_edge_index",
        "pathpyG.statistics.clustering.closed_triads",
        "pathpyG.statistics.degrees.mean_degree",
        "pathpyG.statistics.node_similarities.katz_index",
    } <= names


def test_parameters_for_graphs_have_an_annotation():
    missing = [
        f"{name}({key})"
        for name, _, function in _public_functions()
        for key, value in inspect.signature(function).parameters.items()
        if key in GRAPH_NAMES and value.annotation is value.empty
    ]
    assert missing == []


@pytest.mark.parametrize("name", ["degree_centrality", "closeness_centrality", "katz_centrality"])
def test_centralities_of_networkx_refuse_a_temporal_graph(name, temporal_graph):
    _assert_refused(name, lambda: getattr(centrality, name)(temporal_graph))


def test_sum_with_a_temporal_graph_is_refused(temporal_graph):
    _assert_refused("Graph.__add__", lambda: temporal_graph.to_static_graph() + temporal_graph)


def test_other_kinds_of_static_graphs_are_accepted(temporal_graph):
    event_graph = pp.EventGraph.from_temporal_graph(temporal_graph)
    second_order = pp.MultiOrderModel.from_temporal_graph(temporal_graph, max_order=2).layers[2]
    for graph in (temporal_graph.to_static_graph(), event_graph, second_order):
        assert pp.statistics.degree_sequence(graph).size(0) == graph.n


def test_constraint_graph_can_be_a_temporal_graph(temporal_graph):
    """The exempt methods of `MultiOrderModel` give the same result as for the static graph of the events."""
    paths = pp.PathData(temporal_graph.mapping)
    paths.append_walks([("a", "b", "c"), ("b", "c", "a"), ("c", "a", "b")], weights=[3.0, 2.0, 4.0])
    model = pp.MultiOrderModel.from_path_data(paths, max_order=2)
    # this graph has an edge that no path uses, so it changes the results
    temporal_graph = temporal_graph + pp.TemporalGraph.from_edge_list([("b", "a", 5)])

    def results(graph):
        return [
            model.degrees_of_freedom(max_order=2, constraint_graph=graph),
            model.log_evidence(max_order=2, constraint_graph=graph),
            model.likelihood_ratio_test(null_max_order=1, max_order=2, constraint_graph=graph),
            model.bayes_factor(null_max_order=1, max_order=2, constraint_graph=graph),
            model.estimate_order(max_order=2, constraint_graph=graph),
        ]

    assert results(temporal_graph) == results(temporal_graph.to_static_graph())
    assert results(temporal_graph) != results(None)


def test_layout_and_plots_accept_a_temporal_graph(temporal_graph, tmp_path):
    assert set(pp.layout(temporal_graph, layout="spring", seed=1)) == {"a", "b", "c"}
    assert len(NetworkPlot(temporal_graph).data["edges"]) > 0
    path = tmp_path / "graph.html"
    pp.plot(temporal_graph, kind="static", backend="d3js", filename=str(path))
    assert path.exists()
