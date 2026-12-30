"""Names that a graph no longer has raise an AttributeError that says what to write instead."""

from __future__ import annotations

import copy
import os
import pickle
import subprocess
import sys
import traceback
from pathlib import Path

import pytest
import torch

import pathpyG as pp
from pathpyG.core.base_graph import _REMOVED_NAMES

AGGREGATED = "t.to_time_aggregated_graph()"
#: What the text for each removed member of a temporal graph contains.
TEMPORAL = {
    "m": "t.num_events instead, which counts both stored events of an undirected contact",
    "edges": "[(u, v) for u, v, _ in t.temporal_edges]",
    "degrees": f'{AGGREGATED}.degrees(edge_attr="edge_count")',
    "in_degrees": f'{AGGREGATED}.degrees(mode="in", edge_attr="edge_count")',
    "out_degrees": f'{AGGREGATED}.degrees(mode="out", edge_attr="edge_count")',
    "sparse_adj_matrix": f'{AGGREGATED}.sparse_adj_matrix(edge_attr="edge_count")',
    "laplacian": f'{AGGREGATED}.laplacian(edge_attr="edge_count")',
    "transition_probabilities": f'{AGGREGATED}.transition_probabilities(edge_attr="edge_count")',
    "to_weighted_graph": f"{AGGREGATED} instead",
    "to_static_graph": f"{AGGREGATED} instead, and t.get_window(start, end).to_time_aggregated_graph() for a time window.",
    "from_edge_index": "pp.TemporalGraph(Data(edge_index=edge_index, edge_time=times, num_nodes=n))",
    "successors": f"{AGGREGATED}.successors(node)",
    "predecessors": f"{AGGREGATED}.predecessors(node)",
    "is_edge": f"{AGGREGATED}.is_edge(v, w)",
    "get_successors": f"{AGGREGATED}.get_successors(i)",
    "get_predecessors": f"{AGGREGATED}.get_predecessors(i)",
}
EDGES = [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]


class _SpecialGraph(pp.TemporalGraph):
    """A class that a user derives from the temporal graph."""


class _GraphWithDegrees(pp.TemporalGraph):
    """A subclass that defines a removed name again, with an error in it."""

    @property
    def degrees(self):
        return self.data.missing_attribute


def _graphs() -> dict[str, pp.BaseGraph]:
    temporal_graph = pp.TemporalGraph.from_edge_list(EDGES)
    temporal_graph["edge_x"] = torch.arange(3)
    return {
        "Graph": temporal_graph.to_time_aggregated_graph(edge_reduce={"edge_x": "sum"}),
        "TemporalGraph": temporal_graph,
        "EventGraph": pp.EventGraph.from_temporal_graph(temporal_graph),
        "HigherOrderGraph": pp.MultiOrderModel.from_temporal_graph(temporal_graph, max_order=2).layers[2],
    }


def _error(graph, name: str) -> AttributeError:
    with pytest.raises(AttributeError) as error:
        getattr(graph, name)
    return error.value


def test_every_removed_name_is_tested():
    assert set(_REMOVED_NAMES["TemporalGraph"]) == set(TEMPORAL)


@pytest.mark.parametrize("name", TEMPORAL)
def test_removed_name_of_a_temporal_graph(name):
    graph = pp.TemporalGraph.from_edge_list(EDGES)
    error = _error(graph, name)
    text = str(error)
    assert text.startswith(f"TemporalGraph.{name} no longer exists. Use ")
    assert TEMPORAL[name] in text
    assert error.name == name
    # Python adds nothing, such as "Did you mean: 'nodes'?"
    assert "".join(traceback.format_exception(error)).endswith(f"AttributeError: {text}\n")
    assert not hasattr(graph, name)
    assert not hasattr(pp.TemporalGraph, name)
    # the other names are members of the static graph
    assert hasattr(pp.Graph, name) == (name != "to_static_graph")


def test_entry_holds_for_subclasses():
    graph = _SpecialGraph(pp.TemporalGraph.from_edge_list(EDGES).data)
    assert str(_error(graph, "m")).startswith("TemporalGraph.m no longer exists. Use t.num_events")


def test_removed_name_read_from_the_class():
    with pytest.raises(AttributeError, match="^type object 'TemporalGraph' has no attribute 'from_edge_index'"):
        pp.TemporalGraph.from_edge_index


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph", "EventGraph", "HigherOrderGraph"])
def test_unknown_name_gives_the_error_of_python(name):
    graph = _graphs()[name]
    error = _error(graph, "node_attr")
    assert str(error) == f"'{name}' object has no attribute 'node_attr'"
    assert error.name == "node_attr"
    assert error.obj is graph
    if sys.version_info >= (3, 12):
        # before, the module `traceback` did not know the suggestions
        assert "Did you mean: 'node_attrs'" in "".join(traceback.format_exception(error))


def test_error_inside_a_property_is_kept():
    graph = _GraphWithDegrees(pp.TemporalGraph.from_edge_list(EDGES).data)
    assert "missing_attribute" in str(_error(graph, "degrees"))


@pytest.mark.parametrize("name", ["Graph", "TemporalGraph", "EventGraph", "HigherOrderGraph"])
@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, lambda graph: pickle.loads(pickle.dumps(graph))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_copies(name, duplicate):
    graph = _graphs()[name]
    result = duplicate(graph)
    assert type(result) is type(graph)
    assert result.nodes == graph.nodes
    assert str(result) == str(graph)
    assert torch.equal(result.data.edge_index.as_tensor(), graph.data.edge_index.as_tensor())
    assert result.edge_to_index == graph.edge_to_index


def test_type_checkers_report_unknown_names(tmp_path):
    """The method `__getattr__` is hidden from mypy, which would otherwise accept every name."""
    pytest.importorskip("mypy")
    core = Path(pp.__file__).parent / "core"
    code = """
from pathpyG.core.base_graph import BaseGraph
from pathpyG.core.graph import Graph
from pathpyG.core.temporal_graph import TemporalGraph

def names(b: BaseGraph, g: Graph, t: TemporalGraph) -> None:
    b.n, g.m, t.num_events
    b.edges
    g.unknown
    t.m
"""
    path = tmp_path / "names.py"
    path.write_text(code)
    # only these files are read and no other imports, which takes less than a second
    files = [path, *(core / f"{name}.py" for name in ("base_graph", "graph", "temporal_graph"))]
    options = ["--follow-imports=skip", "--ignore-missing-imports", "--config-file=", f"--cache-dir={os.devnull}"]
    result = subprocess.run(
        [sys.executable, "-m", "mypy", *options, *map(str, files)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "MYPYPATH": str(core.parents[1])},
    )
    errors = [line.partition("error: ")[2] for line in result.stdout.splitlines() if "[attr-defined]" in line]
    assert errors == [
        '"BaseGraph" has no attribute "edges"  [attr-defined]',
        '"Graph" has no attribute "unknown"  [attr-defined]',
        '"TemporalGraph" has no attribute "m"  [attr-defined]',
    ], result.stdout + result.stderr


def test_temporal_graph_is_no_static_graph():
    assert not issubclass(pp.TemporalGraph, pp.Graph)
    assert issubclass(pp.EventGraph, pp.Graph) and issubclass(pp.HigherOrderGraph, pp.Graph)
