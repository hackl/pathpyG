"""This module contains fixtures for testing the io module of pathpyG."""

import io
import json
import zipfile

import pytest

from pathpyG import Graph, TemporalGraph


@pytest.fixture
def backward_idx() -> list[int]:
    """Return a backward index."""
    return [2, 1, 0]


@pytest.fixture
def simple_graph() -> Graph:
    """Return a simple directed graph."""
    return Graph.from_edge_list([("a", "b"), ("b", "c"), ("a", "c")])


@pytest.fixture
def simple_temporal_graph() -> TemporalGraph:
    """Return a simple temporal graph."""
    tedges = [("a", "b", 1), ("b", "c", 5), ("c", "d", 9), ("c", "e", 9)]
    return TemporalGraph.from_edge_list(tedges)


@pytest.fixture
def netzschleuder(monkeypatch):
    """Return a function that lets the readers find a data set called `data` without a network."""

    def store(edges: str, nodes: str, is_directed: bool = True) -> None:
        num_nodes = len(nodes.strip().splitlines()) - 1
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as files:
            files.writestr("edges.csv", edges)
            files.writestr("nodes.csv", nodes)
        record = {"analyses": {"is_directed": is_directed, "num_vertices": num_nodes}}
        answers = {"/api/net/data": json.dumps(record).encode(), "/net/data/files/data.csv.zip": archive.getvalue()}
        monkeypatch.setattr(
            "urllib.request.urlopen", lambda url: io.BytesIO(answers[url.removeprefix("https://networks.skewed.de")])
        )

    return store
