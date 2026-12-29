"""Benchmarks of the most time-consuming operations.

They are deselected by default. Run them with

    pytest -m benchmark --no-cov
"""

from __future__ import annotations

import pytest
import torch

from pathpyG.algorithms.temporal_generative_models import temporal_clusters
from pathpyG.core.event_graph import EventGraph
from pathpyG.core.graph import Graph
from pathpyG.core.multi_order_model import MultiOrderModel
from pathpyG.io.pandas import read_csv_path_data, read_csv_temporal_graph
from pathpyG.utils import unique_rows

pytestmark = pytest.mark.benchmark

# Data sets with the maximum time difference between two consecutive events of a walk.
TEMPORAL_DATA = [("manufacturing_email", 3600), ("sociopatterns_highschool_2013", 900)]


@pytest.fixture(scope="module", params=TEMPORAL_DATA, ids=lambda data: data[0])
def temporal_data(request):
    name, delta = request.param
    return read_csv_temporal_graph(f"docs/data/{name}.tedges", header=False), delta


@pytest.fixture(scope="module")
def tube_paths():
    return read_csv_path_data("docs/data/tube_paths_train.ngram", weight=True, sep=",")


def test_event_graph(benchmark, temporal_data):
    graph, delta = temporal_data
    benchmark.pedantic(EventGraph.build_edge_index, args=(graph, delta), rounds=5)


def test_temporal_multi_order_model(benchmark, temporal_data):
    graph, delta = temporal_data
    benchmark.pedantic(MultiOrderModel.from_temporal_graph, args=(graph,), kwargs={"delta": delta, "max_order": 4}, rounds=3)


def test_temporal_multi_order_model_of_clusters(benchmark):
    graph = temporal_clusters(seed=0)
    benchmark.pedantic(MultiOrderModel.from_temporal_graph, args=(graph,), kwargs={"delta": 1, "max_order": 5}, rounds=5)


def test_path_multi_order_model(benchmark, tube_paths):
    benchmark.pedantic(MultiOrderModel.from_path_data, args=(tube_paths,), kwargs={"max_order": 10}, rounds=3)


def test_estimate_order(benchmark, tube_paths):
    model = MultiOrderModel.from_path_data(tube_paths, max_order=5)
    benchmark.pedantic(model.estimate_order, kwargs={"max_order": 5}, rounds=3)


def test_graph_creation(benchmark):
    edge_index = torch.randint(100_000, (2, 1_000_000), generator=torch.Generator().manual_seed(0))
    benchmark.pedantic(Graph.from_edge_index, args=(edge_index,), rounds=3)


def test_unique_rows(benchmark):
    rows = torch.randint(300, (5_000_000, 3), generator=torch.Generator().manual_seed(0))
    benchmark.pedantic(unique_rows, args=(rows,), rounds=3)
