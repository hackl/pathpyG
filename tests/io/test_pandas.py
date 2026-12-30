"""This module tests high-level functions of the pandas module."""

# pylint: disable=missing-function-docstring

import sqlite3
from contextlib import closing
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from pathpyG import BaseGraph, EventGraph, Graph, HigherOrderGraph, IndexMap, TemporalGraph
from pathpyG.io.pandas import (
    _integer_re,
    _iterable_re,
    _number_re,
    _parse_df_column,
    _parse_timestamp,
    add_edge_attributes,
    add_node_attributes,
    df_to_graph,
    df_to_temporal_graph,
    graph_to_df,
    read_csv_graph,
    read_csv_path_data,
    read_csv_temporal_graph,
    temporal_graph_to_df,
    write_csv,
)
from pathpyG.io.sql import read_sql


def _edges(g: BaseGraph) -> list[tuple]:
    """Return source and target of every stored edge or event."""
    return [(v, w) for v, w, _ in g.temporal_edges] if isinstance(g, TemporalGraph) else g.edges


def test_iterable_regex():
    assert _iterable_re.match("[1, 2, 3]")
    assert _iterable_re.match("(1, 2, 3)")
    assert not _iterable_re.match("{1, 2, 3}")
    assert not _iterable_re.match("1, 2, 3")
    assert not _iterable_re.match("1, 2, 3]")
    assert not _iterable_re.match("(1, 2, 3")
    assert _iterable_re.match("[[1, 2], [3, 4]]")


def test_number_regex():
    assert _number_re.match("1")
    assert _number_re.match("1.0")
    assert _number_re.match("1.0e10")
    assert not _number_re.match("1,000")
    assert not _number_re.match("one")
    assert not _number_re.match("1.0.0")


def test_integer_regex():
    assert _integer_re.match("1")
    assert _integer_re.match("1000")
    assert not _integer_re.match("1.0")
    assert not _integer_re.match("1.0e10")
    assert not _integer_re.match("1,000")
    assert not _integer_re.match("one")
    assert not _integer_re.match("1.0.0")


def test_parse_timestamp_object_string():
    df = pd.DataFrame({"t": ["2023-01-01 12:00:00", "2023-01-01 13:00:00"]})
    _parse_timestamp(df)
    # Should be int64 after conversion
    assert np.issubdtype(df["t"].dtype, np.integer)
    assert df["t"].iloc[1] > df["t"].iloc[0]


def test_parse_timestamp_object_string_with_format():
    df = pd.DataFrame({"t": ["01/01/2023 12:00", "01/01/2023 13:00"]})
    _parse_timestamp(df, timestamp_format="%d/%m/%Y %H:%M")
    assert np.issubdtype(df["t"].dtype, np.integer)
    assert df["t"].iloc[1] > df["t"].iloc[0]


def test_parse_timestamp_int64():
    df = pd.DataFrame({"t": [1000, 2000, 3000]})
    _parse_timestamp(df)
    assert np.all(df["t"] == np.array([1000, 2000, 3000]))


def test_parse_timestamp_float64():
    df = pd.DataFrame({"t": [1000.0, 2000.0, 3000.0]})
    _parse_timestamp(df)
    assert np.all(df["t"] == np.array([1000.0, 2000.0, 3000.0]))


def test_parse_timestamp_datetime64():
    df = pd.DataFrame({"t": pd.to_datetime(["2023-01-01", "2023-01-02"])})
    _parse_timestamp(df)
    assert np.issubdtype(df["t"].dtype, np.integer)
    assert df["t"].iloc[1] > df["t"].iloc[0]


def test_parse_timestamp_rescale():
    df = pd.DataFrame({"t": ["2023-01-01 12:00:00", "2023-01-01 13:00:00"]})
    _parse_timestamp(df, time_rescale=60)  # convert to minutes
    # one hour apart
    assert np.all(df["t"].diff().dropna() == 60)


def test_parse_timestamp_invalid_type():
    df = pd.DataFrame({"t": [None, None]})
    with pytest.raises(ValueError, match="Column `t` must be of type"):
        _parse_timestamp(df)


def test_parse_df_column_numeric(backward_idx):
    df = pd.DataFrame({"attr": [1, 2, 3]})
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]))
    _parse_df_column(df, data, "attr")
    assert torch.equal(data["attr"], torch.tensor([1, 2, 3]))

    df = pd.DataFrame({"attr": ["1", "2", "3"]})
    _parse_df_column(df, data, "attr", prefix="edge_")
    assert torch.equal(data["edge_attr"], torch.tensor([1, 2, 3], device=data.edge_index.device))

    _parse_df_column(df, data, "attr", prefix="node_", idx=backward_idx)
    expected_idx = torch.tensor([3, 2, 1])
    assert torch.equal(data["node_attr"], expected_idx)


def test_parse_df_column_float(backward_idx):
    df = pd.DataFrame({"attr": [1.1, 2.2, 3.3]})
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]))
    _parse_df_column(df, data, "attr")
    assert torch.allclose(data["attr"], torch.tensor([1.1, 2.2, 3.3], dtype=torch.double))

    df = pd.DataFrame({"attr": ["1.1", "2.2", "3.3"]})
    _parse_df_column(df, data, "attr", prefix="node_")
    assert torch.allclose(
        data["node_attr"], torch.tensor([1.1, 2.2, 3.3], dtype=torch.double, device=data.edge_index.device)
    )

    _parse_df_column(df, data, "attr", prefix="edge_", idx=backward_idx)
    expected_idx = torch.tensor([3.3, 2.2, 1.1], dtype=torch.double)
    assert torch.allclose(data["edge_attr"], expected_idx)


def test_parse_df_column_iterable(backward_idx):
    df = pd.DataFrame({"attr": [[1, 2], [3, 4], [5, 6]]})
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]))
    _parse_df_column(df, data, "attr")
    expected = torch.tensor([[1, 2], [3, 4], [5, 6]])
    assert torch.equal(data["attr"], expected)

    df = pd.DataFrame({"attr": ["[1, 2]", "[3, 4]", "[5, 6]"]})
    _parse_df_column(df, data, "attr", prefix="edge_")
    assert torch.equal(data["edge_attr"], expected)

    df = pd.DataFrame({"attr": [(1, 2), (3, 4), (5, 6)]})
    _parse_df_column(df, data, "attr", prefix="node_", idx=backward_idx)
    expected_idx = torch.tensor([[5, 6], [3, 4], [1, 2]])
    assert torch.equal(data["node_attr"], expected_idx)


def test_parse_df_column_string(backward_idx):
    df = pd.DataFrame({"attr": ["foo", "bar", "baz"]})
    data = Data(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]))
    _parse_df_column(df, data, "attr")
    assert np.array_equal(data["attr"], np.array(["foo", "bar", "baz"]))

    _parse_df_column(df, data, "attr", prefix="edge_", idx=backward_idx)
    expected_idx = np.array(["baz", "bar", "foo"])
    assert np.array_equal(data["edge_attr"], expected_idx)


def test_df_to_graph():
    df_graph = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"]})
    g = df_to_graph(df_graph)
    assert g.n == 3
    assert g.m == 3

    df_graph_attribute = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"], "edge_weight": [2.0, 1.0, 42.0]})
    g = df_to_graph(df_graph_attribute)
    assert g.n == 3
    assert g.m == 3
    assert "edge_weight" in g.edge_attrs()
    assert torch.equal(g.data.edge_weight, torch.tensor([2.0, 1.0, 42.0]))

    df_graph_attribute_no_header = pd.DataFrame([["a", "b", 2.0], ["b", "c", 1.0], ["c", "a", 42.0]])
    g = df_to_graph(df_graph_attribute_no_header)
    assert g.n == 3
    assert g.m == 3
    assert "edge_attr_0" in g.edge_attrs()
    assert torch.equal(g.data.edge_attr_0, torch.tensor([2.0, 1.0, 42.0]))

    df_graph_with_multi_edges = pd.DataFrame(
        {"v": ["a", "b", "c", "a"], "w": ["b", "c", "a", "b"], "edge_weight": [2.0, 1.0, 42.0, 3.0]}
    )
    g = df_to_graph(df_graph_with_multi_edges, multiedges=False)
    assert g.n == 3
    assert g.m == 3

    g = df_to_graph(df_graph_with_multi_edges, multiedges=True)
    assert g.n == 3
    assert g.m == 4

    df_graph_with_string_attr = pd.DataFrame(
        {"v": ["a", "b", "c"], "w": ["b", "c", "a"], "edge_weight": ["a", "b", "c"]}
    )
    g = df_to_graph(df_graph_with_string_attr, is_undirected=True)
    assert g.n == 3
    assert g.m == 3


def test_add_node_attributes_by_name(simple_graph):
    df = pd.DataFrame({"v": ["b", "a", "c"], "x": [2, 1, 3], "node_y": [0.2, 0.1, 0.3]})
    add_node_attributes(df, simple_graph)
    assert torch.equal(simple_graph.data["node_x"], torch.tensor([1, 2, 3]))
    assert torch.allclose(simple_graph.data["node_y"], torch.tensor([0.1, 0.2, 0.3], dtype=torch.double))


def test_add_node_attributes_by_index(simple_graph):
    df = pd.DataFrame({"index": [1, 0, 2], "x": [20, 10, 30]})
    add_node_attributes(df, simple_graph)
    assert torch.equal(simple_graph.data["node_x"], torch.tensor([10, 20, 30]))


def test_duplicate_node_attribute_raises(simple_graph):
    df = pd.DataFrame(
        {
            "v": ["a", "a", "b", "c"],
            "x": [1, 2, 3, 4],
        }
    )
    with pytest.raises(ValueError, match="multiple attribute values for single node"):
        add_node_attributes(df, simple_graph)


def test_mismatch_nodes_raises(simple_graph):
    df = pd.DataFrame({"v": ["a", "b", "d"], "x": [1, 2, 3]})
    with pytest.raises(ValueError, match="Mismatch between nodes"):
        add_node_attributes(df, simple_graph)


def test_missing_v_and_index_raises(simple_graph):
    df = pd.DataFrame({"foo": [1, 2, 3], "bar": [4, 5, 6]})
    with pytest.raises(ValueError, match="must either have `index` or `v` column"):
        add_node_attributes(df, simple_graph)


def test_add_edge_attributes_basic(simple_graph):
    df = pd.DataFrame({"v": ["a", "b", "a"], "w": ["b", "c", "c"], "weight": [1, 3, 2]})
    add_edge_attributes(df, simple_graph)
    assert torch.allclose(simple_graph.data["edge_weight"], torch.tensor([1, 2, 3]))


def test_add_edge_attributes_with_prefix(simple_graph):
    df = pd.DataFrame({"v": ["a", "b", "a"], "w": ["b", "c", "c"], "edge_score": [5, 6, 7]})
    add_edge_attributes(df, simple_graph)
    assert torch.equal(simple_graph.data["edge_score"], torch.tensor([5, 7, 6]))


def test_add_edge_attributes_missing_edge_raises(simple_graph):
    df = pd.DataFrame(
        {"v": ["a", "x", "a"], "w": ["b", "c", "c"], "weight": [1.0, 2.0, 3.0]}  # "x" does not exist in graph
    )
    with pytest.raises(ValueError, match="Please ensure all nodes in the DataFrame are present in the graph."):
        add_edge_attributes(df, simple_graph)

    df = pd.DataFrame(
        {"v": ["a", "b", "a"], "w": ["a", "c", "c"], "weight": [1.0, 2.0, 3.0]}  # edge "a -> a" does not exist in graph
    )
    with pytest.raises(ValueError, match="does not exist in the graph"):
        add_edge_attributes(df, simple_graph)


def test_add_edge_attributes_temporal(simple_temporal_graph):
    df = pd.DataFrame({"v": ["a", "b", "c", "c"], "w": ["b", "c", "e", "d"], "t": [1, 5, 9, 9], "weight": [1, 2, 4, 3]})
    add_edge_attributes(df, simple_temporal_graph, time_attr="t")
    assert torch.allclose(simple_temporal_graph.data["edge_weight"], torch.tensor([1, 2, 3, 4]))


def test_add_edge_attributes_temporal_to_few_edges(simple_temporal_graph):
    df = pd.DataFrame({"v": ["a"], "w": ["b"], "t": [99], "weight": [1.0]})  # No such temporal edge
    with pytest.raises(ValueError, match="Please ensure the DataFrame matches the number of edges in the graph"):
        add_edge_attributes(df, simple_temporal_graph, time_attr="t")


def test_add_edge_attributes_temporal_missing_raises(simple_temporal_graph):
    df = pd.DataFrame(
        {
            "v": ["a", "b", "c", "c"],
            "w": ["b", "c", "d", "e"],
            "t": [1, 5, 9, 10],  # Time "10" does not exist in the graph
            "weight": [1.0, 2.0, 3.0, 4.0],
        }
    )
    with pytest.raises(ValueError, match="does not exist at time"):
        add_edge_attributes(df, simple_temporal_graph, time_attr="t")


def test_df_to_temporal_graph_basic():
    df = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"], "t": [1, 2, 3]})
    g = df_to_temporal_graph(df)
    assert g.n == 3
    assert g.num_events == 3
    assert torch.equal(g.data.edge_time, torch.tensor([1, 2, 3]))


def test_df_to_temporal_graph_with_edge_attr():
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": [20, 10], "weight": [2.0, 1.0]})
    g = df_to_temporal_graph(df)
    assert hasattr(g.data, "edge_weight")
    # edge weights should be in the same order as edges (sorted by time)
    assert torch.allclose(g.data.edge_weight, torch.tensor([1.0, 2.0], dtype=torch.double))


def test_df_to_temporal_graph_multiedges_false_removes_duplicates():
    df = pd.DataFrame({"v": ["a", "a", "b"], "w": ["b", "b", "c"], "t": [1, 1, 2]})
    g = df_to_temporal_graph(df, multiedges=False)
    assert g.num_events == 2  # duplicate (a, b, 1) should be removed


def test_df_to_temporal_graph_multiedges_true_keeps_duplicates():
    df = pd.DataFrame({"v": ["a", "a", "b"], "w": ["b", "b", "c"], "t": [1, 1, 2]})
    g = df_to_temporal_graph(df, multiedges=True)
    assert g.num_events == 3  # duplicate (a, b, 1) is kept


def test_df_to_temporal_graph_no_header():
    df = pd.DataFrame([["a", "b", 1], ["b", "c", 2], ["c", "a", 3], ["a", "b", 4]])
    g = df_to_temporal_graph(df)
    assert g.n == 3
    assert g.num_events == 4


def test_df_to_temporal_graph_time_rescale():
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": [1000, 2000]})
    g = df_to_temporal_graph(df, time_rescale=1000)
    print(g.data.edge_time)
    assert torch.equal(g.data.edge_time, torch.tensor([1, 2]))


def test_df_to_temporal_graph_with_extra_edge_attrs():
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": [1, 2], "foo": [10, 20], "edge_bar": [0.1, 0.2]})
    g = df_to_temporal_graph(df)
    assert hasattr(g.data, "edge_foo")
    assert hasattr(g.data, "edge_bar")
    assert torch.equal(g.data.edge_foo, torch.tensor([10, 20]))
    assert torch.allclose(g.data.edge_bar, torch.tensor([0.1, 0.2], dtype=torch.double))


def test_graph_to_df_basic(simple_graph):
    df = graph_to_df(simple_graph)
    assert set(df.columns) == {"v", "w"}
    assert len(df) == 3
    assert set(df["v"]) == {"a", "b"}
    assert set(df["w"]) == {"b", "c"}


def test_graph_to_df_with_edge_attr(simple_graph):
    simple_graph.data.edge_weight = torch.tensor([1.0, 2.0, 3.0])
    df = graph_to_df(simple_graph)
    assert "edge_weight" in df.columns
    assert list(df["edge_weight"]) == [1.0, 2.0, 3.0]


def test_graph_to_df_node_indices(simple_graph):
    df = graph_to_df(simple_graph, node_indices=True)
    assert set(df.columns) == {"v", "w"}
    assert set(df["v"]) == {0, 1}
    assert set(df["w"]) == {1, 2}


def test_graph_to_df_with_multiple_edge_attrs(simple_graph):
    simple_graph.data.edge_weight = torch.tensor([1.0, 2.0, 3.0])
    simple_graph.data.edge_label = torch.tensor([0, 1, 2])
    df = graph_to_df(simple_graph)
    assert "edge_weight" in df.columns
    assert "edge_label" in df.columns
    assert list(df["edge_label"]) == [0, 1, 2]


def test_to_df_with_multi_column_edge_attr(simple_graph, simple_temporal_graph):
    # attributes with several values per edge become lists, and plain lists are accepted as attributes
    for g, to_df in ((simple_graph, graph_to_df), (simple_temporal_graph, temporal_graph_to_df)):
        values = [[i, i + 1] for i in range(g.data.num_edges)]
        g.data["edge_vec"] = torch.tensor(values)
        g.data["edge_list"] = list(range(g.data.num_edges))
        df = to_df(g)
        assert df["edge_vec"].tolist() == values
        assert df["edge_list"].tolist() == list(range(g.data.num_edges))


def test_temporal_graph_to_df_basic(simple_temporal_graph):
    df = temporal_graph_to_df(simple_temporal_graph)
    assert set(df.columns) == {"v", "w", "t"}
    assert len(df) == 4
    assert set(df["v"]) == {"a", "b", "c"}
    assert set(df["w"]) == {"b", "c", "d", "e"}
    assert set(df["t"]) == {1, 5, 9}


def test_temporal_graph_to_df_with_edge_attr(simple_temporal_graph):
    simple_temporal_graph.data.edge_weight = torch.tensor([1.0, 2.0, 3.0, 4.0])
    df = temporal_graph_to_df(simple_temporal_graph)
    assert "edge_weight" in df.columns
    assert list(df["edge_weight"]) == [1.0, 2.0, 3.0, 4.0]


def test_temporal_graph_to_df_node_indices(simple_temporal_graph):
    df = temporal_graph_to_df(simple_temporal_graph, node_indices=True)
    assert set(df.columns) == {"v", "w", "t"}
    assert set(df["v"]) == {0, 1, 2}
    assert set(df["w"]) == {1, 2, 3, 4}
    assert set(df["t"]) == {1, 5, 9}


def test_temporal_graph_to_df_with_multiple_edge_attrs(simple_temporal_graph):
    simple_temporal_graph.data.edge_weight = torch.tensor([1.0, 2.0, 3.0, 4.0])
    simple_temporal_graph.data.edge_label = torch.tensor([0, 1, 0, 1])
    df = temporal_graph_to_df(simple_temporal_graph)
    assert "edge_weight" in df.columns
    assert "edge_label" in df.columns
    assert list(df["edge_label"]) == [0, 1, 0, 1]


def test_read_csv_graph_basic(tmp_path):
    # Create a simple CSV file
    csv_path = tmp_path / "graph.csv"
    df = pd.DataFrame({"v": ["a", "b", "a"], "w": ["b", "c", "c"]})
    df.to_csv(csv_path, index=False)
    g = read_csv_graph(str(csv_path))
    assert isinstance(g, Graph)
    assert g.n == 3
    assert g.m == 3
    assert set(g.nodes) == {"a", "b", "c"}


def test_read_csv_graph_with_edge_attr(tmp_path):
    csv_path = tmp_path / "graph_attr.csv"
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "edge_weight": [1.0, 2.0]})
    df.to_csv(csv_path, index=False)
    g = read_csv_graph(str(csv_path))
    assert hasattr(g.data, "edge_weight")
    assert torch.allclose(g.data.edge_weight, torch.tensor([1.0, 2.0], dtype=torch.double))


def test_read_csv_graph_no_header(tmp_path):
    csv_path = tmp_path / "graph_noheader.csv"
    df = pd.DataFrame([["a", "b"], ["b", "c"], ["a", "c"]])
    df.to_csv(csv_path, index=False, header=False)
    g = read_csv_graph(str(csv_path), header=False)
    assert g.n == 3
    assert g.m == 3
    assert set(g.nodes) == {"a", "b", "c"}


def test_read_csv_graph_multiedges(tmp_path):
    csv_path = tmp_path / "graph_multi.csv"
    df = pd.DataFrame({"v": ["a", "a", "b"], "w": ["b", "b", "c"]})
    df.to_csv(csv_path, index=False)
    g = read_csv_graph(str(csv_path), multiedges=False)
    assert g.m == 2  # duplicate (a, b) should be removed
    g2 = read_csv_graph(str(csv_path), multiedges=True)
    assert g2.m == 3  # all edges kept


def test_read_csv_temporal_graph_basic(tmp_path):
    csv_path = tmp_path / "temporal_graph.csv"
    df = pd.DataFrame({"v": ["a", "b", "c", "c"], "w": ["b", "c", "d", "e"], "t": [1, 5, 9, 9]})
    df.to_csv(csv_path, index=False)
    g = read_csv_temporal_graph(str(csv_path))
    assert isinstance(g, TemporalGraph)
    assert g.n == 5
    assert g.num_events == 4
    assert set(g.nodes) == {"a", "b", "c", "d", "e"}
    assert set(g.data.edge_time.tolist()) == {0, 4, 8, 8} or set(g.data.edge_time.tolist()) == {1, 5, 9}


def test_read_csv_temporal_graph_with_edge_attr(tmp_path):
    csv_path = tmp_path / "temporal_graph_attr.csv"
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": [1, 2], "edge_weight": [1.0, 2.0]})
    df.to_csv(csv_path, index=False)
    g = read_csv_temporal_graph(str(csv_path))
    assert hasattr(g.data, "edge_weight")
    assert torch.allclose(g.data.edge_weight, torch.tensor([1.0, 2.0], dtype=torch.double))


def test_read_csv_temporal_graph_no_header(tmp_path):
    csv_path = tmp_path / "temporal_graph_noheader.csv"
    df = pd.DataFrame([["a", "b", 1], ["b", "c", 2], ["c", "d", 3]])
    df.to_csv(csv_path, index=False, header=False)
    g = read_csv_temporal_graph(str(csv_path), header=False)
    assert g.n == 4
    assert g.num_events == 3
    assert set(g.nodes) == {"a", "b", "c", "d"}


def test_read_csv_temporal_graph_time_rescale(tmp_path):
    csv_path = tmp_path / "temporal_graph_rescale.csv"
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": [1000, 2000]})
    df.to_csv(csv_path, index=False)
    g = read_csv_temporal_graph(str(csv_path), time_rescale=1000)
    assert torch.equal(g.data.edge_time, torch.tensor([1, 2]))


def test_write_csv_graph_and_read(tmp_path, simple_graph):
    # Create a simple graph
    simple_graph.data.edge_weight = torch.tensor([1.0, 2.0, 3.0])
    csv_path = tmp_path / "graph.csv"
    write_csv(simple_graph, path_or_buf=csv_path)
    # Read back and check content
    df = pd.read_csv(csv_path)
    assert set(df.columns) == {"v", "w", "edge_weight"}
    assert len(df) == 3
    assert set(df["v"]) == {"a", "b"}
    assert set(df["w"]) == {"b", "c"}
    assert list(df["edge_weight"]) == [1.0, 2.0, 3.0]


def test_write_csv_temporal_graph_and_read(tmp_path, simple_temporal_graph):
    simple_temporal_graph.data.edge_weight = torch.tensor([1.0, 2.0, 3.0, 4.0])
    csv_path = tmp_path / "temporal_graph.csv"
    write_csv(simple_temporal_graph, path_or_buf=csv_path)
    df = pd.read_csv(csv_path)
    assert set(df.columns) == {"v", "w", "t", "edge_weight"}
    assert len(df) == 4
    assert set(df["v"]) == {"a", "b", "c"}
    assert set(df["w"]) == {"b", "c", "d", "e"}
    assert set(df["t"]) == {1, 5, 9}
    assert list(df["edge_weight"]) == [1.0, 2.0, 3.0, 4.0]


def test_write_csv_with_node_indices(tmp_path, simple_graph):
    csv_path = tmp_path / "graph_indices.csv"
    write_csv(simple_graph, node_indices=True, path_or_buf=csv_path)
    df = pd.read_csv(csv_path)
    assert set(df.columns) == {"v", "w"}
    assert set(df["v"]) == {0, 1}
    assert set(df["w"]) == {1, 2}


def test_read_csv_path_data(tmp_path):
    # write sample ngram without weights
    test_path = tmp_path / 'test_no_weights.ngram'
    with open(test_path, 'w') as f:
        f.writelines(['a,b,c\n', 'a,b\n', 'x,y\n', 'x\n', 'a,x,z\n'])
    paths = read_csv_path_data(path_or_buf=test_path, sep=',', weight=False)
    print(paths)
    assert paths.num_paths == 5
    assert paths.data.dag_weight.sum().item() == 5.0
    assert paths.get_walk(0) == ('a', 'b', 'c')

    # write sample ngram with weights
    test_path = tmp_path / 'test_weights.ngram'
    with open(test_path, 'w') as f:
        f.writelines(['a,b,c,2\n', 'a,b,4\n', 'x,y,6\n', 'x,8\n', 'a,x,z,14\n'])

    paths = read_csv_path_data(path_or_buf=test_path, sep=',', weight=True)
    assert paths.num_paths == 5
    assert paths.data.dag_weight.sum().item() == 34.0
    assert paths.get_walk(0) == ('a', 'b', 'c')


@pytest.mark.parametrize(
    "times",
    [[50, 100], [0.5, 1.5], ["2024-01-01 00:00:00", "2024-01-01 00:10:00"], pd.to_datetime(["2024-01-01", "2024-01-02"])],
    ids=["integers", "decimals", "text", "dates"],
)
def test_df_to_temporal_graph_leaves_the_data_frame_unchanged(times):
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": times, "weight": [1, 2]}, index=[7, 3])
    original = df.copy()
    first, second = (df_to_temporal_graph(df, time_rescale=10) for _ in range(2))
    pd.testing.assert_frame_equal(df, original)
    assert first.temporal_edges == second.temporal_edges


@pytest.mark.parametrize("read", [df_to_graph, df_to_temporal_graph])
def test_readers_leave_a_data_frame_without_header_unchanged(read):
    df = pd.DataFrame([["a", "b", 10, 1.5], ["b", "c", 20, 2.5]])
    original = df.copy()
    read(df)
    pd.testing.assert_frame_equal(df, original)


def _table(**columns) -> pd.DataFrame:
    """Return an edge table with the edges a-b and b-c."""
    return pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], **columns})


@pytest.mark.parametrize("name", ["index", "edge_index"])
def test_column_that_would_replace_the_edges_is_refused(name):
    # with two rows and lists as values, the column has the shape of an edge index
    values = [[0, 1], [1, 0]]
    with pytest.raises(ValueError, match=f"column '{name}' would replace 'edge_index'"):
        df_to_graph(_table(**{name: values}))
    with pytest.raises(ValueError, match=f"column '{name}' would replace 'edge_index'"):
        df_to_temporal_graph(_table(t=[1, 2], **{name: values}))
    static, temporal = df_to_graph(_table()), df_to_temporal_graph(_table(t=[1, 2]))
    for g, options in ((static, {}), (temporal, {"time_attr": "t"})):
        before = _edges(g)
        times = {"t": [1, 2]} if options else {}
        with pytest.raises(ValueError, match=f"column '{name}' would replace 'edge_index'"):
            add_edge_attributes(_table(x=[1, 2], **times, **{name: [0, 1]}), g, **options)
        assert _edges(g) == before
        assert g.edge_attrs() == (["edge_time"] if options else [])


@pytest.mark.parametrize("name", ["time", "edge_time"])
def test_column_that_would_replace_the_times_is_refused(name):
    """A second column with times cannot be stored beside the times of the events; a static graph keeps it."""
    message = f"column '{name}' would replace 'edge_time'.*rename or remove"
    with pytest.raises(ValueError, match=message):
        df_to_temporal_graph(_table(t=[3, 1], **{name: [10, 20]}))
    g = df_to_temporal_graph(_table(t=[3, 1]))
    before = _edges(g)
    with pytest.raises(ValueError, match=message):
        add_edge_attributes(_table(t=[3, 1], x=[1, 2], **{name: [10, 20]}), g, time_attr="t")
    with pytest.raises(ValueError, match=message):
        add_edge_attributes(_table(**{name: [10, 20]}), g)
    assert _edges(g) == before and g.edge_attrs() == ["edge_time"]
    # the column with the times can have this name
    add_edge_attributes(_table(x=[1, 2], **{name: [3, 1]}), g, time_attr=name)
    assert _edges(g) == before and g["edge_x"].tolist() == [2, 1]

    assert df_to_graph(_table(**{name: [10, 20]}))["edge_time"].tolist() == [10, 20]
    static = df_to_graph(_table())
    add_edge_attributes(_table(**{name: [10, 20]}), static)
    assert static["edge_time"].tolist() == [10, 20]


@pytest.mark.parametrize("name", ["time", "edge_time"])
def test_csv_file_with_a_second_column_of_times_is_refused(name, tmp_path):
    file = tmp_path / "events.csv"
    file.write_text(f"v,w,t,{name}\na,b,3,10\nb,c,1,20\n")
    with pytest.raises(ValueError, match=f"column '{name}' would replace 'edge_time'"):
        read_csv_temporal_graph(file)


def test_tables_have_one_column_with_the_times(tmp_path):
    g = TemporalGraph.from_edge_list([("a", "b", 3), ("b", "c", 1)])
    g["edge_x"] = torch.tensor([10, 20])
    assert temporal_graph_to_df(g).to_dict("list") == {"v": ["b", "a"], "w": ["c", "b"], "t": [1, 3], "edge_x": [10, 20]}
    assert graph_to_df(g).to_dict("list") == {"v": ["b", "a"], "w": ["c", "b"], "edge_x": [10, 20]}
    write_csv(g, path_or_buf=tmp_path / "events.csv")
    again = read_csv_temporal_graph(tmp_path / "events.csv")
    assert again.temporal_edges == g.temporal_edges and again["edge_x"].tolist() == [10, 20]
    # the attribute of a static graph is written
    static = df_to_graph(_table(time=[10, 20]))
    assert graph_to_df(static)["edge_time"].tolist() == [10, 20]


@pytest.mark.parametrize("name", ["sequence", "node_sequence", "time", "node_time"])
def test_node_column_that_would_replace_paths_or_times_is_refused(name):
    contacts = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
    events = EventGraph.from_temporal_graph(contacts, delta=1)
    df = pd.DataFrame({"v": ["a->b@1", "b->c@2"], "x": [1, 2], name: [3, 4]})
    with pytest.raises(ValueError, match=f"column '{name}' would replace"):
        add_node_attributes(df, events)
    assert events.node_attrs() == ["node_time"]
    assert events.data.node_sequence.tolist() == [[0, 1], [1, 2]]

    paths = HigherOrderGraph.from_temporal_graph(contacts, order=2, delta=1)
    df = pd.DataFrame({"index": [0, 1], name: [3, 4]})
    if name.endswith("sequence"):
        with pytest.raises(ValueError, match=f"column '{name}' would replace"):
            add_node_attributes(df, paths)
    else:
        # the nodes of this graph have no times, so the name is free, as in version 0.3.1
        add_node_attributes(df, paths)
        assert paths.data.node_time.tolist() == [3, 4]


def test_node_columns_called_sequence_and_time_are_free_in_a_first_order_graph(simple_graph):
    # protects what was right before
    add_node_attributes(pd.DataFrame({"v": ["a", "b", "c"], "sequence": [1, 2, 3], "time": [4, 5, 6]}), simple_graph)
    assert simple_graph.data.node_sequence.tolist() == [1, 2, 3]
    assert simple_graph.data.node_time.tolist() == [4, 5, 6]


def test_two_columns_with_one_name_in_the_graph_are_refused(simple_graph):
    columns = {"weight": [1, 2], "edge_weight": [7, 8]}
    message = "columns 'weight' and 'edge_weight' would both be stored as 'edge_weight'"
    with pytest.raises(ValueError, match=message):
        df_to_graph(_table(**columns))
    with pytest.raises(ValueError, match=message):
        df_to_temporal_graph(_table(t=[1, 2], **columns))
    g = df_to_graph(_table())
    with pytest.raises(ValueError, match=message):
        add_edge_attributes(_table(x=[1, 2], **columns), g)
    assert g.edge_attrs() == []
    df = pd.DataFrame({"v": ["a", "b", "c"], "x": [1, 2, 3], "size": [1, 2, 3], "node_size": [4, 5, 6]})
    with pytest.raises(ValueError, match="columns 'size' and 'node_size' would both be stored as 'node_size'"):
        add_node_attributes(df, simple_graph)
    assert simple_graph.node_attrs() == []


@pytest.mark.parametrize("column", ["v", "index"])
def test_node_attributes_follow_their_rows_in_every_order(column):
    g = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "d")])
    names = {"v": ["a", "b", "c", "d"], "index": [0, 1, 2, 3]}[column]
    table = pd.DataFrame({column: names, "size": [10, 20, 30, 40], "color": ["red", "green", "blue", "grey"]})
    # a CSV file holds lists as text
    table["place"] = ["[1, 10]", "[2, 20]", "[3, 30]", "[4, 40]"]
    for order in permutations(range(4)):
        add_node_attributes(table.iloc[list(order)], g)
        assert g.data.node_size.tolist() == [10, 20, 30, 40]
        assert g.data.node_color.tolist() == ["red", "green", "blue", "grey"]
        assert g.data.node_place.tolist() == [[1, 10], [2, 20], [3, 30], [4, 40]]


@pytest.mark.parametrize("edges", [[(1, 2), (2, 3)], [("a", "b"), ("b", "c")], [("0", "1"), ("1", "2")]])
def test_node_positions_are_refused_if_a_node_without_id_can_shift_them(edges):
    # the IDs 1, 2, 3 have the positions 0, 1, 2, although node 0 may be the one without an ID
    g = df_to_graph(pd.DataFrame(edges, columns=["v", "w"]), num_nodes=4)
    with pytest.raises(ValueError, match="has 4 nodes, but only 3 of them have an ID"):
        add_node_attributes(pd.DataFrame({"index": [0, 1, 2, 3], "x": [10, 11, 12, 13]}), g)
    assert g.node_attrs() == []


def test_node_positions_are_accepted_if_the_ids_are_positions_or_missing():
    # protects what was right before
    table = pd.DataFrame({"index": [3, 0, 2, 1], "x": [13, 10, 12, 11]})
    edges = pd.DataFrame({"v": [0, 1], "w": [1, 2]})
    for g in (df_to_graph(edges, num_nodes=4), Graph.from_edge_index(torch.tensor([[0, 1], [1, 2]]), num_nodes=4)):
        add_node_attributes(table, g)
        assert g.data.node_x.tolist() == [10, 11, 12, 13]


def test_events_of_one_pair_need_the_column_with_their_times():
    g = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 5), ("b", "c", 7)])
    df = pd.DataFrame({"v": ["a", "a", "b"], "w": ["b", "b", "c"], "t": [1, 5, 7], "x": [1, 2, 3]})
    with pytest.raises(ValueError, match="several events from 'a' to 'b'.*`time_attr`"):
        add_edge_attributes(df, g)
    assert g.edge_attrs() == ["edge_time"]
    add_edge_attributes(df, g, time_attr="t")
    assert g.data.edge_x.tolist() == [1, 2, 3]
    # the times belong to the graph already and are not stored again
    assert g.edge_attrs() == ["edge_time", "edge_x"]


def test_error_about_missing_times_names_the_pair_with_several_events():
    g = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 5), ("b", "c", 7)])
    with pytest.raises(ValueError, match="several events from 'b' to 'c'"):
        add_edge_attributes(pd.DataFrame({"v": ["a", "b", "b"], "w": ["b", "c", "c"], "x": [1, 2, 3]}), g)


def test_events_of_different_pairs_do_not_need_their_times():
    # protects what was right before
    g = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 1), ("b", "c", 7)])
    add_edge_attributes(pd.DataFrame({"v": ["b", "a", "b"], "w": ["a", "b", "c"], "x": [2, 1, 3]}), g)
    assert g.data.edge_x.tolist() == [1, 2, 3]


def test_edge_attributes_follow_their_rows_in_every_order():
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]
    table = pd.DataFrame(edges, columns=["v", "w"]).assign(x=[10, 20, 30, 40], color=["red", "green", "blue", "grey"])
    static = Graph.from_edge_list(edges)
    temporal = TemporalGraph.from_edge_list([(*edge, t) for t, edge in enumerate(edges)])
    for order in permutations(range(4)):
        rows = table.iloc[list(order)]
        add_edge_attributes(rows, static)
        add_edge_attributes(rows, temporal)
        add_edge_attributes(rows[["v", "w"]].assign(t=order, y=rows["x"]), temporal, time_attr="t")
        assert static.data.edge_x.tolist() == temporal.data.edge_x.tolist() == [10, 20, 30, 40]
        assert static.data.edge_color.tolist() == ["red", "green", "blue", "grey"]
        assert temporal.data.edge_y.tolist() == [10, 20, 30, 40]


def test_parallel_edges_get_their_rows_in_the_order_of_the_table():
    g = Graph.from_edge_list([("a", "b"), ("a", "b"), ("b", "c")])
    add_edge_attributes(pd.DataFrame({"v": ["a", "b", "a"], "w": ["b", "c", "b"], "x": [1, 3, 2]}), g)
    assert g.edges == [("a", "b"), ("a", "b"), ("b", "c")]
    assert g.data.edge_x.tolist() == [1, 2, 3]


def test_equal_events_get_their_rows_in_the_order_of_the_table():
    g = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 1), ("b", "c", 2)])
    df = pd.DataFrame({"v": ["b", "a", "a"], "w": ["c", "b", "b"], "t": [2.0, 1.0, 1.0], "x": [3, 1, 2]})
    add_edge_attributes(df, g, time_attr="t")
    assert g.data.edge_x.tolist() == [1, 2, 3]


def test_many_parallel_edges_and_equal_events_get_their_rows_in_the_order_of_the_table():
    # a sort that is not stable keeps the order of a few rows, but not that of so many
    n = 40
    edges = [("a", "b")] * n + [("b", "c")] * n
    static, temporal = Graph.from_edge_list(edges), TemporalGraph.from_edge_list([(*edge, 1) for edge in edges])
    # the rows of the two pairs alternate
    df = pd.DataFrame({"v": ["a", "b"] * n, "w": ["b", "c"] * n, "t": 1, "x": range(2 * n)})
    add_edge_attributes(df.drop(columns="t"), static)
    add_edge_attributes(df, temporal, time_attr="t")
    assert static.edges == edges
    assert static.data.edge_x.tolist() == [*range(0, 2 * n, 2), *range(1, 2 * n, 2)]
    assert temporal.data.edge_x.tolist() == static.data.edge_x.tolist()


def test_row_without_a_time_belongs_to_the_event_without_a_time():
    g = TemporalGraph.from_edge_list([("a", "b", 1.0), ("b", "c", float("nan"))])
    df = pd.DataFrame({"v": ["b", "a"], "w": ["c", "b"], "t": [None, 1.0], "x": [2, 1]})
    add_edge_attributes(df, g, time_attr="t")
    assert g.data.edge_x.tolist() == [1, 2]


@pytest.mark.parametrize("through_data", [False, True])
def test_edge_attributes_follow_times_that_were_assigned_later(through_data):
    g = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 2)])
    assert g.tedge_to_index == {(0, 1, 1): 0, (0, 1, 2): 1}
    if through_data:
        g.data.edge_time = torch.tensor([2, 1])
    else:
        # sorts the events at once
        g["edge_time"] = torch.tensor([2, 1])
    add_edge_attributes(pd.DataFrame({"v": "a", "w": "b", "t": [1, 2], "x": [10, 20]}), g, time_attr="t")
    assert g.data.edge_time.tolist() == ([2, 1] if through_data else [1, 2])
    assert g.data.edge_x.tolist() == ([20, 10] if through_data else [10, 20])


def test_large_times_are_compared_exactly():
    # as decimal numbers, the three times are equal
    times = [2**60, 2**60 + 1, 2**60 + 2]
    g = TemporalGraph.from_edge_list([("a", "b", t) for t in times])
    add_edge_attributes(pd.DataFrame({"v": "a", "w": "b", "t": times[::-1], "x": [3, 2, 1]}), g, time_attr="t")
    assert g.data.edge_x.tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="3 rows for the edge from 'a' to 'b'"):
        add_edge_attributes(pd.DataFrame({"v": "a", "w": "b", "t": np.array(times, float), "x": 1}), g, time_attr="t")


def test_edge_table_with_wrong_rows_names_the_nodes():
    g = Graph.from_edge_list([("a", "b"), ("b", "c")])
    message = "2 rows for the edge from 'a' to 'b', but the number of such edges in the graph is 1"
    with pytest.raises(ValueError, match=message):
        add_edge_attributes(pd.DataFrame({"v": ["a", "a"], "w": ["b", "b"], "x": [1, 2]}), g)
    with pytest.raises(ValueError, match="edge from 'a' to 'c' does not exist in the graph"):
        add_edge_attributes(pd.DataFrame({"v": ["a", "a"], "w": ["b", "c"], "x": [1, 2]}), g)
    assert g.edge_attrs() == []
    g = TemporalGraph.from_edge_list([(1, 2, 1), (1, 2, 5)])
    with pytest.raises(ValueError, match="2 rows for the edge from 1 to 2 at time 1, but the number .* is 1"):
        add_edge_attributes(pd.DataFrame({"v": [1, 1], "w": [2, 2], "t": [1, 1], "x": [1, 2]}), g, time_attr="t")
    with pytest.raises(ValueError, match="edge from 1 to 2 does not exist at time 6 in the graph"):
        add_edge_attributes(pd.DataFrame({"v": [1, 1], "w": [2, 2], "t": [1, 6], "x": [1, 2]}), g, time_attr="t")


@pytest.mark.parametrize(
    "rows, message",
    [
        (["ab", "bc"], "contains 2 edges, but the graph has 3 edges.* 0 rows for the edge from 'c' to 'a'"),
        (["ab", "ca", "ab", "bc"], "contains 4 edges, but the graph has 3 edges.* 2 rows for the edge from 'a' to 'b'"),
        (["ab", "bc", "ca", "cb"], "contains 4 edges, .* edge from 'c' to 'b' does not exist"),
        ([], "contains 0 edges, .* 0 rows for the edge from 'a' to 'b'"),
    ],
)
def test_edge_table_with_a_wrong_number_of_rows_names_the_nodes(rows, message):
    g = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a")])
    df = pd.DataFrame({"v": [v for v, _ in rows], "w": [w for _, w in rows], "x": range(len(rows))})
    with pytest.raises(ValueError, match=message):
        add_edge_attributes(df, g)
    assert g.edge_attrs() == []


def test_date_without_an_event_is_named_as_a_date():
    g = TemporalGraph.from_edge_list([("a", "b", 0)])
    df = pd.DataFrame({"v": ["a"], "w": ["b"], "t": pd.to_datetime(["2024-01-01 00:01:00"]).astype("datetime64[ns]")})
    with pytest.raises(ValueError, match="does not exist at time 2024-01-01 00:01:00 in the graph"):
        add_edge_attributes(df, g, time_attr="t")


def test_time_attr_is_refused_for_a_static_graph(simple_graph):
    df = pd.DataFrame({"v": ["a", "b", "a"], "w": ["b", "c", "c"], "t": [1, 2, 3]})
    with pytest.raises(ValueError, match="`time_attr` can only be used for a temporal graph"):
        add_edge_attributes(df, simple_graph, time_attr="t")


def _waiting_events() -> EventGraph:
    """Return an event graph whose three edges have the waiting times 1.5, 2.0 and 2.5, stored with 32 bits."""
    contacts = TemporalGraph.from_edge_list([("a", "b", 1.0), ("b", "c", 2.5), ("c", "a", 4.5), ("a", "b", 7.0)])
    contacts.data.edge_time = contacts.data.edge_time.float()
    events = EventGraph.from_temporal_graph(contacts, delta=3)
    assert events.data.edge_delta.tolist() == [1.5, 2.0, 2.5]
    assert events.data.edge_delta.dtype == torch.float32
    return events


@pytest.mark.parametrize("name", ["delta", "edge_delta"])
@pytest.mark.parametrize("order", [[0, 1, 2], [2, 0, 1]])
def test_table_of_an_event_graph_can_be_given_back_with_another_column(name, order):
    # protects what was right before, except for the type of the waiting times
    events = _waiting_events()
    df = graph_to_df(events).rename(columns={"edge_delta": name}).assign(x=[10, 20, 30])
    add_edge_attributes(df.iloc[order], events)
    assert events.data.edge_x.tolist() == [10, 20, 30]
    assert events.data.edge_delta.tolist() == [1.5, 2.0, 2.5]
    assert events.data.edge_delta.dtype == torch.float32


@pytest.mark.parametrize("name", ["delta", "edge_delta"])
@pytest.mark.parametrize("values", [[1.5, 2.0, 50.0], [2.5, 2.0, 1.5], [1.5, 2.0, None], ["x", "y", "z"]])
def test_edge_column_that_would_change_the_waiting_times_is_refused(name, values):
    events = _waiting_events()
    df = graph_to_df(events).drop(columns="edge_delta").assign(**{"x": [10, 20, 30], name: values})
    with pytest.raises(ValueError, match=f"column '{name}' would change the values of 'edge_delta'"):
        add_edge_attributes(df, events)
    assert events.data.edge_delta.tolist() == [1.5, 2.0, 2.5]
    assert events.edge_attrs() == ["edge_delta"]


def test_table_of_an_event_graph_can_be_given_back_after_a_csv_file(tmp_path):
    # protects what was right before: pandas reads 0.19999999999999998 from a CSV file as 0.1999999999999999
    contacts = TemporalGraph.from_edge_list([("a", "b", 0.1), ("b", "c", 0.3), ("c", "d", 0.7)])
    events = EventGraph.from_temporal_graph(contacts, delta=1)
    waiting_times = events.data.edge_delta.clone()
    write_csv(events, path_or_buf=tmp_path / "events.csv")
    add_edge_attributes(pd.read_csv(tmp_path / "events.csv").assign(x=[10, 20]), events)
    assert events.data.edge_x.tolist() == [10, 20]
    assert torch.equal(events.data.edge_delta, waiting_times)


@pytest.mark.parametrize(("factor", "is_accepted"), [(1 + 1e-14, True), (1 - 1e-14, True), (1 + 1e-6, False)])
def test_waiting_times_are_compared_up_to_the_rounding_of_a_text_file(factor, is_accepted):
    contacts = TemporalGraph.from_edge_list([("a", "b", 0.1), ("b", "c", 0.3), ("c", "d", 0.7)])
    events = EventGraph.from_temporal_graph(contacts, delta=1)
    waiting_times = events.data.edge_delta.clone()
    df = graph_to_df(events).assign(x=[10, 20])
    df["edge_delta"] = df["edge_delta"] * factor
    assert df["edge_delta"].tolist() != waiting_times.tolist()
    if is_accepted:
        add_edge_attributes(df, events)
        assert events.data.edge_x.tolist() == [10, 20]
    else:
        with pytest.raises(ValueError, match="column 'edge_delta' would change the values of 'edge_delta'"):
            add_edge_attributes(df, events)
    assert torch.equal(events.data.edge_delta, waiting_times)


def test_table_of_an_event_graph_without_edges_can_be_given_back():
    # protects what was right before
    events = EventGraph.from_temporal_graph(TemporalGraph.from_edge_list([("a", "b", 1), ("c", "d", 2)]), delta=1)
    add_edge_attributes(graph_to_df(events), events)
    assert events.data.edge_delta.tolist() == []


@pytest.mark.parametrize("name", ["first_order_node", "edge_first_order_node"])
def test_edge_column_with_the_nodes_of_order_zero_must_not_change_them(name):
    weights = torch.tensor([3.0, 1.0, 2.0])
    visits = HigherOrderGraph.from_node_weights(weights, first_order_mapping=IndexMap(["a", "b", "c"]))
    df = pd.DataFrame({"v": [()] * 3, "w": [()] * 3, "x": [10, 20, 30], name: [0, 1, 2]})
    # all edges connect the same node, so the rows are assigned in the order of the table
    for wrong in (df.iloc[[2, 0, 1]], df.assign(**{name: 1})):
        with pytest.raises(ValueError, match=f"column '{name}' would change the values of 'edge_first_order_node'"):
            add_edge_attributes(wrong, visits)
        assert "edge_x" not in visits.edge_attrs()
    add_edge_attributes(df, visits)
    assert visits.data.edge_first_order_node.tolist() == [0, 1, 2]
    assert visits.data.edge_x.tolist() == [10, 20, 30]


def test_edge_columns_called_delta_and_first_order_node_are_free_in_other_graphs():
    # protects what was right before
    contacts = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
    for g in (df_to_graph(_table()), contacts, HigherOrderGraph.from_temporal_graph(contacts, order=1)):
        add_edge_attributes(_table(delta=[50, 60], first_order_node=[7, 8]), g)
        assert g.data.edge_delta.tolist() == [50, 60]
        assert g.data.edge_first_order_node.tolist() == [7, 8]


def _undirected_graphs() -> list[tuple[BaseGraph, dict]]:
    """Return the undirected graph a-b, b-c, c-c without and with times, and the options to add attributes."""
    static = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "c")]).to_undirected()
    temporal = TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "c", 3)]).to_undirected()
    return [(static, {}), (temporal, {"time_attr": "t"})]


def _values(g: BaseGraph, name: str) -> dict:
    """Return the value of every stored edge of a graph without parallel edges."""
    return dict(zip(_edges(g), g.data[name].tolist()))


def test_one_row_per_undirected_edge_counts_for_both_directions():
    # the rows name either direction
    table = pd.DataFrame({"v": ["b", "b", "c"], "w": ["a", "c", "c"], "t": [1, 2, 3], "x": [1, 2, 3]})
    expected = {("a", "b"): 1, ("b", "a"): 1, ("b", "c"): 2, ("c", "b"): 2, ("c", "c"): 3}
    for order in permutations(range(3)):
        for g, options in _undirected_graphs():
            rows = table.iloc[list(order)]
            add_edge_attributes(rows if options else rows.drop(columns="t"), g, **options)
            assert _values(g, "edge_x") == expected


def test_one_row_is_enough_for_a_graph_with_one_undirected_edge():
    g = Graph.from_edge_list([("a", "b")]).to_undirected()
    add_edge_attributes(pd.DataFrame({"v": ["b"], "w": ["a"], "x": [7]}), g)
    assert g.data.edge_x.tolist() == [7, 7]


def test_one_row_per_stored_edge_can_hold_different_values_for_the_two_directions():
    edges = {("b", "c"): 2, ("a", "b"): 1, ("c", "c"): 3, ("c", "b"): 20, ("b", "a"): 10}
    table = pd.DataFrame(edges.keys(), columns=["v", "w"]).assign(t=[2, 1, 3, 2, 1], x=edges.values())
    for g, options in _undirected_graphs():
        add_edge_attributes(table if options else table.drop(columns="t"), g, **options)
        assert _values(g, "edge_x") == edges


def test_exported_table_of_an_undirected_graph_can_be_added_again():
    static, temporal = (g for g, _ in _undirected_graphs())
    static.data.edge_x = torch.arange(5)
    temporal.data.edge_x = torch.arange(5)
    add_edge_attributes(graph_to_df(static).rename(columns={"edge_x": "y"})[::-1], static)
    add_edge_attributes(temporal_graph_to_df(temporal).rename(columns={"edge_x": "y"})[::-1], temporal, time_attr="t")
    assert static.data.edge_y.tolist() == temporal.data.edge_y.tolist() == [0, 1, 2, 3, 4]


def test_parallel_undirected_edges_share_the_rows_in_the_order_of_the_table():
    edge_list = [("a", "b"), ("a", "b"), ("b", "a"), ("b", "a")]
    g = Graph.from_edge_list(edge_list, is_undirected=True)
    add_edge_attributes(pd.DataFrame({"v": ["b", "a"], "w": ["a", "b"], "x": [1, 2]}), g)
    assert g.edges == edge_list
    assert g.data.edge_x.tolist() == [1, 2, 1, 2]


def test_wrong_tables_of_an_undirected_graph_are_refused():
    g = Graph.from_edge_list([("a", "b"), ("b", "c")]).to_undirected()
    # both directions of one edge, but none of the other
    with pytest.raises(ValueError, match="2 rows for the edge from 'a' to 'b'|0 rows for the edge from 'b' to 'c'"):
        add_edge_attributes(pd.DataFrame({"v": ["a", "b"], "w": ["b", "a"], "x": [1, 2]}), g)
    with pytest.raises(ValueError, match="edge from 'c' to 'a' does not exist"):
        add_edge_attributes(pd.DataFrame({"v": ["a", "c"], "w": ["b", "a"], "x": [1, 2]}), g)
    for num_rows in (1, 3, 5):
        df = pd.DataFrame({"v": ["a"] * num_rows, "w": ["b"] * num_rows, "x": range(num_rows)})
        with pytest.raises(ValueError, match=f"{num_rows} edges, but the graph has 2 edges.* stored as 4 directed"):
            add_edge_attributes(df, g)
    assert g.edge_attrs() == []


def test_text_attribute_of_a_single_row_is_an_array():
    edge, loop = (pd.DataFrame({"v": ["a"], "w": [w], "label": ["red"]}) for w in "ba")
    assert df_to_graph(edge).data.edge_label.tolist() == ["red"]
    assert df_to_graph(edge, is_undirected=True).data.edge_label.tolist() == ["red", "red"]
    assert df_to_graph(loop, is_undirected=True).data.edge_label.tolist() == ["red"]
    g = df_to_temporal_graph(edge.assign(t=1))
    for part in (g, g.get_window(0, 2), g.get_batch(0, 1)):
        assert part.data.edge_label.tolist() == ["red"]
    assert g.get_window(2, 3).data.edge_label.tolist() == []


@pytest.mark.parametrize("name", ["index_pair", "label_index", "pair"])
@pytest.mark.parametrize("num_values", [2, 3])
@pytest.mark.parametrize("as_text", [False, True])
def test_lists_follow_their_edges_whatever_the_name_of_the_column(name, num_values, as_text):
    # with three values per edge and three edges, the values form a square matrix
    # the name pair, and index_pair with two values, protect what was right before
    values = {"c": [3, 30, 300], "a": [1, 10, 100], "b": [2, 20, 200]}
    values = {v: row[:num_values] for v, row in values.items()}
    df = pd.DataFrame({"v": ["c", "a", "b"], "w": ["a", "b", "c"], name: values.values()})
    if as_text:
        # as in a CSV file
        df[name] = df[name].astype(str)

    def assert_at_their_edges(g: BaseGraph) -> None:
        assert g.data[f"edge_{name}"].tolist() == [values[edge[0]] for edge in _edges(g)]

    assert_at_their_edges(df_to_graph(df))
    # the events a-b, b-c, c-a happen in the order of their times, not in the order of the rows
    temporal = df_to_temporal_graph(df.assign(t=[3, 1, 2]))
    assert temporal.data.edge_time.tolist() == [1, 2, 3]
    assert_at_their_edges(temporal)
    undirected = df_to_graph(df, is_undirected=True)
    source = {frozenset(edge): edge[0] for edge in zip(df["v"], df["w"])}
    assert undirected.data[f"edge_{name}"].tolist() == [values[source[frozenset(edge)]] for edge in undirected.edges]


def test_attribute_without_prefix_follows_the_events():
    # protects what was right before
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]])
    weight = torch.tensor([30, 10, 20, 0])
    g = TemporalGraph(Data(edge_index=edge_index, edge_time=torch.tensor([3, 1, 2, 0]), weight=weight, num_nodes=3))
    assert g.data.weight.tolist() == [0, 10, 20, 30]


def test_number_with_decimals_in_a_column_of_whole_numbers_is_refused():
    # an SQLite column without a type can hold text and numbers
    df = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"], "amount": pd.Series(["1", 2.7, 3], dtype=object)})
    with pytest.raises(ValueError, match=r"column 'amount' .* contains the value 2\.7"):
        df_to_graph(df)
    with pytest.raises(ValueError, match=r"column 'amount' .* contains the value 2\.7"):
        df_to_temporal_graph(df.assign(t=[1, 2, 3]))


def test_no_column_is_stored_if_one_of_them_is_refused():
    g = Graph.from_edge_list([("a", "b"), ("b", "c")])
    g.data.edge_x = torch.tensor([7, 8])
    mixed = pd.Series(["1", 2.7], dtype=object)
    with pytest.raises(ValueError, match="column 'y'"):
        add_edge_attributes(pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "x": [1, 2], "y": mixed}), g)
    with pytest.raises(ValueError, match="column 'y'"):
        add_node_attributes(pd.DataFrame({"v": ["a", "b", "c"], "x": 1, "y": ["1", 2.7, 3]}), g)
    assert g.edge_attrs() == ["edge_x"]
    assert g.data.edge_x.tolist() == [7, 8]
    assert g.node_attrs() == []


@pytest.mark.parametrize(
    "values, expected",
    [
        (["1", 2.0, 3], [1, 2, 3]),
        (["007", "010", "-3"], [7, 10, -3]),
        ([str(2**62 + 1), str(2**53 + 1), 2**53 + 1], [2**62 + 1, 2**53 + 1, 2**53 + 1]),
    ],
)
def test_whole_numbers_in_text_are_read_exactly(values, expected):
    # protects what was right before
    df = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"], "x": pd.Series(values, dtype=object)})
    assert df_to_graph(df).data.edge_x.tolist() == expected


def test_columns_are_exported_in_the_order_of_the_attributes(tmp_path):
    names = [f"edge_{name}" for name in ("size", "x", "cost", "b", "weight", "a", "label", "kind")]
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], **{name: [i, i + 10] for i, name in enumerate(names)}})
    static, temporal = df_to_graph(df), df_to_temporal_graph(df.assign(t=[1, 2]))
    for g in (static, static.to_undirected()):
        assert graph_to_df(g).columns.tolist() == ["v", "w", *names]
    for g in (temporal, temporal.to_undirected(), temporal.get_window(1, 2), temporal.get_batch(0, 1)):
        assert temporal_graph_to_df(g).columns.tolist() == ["v", "w", "t", *names]
    # events are nodes of the event graph, and its own `edge_delta` precedes the attributes that are added later
    events = EventGraph.from_temporal_graph(temporal, delta=1)
    assert events.node_attrs() == ["node_time", *(name.replace("edge_", "node_") for name in names)]
    for name in names:
        events.data[name] = torch.tensor([1])
    assert events.edge_attrs() == events.reduce_delta(0).edge_attrs() == ["edge_delta", *names]
    # node attributes follow the order of the table as well
    names = [name.removeprefix("edge_") for name in names]
    add_node_attributes(pd.DataFrame({"v": ["a", "b", "c"], **{name: [1, 2, 3] for name in names}}), static)
    assert static.node_attrs() == [f"node_{name}" for name in names]
    # without a header, the order is the only way to tell the columns apart
    write_csv(static, path_or_buf=tmp_path / "graph.csv", header=False)
    assert (tmp_path / "graph.csv").read_text().splitlines() == ["a,b,0,1,2,3,4,5,6,7", "b,c,10,11,12,13,14,15,16,17"]


def test_decimal_timestamps_stay_as_they_are(tmp_path):
    df = pd.DataFrame({"v": ["a", "a", "b"], "w": ["b", "b", "c"], "t": [0.1, 0.5, 0.9]})
    events = [("a", "b", 0.1), ("a", "b", 0.5), ("b", "c", 0.9)]
    assert df_to_temporal_graph(df).temporal_edges == events
    df.to_csv(tmp_path / "events.csv", index=False)
    assert read_csv_temporal_graph(str(tmp_path / "events.csv")).temporal_edges == events


def test_whole_timestamps_keep_their_type():
    # protects what was right before
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": [2**60, 2**60 + 1]})
    assert df_to_temporal_graph(df).data.edge_time.tolist() == [2**60, 2**60 + 1]
    assert df_to_temporal_graph(df).data.edge_time.dtype == torch.int64


@pytest.mark.parametrize("multiedges", [False, True])
@pytest.mark.parametrize(
    "times",
    [
        [1, None, 3],
        ["2024-01-01 00:00:00", None, "2024-01-01 00:00:05"],
        ["2024-01-01 00:00:00", "", "2024-01-01 00:00:05"],
        ["2024-01-01 00:00:00", "NaT", "2024-01-01 00:00:05"],
        pd.to_datetime(["2024-01-01", None, "2024-01-02"]),
    ],
    ids=["numbers", "text", "empty text", "text NaT", "dates"],
)
def test_missing_timestamp_is_refused(times, multiedges):
    df = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "d"], "t": times})
    with pytest.raises(ValueError, match=r"1 of 3 rows have no timestamp in the column 't'.*df.dropna\(subset=\['t'\]\)"):
        df_to_temporal_graph(df, multiedges=multiedges)
    # `dropna` alone does not remove a text
    hint = "has to be replaced by `None` before"
    with pytest.raises(ValueError) as error:
        df_to_temporal_graph(df, multiedges=multiedges)
    assert (hint in str(error.value)) == any(time in ("", "NaT") for time in times)
    # the way out that the message names
    df["t"] = df["t"].replace(["", "NaT"], None)
    assert df_to_temporal_graph(df.dropna(subset=["t"])).num_events == 2


def test_missing_timestamp_names_the_column_of_the_user(tmp_path):
    for missing in (None, "", "NaT", "nan"):
        with pytest.raises(ValueError, match=r"2 of 2 rows have no timestamp in the column 2\."):
            df_to_temporal_graph(pd.DataFrame([["a", "b", missing], ["b", "c", missing]]))
    (tmp_path / "events.csv").write_text("v,w,t\na,b,1\nb,c,\nc,d,3\n")
    with pytest.raises(ValueError, match="1 of 3 rows have no timestamp in the column 't'"):
        read_csv_temporal_graph(str(tmp_path / "events.csv"))


FRACTIONS = ["2024-01-01 00:00:00.100", "2024-01-01 00:00:00.500", "2024-01-01 00:00:01.100", "2024-01-01 00:00:01.900"]


@pytest.mark.parametrize("dates", [False, True])
def test_fractions_of_a_second_are_cut_off_with_a_warning(dates):
    df = pd.DataFrame({"v": list("abcd"), "w": list("bcda"), "t": FRACTIONS})
    if dates:
        df["t"] = pd.to_datetime(df["t"])
    # 0.4 and 1.8 seconds after the first timestamp become 0 and 1, while 0 and 1.0 lose nothing
    with pytest.warns(UserWarning, match="2 of 4 timestamps lost a fraction of a second") as record:
        g = df_to_temporal_graph(df, timestamp_format="%Y-%m-%d %H:%M:%S.%f")
    assert len(record) == 1
    assert g.data.edge_time.tolist() == [0, 0, 1, 1]


def test_nanoseconds_never_round_a_date_up():
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": ["2024-01-01", "2024-04-30 23:59:59.999999999"]})
    df["t"] = pd.to_datetime(df["t"], format="ISO8601").astype("datetime64[ns]")
    with pytest.warns(UserWarning, match="1 of 2 timestamps"):
        assert df_to_temporal_graph(df).data.edge_time.tolist() == [0, 121 * 86400 - 1]


def test_microseconds_never_round_a_date_up_after_centuries():
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"]})
    df["t"] = np.array(["1700-01-01", "2024-04-30T23:59:59.999999"], dtype="datetime64[us]")
    with pytest.warns(UserWarning, match="1 of 2 timestamps"):
        assert df_to_temporal_graph(df).data.edge_time.tolist() == [0, 10234857599]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_dates_can_be_centuries_apart(unit):
    # protects what was right before: nanoseconds could count only 292 years
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"]})
    df["t"] = np.array(["1700-01-01", "2024-01-01"], dtype=f"datetime64[{unit}]")
    assert str(df["t"].dtype) == f"datetime64[{unit}]"
    assert df_to_temporal_graph(df).data.edge_time.tolist() == [0, 10224403200]


@pytest.mark.filterwarnings("error")
def test_dates_without_a_loss_give_no_warning():
    # protects what was right before; the fraction .5 is the same in all rows
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": ["2024-01-01 00:00:00.5", "2024-01-01 00:00:07.5"]})
    assert df_to_temporal_graph(df, timestamp_format="%Y-%m-%d %H:%M:%S.%f").data.edge_time.tolist() == [0, 7]


@pytest.mark.parametrize("reader", ["data frame", "CSV", "SQL"])
def test_warning_names_the_line_of_the_user(reader, tmp_path):
    df = pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "t": ["2024-01-01 00:00:00.0", "2024-01-01 00:00:01.5"]})
    df.to_csv(tmp_path / "events.csv", index=False)
    with closing(sqlite3.connect(tmp_path / "events.db")) as connection:
        df.to_sql("edges", connection, index=False)

    options = {"timestamp_format": "%Y-%m-%d %H:%M:%S.%f"}
    with pytest.warns(UserWarning, match="1 of 2 timestamps") as record:
        if reader == "data frame":
            df_to_temporal_graph(df, **options)
        elif reader == "CSV":
            read_csv_temporal_graph(str(tmp_path / "events.csv"), **options)
        else:
            read_sql(str(tmp_path / "events.db"), source_name="v", target_name="w", time_name="t", **options)
    assert [warning.filename for warning in record if warning.category is UserWarning] == [__file__]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timestamps_do_not_depend_on_the_unit_of_the_dates(unit):
    # protects what was right before
    dates = pd.to_datetime(["2024-01-01 00:00:05", "2024-01-01 00:00:00", "2024-01-02 00:00:00"])
    df = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"], "t": dates.astype(f"datetime64[{unit}]")})
    assert str(df["t"].dtype) == f"datetime64[{unit}]"
    assert df_to_temporal_graph(df).temporal_edges == [("b", "c", 0), ("a", "b", 5), ("c", "a", 86400)]


def _events_at(times, **options) -> TemporalGraph:
    """Return the graph of a table with one event per given time."""
    n = len(times)
    return df_to_temporal_graph(pd.DataFrame({"v": range(n), "w": range(1, n + 1), "t": times}), **options)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "times, factor, expected",
    [
        ([1, 2, 3], 0.1, [10, 20, 30]),
        ([0.5, 1.5], 0.001, [500, 1500]),
        ([0.1, 0.2, 0.3, 0.7], 0.1, [1, 2, 3, 7]),
        ([1262454010.1, 1262454010.7], 0.1, [12624540101, 12624540107]),
        ([2.9999999999999996, 6.0], 3, [1, 2]),
        (pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 00:00:03"]), 0.001, [0, 3000]),
        # a factor with 15 digits is the number that was written
        ([314159265358979], 3.14159265358979, [10**14]),
        # these times are the multiples as they are stored: the exact ones end with .3 and with .1269
        ([1646050091338282.25], 1.1, [1496409173943893]),
        ([1660247334063.127], 0.0333, [49857277299193]),
        # an infinite time stays infinite
        ([1.5, np.inf], 0.5, [3, np.inf]),
        # the cases from here on protect what was right before
        ([-0.3, 0.0], 0.1, [-3, 0]),
        # rounding errors can add up to a relative difference of almost 4.4e-16
        ([279.6815], 0.1435, [1949]),
        ([1, 2, 5], 1 / 3, [3, 6, 15]),
        # powers of two are divided as they are stored, not as they are printed
        ([2**60, 2**61], 2.0**60, [1, 2]),
        ([-1, 64], 2.0**-43, [-(2**43), 2**49]),
        # these times or quotients are too large for 64-bit integers
        ([10.0, 1e19], 10, [1, 10**18]),
        ([10**17, 10**18], 0.01, [10**19, 10**20]),
    ],
)
def test_multiples_of_a_decimal_factor_give_whole_numbers(times, factor, expected):
    assert _events_at(times, time_rescale=factor).data.edge_time.tolist() == expected


@pytest.mark.parametrize(
    "times, factor, expected, message",
    [
        ([5, 10, 15], 10, [0, 1, 1], "2 of 3 timestamps are not a multiple of `time_rescale=10`"),
        ([2.5, 7.5, 10.0], 10, [0, 0, 1], "2 of 3"),
        ([0.123, 0.187, 0.31], 0.1, [1, 1, 3], "3 of 3"),
        ([1, 2, 3, 4, 5], 2.5, [0, 0, 1, 1, 2], "4 of 5"),
        ([-5, 5], 10, [-1, 0], "2 of 2"),
        (["2024-01-01 00:00:00", "2024-01-01 00:01:30"], 60, [0, 1], "1 of 2"),
        # a microsecond is no floating-point error, also in Unix time
        ([1700000149.072999, 1700000149.073], 0.001, [1700000149072, 1700000149073], "1 of 2"),
        # nor is a fraction such as 5/6 or 0.7 a whole number, if the quotient has 15 digits or more
        ([1700000000000000.5, 1700000000000001.0], 3.0, [566666666666666, 566666666666667], "1 of 2"),
        ([1700000000.0000007, 1700000000.000001], 1e-6, [1700000000000000, 1700000000000001], "1 of 2"),
        # nor is a remainder of 0.15, 0.9 or 0.03315, if the multiple is rounded while it is computed
        ([1600035161970396.75], 0.3, [5333450539901322], "1 of 1"),
        ([1600069534098273.5], 1.1, [1454608667362066], "1 of 1"),
        ([1600956559248.2], 0.0333, [48076773550996], "1 of 1"),
        # whole numbers are compared exactly, whatever their size
        ([10**18 - 1, 10**18], 10**9, [10**9 - 1, 10**9], "1 of 2"),
        ([1e15 - 1, 1e15], 10**6, [10**9 - 1, 10**9], "1 of 2"),
        ([0.5, 9e15 - 1], 10**6, [0, 9 * 10**9 - 1], "2 of 2"),
        ([1699999999999999999, 1700000000000000000], 1e9, [1699999999, 1700000000], "1 of 2"),
        ([1700000000000000000, 1700000000000000100], 1e9, [1700000000, 1700000000], "1 of 2"),
        # so are quotients of whole numbers by a decimal number
        ([1700000000000002, 1700000000000003], 2.5, [680000000000000, 680000000000001], "2 of 2"),
        ([1700000000000001, 1700000000000002], 1.1, [1545454545454546, 1545454545454547], "2 of 2"),
        # and by a fraction, also if microseconds since 1970 give quotients with 16 digits
        ([1700000000000001, 1700000000000002], 2 / 3, [2550000000000001, 2550000000000003], "1 of 2"),
        ([1700000000000001, 1700000000000002], 1 / 0.7, [1190000000000000, 1190000000000001], "2 of 2"),
        ([1700000000000000, 1700000000000001], 1.23456789012, [1377000012396855, 1377000012396856], "2 of 2"),
        # a computed factor that is no simple fraction is used as it is stored, so all of these times have remainders
        ([500000, 1000000], 1 / 299.792458, [149896229, 299792458], "2 of 2"),
        ([500000.0, 1000000.0], 1 / 299.792458, [149896229, 299792458], "2 of 2"),
        ([499999, 500000], 1 / 299.792458, [149895929, 149896229], "2 of 2"),
        ([9395000000], 5000000 / 3077361, [5782361319], "1 of 1"),
        ([1700000000000001, 1700000000000002], 1 / 1.23456789, [2098765413000001, 2098765413000002], "2 of 2"),
        # a whole number has no rounding error, however many digits it has
        ([666 * 2937723006851421 - 1, 666 * 2937723006851421], 2937723006851421.0, [665, 666], "1 of 2"),
        # whole numbers that are divided by an integer stay exact up to the largest one
        ([2**63 - 3, 2**63 - 1], 2, [2**62 - 2, 2**62 - 1], "2 of 2"),
        # six times the machine epsilon is more than the rounding errors of a division
        ([2 - 6 * np.finfo(float).eps, 6.0], 2, [0, 3], "1 of 2"),
    ],
)
def test_remainders_are_cut_off_with_a_warning(times, factor, expected, message):
    with pytest.warns(UserWarning, match=message) as record:
        g = _events_at(times, time_rescale=factor)
    assert g.data.edge_time.tolist() == expected
    assert [warning.filename for warning in record] == [__file__]


@pytest.mark.parametrize(
    "times, factor, expected",
    [
        # nanoseconds since 1970 and a computed factor
        ([1717583846343052218, 1717583846343053218], 141494.57716514726, [12138866949920, 12138866949921]),
        # video frames, where the first time is 300 ns before the next frame
        ([1668335001668334825, 1668335001668335125], 1e9 / 29.97, [49999999999, 50000000000]),
        # microseconds, and factors that were written with 13 digits
        ([1718730608780830, 1718730608780831], 746.0213852035, [2303862386346, 2303862386347]),
        ([2669643254542, 2669643254543], 1.719276554709, [1552771278843, 1552771278844]),
    ],
)
def test_events_just_below_and_above_a_multiple_stay_apart(times, factor, expected):
    # if the first time is rounded up, one of the two events is dropped
    df = pd.DataFrame({"v": ["a", "a"], "w": ["b", "b"], "t": times})
    with pytest.warns(UserWarning, match="2 of 2 timestamps are not a multiple"):
        g = df_to_temporal_graph(df, time_rescale=factor)
    assert g.data.edge_time.tolist() == expected


@pytest.mark.parametrize(
    "times, factor, expected",
    [
        # a 32-bit number is used as it is stored, which is 0.10000000149011612 here
        ([1000000000.0, 1000000000.5], np.float32(0.1), [9999999850, 9999999855]),
        # both quotients are just below 2**40
        ([47904922581679483, 47904922581679484], 43569.2732768798, [2**40 - 1, 2**40 - 1]),
    ],
)
def test_an_earlier_event_never_gets_the_later_time(times, factor, expected):
    with pytest.warns(UserWarning, match="2 of 2 timestamps are not a multiple"):
        g = _events_at(times, time_rescale=factor)
    assert {v: t for v, _, t in g.temporal_edges} == dict(enumerate(expected))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("time", "factor", "expected"),
    [
        # as close to 10512427/19028, 27173305/35077 and 1433869/413880 as the result of 2 / 3 is to 2/3
        (552471463107, 552.471463107, 10**9),
        (774675855974, 774.675855974, 10**9),
        (346445588093167, 3.46445588093167, 10**14),
    ],
)
def test_a_written_decimal_is_not_taken_for_a_fraction(time, factor, expected):
    assert _events_at([time], time_rescale=factor).data.edge_time.tolist() == [expected]


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(("times", "factor", "expected"), [([3, 21], 3 / 31, [31, 217]), ([1, 7], 1 / 122, [122, 854])])
def test_a_simple_fraction_is_recognised_if_it_is_printed_with_few_digits(times, factor, expected):
    # 3 / 31 is printed as 0.0967741935483871; divided by this decimal number, 21 gives 216 with a remainder
    assert len(repr(factor)) <= 19
    assert _events_at(times, time_rescale=factor).data.edge_time.tolist() == expected


@pytest.mark.filterwarnings("ignore:.* timestamps are not a multiple")
@pytest.mark.parametrize("factor", [1 / 299.792458, 1e9 / 29.97, 1e9 / 23.976, 3.141592653589793, 1 / 1234.567891])
def test_whole_numbers_are_divided_by_a_long_factor_as_it_is_stored(factor):
    # protects what was right before: whole times next to multiples of the factor
    quotients = np.floor(np.linspace(1, min(2**52 / factor, 2**50), 100))
    near = np.floor(quotients * factor).astype("int64")
    times = np.concatenate([near, near + 1])
    df = pd.DataFrame({"t": times})
    _parse_timestamp(df, time_rescale=factor)
    assert df["t"].tolist() == (times // factor).tolist()


@pytest.mark.filterwarnings("error")
def test_whole_numbers_that_are_rescaled_without_remainder_keep_their_type():
    # protects what was right before
    time = _events_at([2**60, 2**60 + 2], time_rescale=2).data.edge_time
    assert time.tolist() == [2**59, 2**59 + 1]
    assert time.dtype == torch.int64
    assert _events_at([-(2**62) - 1, 2**62 + 1], time_rescale=-1).data.edge_time.tolist() == [-(2**62) - 1, 2**62 + 1]
    for factor in (2.0, 0.5):
        assert _events_at([2, 4], time_rescale=factor).data.edge_time.dtype == torch.float64


@pytest.mark.parametrize("times", [[1, 2], [0.5, 1.5], ["2024-01-01 00:00:00", "2024-01-01 00:00:01"]])
def test_rescaling_by_zero_is_refused(times):
    with pytest.raises(ValueError, match="`time_rescale` must not be 0"):
        _events_at(times, time_rescale=0)


@pytest.mark.parametrize("times", [[1, 2], [0.5, 1.5], ["2024-01-01 00:00:00", "2024-01-01 00:00:01"]])
@pytest.mark.parametrize("factor", [float("inf"), -float("inf"), float("nan")])
def test_rescaling_by_a_number_that_is_not_finite_is_refused(times, factor):
    with pytest.raises(ValueError, match="`time_rescale` must be a finite number, but it is (-?inf|nan)"):
        _events_at(times, time_rescale=factor)


def test_format_is_not_used_for_numbers_and_a_warning_says_so(tmp_path):
    (tmp_path / "days.csv").write_text("v,w,t\na,b,20240131\nb,c,20240201\n")
    with pytest.warns(UserWarning, match="The format '%Y%m%d' is not used.*convert this column to text") as record:
        g = read_csv_temporal_graph(str(tmp_path / "days.csv"), timestamp_format="%Y%m%d")
    assert g.data.edge_time.tolist() == [20240131, 20240201]
    assert [warning.filename for warning in record] == [__file__]


@pytest.mark.filterwarnings("error")
def test_format_is_used_for_numbers_that_are_read_as_text(tmp_path):
    # protects what was right before: the way out that the warning names
    (tmp_path / "days.csv").write_text("v,w,t\na,b,20240131\nb,c,20240201\n")
    df = pd.read_csv(tmp_path / "days.csv")
    for text in (df.assign(t=df["t"].astype(str)), pd.read_csv(tmp_path / "days.csv", dtype={"t": str})):
        assert df_to_temporal_graph(text, timestamp_format="%Y%m%d").data.edge_time.tolist() == [0, 86400]
