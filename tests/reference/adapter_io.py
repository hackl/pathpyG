"""The calls of pathpyG that read and write tables, CSV files, SQLite files and netzschleuder data.

A table is a dictionary {column name: list of values}. A graph is returned as its contents:
{"temporal": bool, "nodes": {ID: {attribute: value}}, "edges": [{"v": ..., "w": ..., attribute: value}]}
with one row per stored edge, and `t` in every row of a temporal graph. The prefixes `edge_` and `node_`, which
pathpyG puts before the names of attributes, are removed.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import torch

import pathpyG as pp

from .adapter import build_graph, build_temporal_graph, plain
from .zoo import GraphSpec, TemporalSpec

########################################################################################
# Helpers
########################################################################################


def _build(spec: GraphSpec | TemporalSpec) -> pp.Graph:
    return build_temporal_graph(spec) if isinstance(spec, TemporalSpec) else build_graph(spec)


def _frame(table: dict[str, list], header: bool = True) -> pd.DataFrame:
    """Return a table as data frame; without header the columns are numbered."""
    frame = pd.DataFrame(table)
    if not header:
        frame.columns = range(len(table))
    return frame


def _frame_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return the rows of a data frame with plain column names."""
    columns = [name.removeprefix("edge_").removeprefix("node_") for name in frame.columns]
    return [dict(zip(columns, values)) for values in zip(*(frame[name].tolist() for name in frame.columns))]


def _edge_ids(g: pp.Graph) -> list[tuple]:
    """Return (source, target) or (source, target, time) for every stored edge."""
    return plain(g.temporal_edges if isinstance(g, pp.TemporalGraph) else g.edges)


def graph_contents(g: pp.Graph) -> dict[str, Any]:
    """Return the nodes and the stored edges of a graph with all their attributes."""
    nodes: dict[Any, dict] = {node: {} for node in plain(g.nodes)}
    assert len(nodes) == g.n, f"{len(nodes)} different node IDs for {g.n} nodes"
    for name in g.node_attrs():
        values = plain(g.data[name])
        assert len(values) == len(nodes), f"{len(values)} values of {name} for {len(nodes)} nodes"
        for node, value in zip(nodes, values):
            nodes[node][name.removeprefix("node_")] = value
    edges: list[dict] = [dict(zip(("v", "w", "t"), edge)) for edge in _edge_ids(g)]
    for name in g.edge_attrs():
        if name == "edge_time" and isinstance(g, pp.TemporalGraph):
            # the time stamps are compared as the entry "t" of the events
            continue
        values = plain(g.data[name])
        assert isinstance(values, list), f"{name} is {values!r} instead of one value per edge"
        assert len(values) == len(edges), f"{len(values)} values of {name} for {len(edges)} stored edges"
        for edge, value in zip(edges, values):
            edge[name.removeprefix("edge_")] = value
    return {"temporal": isinstance(g, pp.TemporalGraph), "nodes": nodes, "edges": edges}


def _build_with_attributes(
    spec: GraphSpec | TemporalSpec, edges: dict[str, list], nodes: dict[str, list] | None = None
) -> pp.Graph:
    """Return the graph of a zoo entry with attributes that are set directly, not through pp.io.

    `edges` has one row per stored edge; a row is given to the first edge with its IDs that is free.
    `nodes` has its rows in index order.
    """
    g = _build(spec)
    keys = [name for name in ("v", "w", "t") if name in edges]
    waiting = list(zip(*(edges[name] for name in keys)))
    rows = []
    for edge in _edge_ids(g):
        row = waiting.index(tuple(edge))
        waiting[row] = None
        rows.append(row)
    for name in edges:
        if name not in keys:
            g.data[f"edge_{name}"] = _attribute([edges[name][row] for row in rows])
    for name in nodes or {}:
        if name != "v":
            g.data[f"node_{name}"] = _attribute(nodes[name])
    return g


def _attribute(values: list) -> Any:
    """Return values the way pathpyG stores them: text as array, numbers as tensor."""
    return np.array(values) if values and isinstance(values[0], str) else torch.tensor(values)


########################################################################################
# Data frames
########################################################################################


def graph_from_table(
    table: dict[str, list],
    directed: bool = True,
    multi_edges: bool = True,
    num_nodes: int | None = None,
    header: bool = True,
    nodes: dict[str, list] | None = None,
) -> dict[str, Any]:
    """Return the contents of the graph read from a table, with the attributes of a node table."""
    g = pp.io.df_to_graph(
        _frame(table, header), is_undirected=not directed, multiedges=multi_edges, num_nodes=num_nodes
    )
    if nodes is not None:
        pp.io.add_node_attributes(_frame(nodes), g)
    return graph_contents(g)


def table_is_read_as_directed(table: dict[str, list], directed: bool) -> bool:
    """Return whether the graph read from a table is directed."""
    return pp.io.df_to_graph(_frame(table), is_undirected=not directed).is_directed()


def temporal_graph_from_table(
    table: dict[str, list], multi_edges: bool = True, header: bool = True, dates: bool = False, **options: Any
) -> dict[str, Any]:
    """Return the contents of the temporal graph read from a table.

    `dates` turns the text in column `t` into dates first. Options: `timestamp_format`, `time_rescale`,
    `num_nodes`.
    """
    frame = _frame(table)
    if dates:
        frame["t"] = pd.to_datetime(frame["t"])
    if not header:
        frame.columns = range(len(table))
    return graph_contents(pp.io.df_to_temporal_graph(frame, multiedges=multi_edges, **options))


def graph_with_edge_attributes(spec: GraphSpec | TemporalSpec, table: dict[str, list]) -> dict[str, Any]:
    """Return the contents of the graph after the attributes in an edge table were added."""
    g = _build(spec)
    pp.io.add_edge_attributes(_frame(table), g, time_attr="t" if isinstance(spec, TemporalSpec) else None)
    return graph_contents(g)


def graph_with_node_attributes(spec: GraphSpec | TemporalSpec, table: dict[str, list]) -> dict[str, Any]:
    """Return the contents of the graph after the attributes in a node table were added."""
    g = _build(spec)
    pp.io.add_node_attributes(_frame(table), g)
    return graph_contents(g)


def table_from_graph(
    spec: GraphSpec | TemporalSpec, edges: dict[str, list], node_indices: bool = False
) -> list[dict[str, Any]]:
    """Return the rows of the table that a graph is turned into."""
    g = _build_with_attributes(spec, edges)
    to_frame = pp.io.temporal_graph_to_df if isinstance(spec, TemporalSpec) else pp.io.graph_to_df
    return _frame_rows(to_frame(g, node_indices=node_indices))


def graph_through_table(spec: GraphSpec | TemporalSpec, edges: dict[str, list]) -> dict[str, Any]:
    """Return the contents of a graph that was turned into a table and read again.

    The table has one row per stored edge, so it is read as a directed graph. Whether the rows a-b and b-a
    of an undirected graph with multi-edges are one edge or two is not decided.
    """
    g = _build_with_attributes(spec, edges)
    if isinstance(spec, TemporalSpec):
        return graph_contents(pp.io.df_to_temporal_graph(pp.io.temporal_graph_to_df(g), multiedges=True))
    return graph_contents(pp.io.df_to_graph(pp.io.graph_to_df(g), multiedges=True))


def table_before_and_after(
    function: str, table: dict[str, list], header: bool = True, spec: Any = None, **options: Any
) -> tuple[dict, dict]:
    """Return the names, types and values of the caller's data frame before and after a call.

    `function` is "read graph", "read temporal graph", "add edges" or "add nodes".
    """
    frame = _frame(table, header)

    def state() -> dict[str, Any]:
        return {
            "columns": [str(name) for name in frame.columns],
            "types": [str(dtype) for dtype in frame.dtypes],
            "values": [frame[name].tolist() for name in frame.columns],
        }

    before = state()
    if function == "read graph":
        pp.io.df_to_graph(frame, **options)
    elif function == "read temporal graph":
        pp.io.df_to_temporal_graph(frame, **options)
    elif function == "add edges":
        pp.io.add_edge_attributes(frame, _build(spec), time_attr="t" if isinstance(spec, TemporalSpec) else None)
    elif function == "add nodes":
        pp.io.add_node_attributes(frame, _build(spec))
    else:
        raise ValueError(function)
    return before, state()


########################################################################################
# CSV files
########################################################################################


def graph_from_csv(
    path: Path, directed: bool = True, multi_edges: bool = True, sep: str = ",", header: bool = True
) -> dict[str, Any]:
    """Return the contents of the graph read from a CSV file."""
    return graph_contents(
        pp.io.read_csv_graph(str(path), sep=sep, header=header, is_undirected=not directed, multiedges=multi_edges)
    )


def temporal_graph_from_csv(path: Path, sep: str = ",", header: bool = True, **options: Any) -> dict[str, Any]:
    """Return the contents of the temporal graph read from a CSV file with all its events."""
    return graph_contents(
        pp.io.read_csv_temporal_graph(str(path), sep=sep, header=header, multiedges=True, **options)
    )


def csv_rows_of_graph(
    spec: GraphSpec | TemporalSpec, edges: dict[str, list], path: Path, node_indices: bool = False
) -> list[dict[str, str]]:
    """Return the rows of the CSV file that a graph is written to, every value as text."""
    pp.io.write_csv(_build_with_attributes(spec, edges), node_indices=node_indices, path_or_buf=str(path))
    with open(path, newline="") as file:
        return [{name.removeprefix("edge_"): value for name, value in row.items()} for row in csv.DictReader(file)]


def graph_through_csv(spec: GraphSpec | TemporalSpec, edges: dict[str, list], path: Path) -> dict[str, Any]:
    """Return the contents of a graph that was written to a CSV file and read again.

    The file has one row per stored edge and is read as a directed graph, as in `graph_through_table`.
    """
    pp.io.write_csv(_build_with_attributes(spec, edges), path_or_buf=str(path))
    if isinstance(spec, TemporalSpec):
        return temporal_graph_from_csv(path)
    return graph_from_csv(path)


def paths_from_csv(path: Path, weight: bool, sep: str) -> list[tuple[list, float]]:
    """Return the node sequence and the weight of every path in an n-gram file."""
    paths = pp.io.read_csv_path_data(str(path), weight=weight, sep=sep)
    weights = plain(paths.data.dag_weight)
    return [(plain(paths.get_walk(i)), weights[i]) for i in range(paths.num_paths)]


########################################################################################
# SQLite files
########################################################################################


def graph_from_database(path: Path, **options: Any) -> dict[str, Any]:
    """Return the contents of the graph read from an SQLite file; the options are those of read_sql."""
    return graph_contents(pp.io.read_sql(str(path), **options))


def database_rows_of_graph(
    spec: GraphSpec | TemporalSpec, edges: dict[str, list], nodes: dict[str, list], path: Path
) -> dict[str, list[dict[str, Any]]]:
    """Return the rows of the tables `edges` and `nodes` that a graph is written to."""
    pp.io.write_sql(_build_with_attributes(spec, edges, nodes), path)
    connection = sqlite3.connect(path)
    result = {}
    for table in ("edges", "nodes"):
        cursor = connection.execute(f"SELECT * FROM {table}")
        names = [column[0].removeprefix("edge_").removeprefix("node_") for column in cursor.description]
        result[table] = [dict(zip(names, row)) for row in cursor.fetchall()]
    connection.close()
    return result


def graph_through_database(
    spec: GraphSpec | TemporalSpec,
    edges: dict[str, list],
    nodes: dict[str, list],
    path: Path,
    name_time: bool = True,
    edge_table: str = "edges",
    node_table: str = "nodes",
) -> dict[str, Any]:
    """Return the contents of a graph that was written to an SQLite file and read again.

    `name_time` tells the reader the name of the time column.
    """
    g = _build_with_attributes(spec, edges, nodes)
    pp.io.write_sql(g, path, edge_table=edge_table, node_table=node_table)
    time_name = "t" if name_time and isinstance(spec, TemporalSpec) else None
    return graph_contents(
        pp.io.read_sql(str(path), edge_table=edge_table, node_table=node_table, time_name=time_name)
    )


########################################################################################
# netzschleuder, with a function in the place of the network
########################################################################################


class _Server:
    """Answers requests from a dictionary {address: bytes} and keeps the addresses."""

    def __init__(self, answers: dict[str, bytes] | None = None, error: Exception | None = None) -> None:
        self.answers, self.error, self.addresses = answers, error, []

    def __call__(self, address: str, *args: Any, **kwargs: Any) -> io.BytesIO:
        self.addresses.append(address)
        if self.error is not None:
            raise self.error
        if self.answers is None:
            return io.BytesIO(b"{}")
        if address not in self.answers:
            raise HTTPError(address, 404, "Not Found", None, None)  # type: ignore[arg-type]
        return io.BytesIO(self.answers[address])


def netzschleuder_list_address(base_url: str, parameters: dict[str, str]) -> str:
    """Return the address that is requested for the list of data sets."""
    server = _Server()
    with patch("urllib.request.urlopen", server):
        pp.io.list_netzschleuder_records(base_url, **parameters)
    return server.addresses[0]


def netzschleuder_record_address(base_url: str, name: str) -> str:
    """Return the address that is requested for the record of a data set."""
    server = _Server()
    with patch("urllib.request.urlopen", server):
        pp.io.read_netzschleuder_record(name, base_url)
    return server.addresses[0]


def netzschleuder_graph(
    answers: dict[str, bytes], base_url: str, name: str, network: str | None = None, time_attr: str | None = None
) -> tuple[list[str], dict[str, Any]]:
    """Return the requested addresses and the contents of the graph read from the given answers."""
    server = _Server(answers)
    with patch("urllib.request.urlopen", server):
        g = pp.io.read_netzschleuder_graph(name, network, multiedges=True, time_attr=time_attr, base_url=base_url)
    return server.addresses, graph_contents(g)


def netzschleuder_error_message(function: str, base_url: str, error: Exception) -> str:
    """Return the message of the exception raised when every request fails with `error`.

    `function` is "list", "record" or "graph".
    """
    calls = {
        "list": lambda: pp.io.list_netzschleuder_records(base_url),
        "record": lambda: pp.io.read_netzschleuder_record("karate", base_url),
        "graph": lambda: pp.io.read_netzschleuder_graph("karate", base_url=base_url),
    }
    with patch("urllib.request.urlopen", _Server(error=error)):
        try:
            calls[function]()
        except Exception as raised:
            return str(raised)
    raise AssertionError("no exception was raised")
