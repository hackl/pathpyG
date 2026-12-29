"""Tables, files and the graphs they describe, worked out row by row.

A table is a dictionary {column name: list of values}. The columns `v` and `w` hold the source and
the target, `t` the time stamp, every other column is an attribute. A graph is described by its
contents: {"temporal": bool, "nodes": {ID: {attribute: value}}, "edges": [{"v": ..., "w": ...,
attribute: value}]} with one row per direction for an undirected edge, and `t` in every row of a
temporal graph.

Rows are matched to nodes and edges by their IDs only. Origin of every value: brute force over the
rows, unless a docstring says otherwise.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import zipfile
from itertools import permutations
from pathlib import Path
from typing import Any, Iterable, Iterator

from .zoo import GraphSpec, TemporalSpec

Table = dict[str, list]
Row = dict[str, Any]
Contents = dict[str, Any]

########################################################################################
# Tables made from zoo entries
########################################################################################


def edge_table(spec: GraphSpec | TemporalSpec) -> Table:
    """Return one row per edge or event as the entry lists them, with two attributes.

    `weight` and `label` differ in every row, so a value in the wrong place is always noticed.
    """
    rows = spec.events if isinstance(spec, TemporalSpec) else spec.edges
    table: Table = {"v": [row[0] for row in rows], "w": [row[1] for row in rows]}
    if isinstance(spec, TemporalSpec):
        table["t"] = [row[2] for row in rows]
    table["weight"] = [position + 0.5 for position in range(len(rows))]
    table["label"] = [f"edge {position}" for position in range(len(rows))]
    return table


def both_directions(table: Table, directed: bool) -> Table:
    """Return the table with one row per direction: an undirected edge that is no self-loop twice.

    Both directions of an undirected edge carry the same attributes.
    """
    result: list[Row] = []
    for row in rows_of(table):
        result.append(row)
        if not directed and row["v"] != row["w"]:
            result.append({**row, "v": row["w"], "w": row["v"]})
    return table_of(result, list(table))


def node_table(spec: GraphSpec | TemporalSpec, id_column: str = "v") -> Table:
    """Return one row per node in index order with two attributes that differ in every row.

    The nodes are named by their ID (`id_column="v"`) or by their position (`id_column="index"`).
    """
    return {
        id_column: list(range(len(spec.nodes))) if id_column == "index" else list(spec.nodes),
        "size": [100 + position for position in range(len(spec.nodes))],
        "name": [f"node {position}" for position in range(len(spec.nodes))],
    }


def in_order_of(table: Table, column: str, order: Iterable[Any]) -> Table:
    """Return the table with its rows sorted by the position of `column` in `order`, stable."""
    position = {value: index for index, value in enumerate(order)}
    return table_of(sorted(rows_of(table), key=lambda row: position[row[column]]), list(table))


def row_orders(table: Table) -> Iterator[Table]:
    """Return the table in every order of its rows.

    More than four rows: every rotation, forwards and backwards.
    """
    rows = rows_of(table)
    if len(rows) <= 4:
        orders: Iterable = permutations(rows)
    else:
        orders = [start[k:] + start[:k] for start in (rows, rows[::-1]) for k in range(len(rows))]
    for order in orders:
        yield table_of(order, list(table))


def rows_of(table: Table) -> list[Row]:
    """Return the rows of a table as dictionaries."""
    return [dict(zip(table, values)) for values in zip(*table.values())]


def table_of(rows: Iterable[Row], columns: list[str]) -> Table:
    """Return rows as a table with the given columns."""
    rows = list(rows)
    return {column: [row[column] for row in rows] for column in columns}


def first_of_each(table: Table, columns: tuple[str, ...], directed: bool = True) -> Table:
    """Keep the first of all rows that agree in `columns`; undirected, a-b and b-a agree.

    That the first row wins is what pathpyG does today; its documentation says only that multiple
    edges are ignored.
    """
    kept, seen = [], set()
    for row in rows_of(table):
        key = tuple(row[column] for column in columns)
        if not directed:
            key = tuple(sorted(key))
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return table_of(kept, list(table))


########################################################################################
# The graph that a table describes
########################################################################################


def contents(edges: Table, directed: bool, nodes: Table | list | None = None) -> Contents:
    """Return the nodes and edges that a table describes; with a column `t` they are temporal.

    `nodes` is a node table with the column `v`, a list of IDs, or None for the IDs in the edges.
    """
    if nodes is None:
        nodes = list(dict.fromkeys([*edges["v"], *edges["w"]]))
    if isinstance(nodes, list):
        nodes = {"v": nodes}
    return {
        "temporal": "t" in edges,
        "nodes": {row.pop("v"): row for row in rows_of(nodes)},
        "edges": rows_of(both_directions(edges, directed)),
    }


def sorted_rows(rows: Iterable[Row]) -> list[Row]:
    """Return rows in an order that depends only on their values, so that 1 and 1.0 sort alike."""

    def key(row: Row) -> list[tuple]:
        return [
            (column, 0, float(value), "") if isinstance(value, (int, float)) else (column, 1, 0.0, repr(value))
            for column, value in sorted(row.items())
        ]

    return sorted(rows, key=key)


########################################################################################
# Files, written and read without pandas
########################################################################################


def write_csv_file(path: Path, table: Table, sep: str = ",", header: bool = True) -> None:
    """Write a table with the csv module of Python."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, delimiter=sep)
        if header:
            writer.writerow(table)
        writer.writerows(zip(*table.values()))


def as_text(rows: Iterable[Row]) -> list[Row]:
    """Return the rows as a CSV file holds them: every value as text."""
    return [{column: str(value) for column, value in row.items()} for row in rows]


def write_database(path: Path, tables: dict[str, Table]) -> None:
    """Write tables into an SQLite file with the sqlite3 module of Python."""
    connection = sqlite3.connect(path)
    for name, table in tables.items():
        connection.execute(f'CREATE TABLE "{name}" ({", ".join(table)})')
        marks = ", ".join("?" for _ in table)
        connection.executemany(f'INSERT INTO "{name}" VALUES ({marks})', list(zip(*table.values())))
    connection.commit()
    connection.close()


def netzschleuder_answers(
    base_url: str, name: str, network: str | None, spec: GraphSpec | TemporalSpec
) -> dict[str, bytes]:
    """Return what the netzschleuder server answers for one network, keyed by request address.

    The addresses are those of https://networks.skewed.de/api: the record is at /api/net/<name>, the
    data at /net/<name>/files/<network>.csv.zip, where a data set with a single network uses its own
    name. The archive holds edges.csv and nodes.csv, whose first columns are called "# source" and
    "# index". By hand.
    """
    properties = {"is_directed": spec.directed, "num_vertices": len(spec.nodes)}
    record = {"analyses": properties if network is None else {network: properties, "another": properties}}
    edges, nodes = edge_table(spec), node_table(spec, "index")
    headers = {"v": "# source", "w": "target", "t": "time", "index": "# index"}
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as files:
        for filename, table in (("edges.csv", edges), ("nodes.csv", nodes)):
            lines = [", ".join(headers.get(column, column) for column in table)]
            lines += [", ".join(str(value) for value in values) for values in zip(*table.values())]
            files.writestr(filename, "\n".join(lines) + "\n")
    return {
        f"{base_url}/api/net/{name}": json.dumps(record).encode(),
        f"{base_url}/net/{name}/files/{network or name}.csv.zip": archive.getvalue(),
    }
