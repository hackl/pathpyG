"""Module for database I/O operations."""

import logging
import sqlite3
import warnings
from contextlib import closing
from pathlib import Path
from typing import Union

import pandas as pd

from pathpyG.core.base_graph import BaseGraph, _stacklevel_of_caller
from pathpyG.core.graph import Graph
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.io.pandas import (
    _check_timestamps,
    _rename_columns,
    add_node_attributes,
    df_to_graph,
    df_to_temporal_graph,
    graph_to_df,
    temporal_graph_to_df,
)

logger = logging.getLogger(__name__)


def _quote_table_name(name: str) -> str:
    """Return the name of a table as a quoted SQL identifier, which SQLite never reads as SQL."""
    return '"' + name.replace('"', '""') + '"'


def read_sql(
    db_path: str,
    edge_table: str = "edges",
    node_table: str | None = None,
    source_name: str = "source",
    target_name: str = "target",
    time_name: str | None = None,
    node_name: str = "node_id",
    timestamp_format: str = "%Y-%m-%d %H:%M:%S",
    time_rescale: int = 1,
) -> Union[Graph, TemporalGraph]:
    """Read a graph from an SQL database file.

    The function reads edge and node data from specified tables in the database
    and constructs a [graph][pathpyG.Graph] or a [temporal graph][pathpyG.TemporalGraph]
    if a time column is provided. 
    
    By default, it looks for an "edges" table for edge data
    and creates a graph from the edges with optional edge attributes corresponding to other 
    columns (except source, target, and time) in the table.
    Additionally, if a node table is specified, node attributes are read from that table
    and added to the graph.

    The names of the tables are taken literally: any name that SQLite allows works without quotation marks,
    and SQL in a name is not executed.

    Parallel edges are not read: of several edges with the same source and target, only the first one is
    kept, without a message. In a temporal graph, this applies to events with the same source, target and
    timestamp, including events that become equal only when their timestamps are converted or rescaled.
    There is no option to keep all of them.

    Args:
        db_path: Path to the SQL database file.
        edge_table: Name of the table containing edges and optional edge attributes. Defaults to "edges".
        node_table: Name of the table containing nodes and optional node attributes. If None, nodes are inferred from edges. Defaults to None.
        source_name: Name of the column representing source nodes in the edge table. Defaults to "source".
        target_name: Name of the column representing target nodes in the edge table. Defaults to "target".
        time_name: Name of the column representing timestamps in the edge table. If None, edges are considered static. Defaults to None.
        node_name: Name of the column representing node IDs in the node table. Defaults to "node_id".
        timestamp_format: Format of the timestamps if time_name is provided. It is used only for text, and a warning says
            so if the column holds numbers. Defaults to "%Y-%m-%d %H:%M:%S".
        time_rescale: Number by which time values are divided (e.g., to convert microseconds to seconds). The quotients
            are rounded down, with a warning if this cuts off a remainder. See `df_to_temporal_graph`. Defaults to 1,
            meaning no rescaling and no rounding.

    Returns:
        The [graph][pathpyG.Graph] read from the database or the [temporal graph][pathpyG.TemporalGraph] if time_name is provided.

    Raises:
        ValueError: If the edge table has a column `index` or `edge_index`, the name under which the graph stores
            its edges. `pandas.DataFrame.to_sql` writes such a column unless it is called with `index=False`.
            Also if two columns of a table would be stored under the same name, such as `x` and `edge_x`, if a
            column besides those named in the arguments is called `v`, `w` or, with `time_name`, `t`, `time` or
            `edge_time`, or if `time_rescale` is 0, or if a row has no timestamp in the column `time_name`. Such a
            table can be read with `pandas.read_sql_query` and passed to `df_to_temporal_graph` without these rows.
    """
    with closing(sqlite3.connect(db_path)) as conn:
        # Read edges
        edge_query = f"SELECT * FROM {_quote_table_name(edge_table)}"
        edges_df = _rename_columns(pd.read_sql_query(edge_query, conn), {source_name: "v", target_name: "w"})

        # Create graph
        g: Union[Graph, TemporalGraph]
        if time_name and time_name in edges_df.columns:
            _check_timestamps(edges_df[time_name], time_name)
            edges_df = _rename_columns(edges_df, {time_name: "t"})
            g = df_to_temporal_graph(df=edges_df, timestamp_format=timestamp_format, time_rescale=time_rescale)
        else:
            if time_name:
                warnings.warn(
                    f"Column '{time_name}' not found in edge table. Reading as static graph.",
                    stacklevel=_stacklevel_of_caller(),
                )
            g = df_to_graph(df=edges_df)

        # Read and add node attributes if node_table is provided
        if node_table:
            node_query = f"SELECT * FROM {_quote_table_name(node_table)}"
            nodes_df = _rename_columns(pd.read_sql_query(node_query, conn), {node_name: "v"})
            add_node_attributes(df=nodes_df, g=g)

    return g


def write_sql(g: BaseGraph, db_path: str | Path, edge_table: str = "edges", node_table: str = "nodes") -> None:
    """Write a graph to an SQL database file.

    The function writes edge and node data from a [graph][pathpyG.Graph] or a [temporal graph][pathpyG.TemporalGraph]
    to specified tables in the database. By default, it writes to "edges" and "nodes" tables,
    storing edges and edge attributes, as well as nodes and node attributes, respectively.
    For a [temporal graph][pathpyG.TemporalGraph], the time attribute is also included in the edges table.
    SQLite stores one value per cell, so attributes with several values per node or edge cannot be written.
    If the file exists, the two tables are replaced and all other tables in it are kept. A warning names the
    tables that are replaced.
    To replace a table, write its name with the same upper and lower case as in the file; if only the case
    differs, SQLite refuses the new table with an error.

    Args:
        g: The [graph][pathpyG.Graph] or [temporal graph][pathpyG.TemporalGraph] to write to the database.
        db_path: Path to the SQL database file.
        edge_table: Name of the table to store edges and edge attributes. Defaults to "edges".
        node_table: Name of the table to store nodes and node attributes. Defaults to "nodes".

    Raises:
        ValueError: If `edge_table` and `node_table` name the same table. SQLite does not distinguish the
            upper and lower case of the letters A to Z in the name of a table.
    """
    # Like SQLite, `bytes.lower` changes the letters A to Z only: "Ä" and "ä" are two tables
    if edge_table.encode().lower() == node_table.encode().lower():
        raise ValueError(
            f"edge_table and node_table must name two different tables, got {edge_table!r} and {node_table!r}. "
            "SQLite does not distinguish upper and lower case in the names of tables."
        )

    if isinstance(db_path, str):
        db_path = Path(db_path)
    if db_path.exists():
        with closing(sqlite3.connect(db_path)) as conn:
            names = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type = 'table'", conn)["name"].tolist()
        # pandas replaces a table only if its name is written in the same way
        replaced = [name for name in (edge_table, node_table) if name in names]
        if replaced:
            warnings.warn(
                f"Database file {db_path} already exists. The {'tables' if len(replaced) > 1 else 'table'} "
                f"{' and '.join(map(repr, replaced))} in it will be replaced; all other tables are kept.",
                stacklevel=_stacklevel_of_caller(),
            )

    conn = sqlite3.connect(db_path)

    # Write edges
    if isinstance(g, TemporalGraph):
        edges_df = temporal_graph_to_df(g)
    else:
        edges_df = graph_to_df(g)
    edges_df.to_sql(edge_table, conn, if_exists="replace", index=False)

    # Write nodes
    nodes_df = pd.DataFrame({"v": list(g.nodes)})
    for attr_name in g.node_attrs():
        nodes_df[attr_name] = g.data[attr_name]
    nodes_df.to_sql(node_table, conn, if_exists="replace", index=False)

    conn.commit()
    conn.close()
