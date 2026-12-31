"""Unit tests for sql.py module."""

import sqlite3
import warnings
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from pathpyG.core.graph import Graph
from pathpyG.io.sql import read_sql, write_sql


class TestReadSql:
    """Tests for read_sql function."""

    def test_read_sql_static_graph(self, tmp_path):
        """Test reading a static graph from SQL database."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)

        # Create test edge table
        edges_data = {"source": ["A", "B", "C"], "target": ["B", "C", "A"], "weight": [1.0, 2.0, 3.0]}
        edges_df = pd.DataFrame(edges_data)
        edges_df.to_sql("edges", conn, if_exists="replace", index=False)
        conn.close()

        # Read graph
        g = read_sql(str(db_path))

        assert isinstance(g, Graph)
        assert len(g.nodes) == 3
        assert len(g.edges) == 3
        assert g.data["edge_weight"].tolist() == [1.0, 2.0, 3.0]

    def test_read_sql_temporal_graph(self, tmp_path):
        """Test reading a temporal graph from SQL database."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)

        # Create test edge table with timestamps
        edges_data = {
            "source": ["A", "B", "C"],
            "target": ["B", "C", "A"],
            "timestamp": ["2023-01-01 10:00:00", "2023-01-01 10:00:10", "2023-01-01 10:00:25"],
        }
        edges_df = pd.DataFrame(edges_data)
        edges_df.to_sql("edges", conn, if_exists="replace", index=False)
        conn.close()

        # Read temporal graph
        g = read_sql(str(db_path), time_name="timestamp")

        assert len(g.nodes) == 3
        assert len(g.temporal_edges) == 3
        assert "edge_time" in g.data
        assert g.data["edge_time"].tolist() == [0, 10, 25]

    def test_read_sql_with_node_table(self, tmp_path):
        """Test reading graph with node attributes from separate node table."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)

        # Create edge table
        edges_data = {"source": ["A", "B"], "target": ["B", "C"]}
        pd.DataFrame(edges_data).to_sql("edges", conn, if_exists="replace", index=False)

        # Create node table with attributes
        nodes_data = {
            "node_id": ["A", "B", "C"],
            "label": ["Node A", "Node B", "Node C"],
            "color": ["red", "blue", "green"],
        }
        pd.DataFrame(nodes_data).to_sql("nodes", conn, if_exists="replace", index=False)
        conn.close()

        # Read graph
        g = read_sql(str(db_path), node_table="nodes")

        assert g.nodes == ["A", "B", "C"]
        assert g.data["node_label"].tolist() == ["Node A", "Node B", "Node C"]
        assert g.data["node_color"].tolist() == ["red", "blue", "green"]
        assert g.data.edge_index.shape[1] == 2

    def test_read_sql_custom_column_names(self, tmp_path):
        """Test reading graph with custom column names."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)

        # Create edge table with custom column names
        edges_data = {"from_node": ["X", "Y"], "to_node": ["Y", "Z"]}
        pd.DataFrame(edges_data).to_sql("my_edges", conn, if_exists="replace", index=False)
        conn.close()

        # Read graph with custom names
        g = read_sql(str(db_path), edge_table="my_edges", source_name="from_node", target_name="to_node")

        assert len(g.nodes) == 3
        assert len(g.edges) == 2

    def test_read_sql_missing_time_column(self, tmp_path):
        """Test reading graph when time_name column doesn't exist."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)

        edges_data = {"source": ["A", "B"], "target": ["B", "C"]}
        pd.DataFrame(edges_data).to_sql("edges", conn, if_exists="replace", index=False)
        conn.close()

        # Should return static graph even if time_name is specified but not present and give a warning
        with pytest.warns(UserWarning, match="Column 'nonexistent_time' not found") as caught:
            g = read_sql(str(db_path), time_name="nonexistent_time")
        assert [warning.filename for warning in caught] == [__file__]

        assert isinstance(g, Graph)
        assert len(g.edges) == 2

    def test_read_sql_closes_the_database_if_the_warning_is_an_error(self, tmp_path):
        """Test that no connection stays open if the program turns warnings into errors."""
        db_path = tmp_path / "test.db"
        with closing(sqlite3.connect(db_path)) as conn:
            pd.DataFrame({"source": ["A"], "target": ["B"]}).to_sql("edges", conn, index=False)

        with closing(sqlite3.connect(db_path)) as conn, warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with patch("pathpyG.io.sql.sqlite3.connect", return_value=conn):
                with pytest.raises(UserWarning, match="Column 'time' not found"):
                    read_sql(db_path, time_name="time")
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")

    def test_read_sql_index_column_is_refused(self, tmp_path):
        """Test that a column `index`, which pandas writes by default, is named in the error."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        pd.DataFrame({"source": ["A", "B"], "target": ["B", "C"], "time": [1, 2]}).to_sql("edges", conn)
        conn.close()

        for time_name in (None, "time"):
            with pytest.raises(ValueError, match="column 'index' would replace 'edge_index'"):
                read_sql(str(db_path), time_name=time_name)

    def test_read_sql_second_column_of_times_is_refused(self, tmp_path):
        """Test that a column `time` beside the column with the timestamps does not replace them."""
        db_path = tmp_path / "test.db"
        table = pd.DataFrame({"source": ["A", "B"], "target": ["B", "C"], "stamp": [3, 1], "time": [10, 20]})
        with closing(sqlite3.connect(db_path)) as conn:
            table.to_sql("edges", conn, index=False)

        with pytest.raises(ValueError, match="column 'time' would replace 'edge_time'"):
            read_sql(str(db_path), time_name="stamp")
        # without timestamps, it is an attribute of the edges
        assert read_sql(str(db_path))["edge_time"].tolist() == [10, 20]

    def test_read_sql_column_of_mixed_numbers_is_refused(self, tmp_path):
        """Test that a number with decimals is not cut off in a column without a type that starts with a text."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE edges (source TEXT, target TEXT, amount)")
        conn.executemany("INSERT INTO edges VALUES (?, ?, ?)", [("A", "B", "1"), ("B", "C", 2.7), ("C", "A", 3)])
        conn.commit()
        conn.close()

        with pytest.raises(ValueError, match="column 'amount'"):
            read_sql(str(db_path))

    @pytest.mark.parametrize(
        "name",
        [
            "my edges",
            "my-edges",
            "2024-edges",
            "order",
            'e"q',
            "e`q",
            '"edges"',
            "[edges]",
            "main.edges",
            "edges old",
            "edges --backup",
            "edges WHERE weight > 1",
            "secret UNION SELECT * FROM edges",
            "edges; DROP TABLE secret",
        ],
    )
    def test_read_sql_reaches_the_table_of_that_name(self, tmp_path, name):
        """Test that every name reaches its own table, for the edges and for the nodes."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        for table in ("edges", "secret"):
            pd.DataFrame({"source": ["X", "Y"], "target": ["Y", "X"], "weight": [1, 2]}).to_sql(
                table, conn, index=False
            )
        pd.DataFrame({"source": ["A", "B"], "target": ["B", "C"], "weight": [3, 4]}).to_sql(name, conn, index=False)
        conn.close()

        g = read_sql(str(db_path), edge_table=name)
        assert g.nodes == ["A", "B", "C"]
        assert g.data["edge_weight"].tolist() == [3, 4]

        db_path = tmp_path / "nodes.db"
        conn = sqlite3.connect(db_path)
        pd.DataFrame({"source": ["A", "B"], "target": ["B", "C"], "weight": [3, 4]}).to_sql("edges", conn, index=False)
        pd.DataFrame({"node_id": ["A", "B", "C"], "size": [5, 6, 7]}).to_sql(name + "_n", conn, index=False)
        conn.close()

        g = read_sql(str(db_path), node_table=name + "_n")
        assert g.data["node_size"].tolist() == [5, 6, 7]

    @pytest.mark.parametrize(
        "name",
        [
            "edges old",
            "edges --backup",
            "edges WHERE weight > 1",
            "secret UNION SELECT * FROM edges",
            "main.edges",
            '"edges"',
            "[edges]",
        ],
    )
    def test_read_sql_does_not_execute_sql_in_a_table_name(self, tmp_path, name):
        """Test that a name that is no table is an error, also if it is valid SQL."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        for table in ("edges", "secret"):
            pd.DataFrame({"source": ["X", "Y"], "target": ["Y", "X"], "weight": [1, 2]}).to_sql(
                table, conn, index=False
            )
        pd.DataFrame({"node_id": ["X", "Y"], "size": [5, 6]}).to_sql("nodes", conn, index=False)
        conn.close()

        with pytest.raises(pd.errors.DatabaseError, match="no such table"):
            read_sql(str(db_path), edge_table=name)
        with pytest.raises(pd.errors.DatabaseError, match="no such table"):
            read_sql(str(db_path), node_table=name.replace("edges", "nodes"))

    def test_read_sql_ignores_the_case_of_table_names(self, tmp_path):
        """Test that upper and lower case still do not matter, as everywhere in SQLite."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        pd.DataFrame({"source": ["A"], "target": ["B"]}).to_sql("Edges", conn, index=False)
        pd.DataFrame({"node_id": ["A", "B"], "size": [5, 6]}).to_sql("Nodes", conn, index=False)
        conn.close()

        g = read_sql(str(db_path), edge_table="edges", node_table="NODES")

        assert g.nodes == ["A", "B"]
        assert g.data["node_size"].tolist() == [5, 6]


class TestWriteSql:
    """Tests for write_sql function."""

    def test_write_sql_creates_database(self, tmp_path):
        """Test that write_sql creates a database file."""
        db_path = tmp_path / "output.db"

        # Create a simple graph
        g = Graph.from_edge_list([("A", "B"), ("B", "C")])

        # Write to database
        write_sql(g, db_path)

        assert db_path.exists()

    def test_write_sql_creates_tables(self, tmp_path):
        """Test that write_sql creates edge and node tables."""
        db_path = tmp_path / "output.db"

        g = Graph.from_edge_list([("A", "B"), ("B", "C")])
        write_sql(g, db_path)

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Check tables exist
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        assert "edges" in tables
        assert "nodes" in tables
        conn.close()

    def test_write_sql_custom_table_names(self, tmp_path):
        """Test write_sql with custom table names."""
        db_path = tmp_path / "output.db"

        g = Graph.from_edge_list([("A", "B")])

        write_sql(g, db_path, edge_table="my_edges", node_table="my_nodes")

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        assert "my_edges" in tables
        assert "my_nodes" in tables
        conn.close()

    def test_write_sql_overwrite_warning(self, tmp_path):
        """Test that write_sql gives a warning when overwriting existing database."""
        db_path = tmp_path / "output.db"

        g = Graph.from_edge_list([("A", "B")])

        # Write once
        write_sql(g, db_path)

        # Write again and check for warning
        with pytest.warns(UserWarning, match="already exists") as caught:
            write_sql(g, db_path)
        assert [warning.filename for warning in caught] == [__file__]

    def test_write_sql_warning_names_what_is_replaced(self, tmp_path):
        """Test that only the two tables are replaced and that the warning says so."""
        db_path = tmp_path / "output.db"
        conn = sqlite3.connect(db_path)
        pd.DataFrame({"x": [1, 2]}).to_sql("other", conn, index=False)
        pd.DataFrame({"x": [3]}).to_sql("my_edges", conn, index=False)
        conn.close()

        with pytest.warns(UserWarning) as caught:
            write_sql(Graph.from_edge_list([("A", "B")]), db_path, edge_table="my_edges", node_table="my_nodes")
        message = str(caught[0].message)

        assert str(db_path) in message
        assert "overwritten" not in message
        assert "The table 'my_edges' in it will be replaced" in message
        assert "my_nodes" not in message
        assert "other tables are kept" in message
        conn = sqlite3.connect(db_path)
        assert conn.execute("SELECT * FROM other").fetchall() == [(1,), (2,)]
        assert conn.execute("SELECT * FROM my_edges").fetchall() == [("A", "B")]
        conn.close()

    def test_write_sql_does_not_warn_for_a_new_file(self, tmp_path):
        """Test that there is no warning if there is nothing to replace."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            write_sql(Graph.from_edge_list([("A", "B")]), tmp_path / "new.db")

    @pytest.mark.parametrize("content", ["other tables", "nothing"])
    def test_write_sql_does_not_warn_if_no_table_is_replaced(self, tmp_path, content):
        """Test that a file without the two tables is no reason for a warning."""
        db_path = tmp_path / "output.db"
        g = Graph.from_edge_list([("A", "B")])
        if content == "nothing":
            db_path.touch()
        else:
            write_sql(g, db_path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            write_sql(g, db_path, edge_table="edges2", node_table="nodes2")
        assert read_sql(db_path, edge_table="edges2", source_name="v", target_name="w").m == 1

    def test_write_sql_does_not_announce_a_table_that_sqlite_refuses(self, tmp_path):
        """Test that a table is not reported as replaced if only the case of its name differs."""
        db_path = tmp_path / "output.db"
        g = Graph.from_edge_list([("A", "B")])
        write_sql(g, db_path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(sqlite3.OperationalError, match="already exists"):
                write_sql(g, db_path, edge_table="Edges", node_table="Nodes")
        assert read_sql(db_path, source_name="v", target_name="w").m == 1

    def test_write_sql_refuses_a_file_that_is_no_database(self, tmp_path):
        """Test that such a file fails with the error of pandas and is not changed."""
        db_path = tmp_path / "output.db"
        db_path.write_text("This is a text file and not a database. " * 50)
        content = db_path.read_bytes()
        with pytest.raises(pd.errors.DatabaseError, match="file is not a database"):
            write_sql(Graph.from_edge_list([("A", "B")]), db_path)
        assert db_path.read_bytes() == content

    @pytest.mark.parametrize(("edge_table", "node_table"), [("x", "x"), ("edges", "EDGES"), ("Nodes", "nodes")])
    def test_write_sql_refuses_one_name_for_both_tables(self, tmp_path, edge_table, node_table):
        """Test that one name for both tables is an error and that nothing is written."""
        g = Graph.from_edge_list([("A", "B"), ("B", "C")])

        with pytest.raises(ValueError, match=f"edge_table and node_table .* got '{edge_table}' and '{node_table}'"):
            write_sql(g, tmp_path / "new.db", edge_table=edge_table, node_table=node_table)
        assert not (tmp_path / "new.db").exists()

        db_path = tmp_path / "existing.db"
        write_sql(g, db_path)
        before = db_path.read_bytes()
        with pytest.raises(ValueError, match="edge_table and node_table"):
            write_sql(g, db_path, edge_table=edge_table, node_table=node_table)
        assert db_path.read_bytes() == before

    @pytest.mark.parametrize(("edge_table", "node_table"), [("x", "x "), ("Äx", "äx"), ("straße", "strasse")])
    def test_write_sql_accepts_names_that_differ_in_sqlite(self, tmp_path, edge_table, node_table):
        """Test that names that are two tables in SQLite are still accepted."""
        db_path = tmp_path / "output.db"
        g = Graph.from_edge_list([("A", "B"), ("B", "C")])
        g.data["node_size"] = [5, 6, 7]

        write_sql(g, db_path, edge_table=edge_table, node_table=node_table)
        g_read = read_sql(str(db_path), edge_table=edge_table, node_table=node_table)

        assert g_read.edges == g.edges
        assert g_read.data["node_size"].tolist() == [5, 6, 7]

    def test_write_read_roundtrip(self, tmp_path):
        """Test that graph can be written and read back."""
        db_path = tmp_path / "roundtrip.db"

        # Create and write graph
        g_original = Graph.from_edge_list([("A", "B"), ("B", "C")])
        g_original.data["edge_weight"] = [1.0, 2.0]
        g_original.data["node_label"] = ["Node A", "Node B", "Node C"]

        write_sql(g_original, db_path)

        # Read back
        g_read = read_sql(str(db_path), node_table="nodes")

        assert len(g_read.nodes) == len(g_original.nodes)
        assert len(g_read.edges) == len(g_original.edges)
        assert g_read.data["edge_weight"].tolist() == g_original.data["edge_weight"]
        assert g_read.data["node_label"].tolist() == g_original.data["node_label"]


class TestReadWriteIntegration:
    """Integration tests for read and write operations."""

    def test_connection_closed_after_read(self, tmp_path):
        """Test that database connection is properly closed after read."""
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)

        edges_data = {"source": ["A"], "target": ["B"]}
        pd.DataFrame(edges_data).to_sql("edges", conn, if_exists="replace", index=False)
        conn.close()

        # Read graph
        read_sql(str(db_path))

        # Should be able to delete file if connection is closed
        Path(db_path).unlink()
        assert not Path(db_path).exists()


@pytest.mark.parametrize("times", [[1, None], *(["2024-01-01 00:00:00", text] for text in (None, "", "NaT", "nan"))])
def test_missing_timestamp_names_the_column_in_the_database(tmp_path, times):
    with closing(sqlite3.connect(tmp_path / "events.db")) as connection:
        table = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "sent": times})
        table.to_sql("edges", connection, index=False)
    with pytest.raises(ValueError, match="1 of 2 rows have no timestamp in the column 'sent'"):
        read_sql(str(tmp_path / "events.db"), time_name="sent")


def test_columns_with_the_name_of_a_column_that_the_graph_needs_are_named(tmp_path):
    path = str(tmp_path / "events.db")
    with closing(sqlite3.connect(path)) as connection:
        table = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "sent": [1, 2], "t": [3, 4]})
        table.to_sql("edges", connection, index=False)
        table.rename(columns={"t": "v"}).to_sql("other_edges", connection, index=False)
        pd.DataFrame({"node_id": ["a", "b", "c"], "v": [1, 2, 3]}).to_sql("nodes", connection, index=False)
    with pytest.raises(ValueError, match="columns 'sent' and 't' would both be read as the column 't'"):
        read_sql(path, time_name="sent")
    with pytest.raises(ValueError, match="columns 'source' and 'v' would both be read as the column 'v'"):
        read_sql(path, edge_table="other_edges")
    with pytest.raises(ValueError, match="columns 'node_id' and 'v' would both be read as the column 'v'"):
        read_sql(path, node_table="nodes")
    # the names can be exchanged, and without `time_name` both columns are attributes
    assert read_sql(path, source_name="target", target_name="source").edges == [("b", "a"), ("c", "b")]
    assert read_sql(path).edge_attrs() == ["edge_sent", "edge_t"]
