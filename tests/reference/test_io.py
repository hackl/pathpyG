"""Tables, CSV files, SQLite files and netzschleuder data against a row-by-row reading.

Every attribute value differs from row to row, and rows are compared as a multiset: their order is
free, but every value has to stand next to the right IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from . import adapter_io, oracle_io, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases


def _known(reason: str, measures: str | tuple[str, ...], names: str) -> dict[tuple[str, str], str]:
    """Return one entry per measure and per name in the text `names`."""
    measures = (measures,) if isinstance(measures, str) else measures
    return {(measure, name): reason for measure in measures for name in names.split()}


# Groups of zoo entries: undirected graphs with an edge, directed graphs with at least three edges and no
# parallel ones (two rows can only be swapped, which is its own inverse), entries with at least three
# nodes, and so on.
_UNDIRECTED = (
    "edge_u path3_u triangle_u star_u diamond_u complete4_u isolated_last_u isolated_first_u two_components_u "
    "self_loop_u parallel_u toy_u int_ids_u"
)
_THREE_EDGES = (
    "triangle_d star_d diamond_d complete4_d two_components_d self_loop_d toy_d int_ids_d bidirectional_d cycle_tail_d"
)
_THREE_NODES = (
    "path3_d path3_u triangle_d triangle_u star_d star_u diamond_d diamond_u complete4_d complete4_u isolated_last_d "
    "isolated_last_u isolated_first_d isolated_first_u two_components_d two_components_u self_loop_d self_loop_u "
    "parallel_d parallel_u toy_d toy_u int_ids_d int_ids_u bidirectional_d two_sources_d cycle_tail_d"
)
_THREE_EVENTS = "t_chain t_same_time t_branch t_revisit t_self_loop t_float_times t_unsorted t_toy t_dense"
_THREE_NODES_TEMPORAL = f"t_gap t_duplicate t_isolated_last t_chain_u t_toy_u {_THREE_EVENTS}"

KNOWN_FAILURES: KnownFailures = {
    # ---- fixed in 0.3.2 ----
    **_known(
        "0.3.2: values land on the wrong edges unless the order of the rows is its own inverse",
        "add edges",
        f"{_THREE_EDGES} {_THREE_EVENTS}",
    ),
    **_known(
        "0.3.2: an undirected graph takes no edge table: one row per stored edge is refused, one row per edge "
        "gives an IndexError or too few values",
        "add edges",
        f"{_UNDIRECTED} t_chain_u t_toy_u",
    ),
    **_known(
        "0.3.2: all parallel edges get the value of the last one", ("add edges", "add edges, edge order"), "parallel_d"
    ),
    **_known(
        "0.3.2: equal events all get the value of the last one", ("add edges", "add edges, edge order"), "t_duplicate"
    ),
    **_known(
        "0.3.2: one row per undirected edge passes the length check, then IndexError or one value for two edges",
        "add edges, one row per undirected edge",
        f"{_UNDIRECTED} t_chain_u t_toy_u",
    ),
    **_known(
        "0.3.2: values land on the wrong nodes unless the order of the rows is its own inverse",
        ("add nodes by ID", "add nodes by index"),
        f"{_THREE_NODES} {_THREE_NODES_TEMPORAL}",
    ),
    **_known(
        "0.3.2: values land on the wrong nodes unless the order of the rows is its own inverse",
        "read_sql, node table",
        "four_nodes_d",
    ),
    **_known(
        "0.3.2: nodes that no edge names have no ID, and the attributes of the others shift",
        "netzschleuder",
        "gap_first_d gap_middle_d gap_last_d gap_middle_u",
    ),
    **_known("0.3.2: undirected contacts are read as directed events", "netzschleuder", "contacts_u"),
    **_known(
        "0.3.2: the name of the table goes into the query unquoted and is read as SQL",
        "read_sql, table names",
        "edges_condition nodes_condition edges_space nodes_space",
    ),
    **_known(
        "0.3.2: decimal time stamps are rounded down",
        ("df_to_temporal_graph", "df_to_temporal_graph, no multi-edges", "read_csv_temporal_graph"),
        "t_float_times t_int_then_float",
    ),
    **_known(
        "0.3.2: decimal time stamps are rounded down",
        ("through a table", "through CSV", "through SQL"),
        "t_float_times",
    ),
    **_known(
        "0.3.2: decimal time stamps are rounded down",
        ("times in a table", "times in CSV", "times in SQL"),
        "decimals decimals_after_integer unix_decimals",
    ),
    **_known(
        "0.3.2: the data frame of the caller is changed",
        "caller's data frame",
        "graph_no_header temporal_no_header temporal_text temporal_decimals temporal_rescaled",
    ),
    **_known(
        "0.3.2: the parameters in the address are joined by ? and not encoded",
        "netzschleuder list",
        "two_parameters special_characters",
    ),
    **_known(
        "0.3.2: a text attribute of a graph with a single edge is stored as a bare string, not as an array",
        ("df_to_graph", "df_to_graph, no multi-edges", "read_csv_graph", "read_sql"),
        "edge_d edge_u",
    ),
    **_known(
        "0.3.2: a text attribute of a graph with a single edge is stored as a bare string, not as an array",
        ("df_to_temporal_graph", "df_to_temporal_graph, no multi-edges", "read_csv_temporal_graph"),
        "t_one_event",
    ),
    **_known(
        "0.3.2: a text attribute of a graph with a single edge is stored as a bare string, not as an array",
        ("through a table", "through CSV", "through SQL"),
        "edge_d t_one_event",
    ),
    **_known(
        "0.3.2: a text attribute of a graph with a single edge is stored as a bare string, not as an array",
        "through SQL, time column not named",
        "t_one_event",
    ),
    **_known(
        "0.3.2: a table that names one edge twice and misses another is accepted",
        "refused edge table",
        "one_edge_twice temporal_one_event_twice",
    ),
    # ---- fixed in 0.3.3 ----
    **_known(
        "0.3.3 block 2: a graph without nodes cannot be constructed, IndexMap([]) raises IndexError",
        (
            "add edges", "add nodes by ID", "add nodes by index", "add nodes, node order", "graph_to_df",
            "graph_to_df, indices", "write_csv", "write_csv, indices", "write_sql",
        ),
        "empty_d empty_u",
    ),
    **_known(
        "0.3.3 block 2: a graph without nodes cannot be constructed, IndexMap([]) raises IndexError",
        "add edges, edge order",
        "empty_d",
    ),
    **_known(
        "0.3.3 block 2: a graph without nodes cannot be constructed, IndexMap([]) raises IndexError",
        "add edges, one row per undirected edge",
        "empty_u",
    ),
    **_known(
        "0.3.3 block 1: TemporalGraph.from_edge_list crashes on an integer time stamp followed by a decimal one",
        (
            "add edges", "add edges, edge order", "add nodes by ID", "add nodes by index", "add nodes, node order",
            "temporal_graph_to_df", "temporal_graph_to_df, indices", "through a table", "through CSV", "through SQL",
            "write_csv", "write_csv, indices", "write_sql", "through SQL, time column not named",
        ),
        "t_int_then_float",
    ),
    **_known(
        "0.3.3 block 4: a table without rows crashes (IndexError)",
        ("df_to_graph", "df_to_graph, no multi-edges", "read_csv_graph", "read_sql"),
        "empty_d empty_u one_node_d one_node_u two_isolated_d two_isolated_u",
    ),
    **_known(
        # the graph itself cannot be built before block 2, and then the readers crash
        "0.3.3 block 4: a table without rows crashes (IndexError)",
        ("through a table", "through CSV", "through SQL"),
        "empty_d empty_u",
    ),
    **_known(
        "0.3.3 block 4: graph_to_df drops isolated nodes, and a table without rows crashes (IndexError)",
        ("through a table", "through CSV"),
        "one_node_d one_node_u two_isolated_d two_isolated_u",
    ),
    **_known(
        "0.3.3 block 4: graph_to_df drops isolated nodes",
        ("through a table", "through CSV"),
        "isolated_first_d isolated_first_u isolated_last_d isolated_last_u t_isolated_last",
    ),
    **_known(
        "0.3.3 block 4: read_sql takes the nodes from the edges only and crashes on an isolated node",
        "through SQL",
        "one_node_d one_node_u two_isolated_d two_isolated_u isolated_first_d isolated_first_u isolated_last_d "
        "isolated_last_u t_isolated_last",
    ),
    **_known(
        "0.3.3 block 4: read_sql takes the nodes from the edges only and crashes on an isolated node",
        "through SQL, time column not named",
        "t_isolated_last",
    ),
    **_known(
        "0.3.3 block 4: read_sql drops parallel edges and equal events and has no option to keep them",
        "through SQL, time column not named",
        "t_revisit t_duplicate t_toy t_toy_u t_dense",
    ),
    **_known('0.3.3 block 4: the IDs "01" and "1" are merged', "through CSV", "leading_zeros_d t_leading_zeros"),
    **_known('0.3.3 block 4: the ID "NA" is read as a missing value (TypeError)', "through CSV", "na_id_d"),
    **_known(
        "0.3.3 block 4: the type of a text column is taken from its first value, others crash (ValueError)",
        ("column in df_to_graph", "column in add_edge_attributes", "column in add_node_attributes"),
        "text_integer_then_decimal text_number_then_word",
    ),
    **_known(
        "0.3.3 block 4: num_nodes larger than the number of IDs gives a graph with nodes without an ID (IndexError)",
        "num_nodes",
        "gap_first_d gap_middle_d gap_last_d gap_middle_u",
    ),
    **_known(
        "0.3.3 block 4: num_nodes larger than the number of IDs gives a graph with nodes without an ID (IndexError)",
        "num_nodes, temporal",
        "t_gap_first t_gap_middle t_gap_last",
    ),
    **_known(
        "0.3.3 block 4: only HTTPError is handled; without a connection the message does not name the server",
        "netzschleuder without answer",
        "list_no_connection record_no_connection graph_no_connection",
    ),
    **_known(
        "0.3.3 block 4: df_to_graph merges parallel edges of an undirected graph although multiedges=True",
        ("df_to_graph", "read_csv_graph"),
        "parallel_u",
    ),
    **_known(
        "0.3.3 block 4: read_sql drops parallel edges and equal events and has no option to keep them",
        ("read_sql", "through SQL"),
        "parallel_d parallel_u",
    ),
    **_known(
        "0.3.3 block 4: read_sql drops parallel edges and equal events and has no option to keep them",
        "through SQL",
        "t_duplicate",
    ),
}  # fmt: skip

_USED: set[tuple[str, str]] = set()


def _cases(measure: str, specs: Any) -> list[Any]:
    """Return `checks.cases` for this module and remember which cases exist."""
    specs = list(specs)
    _USED.update((measure, spec.name) for spec in specs)
    return cases(measure, specs, KNOWN_FAILURES)


@dataclass(frozen=True)
class Case:
    """A named case that is not a graph: values that go in and values that have to come out."""

    name: str
    given: Any = None
    expected: Any = None
    options: dict = field(default_factory=dict)


def _assert_same_rows(value: list, expected: list, tol: float = 1e-9) -> None:
    value, expected = oracle_io.sorted_rows(value), oracle_io.sorted_rows(expected)
    assert_same(value, expected, tol)
    # numbers are compared by value, so that 1 and 1.0 agree; IDs and booleans must also keep their type
    assert_same([_types(row) for row in value], [_types(row) for row in expected], where="types")


def _types(row: dict[str, Any]) -> dict[str, str]:
    """Return the names of the types of the IDs and of all booleans in a row."""
    return {name: type(x).__name__ for name, x in row.items() if name in ("v", "w") or isinstance(x, bool)}


def _node_rows(nodes: dict[Any, dict]) -> list[dict[str, Any]]:
    return [{"v": node, **attributes} for node, attributes in nodes.items()]


def _assert_same_graph(value: dict, expected: dict, tol: float = 1e-9) -> None:
    assert_same(value["temporal"], expected["temporal"], where="temporal")
    assert_same(value["nodes"], expected["nodes"], tol, "nodes")
    _assert_same_rows(_node_rows(value["nodes"]), _node_rows(expected["nodes"]), tol)
    _assert_same_rows(value["edges"], expected["edges"], tol)


def _assert_same_as_one_of(value: dict, outcomes: list[dict]) -> None:
    """Compare a graph with every outcome that can be defended while the right one is not decided."""
    for expected in outcomes[1:]:
        try:
            return _assert_same_graph(value, expected)
        except AssertionError:
            continue
    _assert_same_graph(value, outcomes[0])


def _stored_edges(spec: Any) -> dict[str, list]:
    return oracle_io.both_directions(oracle_io.edge_table(spec), spec.directed)


ALL = [*zoo.static(), *zoo.temporal()]
#: Tables have no mark for undirected events, so events are read from the tables of directed graphs
EVENTS = zoo.temporal(directed=True)

########################################################################################
# Tables to graphs
########################################################################################


@pytest.mark.parametrize("spec", _cases("df_to_graph", zoo.static()))
def test_graph_from_table(spec):
    table = oracle_io.edge_table(spec)
    _assert_same_graph(
        adapter_io.graph_from_table(table, directed=spec.directed), oracle_io.contents(table, spec.directed)
    )


# Both directions of one undirected edge. That a-b wins over b-a is not documented; in this order the
# first row and the smaller source node agree.
RECIPROCAL = zoo.GraphSpec("reciprocal_u", tuple("abc"), (("a", "b"), ("b", "a"), ("b", "c")), False)


@pytest.mark.parametrize("spec", _cases("df_to_graph, no multi-edges", [*zoo.static(), RECIPROCAL]))
def test_graph_from_table_without_multi_edges(spec):
    table = oracle_io.edge_table(spec)
    kept = oracle_io.first_of_each(table, ("v", "w"), spec.directed)
    _assert_same_graph(
        adapter_io.graph_from_table(table, directed=spec.directed, multi_edges=False),
        oracle_io.contents(kept, spec.directed),
    )


def test_reciprocal_rows_of_an_undirected_graph_with_multi_edges():
    # Not decided: the rows a-b and b-a are two edges, or one edge with the value of either row.
    first, second, other = oracle_io.rows_of(oracle_io.edge_table(RECIPROCAL))
    outcomes = [
        oracle_io.contents(oracle_io.table_of(rows, list(other)), False)
        for rows in ([first, second, other], [first, other], [second, other])
    ]
    _assert_same_as_one_of(adapter_io.graph_from_table(oracle_io.edge_table(RECIPROCAL), directed=False), outcomes)


@pytest.mark.parametrize("directed", [True, False])
def test_direction_of_graph_from_table(directed):
    assert adapter_io.table_is_read_as_directed({"v": ["a", "b"], "w": ["b", "c"]}, directed) is directed


@pytest.mark.parametrize("spec", _cases("df_to_temporal_graph", EVENTS))
def test_temporal_graph_from_table(spec):
    table = oracle_io.edge_table(spec)
    _assert_same_graph(adapter_io.temporal_graph_from_table(table), oracle_io.contents(table, True), tol=0)


@pytest.mark.parametrize("spec", _cases("df_to_temporal_graph, no multi-edges", EVENTS))
def test_temporal_graph_from_table_without_multi_edges(spec):
    # only the same pair at the same time counts as a multiple edge; this is what pathpyG does today
    table = oracle_io.edge_table(spec)
    _assert_same_graph(
        adapter_io.temporal_graph_from_table(table, multi_edges=False),
        oracle_io.contents(oracle_io.first_of_each(table, ("v", "w", "t")), True),
        tol=0,
    )


def test_prefixed_columns_and_their_order_make_no_difference():
    spec = zoo.by_name("toy_d")
    table = oracle_io.edge_table(spec)
    renamed = {"edge_label": table["label"], "w": table["w"], "edge_weight": table["weight"], "v": table["v"]}
    _assert_same_graph(adapter_io.graph_from_table(renamed), oracle_io.contents(table, True))


def test_columns_without_header():
    # The names of the attributes are not documented (they start at 0 for a graph and at 1 for a
    # temporal graph), so only the values are compared. By hand.
    static = adapter_io.graph_from_table({"v": ["b", "a"], "w": ["c", "b"], "x": [7, 8], "y": [5, 6]}, header=False)
    temporal = adapter_io.temporal_graph_from_table(
        {"v": ["b", "a"], "w": ["c", "b"], "t": [2, 1], "x": [7, 8], "y": [5, 6]}, header=False
    )
    for value, times in ((static, []), (temporal, [1, 2])):
        rows = {(row.pop("v"), row.pop("w")): sorted(row.values()) for row in value["edges"]}
        assert_same(rows, {("a", "b"): times[:1] + [6, 8], ("b", "c"): times[1:] + [5, 7]})


#: Graphs whose IDs are the positions of the nodes, some without an edge
MORE_NODES = [
    zoo.GraphSpec("no_gap_d", (0, 1, 2, 3), ((0, 2), (1, 2), (2, 3)), True),
    zoo.GraphSpec("no_gap_u", (0, 1, 2, 3), ((0, 2), (1, 2), (2, 3)), False),
    zoo.GraphSpec("gap_first_d", (0, 1, 2, 3), ((1, 2), (2, 3)), True),
    zoo.GraphSpec("gap_middle_d", (0, 1, 2, 3), ((0, 2), (2, 3)), True),
    zoo.GraphSpec("gap_middle_u", (0, 1, 2, 3), ((0, 2), (2, 3)), False),
    zoo.GraphSpec("gap_last_d", (0, 1, 2, 3), ((0, 1), (1, 2)), True),
]


@pytest.mark.parametrize("spec", _cases("num_nodes", MORE_NODES))
def test_more_nodes_than_in_the_edges(spec):
    # Not decided: if the edges name fewer IDs than num_nodes, the missing positions become the IDs of
    # the other nodes, or the number is refused, because no ID can be known for them.
    edges = oracle_io.edge_table(spec)
    try:
        value = adapter_io.graph_from_table(
            edges, directed=spec.directed, num_nodes=len(spec.nodes), nodes=oracle_io.node_table(spec, "index")
        )
    except ValueError:
        assert _names_too_few_nodes(spec, edges), "a right number of nodes is refused"
        return
    _assert_same_graph(value, oracle_io.contents(edges, spec.directed, oracle_io.node_table(spec)))


def _names_too_few_nodes(spec: Any, edges: dict[str, list]) -> bool:
    return len({*edges["v"], *edges["w"]}) < len(spec.nodes)


MORE_NODES_TEMPORAL = [
    zoo.TemporalSpec("t_no_gap", (0, 1, 2, 3), ((0, 2, 1), (1, 2, 2), (2, 3, 3)), True),
    zoo.TemporalSpec("t_gap_first", (0, 1, 2, 3), ((1, 2, 1), (2, 3, 2)), True),
    zoo.TemporalSpec("t_gap_middle", (0, 1, 2, 3), ((0, 2, 1), (2, 3, 2)), True),
    zoo.TemporalSpec("t_gap_last", (0, 1, 2, 3), ((0, 1, 1), (1, 2, 2)), True),
]


@pytest.mark.parametrize("spec", _cases("num_nodes, temporal", MORE_NODES_TEMPORAL))
def test_more_nodes_than_in_the_events(spec):
    # not decided, as in the test above
    events = oracle_io.edge_table(spec)
    try:
        value = adapter_io.temporal_graph_from_table(events, num_nodes=len(spec.nodes))
    except ValueError:
        assert _names_too_few_nodes(spec, events), "a right number of nodes is refused"
        return
    _assert_same_graph(value, oracle_io.contents(events, True, list(spec.nodes)))


def test_fewer_nodes_than_in_the_edges_are_refused():
    with pytest.raises(ValueError):
        adapter_io.graph_from_table({"v": ["a", "b"], "w": ["b", "c"]}, num_nodes=2)


########################################################################################
# Time stamps
########################################################################################

#: Time stamps in the rows a-b, b-c, c-a and the times they stand for. By hand.
TIMES = [
    Case("integers", [3, 1, 2], [3, 1, 2]),
    Case("negative_integers", [-5, 0, 5], [-5, 0, 5]),
    Case("unix_integers", [1262454010, 1262454011, 1285884492], [1262454010, 1262454011, 1285884492]),
    Case("decimals", [0.2, 0.7, 1.5], [0.2, 0.7, 1.5]),
    Case("decimals_after_integer", [1, 1.5, 1.75], [1.0, 1.5, 1.75]),
    Case("unix_decimals", [1262454010.25, 1262454010.5, 1262454010.75], [1262454010.25, 1262454010.5, 1262454010.75]),
    # text: seconds since the first time stamp, which need not be in the first row
    Case("text", ["2024-02-29 00:00:05", "2024-02-28 23:59:55", "2024-03-01 00:00:00"], [10, 0, 86405]),
    Case(
        "text_with_format",
        ["01.02.2024 10:00", "01.02.2024 10:01", "02.02.2024 10:00"],
        [0, 60, 86400],
        {"timestamp_format": "%d.%m.%Y %H:%M"},
    ),
    # only multiples of the factor: whether a remainder is cut off is not documented
    Case("integers_rescaled", [30, 10, 20], [3, 1, 2], {"time_rescale": 10}),
    Case(
        "text_rescaled",
        ["2024-01-01 00:02:00", "2024-01-01 00:00:00", "2024-01-01 01:00:00"],
        [2, 0, 60],
        {"time_rescale": 60},
    ),
]


def _with_times(times: list) -> dict[str, list]:
    return {"v": ["a", "b", "c"], "w": ["b", "c", "a"], "t": times, "weight": [0.5, 1.5, 2.5]}


@pytest.mark.parametrize("case", _cases("times in a table", TIMES))
def test_times_in_a_table(case):
    value = adapter_io.temporal_graph_from_table(_with_times(case.given), **case.options)
    _assert_same_graph(value, oracle_io.contents(_with_times(case.expected), True), tol=0)


def test_dates_in_a_table():
    text = ["2024-02-29 00:00:05", "2024-02-28 23:59:55", "2024-03-01 00:00:00"]
    value = adapter_io.temporal_graph_from_table(_with_times(text), dates=True)
    _assert_same_graph(value, oracle_io.contents(_with_times([10, 0, 86405]), True), tol=0)


@pytest.mark.parametrize("case", _cases("times in CSV", TIMES))
def test_times_in_csv(case, tmp_path):
    oracle_io.write_csv_file(tmp_path / "graph.csv", _with_times(case.given))
    value = adapter_io.temporal_graph_from_csv(tmp_path / "graph.csv", **case.options)
    _assert_same_graph(value, oracle_io.contents(_with_times(case.expected), True), tol=0)


@pytest.mark.parametrize("case", _cases("times in SQL", TIMES))
def test_times_in_sql(case, tmp_path):
    oracle_io.write_database(tmp_path / "graph.db", {"edges": _with_times(case.given)})
    value = adapter_io.graph_from_database(tmp_path / "graph.db", time_name="t", **case.options)
    _assert_same_graph(value, oracle_io.contents(_with_times(case.expected), True), tol=0)


########################################################################################
# Types of attribute columns
########################################################################################

#: Three values of an attribute and the values that the graph has to hold. By hand.
#: Whether text that is a number or a list is converted is not decided and not documented. The cases
#: "text_integers", "text_decimals" and "text_lists" record what pathpyG does today, which is not
#: necessarily the right answer. "text_integer_then_decimal" crashes today and may give numbers or text.
COLUMNS = [
    Case("integers", [3, 1, 2], [3, 1, 2]),
    Case("decimals", [0.5, -1.25, 3.0], [0.5, -1.25, 3.0]),
    Case("booleans", [True, False, True], [True, False, True]),
    Case("text", ["red", "light blue", "red"], ["red", "light blue", "red"]),
    Case("lists", [[1, 2], [3, 4], [5, 6]], [[1, 2], [3, 4], [5, 6]]),
    Case("tuples", [(0.5, 1.0), (2.0, 3.0), (4.0, 5.0)], [[0.5, 1.0], [2.0, 3.0], [4.0, 5.0]]),
    Case("text_integers", ["3", "-1", "2"], [3, -1, 2]),
    Case("text_decimals", ["0.5", "1e3", "2"], [0.5, 1000.0, 2.0]),
    Case("text_lists", ["[1, 2]", "[3, 4]", "[5, 6]"], [[1, 2], [3, 4], [5, 6]]),
    Case("text_integer_then_decimal", ["1", "2.5", "3"], [1.0, 2.5, 3.0], {"or": ["1", "2.5", "3"]}),
    Case("text_number_then_word", ["1", "n/a", "3"], ["1", "n/a", "3"]),
]
TRIANGLE = zoo.by_name("triangle_d")


def _triangle_with(values: list) -> dict[str, list]:
    return {"v": ["a", "b", "c"], "w": ["b", "c", "a"], "x": values}


def _outcomes(case: Case) -> list[list]:
    """Return the values that a case accepts: one list, or two where the choice is open."""
    return [case.expected, *case.options.values()]


@pytest.mark.parametrize("case", _cases("column in df_to_graph", COLUMNS))
def test_column_types_in_df_to_graph(case):
    value = adapter_io.graph_from_table(_triangle_with(case.given))
    _assert_same_as_one_of(value, [oracle_io.contents(_triangle_with(x), True) for x in _outcomes(case)])


@pytest.mark.parametrize("case", _cases("column in add_edge_attributes", COLUMNS))
def test_column_types_in_add_edge_attributes(case):
    value = adapter_io.graph_with_edge_attributes(TRIANGLE, _triangle_with(case.given))
    _assert_same_as_one_of(value, [oracle_io.contents(_triangle_with(x), True) for x in _outcomes(case)])


@pytest.mark.parametrize("case", _cases("column in add_node_attributes", COLUMNS))
def test_column_types_in_add_node_attributes(case):
    value = adapter_io.graph_with_node_attributes(TRIANGLE, {"v": ["a", "b", "c"], "x": case.given})
    edges = {"v": ["a", "b", "c"], "w": ["b", "c", "a"]}
    outcomes = [oracle_io.contents(edges, True, {"v": ["a", "b", "c"], "x": x}) for x in _outcomes(case)]
    _assert_same_as_one_of(value, outcomes)


########################################################################################
# Adding edge attributes
########################################################################################


@pytest.mark.parametrize("spec", _cases("add edges", ALL))
def test_add_edge_attributes_in_every_row_order(spec):
    table = _stored_edges(spec)
    expected = oracle_io.contents(table, True, list(spec.nodes))
    try:
        for rows in oracle_io.row_orders(table):
            _assert_same_graph(adapter_io.graph_with_edge_attributes(spec, rows), expected)
    except ValueError:
        # Not decided: an undirected graph takes one row per stored edge or one row per edge, which then
        # counts for both directions. It has to take one of the two.
        if spec.directed:
            raise
        for rows in oracle_io.row_orders(oracle_io.edge_table(spec)):
            _assert_same_graph(adapter_io.graph_with_edge_attributes(spec, rows), expected)


@pytest.mark.parametrize("spec", _cases("add edges, edge order", [*zoo.static(directed=True), *EVENTS]))
def test_add_edge_attributes_in_edge_order(spec):
    # the order in which pathpyG keeps the edges: by source node, events by time
    table = oracle_io.edge_table(spec)
    if isinstance(spec, zoo.TemporalSpec):
        table = oracle_io.in_order_of(table, "t", sorted(set(table["t"])))
    else:
        table = oracle_io.in_order_of(table, "v", spec.nodes)
    _assert_same_graph(
        adapter_io.graph_with_edge_attributes(spec, table), oracle_io.contents(table, True, list(spec.nodes))
    )


@pytest.mark.parametrize(
    "spec",
    _cases("add edges, one row per undirected edge", [*zoo.static(directed=False), *zoo.temporal(directed=False)]),
)
def test_add_edge_attributes_with_one_row_per_undirected_edge(spec):
    # Not documented: such a table may be refused, or the row counts for both directions. Anything
    # else leaves an edge without its value.
    table = oracle_io.edge_table(spec)
    try:
        value = adapter_io.graph_with_edge_attributes(spec, table)
    except ValueError:
        return
    _assert_same_graph(value, oracle_io.contents(table, False, list(spec.nodes)))


def test_prefixed_edge_attribute():
    table = {"v": ["a", "b", "c"], "w": ["b", "c", "a"], "edge_x": [1, 2, 3]}
    value = adapter_io.graph_with_edge_attributes(TRIANGLE, table)
    _assert_same_graph(value, oracle_io.contents(_triangle_with([1, 2, 3]), True))


PATH = zoo.by_name("path3_d")
EVENT_PATH = zoo.by_name("t_gap")  # a-b at 1, b-c at 5
WRONG_EDGE_TABLES = [
    Case("no_target_column", (PATH, {"v": ["a", "b"], "x": [1, 2]})),
    Case("unknown_node", (PATH, {"v": ["a", "b"], "w": ["b", "z"], "x": [1, 2]})),
    Case("edge_not_in_graph", (PATH, {"v": ["a", "a"], "w": ["b", "c"], "x": [1, 2]})),
    Case("opposite_direction", (PATH, {"v": ["a", "c"], "w": ["b", "b"], "x": [1, 2]})),
    Case("missing_edge", (PATH, {"v": ["a"], "w": ["b"], "x": [1]})),
    Case("too_many_rows", (PATH, {"v": ["a", "b", "b"], "w": ["b", "c", "c"], "x": [1, 2, 3]})),
    Case("one_edge_twice", (PATH, {"v": ["a", "a"], "w": ["b", "b"], "x": [1, 2]})),
    Case("temporal_no_time_column", (EVENT_PATH, {"v": ["a", "b"], "w": ["b", "c"], "x": [1, 2]})),
    Case("temporal_other_time", (EVENT_PATH, {"v": ["a", "b"], "w": ["b", "c"], "t": [1, 4], "x": [1, 2]})),
    Case("temporal_one_event_twice", (EVENT_PATH, {"v": ["a", "a"], "w": ["b", "b"], "t": [1, 1], "x": [1, 2]})),
]


@pytest.mark.parametrize("case", _cases("refused edge table", WRONG_EDGE_TABLES))
def test_wrong_edge_table_is_refused(case):
    with pytest.raises(ValueError):
        adapter_io.graph_with_edge_attributes(*case.given)


########################################################################################
# Adding node attributes
########################################################################################


def _graph_with_node_table(spec: Any) -> dict[str, Any]:
    edges = _stored_edges(spec)
    bare = {name: edges[name] for name in ("v", "w", "t") if name in edges}
    return oracle_io.contents(bare, True, oracle_io.node_table(spec))


@pytest.mark.parametrize("spec", _cases("add nodes by ID", ALL))
def test_add_node_attributes_by_id_in_every_row_order(spec):
    for rows in oracle_io.row_orders(oracle_io.node_table(spec)):
        _assert_same_graph(adapter_io.graph_with_node_attributes(spec, rows), _graph_with_node_table(spec))


@pytest.mark.parametrize("spec", _cases("add nodes by index", ALL))
def test_add_node_attributes_by_index_in_every_row_order(spec):
    for rows in oracle_io.row_orders(oracle_io.node_table(spec, "index")):
        _assert_same_graph(adapter_io.graph_with_node_attributes(spec, rows), _graph_with_node_table(spec))


@pytest.mark.parametrize("spec", _cases("add nodes, node order", ALL))
def test_add_node_attributes_in_node_order(spec):
    for column in ("v", "index"):
        value = adapter_io.graph_with_node_attributes(spec, oracle_io.node_table(spec, column))
        _assert_same_graph(value, _graph_with_node_table(spec))


WRONG_NODE_TABLES = [
    Case("no_id_column", {"node": ["a", "b", "c"], "x": [1, 2, 3]}),
    Case("missing_node", {"v": ["a", "b"], "x": [1, 2]}),
    Case("unknown_node", {"v": ["a", "b", "c", "z"], "x": [1, 2, 3, 4]}),
    Case("one_node_twice", {"v": ["a", "b", "c", "c"], "x": [1, 2, 3, 4]}),
    Case("missing_index", {"index": [0, 1], "x": [1, 2]}),
    Case("unknown_index", {"index": [0, 1, 3], "x": [1, 2, 3]}),
]


@pytest.mark.parametrize("case", _cases("refused node table", WRONG_NODE_TABLES))
def test_wrong_node_table_is_refused(case):
    with pytest.raises(ValueError):
        adapter_io.graph_with_node_attributes(PATH, case.given)


########################################################################################
# The data frame of the caller
########################################################################################

_EDGES = {"v": ["b", "a", "a"], "w": ["c", "b", "b"], "x": [1, 2, 3]}
_TIMED = {"v": ["b", "a"], "w": ["c", "b"]}
CALLERS = [
    Case("graph", ("read graph", _EDGES)),
    Case("graph_no_header", ("read graph", _EDGES), options={"header": False}),
    Case("temporal", ("read temporal graph", {**_TIMED, "t": [5, 1]})),
    Case("temporal_no_header", ("read temporal graph", {**_TIMED, "t": [5, 1]}), options={"header": False}),
    Case("temporal_text", ("read temporal graph", {**_TIMED, "t": ["2024-01-01 00:00:05", "2024-01-01 00:00:00"]})),
    Case("temporal_decimals", ("read temporal graph", {**_TIMED, "t": [0.5, 0.25]})),
    Case("temporal_rescaled", ("read temporal graph", {**_TIMED, "t": [50, 10]}), options={"time_rescale": 10}),
    Case("edge_attributes", ("add edges", {**_TIMED, "x": [1, 2]}), options={"spec": PATH}),
    Case("event_attributes", ("add edges", {**_TIMED, "t": [5, 1], "x": [1, 2]}), options={"spec": EVENT_PATH}),
    Case("node_attributes", ("add nodes", {"v": ["b", "a", "c"], "x": [1, 2, 3]}), options={"spec": PATH}),
]


@pytest.mark.parametrize("case", _cases("caller's data frame", CALLERS))
def test_data_frame_of_the_caller_is_unchanged(case):
    before, after = adapter_io.table_before_and_after(*case.given, **case.options)
    assert_same(after, before, tol=0)


########################################################################################
# Graphs to tables and files
########################################################################################


def _with_indices(spec: Any, table: dict[str, list]) -> dict[str, list]:
    return {**table, "v": [spec.nodes.index(v) for v in table["v"]], "w": [spec.nodes.index(w) for w in table["w"]]}


@pytest.mark.parametrize("spec", _cases("graph_to_df", zoo.static()) + _cases("temporal_graph_to_df", zoo.temporal()))
def test_table_from_graph(spec):
    table = _stored_edges(spec)
    _assert_same_rows(adapter_io.table_from_graph(spec, table), oracle_io.rows_of(table))


@pytest.mark.parametrize(
    "spec", _cases("graph_to_df, indices", zoo.static()) + _cases("temporal_graph_to_df, indices", zoo.temporal())
)
def test_table_from_graph_with_node_indices(spec):
    table = _stored_edges(spec)
    _assert_same_rows(
        adapter_io.table_from_graph(spec, table, node_indices=True), oracle_io.rows_of(_with_indices(spec, table))
    )


@pytest.mark.parametrize("spec", _cases("write_csv", ALL))
def test_csv_file_from_graph(spec, tmp_path):
    table = _stored_edges(spec)
    rows = adapter_io.csv_rows_of_graph(spec, table, tmp_path / "graph.csv")
    _assert_same_rows(rows, oracle_io.as_text(oracle_io.rows_of(table)))


@pytest.mark.parametrize("spec", _cases("write_csv, indices", ALL))
def test_csv_file_from_graph_with_node_indices(spec, tmp_path):
    table = _stored_edges(spec)
    rows = adapter_io.csv_rows_of_graph(spec, table, tmp_path / "graph.csv", node_indices=True)
    _assert_same_rows(rows, oracle_io.as_text(oracle_io.rows_of(_with_indices(spec, table))))


@pytest.mark.parametrize("spec", _cases("write_sql", ALL))
def test_database_from_graph(spec, tmp_path):
    edges, nodes = _stored_edges(spec), oracle_io.node_table(spec)
    rows = adapter_io.database_rows_of_graph(spec, edges, nodes, tmp_path / "graph.db")
    _assert_same_rows(rows["edges"], oracle_io.rows_of(edges))
    _assert_same_rows(rows["nodes"], oracle_io.rows_of(nodes))


def test_attribute_with_several_values_cannot_be_written_to_sql(tmp_path):
    nodes = {"v": ["a", "b", "c"], "x": [[1, 2], [3, 4], [5, 6]]}
    with pytest.raises(ValueError):
        adapter_io.database_rows_of_graph(PATH, _stored_edges(PATH), nodes, tmp_path / "graph.db")


########################################################################################
# Files to graphs
########################################################################################


@pytest.mark.parametrize("spec", _cases("read_csv_graph", zoo.static()))
def test_graph_from_csv(spec, tmp_path):
    table = oracle_io.edge_table(spec)
    oracle_io.write_csv_file(tmp_path / "graph.csv", table)
    value = adapter_io.graph_from_csv(tmp_path / "graph.csv", directed=spec.directed)
    _assert_same_graph(value, oracle_io.contents(table, spec.directed))


@pytest.mark.parametrize("spec", _cases("read_csv_temporal_graph", EVENTS))
def test_temporal_graph_from_csv(spec, tmp_path):
    table = oracle_io.edge_table(spec)
    oracle_io.write_csv_file(tmp_path / "graph.csv", table)
    _assert_same_graph(
        adapter_io.temporal_graph_from_csv(tmp_path / "graph.csv"), oracle_io.contents(table, True), tol=0
    )


def test_csv_with_another_separator_and_no_header(tmp_path):
    static, temporal = (oracle_io.edge_table(zoo.by_name(name)) for name in ("toy_d", "t_toy"))
    static, temporal = ({k: t[k] for k in ("v", "w", "t") if k in t} for t in (static, temporal))
    for sep, header in ((";", True), ("\t", False)):
        oracle_io.write_csv_file(tmp_path / "graph.csv", static, sep=sep, header=header)
        value = adapter_io.graph_from_csv(tmp_path / "graph.csv", sep=sep, header=header)
        _assert_same_graph(value, oracle_io.contents(static, True))
        oracle_io.write_csv_file(tmp_path / "graph.csv", temporal, sep=sep, header=header)
        value = adapter_io.temporal_graph_from_csv(tmp_path / "graph.csv", sep=sep, header=header)
        _assert_same_graph(value, oracle_io.contents(temporal, True))


def test_csv_without_multi_edges(tmp_path):
    table = oracle_io.edge_table(zoo.by_name("parallel_d"))
    oracle_io.write_csv_file(tmp_path / "graph.csv", table)
    value = adapter_io.graph_from_csv(tmp_path / "graph.csv", multi_edges=False)
    _assert_same_graph(value, oracle_io.contents(oracle_io.first_of_each(table, ("v", "w")), True))


def test_paths_from_csv(tmp_path):
    # by hand
    path = tmp_path / "paths.ngram"
    path.write_text("a,c,d,2\nb,c,e,0.5\nb,c,3\n")
    assert_same(
        adapter_io.paths_from_csv(path, weight=True, sep=","),
        [(["a", "c", "d"], 2), (["b", "c", "e"], 0.5), (["b", "c"], 3)],
    )
    path.write_text("a;c;d\nb;c\n")
    assert_same(adapter_io.paths_from_csv(path, weight=False, sep=";"), [(["a", "c", "d"], 1), (["b", "c"], 1)])


@pytest.mark.parametrize("spec", _cases("read_sql", zoo.static()))
def test_graph_from_database(spec, tmp_path):
    # read_sql has no option for undirected graphs: every row is one directed edge
    table = oracle_io.edge_table(spec)
    renamed = {"source": table["v"], "target": table["w"], "weight": table["weight"], "label": table["label"]}
    oracle_io.write_database(tmp_path / "graph.db", {"edges": renamed})
    _assert_same_graph(adapter_io.graph_from_database(tmp_path / "graph.db"), oracle_io.contents(table, True))


FOUR_NODES = zoo.GraphSpec("four_nodes_d", tuple("abcd"), (("a", "b"), ("b", "c"), ("c", "d")), True)


@pytest.mark.parametrize("spec", _cases("read_sql, node table", [FOUR_NODES]))
def test_node_table_of_database_in_every_row_order(spec, tmp_path):
    edges, nodes = oracle_io.edge_table(spec), oracle_io.node_table(spec)
    for number, rows in enumerate(oracle_io.row_orders(nodes)):
        oracle_io.write_database(tmp_path / f"{number}.db", {"edges": edges, "nodes": rows})
        value = adapter_io.graph_from_database(tmp_path / f"{number}.db", node_table="nodes")
        _assert_same_graph(value, oracle_io.contents(edges, True, nodes))


def test_database_with_other_names(tmp_path):
    edges, nodes = oracle_io.edge_table(zoo.by_name("t_toy")), oracle_io.node_table(zoo.by_name("t_toy"))
    renamed = {"origin": edges["v"], "goal": edges["w"], "moment": edges["t"], "weight": edges["weight"]}
    people = {"person": nodes["v"], "size": nodes["size"]}
    oracle_io.write_database(tmp_path / "graph.db", {"contacts": renamed, "people": people})
    value = adapter_io.graph_from_database(
        tmp_path / "graph.db",
        edge_table="contacts",
        node_table="people",
        source_name="origin",
        target_name="goal",
        time_name="moment",
        node_name="person",
    )
    del edges["label"], nodes["name"]
    _assert_same_graph(value, oracle_io.contents(edges, True, nodes))


#: Names of an edge table and a node table that are valid in SQLite only between quotation marks
TABLE_NAMES = [
    Case("plain", ("contacts", "people")),
    Case("edges_condition", ("edges WHERE weight > 0", "nodes")),
    Case("nodes_condition", ("edges", "nodes WHERE size > 0")),
    Case("edges_space", ("my edges", "nodes")),
    Case("nodes_space", ("edges", "my nodes")),
]


@pytest.mark.parametrize("case", _cases("read_sql, table names", TABLE_NAMES))
def test_table_names_of_database_are_not_read_as_sql(case, tmp_path):
    edges, nodes = oracle_io.edge_table(PATH), oracle_io.node_table(PATH)
    others = {"edges": {**edges, "weight": [7.5, 8.5]}, "nodes": {**nodes, "size": [7, 8, 9]}}
    edge_name, node_name = case.given
    oracle_io.write_database(tmp_path / "graph.db", {**others, edge_name: edges, node_name: nodes})
    value = adapter_io.graph_from_database(tmp_path / "graph.db", edge_table=edge_name, node_table=node_name)
    _assert_same_graph(value, oracle_io.contents(edges, True, nodes))


########################################################################################
# Round trips: graph -> table or file -> graph
########################################################################################

#: IDs that a CSV file cannot tell from numbers or from a missing value
CSV_IDS = [
    zoo.GraphSpec("leading_zeros_d", ("01", "1", "2"), (("01", "1"), ("1", "2")), True),
    zoo.GraphSpec("na_id_d", ("DE", "FR", "NA"), (("DE", "NA"), ("NA", "FR")), True),
    zoo.TemporalSpec("t_leading_zeros", ("01", "1", "2"), (("01", "1", 1), ("1", "2", 2)), True),
]


@pytest.mark.parametrize("spec", _cases("through a table", ALL))
def test_round_trip_through_table(spec):
    table = _stored_edges(spec)
    value = adapter_io.graph_through_table(spec, table)
    _assert_same_graph(value, oracle_io.contents(table, True, list(spec.nodes)), tol=0)


@pytest.mark.parametrize("spec", _cases("through CSV", [*ALL, *CSV_IDS]))
def test_round_trip_through_csv(spec, tmp_path):
    table = _stored_edges(spec)
    value = adapter_io.graph_through_csv(spec, table, tmp_path / "graph.csv")
    _assert_same_graph(value, oracle_io.contents(table, True, list(spec.nodes)), tol=0)


@pytest.mark.parametrize("spec", _cases("through SQL", [*ALL, *CSV_IDS]))
def test_round_trip_through_database(spec, tmp_path):
    edges, nodes = _stored_edges(spec), oracle_io.node_table(spec)
    value = adapter_io.graph_through_database(spec, edges, nodes, tmp_path / "graph.db")
    _assert_same_graph(value, oracle_io.contents(edges, True, nodes), tol=0)


@pytest.mark.parametrize("spec", _cases("through SQL, time column not named", zoo.temporal()))
def test_round_trip_through_database_without_naming_the_time_column(spec, tmp_path):
    edges, nodes = _stored_edges(spec), oracle_io.node_table(spec)
    value = adapter_io.graph_through_database(spec, edges, nodes, tmp_path / "graph.db", name_time=False)
    # as documented, the graph is static then; the time stamps are an attribute like any other
    _assert_same_graph(value, {**oracle_io.contents(edges, True, nodes), "temporal": False}, tol=0)


def test_database_is_overwritten_in_tables_with_other_names(tmp_path):
    names = {"edge_table": "contacts", "node_table": "people"}
    for name in ("toy_d", "t_toy", "path3_d"):
        spec = zoo.by_name(name)
        edges, nodes = _stored_edges(spec), oracle_io.node_table(spec)
        value = adapter_io.graph_through_database(spec, edges, nodes, tmp_path / "graph.db", **names)
        _assert_same_graph(value, oracle_io.contents(edges, True, nodes), tol=0)


########################################################################################
# netzschleuder without a network
########################################################################################

SERVER = "https://netzschleuder.invalid"
PARAMETERS = [
    Case("no_parameter", {}),
    Case("one_parameter", {"tags": "Temporal"}),
    Case("two_parameters", {"tags": "Temporal", "full": "true"}),
    Case("special_characters", {"search": "books & authors"}),
]


@pytest.mark.parametrize("case", _cases("netzschleuder list", PARAMETERS))
def test_address_of_netzschleuder_list(case):
    address = adapter_io.netzschleuder_list_address(SERVER, case.given)
    parts = urlsplit(address)
    assert_same([f"{parts.scheme}://{parts.netloc}", parts.path], [SERVER, "/api/nets"])
    assert_same(parse_qs(parts.query), {name: [value] for name, value in case.given.items()})
    assert " " not in address


def test_address_of_netzschleuder_record():
    assert_same(adapter_io.netzschleuder_record_address(SERVER, "karate"), f"{SERVER}/api/net/karate")


CONTACTS = [
    zoo.TemporalSpec("contacts_d", (0, 1, 2), ((0, 1, 20), (1, 2, 40), (0, 1, 60)), True),
    zoo.TemporalSpec("contacts_u", (0, 1, 2), ((0, 1, 20), (1, 2, 40), (0, 1, 60)), False),
]


@pytest.mark.parametrize("spec", _cases("netzschleuder", [*MORE_NODES, *CONTACTS]))
def test_graph_from_netzschleuder(spec):
    time_attr = "time" if isinstance(spec, zoo.TemporalSpec) else None
    expected = oracle_io.contents(oracle_io.edge_table(spec), spec.directed, oracle_io.node_table(spec))
    for network in (None, "77"):
        answers = oracle_io.netzschleuder_answers(SERVER, "data", network, spec)
        addresses, value = adapter_io.netzschleuder_graph(answers, SERVER, "data", network, time_attr)
        assert_same(addresses, list(answers))
        _assert_same_graph(value, expected)


def test_netzschleuder_asks_for_the_name_of_the_network():
    answers = oracle_io.netzschleuder_answers(SERVER, "data", "77", MORE_NODES[0])
    with pytest.raises(Exception, match="multiple networks"):
        adapter_io.netzschleuder_graph(answers, SERVER, "data")


NO_ANSWER = [
    Case(f"{function}_{name}", (function, error))
    for function in ("list", "record", "graph")
    for name, error in (
        ("not_found", HTTPError(SERVER, 404, "Not Found", None, None)),
        ("no_connection", URLError("no route to host")),
    )
]


@pytest.mark.parametrize("case", _cases("netzschleuder without answer", NO_ANSWER))
def test_netzschleuder_error_names_the_server(case):
    function, error = case.given
    assert SERVER in adapter_io.netzschleuder_error_message(function, SERVER, error)


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, _USED)
