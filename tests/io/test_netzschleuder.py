"""This module tests high-level functions of the netzschleuder module."""

import io

import pytest
import torch

from pathpyG import Graph, TemporalGraph
from pathpyG.io import list_netzschleuder_records, read_netzschleuder_graph, read_netzschleuder_record


@pytest.mark.network
def test_list_netzschleuder_records():
    """Test the list_netzschleuder_records() function."""
    # Test the function with a valid URL.
    records = list_netzschleuder_records()
    print(records)
    assert len(records) > 0

    # Test the function with an invalid URL.
    url = "https://networks.skewed.de/invalid-url"
    with pytest.raises(Exception, match="Could not connect to netzschleuder repository at"):
        records = list_netzschleuder_records(url)


@pytest.mark.network
def test_node_attrs():
    """Test the extraction of node attributes."""
    g = read_netzschleuder_graph("karate", "77")
    assert "node__pos" in g.node_attrs()
    assert "node_name" in g.node_attrs()
    assert "node_groups" in g.node_attrs()


@pytest.mark.network
def test_edge_attrs():
    """Test the extraction of edge attributes."""
    # Original edge list:
    # source  target  weight
    # 0       1       1
    # 0       2       1
    # 0       3       1
    # 0       8       1
    # 0       9       1
    # 0      11       1
    # 1       2       1
    # 1       8       1
    # 1      11       1
    # 2       4       3
    # 2       5       3
    # 2       8       1
    # 2       9       1
    # 2      11       1
    # 4       5       3
    # 4      14       1
    # 5      14       2
    # 8      11       1
    # 11      12       3

    g = read_netzschleuder_graph("ambassador", "1985_1989", multiedges=True)
    assert "edge_weight" in g.edge_attrs()
    sources = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 4, 4, 5, 8, 11])
    targets = torch.tensor([1, 2, 3, 8, 9, 11, 2, 8, 11, 4, 5, 8, 9, 11, 5, 14, 14, 11, 12])
    weights = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 1, 1, 1, 3, 1, 2, 1, 3])

    for source, target, weight in zip(sources, targets, weights):
        edge = g.mapping.to_idxs([source, target])
        # find edge in edge_index tensor
        mask = (g.data.edge_index[0] == edge[0]) & (g.data.edge_index[1] == edge[1])
        assert (g.data.edge_weight[mask] == weight).all()


@pytest.mark.network
def test_graph_attrs():
    """Test the extraction of graph attributes."""
    g = read_netzschleuder_graph("karate", "77")
    assert "analyses_diameter" in g.data
    assert g.data.analyses_diameter == 5


@pytest.mark.network
def test_read_netzschleuder_record():
    """Test the read_netzschleuder_record() function."""
    # Test the function with a valid URL.
    record_name = list_netzschleuder_records()[0]
    record = read_netzschleuder_record(record_name)
    assert isinstance(record, dict)
    assert record

    # Test the function with an invalid URL.
    url = "https://networks.skewed.de/invalid-url"
    with pytest.raises(Exception, match="Could not connect to netzschleuder repository at"):
        record = read_netzschleuder_record(record_name, url)


@pytest.mark.network
def test_read_netzschleuder_graph():
    """Test the read_netzschleuder_graph() function for timestamped data."""
    g = read_netzschleuder_graph(name="email_company")
    assert isinstance(g, Graph)
    assert g.n == 167
    assert g.m == 5784


@pytest.mark.network
def test_read_netzschleuder_graph_temporal():
    """Test the read_netzschleuder_graph() function for timestamped data."""
    g = read_netzschleuder_graph(name="email_company", time_attr="time", multiedges=True)
    assert isinstance(g, TemporalGraph)
    assert g.n == 167
    assert g.num_events == 82927
    assert g.start_time == 1262454010
    assert g.end_time == 1285884492
    assert "edge_weight" in g.edge_attrs()


def test_missing_timestamp_names_the_column_in_the_file(netzschleuder):
    netzschleuder("# source, target, time\n0, 1, 20\n1, 2,\n", "# index\n0\n1\n2\n")
    with pytest.raises(ValueError, match="1 of 2 rows have no timestamp in the column 'time'"):
        read_netzschleuder_graph("data", time_attr="time")


@pytest.mark.parametrize(
    "parameters, query",
    [
        # the first two protect what was right before
        ({}, ""),
        ({"tags": "Temporal"}, "?tags=Temporal"),
        ({"tags": "Temporal", "full": "true"}, "?tags=Temporal&full=true"),
        ({"tags": "books & authors"}, "?tags=books+%26+authors"),
        ({"tags": ["Temporal", "Weighted"]}, "?tags=Temporal&tags=Weighted"),
    ],
)
def test_parameters_of_the_list_are_joined_and_encoded(monkeypatch, parameters, query):
    addresses = []
    monkeypatch.setattr("urllib.request.urlopen", lambda url: addresses.append(url) or io.BytesIO(b"[]"))
    list_netzschleuder_records(**parameters)
    assert addresses == [f"https://networks.skewed.de/api/nets{query}"]


@pytest.mark.parametrize("time_attr", ["tyme", ""])
def test_time_attr_that_is_no_column_is_refused(netzschleuder, time_attr):
    netzschleuder("# source, target, t, weight\n0, 1, 20, 3\n1, 2, 40, 5\n", "# index\n0\n1\n2\n")
    with pytest.raises(ValueError, match=rf"no attribute '{time_attr}'.*\['t', 'weight'\]"):
        read_netzschleuder_graph("data", time_attr=time_attr)
    assert read_netzschleuder_graph("data", time_attr="t").data.edge_time.tolist() == [20, 40]


def test_attributes_with_the_name_of_a_column_that_the_graph_needs_are_named(netzschleuder):
    netzschleuder("# source, target, time, t\n0, 1, 20, 3\n1, 2, 40, 5\n", "# index\n0\n1\n2\n")
    with pytest.raises(ValueError, match="columns 'time' and 't' would both be read as the column 't'"):
        read_netzschleuder_graph("data", time_attr="time")
    # without timestamps, both are attributes of the edges
    assert read_netzschleuder_graph("data").edge_attrs() == ["edge_time", "edge_t"]
    netzschleuder("# source, target, w\n0, 1, 20\n", "# index\n0\n1\n")
    with pytest.raises(ValueError, match="columns 'target' and 'w' would both be read as the column 'w'"):
        read_netzschleuder_graph("data")


def test_second_attribute_with_times_is_refused(netzschleuder):
    netzschleuder("# source, target, stamp, time\n0, 1, 20, 3\n1, 2, 40, 5\n", "# index\n0\n1\n2\n")
    with pytest.raises(ValueError, match="column 'time' would replace 'edge_time'"):
        read_netzschleuder_graph("data", time_attr="stamp")
    assert read_netzschleuder_graph("data")["edge_time"].tolist() == [3, 5]


NODES = "# index, name\n0, zero\n1, one\n2, two\n3, three\n4, four\n"


@pytest.mark.parametrize("is_directed", [True, False])
@pytest.mark.parametrize("edges", ["1, 3\n3, 4", "0, 2\n2, 4", "0, 1\n1, 2"], ids=["first", "between", "last"])
def test_node_without_edges_keeps_its_name(netzschleuder, edges, is_directed):
    netzschleuder(f"# source, target\n{edges}\n", NODES, is_directed=is_directed)
    g = read_netzschleuder_graph("data")
    pairs = [tuple(int(node) for node in edge.split(",")) for edge in edges.splitlines()]
    assert g.nodes == [0, 1, 2, 3, 4]
    assert g["node_name", 3] == "three"
    assert g.data.node_name.tolist() == ["zero", "one", "two", "three", "four"]
    assert sorted(g.edges) == sorted(pairs + ([] if is_directed else [(w, v) for v, w in pairs]))
    assert g.is_directed() == is_directed
    assert g.m == 2
    assert g.successors(pairs[0][0]) == [pairs[0][1]]


def test_node_without_events_keeps_its_name(netzschleuder):
    netzschleuder("# source, target, time, x\n1, 3, 40, 7\n4, 1, 20, 8\n", NODES)
    g = read_netzschleuder_graph("data", time_attr="time")
    assert g.nodes == [0, 1, 2, 3, 4]
    assert g.data.node_name.tolist() == ["zero", "one", "two", "three", "four"]
    assert g.temporal_edges == [(4, 1, 20), (1, 3, 40)]
    assert g.data.edge_x.tolist() == [8, 7]


def test_parallel_edges_of_a_record_with_isolated_nodes_keep_their_values(netzschleuder):
    rows = [(1, 3, 10), (1, 3, 20), (1, 2, 30), (3, 1, 40), (1, 3, 50)]
    netzschleuder("# source, target, x\n" + "".join(f"{v}, {w}, {x}\n" for v, w, x in rows), NODES)
    g = read_netzschleuder_graph("data", multiedges=True)
    assert sorted((*edge, x) for edge, x in zip(g.edges, g.data.edge_x.tolist(), strict=True)) == sorted(rows)


@pytest.mark.parametrize("time_attr", [None, "time"])
# in the second case, as many nodes have an edge as the record has nodes
@pytest.mark.parametrize("edges", ["0, 5, 1\n", "0, 1, 1\n2, 3, 1\n3, 5, 1\n"], ids=["one edge", "three edges"])
def test_edge_to_a_node_that_the_record_does_not_have_is_refused(netzschleuder, time_attr, edges):
    netzschleuder(f"# source, target, time\n{edges}", NODES)
    with pytest.raises(ValueError, match="larger indices"):
        read_netzschleuder_graph("data", time_attr=time_attr)


CONTACTS = "# source, target, time, x\n0, 1, 20, 1\n1, 0, 20, 2\n2, 1, 40, 3\n3, 3, 50, 4\n"


@pytest.mark.parametrize(
    "multiedges, expected",
    [
        (False, [(0, 1, 20, 1), (1, 0, 20, 1), (1, 2, 40, 3), (2, 1, 40, 3), (3, 3, 50, 4)]),
        # both rows of the contact 0-1 count, and each of them is stored in both directions
        (
            True,
            [(0, 1, 20, 1), (0, 1, 20, 2), (1, 0, 20, 1), (1, 0, 20, 2), (1, 2, 40, 3), (2, 1, 40, 3), (3, 3, 50, 4)],
        ),
    ],
)
def test_contacts_of_an_undirected_record_have_no_direction(netzschleuder, multiedges, expected):
    netzschleuder(CONTACTS, NODES, is_directed=False)
    g = read_netzschleuder_graph("data", time_attr="time", multiedges=multiedges)
    assert isinstance(g, TemporalGraph)
    assert g.is_undirected()
    # each contact between two nodes is two events, and the self-loop is one
    assert g.num_events == (7 if multiedges else 5)
    assert sorted((*event, x) for event, x in zip(g.temporal_edges, g.data.edge_x.tolist(), strict=True)) == expected
    assert g.nodes == [0, 1, 2, 3, 4]
    assert g.data.node_name.tolist() == ["zero", "one", "two", "three", "four"]
    assert g.data.analyses_num_vertices == 5


def test_contact_named_in_both_directions_counts_twice_with_multiedges(netzschleuder):
    # also if every contact of the file is named in both directions
    netzschleuder("# source, target, time\n0, 1, 20\n1, 0, 20\n", "# index\n0\n1\n", is_directed=False)
    assert read_netzschleuder_graph("data", time_attr="time", multiedges=True).num_events == 4
    assert read_netzschleuder_graph("data", time_attr="time").num_events == 2


def test_undirected_record_with_one_contact_and_a_text_attribute(netzschleuder):
    netzschleuder("# source, target, time, kind\n1, 0, 20, red\n", "# index\n0\n1\n", is_directed=False)
    g = read_netzschleuder_graph("data", time_attr="time")
    assert sorted(g.temporal_edges) == [(0, 1, 20), (1, 0, 20)]
    assert g.data.edge_kind.tolist() == ["red", "red"]


def test_contacts_of_a_directed_record_keep_their_direction(netzschleuder):
    # protects what was right before
    netzschleuder(CONTACTS, NODES, is_directed=True)
    g = read_netzschleuder_graph("data", time_attr="time")
    assert g.is_directed()
    assert sorted(g.temporal_edges) == [(0, 1, 20), (1, 0, 20), (2, 1, 40), (3, 3, 50)]
