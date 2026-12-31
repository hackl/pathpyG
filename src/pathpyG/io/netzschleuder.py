"""PathpyG input/output module for the netzschleuder repository."""

import json
import tempfile
import zipfile
from io import BytesIO
from typing import Any, Optional, TypeVar, Union
from urllib import request
from urllib.error import HTTPError
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import torch
from torch_geometric import EdgeIndex

from pathpyG.core.base_graph import BaseGraph
from pathpyG.core.graph import Graph
from pathpyG.core.index_map import IndexMap
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.io.pandas import (
    _check_timestamps,
    _rename_columns,
    add_node_attributes,
    df_to_graph,
    df_to_temporal_graph,
)

_AnyGraph = TypeVar("_AnyGraph", bound=BaseGraph)


def list_netzschleuder_records(base_url: str = "https://networks.skewed.de", **kwargs: Any) -> Union[list, dict]:
    """Read a list of data sets available at the netzschleuder repository.

    Args:
        base_url: Base URL of netzschleuder repository
        **kwargs: Keyword arguments that will be passed to the netzschleuder repository as HTTP GET parameters.
            For supported parameters see https://networks.skewed.de/api. The values are encoded for the address,
            so they are given as plain text. A list gives one parameter for each of its values.

    Examples:
        Return a list of all data sets

        >>> import pathpyG as pp
        >>> pp.io.list_netzschleuder_records()
        [..., 'karate', ...]

        Return a list of all data sets with a given tag

        >>> pp.io.list_netzschleuder_records(tags="Temporal")
        [..., 'sp_baboons', ...]

    Returns:
        Either a list of data set names or a dictionary containing all data set names and network attributes.
    """
    url = "/api/nets"
    if kwargs:
        url += "?" + urlencode(kwargs, doseq=True)
    try:
        f = request.urlopen(base_url + url).read()
        return json.loads(f)
    except HTTPError:
        msg = "Could not connect to netzschleuder repository at {0}".format(base_url)
        # LOG.error(msg)
        raise Exception(msg)


def read_netzschleuder_record(name: str, base_url: str = "https://networks.skewed.de") -> dict:
    """Read metadata of a single data record with given name from the netzschleuder repository.

    Args:
        name: Name of the data set for which to retrieve the metadata
        base_url: Base URL of netzschleuder repository

    Examples:
        Retrieve metadata of karate club network

        >>> import pathpyG as pp
        >>> metadata = pp.io.read_netzschleuder_record("karate")
        >>> metadata["nets"]
        ['77', '78']
        >>> metadata["analyses"]["77"]["average_degree"]
        4.52...

    Returns:
        Dictionary containing key-value pairs of metadata
    """
    url = f"/api/net/{name}"
    try:
        return json.loads(request.urlopen(base_url + url).read())
    except HTTPError as exc:
        msg = f"Could not connect to netzschleuder repository at {base_url}"
        # LOG.error(msg)
        raise Exception(msg) from exc


def _with_all_nodes(g: _AnyGraph) -> _AnyGraph:
    """Return a graph in which every node has its position in the netzschleuder record as ID.

    Args:
        g: A graph or temporal graph whose IDs are the positions of the nodes that have an edge, in this order.
    """
    if np.array_equal(g.mapping.node_ids, np.arange(g.n)):  # type: ignore[arg-type]
        return g
    edge_index = g.data.edge_index
    # the positions have the same order as the indices they replace, so the edges stay sorted
    g.data.edge_index = EdgeIndex(
        torch.as_tensor(g.mapping.to_ids(edge_index.as_tensor())),
        sparse_size=(g.n, g.n),
        sort_order=edge_index.sort_order,
        is_undirected=edge_index.is_undirected,
    ).validate()
    return type(g)(g.data, mapping=IndexMap(np.arange(g.n)))


def read_netzschleuder_graph(
    name: str,
    network: Optional[str] = None,
    multiedges: bool = False,
    time_attr: Optional[str] = None,
    base_url: str = "https://networks.skewed.de",
) -> Union[Graph, TemporalGraph]:
    """Read a graph or temporal graph from the netzschleuder repository.

    The IDs of the nodes are their positions 0, 1, 2, ... in the record, also if a node has no edge.
    The graph is undirected if the record says so, with and without `time_attr`. An undirected temporal
    graph stores every contact in both directions.

    Args:
        name: Name of the network data set to read from
        network: Identifier of the network within the data set to read. For data sets
            containing a single network only, this can be set to None.
        multiedges: Whether to keep edges or events that are equal. By default, only the first of several edges
            with the same source and target is kept, without a message, and in a temporal graph the first of
            several events that also have the same timestamp. In an undirected temporal graph, the rows
            0, 1 and 1, 0 with the same timestamp are the same contact. With `multiedges=True`, they are two.
            In an undirected graph without `time_attr`, parallel edges are always merged into one that has the
            attributes of one of them, also with `multiedges=True`.
        time_attr: Name of the edge attribute containing timestamps. If None,
            the function will read the graph as static network.
        base_url: Base URL of netzschleuder repository.

    Examples:
        Read network '77' from karate club data set

        >>> import pathpyG as pp
        >>> n = pp.io.read_netzschleuder_graph(name="karate", network="77")
        >>> pp.plot(n)
        <IPython.core.display.HTML object>
        <pathpyG.visualisations._d3js.backend.D3jsBackend object at 0x...>

        <iframe src="karate_club.html" width="550" height="450"></iframe>

    Returns:
        Graph or TemporalGraph object

    Raises:
        ValueError: If the edges have an attribute `v` or `w`, or an attribute `t`, `time` or `edge_time` besides
            `time_attr`. Also if they have no attribute `time_attr`, or if a row has no timestamp in this column.
            If a column has to be renamed or a row removed, the files of the record can be downloaded, read with
            pandas, and passed to `df_to_temporal_graph` after the change.
    """
    # build URL
    try:
        # retrieve properties of data record via API
        properties = json.loads(request.urlopen(f"{base_url}/api/net/{name}").read())

        timestamps = time_attr is not None

        if not network:
            analyses = properties["analyses"]
            network = name
        else:
            analyses = properties["analyses"][network]

        try:
            is_directed = analyses["is_directed"]
            num_nodes = analyses["num_vertices"]
        except KeyError as exc:
            raise Exception(f"Record {name} contains multiple networks, please specify network name.") from exc

        # Retrieve CSV data
        url = f"{base_url}/net/{name}/files/{network}.csv.zip"
        try:
            response = request.urlopen(url)

            # decompress zip into temporary folder
            data = BytesIO(response.read())

            with zipfile.ZipFile(data, "r") as zip_ref:
                with tempfile.TemporaryDirectory() as temp_dir:
                    zip_ref.extractall(path=temp_dir)

                    # edges.csv contains edge list with edge properties
                    edges = pd.read_csv(
                        f"{temp_dir}/edges.csv", header=0, sep=",", skip_blank_lines=True, skipinitialspace=True
                    )

                    # rename columns
                    edges = _rename_columns(edges, {"# source": "v", "target": "w"})
                    if timestamps:
                        attributes = [column for column in edges.columns if column not in ("v", "w")]
                        if time_attr not in attributes:
                            raise ValueError(
                                f"The edges of the network have no attribute {time_attr!r} that can be used as "
                                f"`time_attr`. Their attributes are {attributes}."
                            )
                        _check_timestamps(edges[time_attr], time_attr)
                        edges = _rename_columns(edges, {time_attr: "t"})

                    # construct graph and assign edge attributes
                    g: Union[Graph, TemporalGraph]
                    if not timestamps:
                        g = df_to_graph(
                            df=edges, multiedges=multiedges, is_undirected=not is_directed, num_nodes=num_nodes
                        )
                    else:
                        if not is_directed:
                            # a contact is the same whichever of its two nodes the file names first
                            edges[["v", "w"]] = np.sort(edges[["v", "w"]].to_numpy(), axis=1)
                        g = df_to_temporal_graph(df=edges, multiedges=multiedges, num_nodes=num_nodes)

                    g = _with_all_nodes(g)
                    if timestamps and not is_directed:
                        g = g.to_undirected()

                    # nodes.csv contains node indices with node properties (like name)
                    node_attrs = pd.read_csv(
                        f"{temp_dir}/nodes.csv", header=0, sep=",", skip_blank_lines=True, skipinitialspace=True
                    )
                    node_attrs.rename(columns={"# index": "index"}, inplace=True)

                    add_node_attributes(node_attrs, g)

                    # add graph-level attributes
                    for x in analyses:
                        g.data["analyses_" + x] = analyses[x]

                    return g
        except HTTPError as exc:
            msg = f"Could not retrieve netzschleuder record at {url}"
            raise Exception(msg) from exc
    except HTTPError as exc:
        msg = f"Could not retrieve netzschleuder record at {base_url}/api/net/{name}"
        raise Exception(msg) from exc
    return None
