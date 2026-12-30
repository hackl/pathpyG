"""Functions to read and write graphs from and to pandas DataFrames."""

import ast
import csv
import logging
import math
import re
import warnings
from decimal import Decimal
from fractions import Fraction
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from pandas.io.common import get_handle
from torch_geometric.data import Data

from pathpyG.core.base_graph import BaseGraph, _as_tensor, _stacklevel_of_caller
from pathpyG.core.event_graph import EventGraph
from pathpyG.core.graph import Graph
from pathpyG.core.higher_order_graph import HigherOrderGraph
from pathpyG.core.index_map import IndexMap
from pathpyG.core.path_data import PathData
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.utils.convert import to_numpy
from pathpyG.utils.tensor import unique_rows

logger = logging.getLogger(__name__)

# Regex to check if the attribute is iterable (e.g., list or tuple), a number (int or float), or an integer.
_iterable_re = re.compile(r"^\s*[\[\(].*[\]\)]\s*$")
_number_re = re.compile(r"^\s*[+-]?((\d+\.\d*)|(\.\d+)|(\d+))([eE][+-]?\d+)?\s*$")
_integer_re = re.compile(r"^\s*[+-]?\d+\s*$")

_DEFAULT_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# Text that `pandas.to_datetime` reads as a missing date, whatever the format.
_MISSING_DATES = ["", "NaT", "nat", "NAT", "NaN", "nan", "NAN"]


def _check_timestamps(times: pd.Series, column: Any) -> None:
    """Raise a `ValueError` if a row has no timestamp.

    Args:
        times: The timestamps as the user gave them.
        column: The name of the column in the table of the user.
    """
    # as objects, because pandas would turn the text into dates for a column of dates
    is_missing_text = times.astype(object).isin(_MISSING_DATES)
    is_missing = times.isna() | is_missing_text
    if is_missing.any():
        # `dropna` removes only what pandas takes for missing
        hint = (
            " Text that stands for a missing timestamp, such as '', has to be replaced by `None` before."
            if is_missing_text.any()
            else ""
        )
        raise ValueError(
            f"{is_missing.sum()} of {len(times)} rows have no timestamp in the column {column!r}. Please remove these "
            "rows from the table before reading the graph, for example in pandas with "
            f"`df.dropna(subset=[{column!r}])`.{hint}"
        )


def _to_whole_seconds(dates: pd.Series) -> pd.Series:
    """Return the whole seconds since the first date, with a warning if a fraction of a second is cut off."""
    elapsed = dates - dates.min()
    # this cuts off the fraction, while a division by one second fails in pandas 2 for more than 292 years
    whole = elapsed.astype("timedelta64[s]")
    num_cut_off = (whole != elapsed).sum()
    if num_cut_off > 0:
        warnings.warn(
            f"{num_cut_off} of {len(dates)} timestamps lost a fraction of a second, because dates are converted to "
            "whole seconds since the first timestamp. Events at different times can therefore coincide.",
            stacklevel=_stacklevel_of_caller(),
        )
    return whole.astype("int64")


def _as_fraction(factor: Any) -> Fraction:
    """Return the number that a factor stands for.

    This is a simple fraction such as 2/3, or the decimal number that was written if it has at most 15 digits, or
    otherwise the number as it is stored, as for the result of 1 / 299.792458.
    """
    written = Fraction(str(factor))
    # Python prints a number with up to 15 digits as it was written. For a longer one, a rounding error cannot be told
    # from a real difference.
    may_be_written = len(Decimal(str(factor)).normalize().as_tuple().digits) <= 15
    # A result such as 2 / 3 or 1 / 0.7 has more digits than can be stored. It is recognised as 2/3 or 10/7, because
    # hardly any other number is that close to a fraction with a small numerator and denominator. Their product can
    # be up to 10**12. For a number that may have been written, it can only be up to 10**9: with the larger limit,
    # more than a hundred of a million decimal numbers with 12 digits are taken for a fraction, such as 552.471463107
    # for 10512427/19028.
    largest_product = 10**9 if may_be_written else 10**12
    simple = written.limit_denominator(max(1, int(math.sqrt(largest_product) / math.sqrt(abs(written)))))
    if written.denominator > 1 and abs(simple / written - 1) <= 2 * np.finfo(float).eps:
        return simple
    return written if may_be_written else Fraction(factor)


def _stored_multiple(quotient: float, numerator: int, denominator: int) -> float:
    """Return quotient * numerator / denominator as it is stored, which means rounded only once."""
    try:
        # Python divides integers with a single rounding
        return int(quotient) * numerator / denominator
    except OverflowError:
        # an infinite quotient, or a multiple above the largest floating-point number
        return quotient * (numerator / denominator)


def _rescale(times: pd.Series, factor: Any) -> pd.Series:
    """Divide numbers by a factor and round down, with a warning if a remainder is cut off."""
    if isinstance(factor, np.floating):
        # a 32-bit number is divided by what it holds, so np.float32(0.1) is 0.10000000149011612 and not 0.1
        factor = float(factor)
    rescaled = times // factor
    if rescaled.dtype == "int64":
        is_multiple = times % factor == 0
    else:
        # In floating-point numbers, 1.5 // 0.1 is 14, so a quotient that is whole up to rounding errors replaces the
        # result. The timestamp, the factor and the quotient are each rounded by up to a quarter of this difference,
        # which is about 4.4e-16.
        quotient = times / factor
        nearest = quotient.round()
        is_multiple = np.isclose(quotient, nearest, rtol=2 * np.finfo(float).eps, atol=0)
        # For large quotients, this difference is not small compared with one. There, a timestamp is a multiple only if
        # it is the multiple as it is stored. Whole numbers below 2**63 are tested further below.
        numerator, denominator = _as_fraction(factor).as_integer_ratio()
        is_whole = (times % 1 == 0) & (times.abs() < 2**63) & np.isfinite(quotient)
        is_large = is_multiple & ~is_whole & (nearest.abs() >= 2**45)
        multiples = [_stored_multiple(number, numerator, denominator) for number in nearest[is_large]]
        is_multiple[is_large] = times[is_large] == multiples
        rescaled = rescaled.mask(is_multiple, nearest)
        # Whole numbers are divided exactly, as Python integers, and only a remainder of zero makes a multiple. With
        # a tolerance, a timestamp just below a multiple could be rounded up.
        if is_whole.any():
            products = times.where(is_whole, 0).astype("int64").astype(object) * denominator
            rescaled = (products // numerator).astype("float64").where(is_whole, rescaled)
            is_multiple = np.where(is_whole, products % numerator == 0, is_multiple)
    num_cut_off = len(times) - is_multiple.sum()
    if num_cut_off > 0:
        warnings.warn(
            f"{num_cut_off} of {len(times)} timestamps are not a multiple of `time_rescale={factor}` and were "
            "rounded down. Events at different times can therefore coincide.",
            stacklevel=_stacklevel_of_caller(),
        )
    return rescaled


def _parse_timestamp(
    df: pd.DataFrame, timestamp_format: str = _DEFAULT_TIMESTAMP_FORMAT, time_rescale: int = 1
) -> None:
    """Convert the timestamps in the column `t` of a [DataFrame][pandas.DataFrame] to rescaled numbers.

    Text in the given format and dates are converted to whole seconds since the first timestamp. Numbers keep
    their unit and are left as they are if `time_rescale` is 1. The column is replaced in `df` itself.

    Args:
        df: The DataFrame containing the time stamps in a column named `t`.
        timestamp_format: The format of the time stamps in the `t` column. It is used only for text. If the
            column holds numbers, such as 20240131, a warning says that the format is ignored.
        time_rescale: The number by which the time stamps are divided. The quotients are rounded down, and a
            warning says how many of them had a remainder. Whole time stamps are divided exactly by the number
            that `time_rescale` stands for: the decimal number as it is written, so 3 with `time_rescale=0.1`
            gives 30, or a simple fraction, so 10 with `time_rescale=10 / 7` gives 7. A number with more than 15
            digits that is no simple fraction, such as the result of `1 / 299.792458`, is used as it is stored.
            For time stamps with decimals, a quotient below 2**45 that is a whole number up to floating-point
            error counts as that number. If `time_rescale` is a decimal number, the results are decimal numbers
            too and cannot hold every whole number above 2**53; only numbers with `time_rescale=1.0` stay as
            they are. Defaults to 1, meaning no rescaling and no rounding.

    Raises:
        ValueError: If `time_rescale` is 0 or not finite, if a row has no timestamp, or if the column has another type.
    """
    if time_rescale == 0:
        raise ValueError("`time_rescale` must not be 0, because the timestamps are divided by it.")
    if not math.isfinite(time_rescale):
        raise ValueError(f"`time_rescale` must be a finite number, but it is {time_rescale}.")

    if pd.api.types.is_string_dtype(df["t"]):
        df["t"] = _rescale(_to_whole_seconds(pd.to_datetime(df["t"], format=timestamp_format)), time_rescale)
    elif df["t"].dtype == "int64" or df["t"].dtype == "float64":
        if timestamp_format != _DEFAULT_TIMESTAMP_FORMAT:
            warnings.warn(
                f"The format {timestamp_format!r} is not used, because the column with the timestamps holds numbers. "
                "If these numbers are dates, please read the table with pandas, convert this column to text, for "
                "example with `astype(str)`, and pass the table to `df_to_temporal_graph`.",
                stacklevel=_stacklevel_of_caller(),
            )
        # without rescaling, the numbers are the timestamps, also those with decimals
        if time_rescale != 1:
            df["t"] = _rescale(df["t"], time_rescale)
    elif pd.api.types.is_datetime64_any_dtype(df["t"]):
        df["t"] = _rescale(_to_whole_seconds(df["t"]), time_rescale)
    else:
        raise ValueError(
            "Column `t` must be of type `object`, `int64`, `float64`, or a datetime type. "
            f"Found {df['t'].dtype} instead."
        )


def _rename_columns(df: pd.DataFrame, names: dict[Any, str]) -> pd.DataFrame:
    """Return a table with other column names, or raise a `ValueError` if two columns would get the same name."""
    renamed = df.rename(columns=names)
    is_repeated = renamed.columns.duplicated()
    if is_repeated.any():
        name = renamed.columns[is_repeated][0]
        first, second = df.columns[renamed.columns == name][:2]
        raise ValueError(
            f"The columns {first!r} and {second!r} would both be read as the column {name!r}. "
            "Please rename or remove one of them."
        )
    return renamed


def _attribute_prefixes(df: pd.DataFrame, prefix: str, id_columns: set[str], reserved: set[str]) -> dict[str, str]:
    """Return the attribute columns of a table, each with the prefix that its name lacks.

    Args:
        df: The table with one row per edge or node.
        prefix: The prefix of the attributes in the graph, `edge_` or `node_`.
        id_columns: The columns that name the edges or nodes and are not attributes.
        reserved: Names under which the graph stores its structure, such as its edges, the nodes of its paths or
            its timestamps.

    Raises:
        ValueError: If a column would replace a reserved attribute, or if two columns would get the same name.
    """
    columns: dict[str, str] = {}
    for col in df.columns:
        if col in id_columns:
            continue
        name = col if col.startswith(prefix) else prefix + col
        if name in reserved:
            raise ValueError(
                f"The column '{col}' would replace '{name}', which the graph needs for itself. "
                "Please rename or remove the column."
            )
        if name in columns:
            raise ValueError(
                f"The columns '{columns[name]}' and '{col}' would both be stored as '{name}'. "
                "Please rename or remove one of them."
            )
        columns[name] = col
    return {col: name.removesuffix(col) for name, col in columns.items()}


def _parse_df_column(
    df: pd.DataFrame, data: Data, attr: str, idx: list | np.ndarray | None = None, prefix: str = ""
) -> None:
    """Parse a column in a DataFrame and add it as an attribute to the graph.

    Parses a column in a DataFrame and adds it as an attribute to the graph's data object. We assume that the attribute
    in the DataFrame is ordered in the same way as the nodes/edges in the graph if `idx` is not provided. If `idx` is
    provided, the order of the attribute values is determined by the indices in `idx`.

    Args:
        df: The DataFrame containing the attribute. Attributes are expected to be numeric, string, or iterable types.
        data: The Data object of the graph to which the attribute should be added.
        attr: The name of the attribute column in the DataFrame.
        idx: The rows from which the values are taken, in the order of the attribute. If None, all values are used in
            the given order.
        prefix: A prefix to be added to the attribute name in the Data object, e.g., "edge_" or "node_".

    Raises:
        ValueError: If a column that is read as whole numbers, because it starts with a text such as "1", contains
            another number, or if the type of a column is not supported.
    """
    # if idx is None, use all indices in the given order
    if idx is None:
        idx = np.arange(len(df))

    # check if the attribute is a string, list, tuple, etc.
    if df[attr].dtype == "object" or pd.api.types.is_string_dtype(df[attr]):
        if isinstance(df[attr].values[0], str):
            # if the attribute is a string, check if it is iterable or numeric
            if _iterable_re.match(str(df[attr].values[0])):
                # if the attribute is a string that can be converted to an iterable, convert it to a tensor
                data[prefix + attr] = torch.tensor(
                    [ast.literal_eval(x) for x in df[attr].values[idx]], device=data.edge_index.device
                )
            elif _number_re.match(str(df[attr].values[0])):
                # if the attribute is a number, convert it to a tensor
                if _integer_re.match(str(df[attr].values[0])):
                    whole = df[attr].values.astype(int)
                    is_rounded = np.asarray(df[attr].values.astype(float)) != whole
                    if is_rounded.any():
                        raise ValueError(
                            f"The column '{attr}' starts with a whole number and is read as whole numbers, "
                            f"but it also contains the value {df[attr].values[is_rounded][0]}."
                        )
                    data[prefix + attr] = torch.tensor(whole[idx], device=data.edge_index.device)
                else:
                    data[prefix + attr] = torch.tensor(
                        df[attr].values.astype(float)[idx], device=data.edge_index.device
                    )
            else:
                # if the attribute is not iterable, convert it to a string
                data[prefix + attr] = np.array(df[attr].values.astype(str)[idx])
        elif isinstance(df[attr].values[0], (list, tuple)):
            data[prefix + attr] = torch.tensor([np.array(x) for x in df[attr].values[idx]])
        else:
            raise ValueError(f"Unsupported data type for attribute '{attr}': {type(df[attr].values[0])}")
    else:
        # if the attribute is numeric, convert it to a tensor directly
        data[prefix + attr] = torch.tensor(df[attr].values[idx], device=data.edge_index.device)


def _parse_df_columns(df: pd.DataFrame, data: Data, prefixes: dict[str, str], idx: np.ndarray | None = None) -> None:
    """Parse columns of a DataFrame and add them to an existing graph, or none of them if one raises an error."""
    parsed = Data(edge_index=data.edge_index)
    for col, prefix in prefixes.items():
        _parse_df_column(df=df, data=parsed, attr=col, idx=idx, prefix=prefix)
    for col, prefix in prefixes.items():
        data[prefix + col] = parsed[prefix + col]


def df_to_graph(
    df: pd.DataFrame, is_undirected: bool = False, multiedges: bool = False, num_nodes: int | None = None
) -> Graph:
    """Reads a network from a [pandas.DataFrame][].

    The data frame is expected to have a minimum of two columns
    that give the source and target nodes of edges. Additional columns in the
    data frame will be mapped to edge attributes.

    Args:
        df: A data frame with rows containing edges and optional edge attributes. If the
            data frame contains column names, the source and target columns must be called
            'v' and 'w' respectively. If no column names are used the first two columns
            are interpreted as source and target.
        is_undirected: Whether or not to interpret edges as undirected.
        multiedges: Whether or not to allow multiple edges between the same node pair. By
            default multi edges are ignored.
        num_nodes: The number of nodes in the graph. If None, the number of unique nodes
            in the data frame is used.

    Raises:
        ValueError: If a column is called `index` or `edge_index`, the name under which the graph stores
            its edges, or if two columns would be stored under the same name, such as `x` and `edge_x`.

    Example:
        ```py
        import pathpyG as pp
        import pandas as pd

        df = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"], "edge_weight": [1.0, 5.0, 2.0]})
        g = pp.io.df_to_graph(df)
        print(n)
        ```
    """
    # columns are renamed and replaced in a shallow copy, so that the data frame of the caller stays as it is
    df = df.copy(deep=False)

    # assign column names if no header is present
    no_header = all(isinstance(x, int) for x in df.columns.values.tolist())

    if no_header:
        # interpret first two columns as source and target
        col_names = ["v", "w"]
        # interpret remaining columns as edge attributes
        for i in range(2, len(df.columns.values.tolist())):
            col_names += [f"edge_attr_{i - 2}"]
        df.columns = col_names

    prefixes = _attribute_prefixes(df, "edge_", {"v", "w"}, {"edge_index"})

    # optionally remove multiedges
    if not multiedges and df[["v", "w"]].duplicated().any():
        logger.debug("Data frame contains multiple edges, but multiedges is set to False. Removing duplicates.")
        df = df.drop_duplicates(subset=["v", "w"])

    # Create index mapping and data object
    mapping = IndexMap(node_ids=np.unique(df[["v", "w"]].values).tolist())
    data = Data(
        edge_index=mapping.to_idxs(df[["v", "w"]].values.T),
        num_nodes=num_nodes if num_nodes is not None else mapping.node_ids.shape[0],  # type: ignore
        edge_row=torch.arange(len(df)),
    )

    # Create graph object
    g = Graph(data=data, mapping=mapping)
    # If the graph should be undirected, convert it to an undirected graph
    if is_undirected:
        g = g.to_undirected()

    # Parse all columns except 'v' and 'w' as edge attributes, in the order in which the graph stores the edges.
    # The graph cannot sort all of them itself: if there are two edges, it takes the two pairs in a column `label_index`
    # for the sources and the targets of node pairs, as PyG does.
    row_of_edge = to_numpy(g.data.edge_row)
    del g.data["edge_row"]
    for col, col_prefix in prefixes.items():
        _parse_df_column(df=df, data=g.data, attr=col, idx=row_of_edge, prefix=col_prefix)

    return g


def add_node_attributes(df: pd.DataFrame, g: BaseGraph):
    """Add node attributes from [pandas.DataFrame][] to existing [graph][pathpyG.Graph].

    Each row holds the attributes of the node whose ID is in column `v` or, if there is no such column, whose
    position in the graph is in column `index`. The rows can have any order. Node attributes x are given in
    columns `node_x` or `x`.

    Args:
        df: A DataFrame with rows containing nodes and optional node attributes.
        g: The graph to which the node attributes should be added.

    Raises:
        ValueError: If the nodes in the table are not exactly the nodes of the graph. Also if the nodes are given
            by `index` and only some nodes of the graph have an ID, unless these IDs are 0, 1, 2, ... at their
            own positions. Also if a column would replace the `node_sequence` of a higher-order graph or an event
            graph or the `node_time` of an event graph, or if two columns would be stored under the same name,
            such as `x` and `node_x`.
    """
    if "v" in df:
        logger.debug("Mapping node attributes based on node names in column `v`")
        attributed_nodes = list(df["v"])
    elif "index" in df:
        logger.debug("Mapping node attributes based on node indices in column `index`")
        attributed_nodes = list(df["index"])
    else:
        raise ValueError("DataFrame must either have `index` or `v` column")

    # a graph whose nodes are paths or events stores what they stand for as attributes of the nodes
    reserved = set(g._internal_node_attrs) | ({"node_time"} if isinstance(g, EventGraph) else set())
    prefixes = _attribute_prefixes(df, "node_", {"v", "index"}, reserved)

    # check for duplicated node attributes
    if len(set(attributed_nodes)) < len(attributed_nodes):
        raise ValueError("DataFrame cannot contain multiple attribute values for single node")

    # check for difference between nodes in graph and nodes in attributes
    if "v" in df:
        if set(attributed_nodes) != set([v for v in g.nodes]):
            raise ValueError("Mismatch between nodes in DataFrame and nodes in graph")

        # get indices of nodes in tensor
        node_idx = g.mapping.to_idxs(attributed_nodes).tolist()
    else:
        # The IDs take the first positions, so a node without an ID shifts the others, unless the IDs are positions.
        num_ids = g.mapping.num_ids()
        if 0 < num_ids < g.n and not np.array_equal(g.mapping.node_ids, np.arange(num_ids)):  # type: ignore[arg-type]
            raise ValueError(
                f"The graph has {g.n} nodes, but only {num_ids} of them have an ID, so it is not clear which nodes "
                "the positions in column `index` stand for. Please use a graph in which every node has an ID."
            )

        if set(attributed_nodes) != set([i for i in range(g.n)]):
            raise ValueError("Mismatch between nodes in DataFrame and nodes in graph")

        # get indices of nodes in tensor
        node_idx = attributed_nodes

    # `node_idx` holds the node of every row, but the values are read in the order of the nodes
    row_of_node = np.argsort(node_idx)

    # assign node property tensors
    _parse_df_columns(df, g.data, prefixes, idx=row_of_node)


def _rows_of_edges(df: pd.DataFrame, g: BaseGraph, time_attr: str | None) -> np.ndarray:
    """Return the row of a table that belongs to each stored edge of a graph.

    A row belongs to an edge with the same source and target and, with `time_attr`, the same timestamp. If the
    graph stores such an edge several times, the first of its rows belongs to the first of them, and so on.
    If the graph is undirected and the table does not have as many rows as there are stored edges, a row stands
    for both directions of an edge.

    Raises:
        ValueError: If there is not exactly one row for each of the stored edges.
    """
    source, target = to_numpy(g.data.edge_index)
    num_edges = len(source)
    v, w = (to_numpy(g.mapping.to_idxs(df[col].tolist()).long()) for col in ("v", "w"))
    row = np.arange(len(df))
    is_opposite = np.zeros(len(df), dtype=bool)
    counts_twice = g.is_undirected() and len(df) != num_edges
    if counts_twice:
        # each row that is no self-loop is followed by a copy for the opposite direction
        row = np.repeat(row, np.where(v == w, 1, 2))
        is_opposite = np.append(False, row[1:] == row[:-1])
    # the stored edges, followed by the rows of the table
    edges = pd.DataFrame(
        {
            "v": np.concatenate([source, np.where(is_opposite, w[row], v[row])]),
            "w": np.concatenate([target, np.where(is_opposite, v[row], w[row])]),
        }
    )
    if time_attr is not None:
        # Python numbers are compared exactly, also an integer with a decimal number
        row_time = pd.Series(df[time_attr].values.tolist(), dtype=object)
        edges["t"] = pd.concat([pd.Series(g.data.edge_time.tolist(), dtype=object), row_time[row]], ignore_index=True)
    key = edges.groupby(list(edges.columns), sort=False, dropna=False).ngroup().to_numpy()
    edge_key, row_key = key[:num_edges], key[num_edges:]

    edge_count, row_count = np.bincount(edge_key, minlength=len(key)), np.bincount(row_key, minlength=len(key))
    if (edge_count != row_count).any():
        explanation = ""
        if counts_twice:
            explanation = "In a table with one row per undirected edge, each row counts for both directions. "
        elif len(df) != num_edges:
            explanation = (
                f"DataFrame contains {len(df)} edges, but the graph has {num_edges} edges. "
                "Please ensure the DataFrame matches the number of edges in the graph. "
            )
        # name a row without an edge first, because it is often the reason why another edge has no row
        unknown_rows = np.flatnonzero(edge_count[row_key] == 0)
        wrong_key = row_key[unknown_rows[0]] if len(unknown_rows) else np.flatnonzero(edge_count != row_count)[0]
        v, w, *time = edges.iloc[np.flatnonzero(key == wrong_key)[0]]
        v, w = g.mapping.to_ids(np.array([v, w])).tolist()
        if len(unknown_rows):
            # the time as the table shows it, because a list holds a date with nanoseconds as a number
            at_time = f" at time {df[time_attr].iloc[row[unknown_rows[0]]]}" if time else ""
            raise ValueError(f"{explanation}The edge from {v!r} to {w!r} does not exist{at_time} in the graph.")
        at_time = f" at time {time[0]}" if time else ""
        raise ValueError(
            f"{explanation}The DataFrame has {row_count[wrong_key]} rows for the edge from {v!r} to {w!r}{at_time}, "
            f"but the number of such edges in the graph is {edge_count[wrong_key]}. Every stored edge needs exactly "
            "one row."
        )

    # the k-th edge and the k-th row with the same key have the same position in these two orders
    row_of_edge = np.empty(num_edges, dtype=int)
    row_of_edge[np.argsort(edge_key, kind="stable")] = np.argsort(row_key, kind="stable")
    return row[row_of_edge]


def _has_stored_values(df: pd.DataFrame, data: Data, attr: str, prefix: str) -> bool:
    """Return whether a column, whose rows have the order of the edges, repeats the values that the graph stores."""
    name = prefix + attr
    parsed = Data(edge_index=data.edge_index)
    _parse_df_column(df=df, data=parsed, attr=attr, prefix=prefix)
    given, stored = to_numpy(parsed[name]), to_numpy(data[name])
    if not np.issubdtype(given.dtype, np.number) or given.shape != stored.shape:
        return False
    if np.issubdtype(stored.dtype, np.integer):
        return np.array_equal(given, stored)
    # pandas does not read every decimal number of a CSV file back exactly; the tolerance is that of `math.isclose`
    return bool(np.isclose(given, stored, rtol=1e-9, atol=0, equal_nan=True).all())


def add_edge_attributes(df: pd.DataFrame, g: BaseGraph, time_attr: str | None = None) -> None:
    """Add (temporal) edge attributes from [pandas.DataFrame][] to existing [graph][pathpyG.Graph].

    Edge attributes are mapped based on source/target node IDs in columns `v` and `w`,
    and edge attributes x are given in columns `edge_x` or `x`. The rows can have any order, and every edge
    needs exactly one row. If the graph has several edges between the same nodes, or several events between
    the same nodes at the same time, the first of their rows belongs to the first of them in the order of
    `edges`, the second row to the second one, and so on. This order can differ from the table from which the
    graph was read. To give such edges several attributes that belong together, put all of them into the
    table for `df_to_graph` or add columns to the table that `graph_to_df` returns.

    For an undirected graph, the table has either one row per edge or one row per stored edge. In the first
    case, a row can name either direction, and its values are stored in both. In the second case, an edge
    that is no self-loop has one row for each direction, and the two rows can have different values.

    If `time_attr` is not None, the dataframe is expected to contain temporal data with a timestamp
    in a column named as specified in `time_attr`. The timestamps are compared with those that the graph stores,
    for example with seconds since the first event if the graph was read from a table with dates. The column is
    needed for a temporal graph in which a pair of nodes has several events.

    Args:
        df: A DataFrame with rows containing edges and optional edge attributes.
        g: The graph to which the edge attributes should be added.
        time_attr: If not None, the name of the column containing time stamps for temporal edges.

    Raises:
        ValueError: If the edges in the table are not the edges of the graph, or if `time_attr` is missing
            although a pair of nodes has several events. Also if a column is called `index` or `edge_index`, the
            name under which the graph stores its edges, or if two columns would be stored under the same name,
            such as `x` and `edge_x`. For a temporal graph, also if a column besides `time_attr` is called
            `time` or `edge_time`, the name under which the graph stores its timestamps. Also if a column would
            change the waiting times `edge_delta` of an event graph or the `edge_first_order_node` of a
            higher-order graph of order 0, which the graph computes itself. A column that repeats these values
            is accepted, such as `edge_delta` in the table that `graph_to_df` returns for an event graph, also
            if a CSV file changed the last digits of decimal numbers.
    """
    if "v" not in df or "w" not in df:
        raise ValueError("Data frame must have columns `v` and `w` for source and target nodes")

    # check for non-existent nodes
    node_ids = set(df["v"]).union(set(df["w"]))
    if not node_ids.issubset(set(g.nodes)):
        raise ValueError(
            f"DataFrame contains nodes {node_ids - set(g.nodes)} that do not exist in the graph. "
            "Please ensure all nodes in the DataFrame are present in the graph."
        )

    # check if the number of edges in the data frame is consistent with the graph
    # for a directed graph, the comparison of rows and edges also finds an edge whose number of rows is wrong
    num_stored = g.data.edge_index.size(1)
    source, target = _as_tensor(g.data.edge_index)
    # an undirected edge or contact is stored in both directions, but a self-loop only once
    num_undirected = (num_stored + int((source == target).sum())) // 2
    if g.is_undirected() and len(df) not in (num_undirected, num_stored):
        raise ValueError(
            f"DataFrame contains {len(df)} edges, but the graph has {num_undirected} edges, which are stored as {num_stored} "
            "directed edges. Please ensure the DataFrame matches the number of edges in the graph."
        )

    id_columns = {"v", "w"} if time_attr is None else {"v", "w", time_attr}
    reserved = {"edge_index", "edge_time"} if isinstance(g, TemporalGraph) else {"edge_index"}
    prefixes = _attribute_prefixes(df, "edge_", id_columns, reserved)

    if time_attr is not None and time_attr not in df:
        raise ValueError(f"Data frame must have column {time_attr} for time stamps")

    if time_attr is not None and not isinstance(g, TemporalGraph):
        raise ValueError("`time_attr` can only be used for a temporal graph, because the edges of others have no time.")

    if time_attr is None and isinstance(g, TemporalGraph):
        # without timestamps, the rows can be assigned only if every pair of nodes has a single event
        pairs, _, num_events = unique_rows(_as_tensor(g.data.edge_index), dim=1)
        if (num_events > 1).any():
            v, w = g.mapping.to_ids(to_numpy(pairs[:, num_events > 1][:, 0])).tolist()
            raise ValueError(
                f"The graph has several events from {v!r} to {w!r}, so the rows of the DataFrame cannot be assigned "
                "without their timestamps. Please give the name of the column with the timestamps as `time_attr`."
            )

    # parse the columns in the order of the edges and add them to the graph
    df = df.iloc[_rows_of_edges(df, g, time_attr)]
    # An event graph computes its waiting times itself, and a graph of order 0 the first-order nodes of its edges. The
    # table from `graph_to_df` repeats such values. They are left out, so that the graph keeps them as they are.
    computed = None
    if isinstance(g, EventGraph):
        computed = "edge_delta"
    elif isinstance(g, HigherOrderGraph) and g.order == 0:
        computed = "edge_first_order_node"
    for col, col_prefix in list(prefixes.items()):
        if col_prefix + col == computed:
            if not _has_stored_values(df, g.data, col, col_prefix):
                raise ValueError(
                    f"The column '{col}' would change the values of '{computed}', which the graph computes itself. "
                    "Please rename or remove the column."
                )
            del prefixes[col]
    _parse_df_columns(df, g.data, prefixes)


def df_to_temporal_graph(
    df: pd.DataFrame,
    multiedges: bool = False,
    timestamp_format="%Y-%m-%d %H:%M:%S",
    time_rescale=1,
    num_nodes: int | None = None,
) -> TemporalGraph:
    """Read a temporal graph from a DataFrame.

    The DataFrame is expected to have a minimum of two columns `v` and `w`
    that give the source and target nodes of edges. Each row in the DataFrame is
    mapped to one temporal edge. Additional columns in the DataFrame will be
    mapped to edge attributes.

    Time stamps given as text or dates are converted to whole seconds since the
    first time stamp. If a fraction of a second is cut off, a warning says how many
    time stamps lost one. Numeric time stamps keep their unit and their decimals.

    Args:
        df: pandas.DataFrame with rows containing time-stamped edges and optional edge
            attributes.
        multiedges: Whether or not to keep events that are equal, i.e. that have the same source, target
            and time stamp. By default, only the first of them is kept, without a message. The time stamps
            are compared after they were converted and rescaled, so events at different times can become
            equal. Use `multiedges=True` to keep all events.
        timestamp_format: The format of the time stamps in the `t` column. It is used only for text. If the
            column holds numbers, such as 20240131, a warning says that the format is ignored.
        time_rescale: The number by which the time stamps are divided. The quotients are rounded down, and a
            warning says how many of them had a remainder. Whole time stamps are divided exactly by the number
            that `time_rescale` stands for: the decimal number as it is written, so 3 with `time_rescale=0.1`
            gives 30, or a simple fraction, so 10 with `time_rescale=10 / 7` gives 7. A number with more than 15
            digits that is no simple fraction, such as the result of `1 / 299.792458`, is used as it is stored.
            For time stamps with decimals, a quotient below 2**45 that is a whole number up to floating-point
            error counts as that number. If `time_rescale` is a decimal number, the results are decimal numbers
            too and cannot hold every whole number above 2**53; only numbers with `time_rescale=1.0` stay as
            they are. Defaults to 1, meaning no rescaling and no rounding.
        num_nodes: The number of nodes in the graph. If None, the number of unique nodes
            in the DataFrame is used.

    Raises:
        ValueError: If a row has no timestamp or if `time_rescale` is 0 or not finite. Also if a column is called `index` or
            `edge_index`, the name under which the graph stores its edges, or `time` or `edge_time`, the name under
            which it stores the timestamps of column `t`. Also if two columns would be stored under the same name,
            such as `x` and `edge_x`.

    Example:
        ```py
        import pathpyG as pp
        import pandas as pd

        df = pd.DataFrame({"v": ["a", "b", "c"], "w": ["b", "c", "a"], "t": [1, 2, 3]})
        g = pp.io.df_to_temporal_graph(df)
        print(g)

        df = pd.DataFrame([["a", "b", "c"], ["b", "c", "a"], [1, 2, 3]])
        g = pp.io.df_to_temporal_graph(df)
        print(g)
        ```
    """
    # columns are renamed and replaced in a shallow copy, so that the data frame of the caller stays as it is
    df = df.copy(deep=False)

    # assign column names if no header is present
    no_header = all(isinstance(x, int) for x in df.columns.values.tolist())
    time_column = "t"

    if no_header:
        # interpret first two columns as source and target
        logger.info("Interpreting first three columns as v, w, t")
        col_names = ["v", "w", "t"]
        # interpret remaining columns as edge attributes
        for i in range(3, len(df.columns.values.tolist())):
            col_names += ["edge_attr_{0}".format(i - 2)]
        original_names = df.columns.tolist()
        df.columns = col_names
        time_column = original_names[2]

    prefixes = _attribute_prefixes(df, "edge_", {"v", "w", "t"}, {"edge_index", "edge_time"})

    # parse the time stamp column "t"
    _check_timestamps(df["t"], time_column)
    _parse_timestamp(df=df, timestamp_format=timestamp_format, time_rescale=time_rescale)

    # optionally remove multiedges
    if not multiedges:
        df = df.drop_duplicates(subset=["v", "w", "t"])

    # Create index mapping and data object
    mapping = IndexMap(node_ids=np.unique(df[["v", "w"]].values))
    data = Data(
        edge_index=mapping.to_idxs(df[["v", "w"]].values.T),
        edge_time=torch.tensor(df["t"].values),
        num_nodes=num_nodes if num_nodes is not None else mapping.node_ids.shape[0],  # type: ignore
    )

    # add edge attributes
    for col, col_prefix in prefixes.items():
        _parse_df_column(df=df, data=data, attr=col, prefix=col_prefix)

    # Create temporal graph object
    g = TemporalGraph(data=data, mapping=mapping)

    return g


def _exported_edge_attrs(graph: BaseGraph) -> list[str]:
    """Return the edge attributes for the columns of a table, without the timestamps of a temporal graph.

    `temporal_graph_to_df` writes the timestamps into the column `t`.
    """
    return [attr for attr in graph.edge_attrs() if attr != "edge_time" or not isinstance(graph, TemporalGraph)]


def graph_to_df(graph: BaseGraph, node_indices: Optional[bool] = False) -> pd.DataFrame:
    """Return a [pandas.DataFrame][] for a given [graph][pathpyG.Graph].

    Contains all edges including edge attributes. The timestamps of a temporal graph
    are not included; `temporal_graph_to_df` has a column for them. Node and network-level
    attributes are not included. To facilitate the import into network analysis
    tools that only support integer node identifiers, node uids can be replaced
    by a consecutive, zero-based index.

    Args:
        graph: The graph to export as pandas DataFrame
        node_indices: whether nodes should be exported as integer indices

    Example:
        ```py
        import pathpyG as pp

        n = pp.Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a")])
        df = pp.io.to_dataframe(n)
        print(df)
        ```
    """
    if node_indices:
        vs = to_numpy(graph.data.edge_index[0])
        ws = to_numpy(graph.data.edge_index[1])
    else:
        vs = graph.mapping.to_ids(to_numpy(graph.data.edge_index[0]))
        ws = graph.mapping.to_ids(to_numpy(graph.data.edge_index[1]))
    df = pd.DataFrame(
        {**{"v": vs, "w": ws}, **{a: to_numpy(graph.data[a]).tolist() for a in _exported_edge_attrs(graph)}}
    )

    return df


def temporal_graph_to_df(graph: TemporalGraph, node_indices: Optional[bool] = False) -> pd.DataFrame:
    """Return a [pandas.DataFrame][] for a given [temporal graph][pathpyG.TemporalGraph].

    Contains all edges including edge attributes. Node and network-level
    attributes are not included. To facilitate the import into network analysis
    tools that only support integer node identifiers, node uids can be replaced
    by a consecutive, zero-based index.

    facilitate the import into network analysis tools that only support integer
    node identifiers, node uids can be replaced by a consecutive, zero-based
    index.

    Args:
        graph: The graph to export as pandas DataFrame
        node_indices: whether nodes should be exported as integer indices

    Example:
        ```py
        import pathpyG as pp

        n = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
        df = pp.io.to_df(n)
        print(df)
        ```
    """
    if node_indices:
        vs = to_numpy(graph.data.edge_index[0])
        ws = to_numpy(graph.data.edge_index[1])
    else:
        vs = graph.mapping.to_ids(to_numpy(graph.data.edge_index[0]))
        ws = graph.mapping.to_ids(to_numpy(graph.data.edge_index[1]))
    df = pd.DataFrame(
        {
            **{"v": vs, "w": ws, "t": graph.data.edge_time.tolist()},
            **{a: to_numpy(graph.data[a]).tolist() for a in _exported_edge_attrs(graph)},
        }
    )

    return df


def read_csv_graph(
    filename: str,
    sep: str = ",",
    header: bool = True,
    is_undirected: bool = False,
    multiedges: bool = False,
    **kwargs: Any,
) -> Graph:
    """Read a `Graph` from a csv file.

    This method reads a graph from a `.csv`-file and converts it to a
    `Graph` object. To read a temporal graph, the csv file must have
    a header with column `t` containing time stamps of edges

    Node IDs that look like numbers are read as numbers if all IDs in their column do. IDs that differ only in
    leading zeros, such as 01 and 1, then become the same node. To keep them apart, read the file with
    `pandas.read_csv(..., dtype={"v": str, "w": str})` and pass the table to `df_to_graph`.

    Args:
        filename: The path to the csv file containing the graph data.
        sep: character separating columns in the csv file
        header: whether or not the first line of the csv file is interpreted as header with column names
        is_undirected: whether or not to interpret edges as undirected
        multiedges: whether or not to allow multiple edges between the same node pair. By default multi edges are
            ignored.
        **kwargs: Additional keyword arguments passed to the `df_to_graph` function.

    Example:
        ```py
        import pathpyG as pp

        g = pp.io.read_csv("example_graph.csv")
        g = pp.io.read_csv("example_temporal_graph.csv")
        ```
    """
    if header:
        df = pd.read_csv(filename, header=0, sep=sep)
    else:
        df = pd.read_csv(filename, header=None, sep=sep)

    return df_to_graph(df, is_undirected=is_undirected, multiedges=multiedges, **kwargs)


def read_csv_temporal_graph(
    filename: str,
    sep: str = ",",
    header: bool = True,
    timestamp_format: str = "%Y-%m-%d %H:%M:%S",
    time_rescale: int = 1,
    **kwargs: Any,
) -> TemporalGraph:
    """Read a `TemporalGraph` from a csv file.

    This method reads a temporal graph from a `.csv`-file and converts it to a
    `TemporalGraph` object. The csv file is expected to have a header with columns
    `v`, `w`, and `t` containing source nodes, target nodes, and time stamps of edges,
    respectively. Additional columns in the csv file will be interpreted as edge attributes.
    Time stamps given as text are converted to whole seconds since the first time stamp. If a fraction of
    a second is cut off, a warning says how many time stamps lost one.

    Of several events with the same source, target and time stamp, only the first one is kept, without a
    message. This includes events that become equal only when their time stamps are converted or rescaled.
    Use `multiedges=True` to keep all events.

    Node IDs that look like numbers are read as numbers if all IDs in their column do. IDs that differ only in
    leading zeros, such as 01 and 1, then become the same node. To keep them apart, read the file with
    `pandas.read_csv(..., dtype={"v": str, "w": str})` and pass the table to `df_to_temporal_graph`.

    The graph is always directed. The file of an undirected temporal graph, as `write_csv` writes it, has one
    row for each direction of a contact, and each of these rows becomes a directed event.

    Args:
        filename: The path to the csv file containing the temporal graph data.
        sep: character separating columns in the csv file
        header: whether or not the first line of the csv file is interpreted as header with column names
        timestamp_format: The format of the time stamps in the `t` column. It is used only for text. If the
            column holds numbers, such as 20240131, a warning says that the format is ignored.
        time_rescale: The number by which the time stamps are divided. The quotients are rounded down, and a
            warning says how many of them had a remainder. Whole time stamps are divided exactly by the number
            that `time_rescale` stands for: the decimal number as it is written, so 3 with `time_rescale=0.1`
            gives 30, or a simple fraction, so 10 with `time_rescale=10 / 7` gives 7. A number with more than 15
            digits that is no simple fraction, such as the result of `1 / 299.792458`, is used as it is stored.
            For time stamps with decimals, a quotient below 2**45 that is a whole number up to floating-point
            error counts as that number. If `time_rescale` is a decimal number, the results are decimal numbers
            too and cannot hold every whole number above 2**53; only numbers with `time_rescale=1.0` stay as
            they are. Defaults to 1, meaning no rescaling and no rounding.
        **kwargs: Additional keyword arguments passed to the `df_to_temporal_graph` function.

    Raises:
        ValueError: If a column cannot be stored under its name, for example a column `time` or `edge_time` besides
            `t`. See `df_to_temporal_graph`.

    Example:
        ```py
        import pathpyG as pp

        g = pp.io.read_csv("example_temporal_graph.csv")
        ```
    """
    if header:
        df = pd.read_csv(filename, header=0, sep=sep)
    else:
        df = pd.read_csv(filename, header=None, sep=sep)
    return df_to_temporal_graph(df, timestamp_format=timestamp_format, time_rescale=time_rescale, **kwargs)


def write_csv(
    graph: BaseGraph, node_indices: bool = False, path_or_buf: Any = None, **pdargs: Any
) -> None:
    """Store all edges of a graph or temporal graph in a csv file.

    This method stores a `Graph` or `TemporalGraph` as a `.csv` file. The csv file
    will contain all edges including edge attributes. Node and network-level attributes
    are not included. To facilitate the import into network analysis tools that only
    support integer node identifiers, node uids can be replaced by a consecutive,
    zero-based index.

    The file does not say whether the graph is undirected. An undirected graph is written with one row for
    each direction of an edge. `read_csv_temporal_graph` reads such a file as a directed temporal graph.

    Args:
        graph: The graph to export as pandas DataFrame
        node_indices: whether nodes should be exported as integer indices
        path_or_buf: String, path, or file-like object (see documentation of [pandas.DataFrame.to_csv][])
        **pdargs: Additional keyword arguments passed to [pandas.DataFrame.to_csv][].
    """
    if isinstance(graph, TemporalGraph):
        frame = temporal_graph_to_df(graph=graph, node_indices=node_indices)
    else:
        frame = graph_to_df(graph=graph, node_indices=node_indices)
    frame.to_csv(index=False, path_or_buf=path_or_buf, **pdargs)


def read_csv_path_data(
    path_or_buf: Any = None, weight: bool = True, sep=",", device: Optional[torch.device] = None
) -> PathData:
    """Read multiple paths stored in an n-gram csv file.

    Each line of the file holds one path. Blank lines are skipped.

    Args:
        path_or_buf: File, path, URL or file-like object to read the paths from. Paths and URLs are
            resolved by the same pandas machinery used by [pandas.read_csv][], so compressed files
            and remote locations are supported.
        weight: If True the last column of each row in the CSV file will be interpreted as a count or weight
        sep: character that separates the nodes (and weight) in each line of the input file
        device: The device on which the PathData object should be created
    """
    with get_handle(path_or_buf, "r") as handles:
        # the reader returns a blank line as an empty row
        rows = [row for row in csv.reader(handles.handle, delimiter=sep) if row]
        if weight:
            data = [(row[:-1], ast.literal_eval(row[-1])) for row in rows]
            paths, weights = zip(*data)
        else:
            paths = rows  # type: ignore[assignment]
            weights = [1.0] * len(paths)  # type: ignore[assignment]

    # create index mapping
    mapping = IndexMap()
    mapping.add_ids(np.unique(np.hstack(paths)))

    # create path_data object
    pathdata = PathData(mapping, device)
    pathdata.append_walks(node_seqs=paths, weights=weights)
    return pathdata
