"""Temporal Graph class for handling time-stamped edges."""

import math
import warnings
from collections import Counter
from copy import copy
from functools import cached_property
from typing import Any, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.typing import TensorFrame
from torch_geometric.utils import cumsum

from pathpyG.core._merge import _is_numeric, check_edge_reduce, merge_values, must_count_edges
from pathpyG.core.base_graph import BaseGraph, _as_tensor, _stacklevel_of_caller, _take
from pathpyG.core.graph import (
    _PYG_NODE_ATTRS,
    Graph,
    _warn_if_directedness_differs,
    infer_mapping,
)
from pathpyG.core.index_map import IndexMap
from pathpyG.utils import to_numpy, unique_rows

# Edge attributes that the library reads in a special way, although no call names them: the edges and times, pairs of
# nodes that are no edges, their labels, the number of merged edges, the weights of the events, and what a plot draws.
# The last line has the names that event graphs and higher-order models use for their own values. An event graph refuses
# `edge_sequence`, because this would become its `node_sequence`, which holds the nodes of the events.
_SPECIAL_EDGE_ATTRS = frozenset(
    {"edge_index", "edge_time", "edge_label_index", "edge_label", "edge_count", "edge_weight"}
    | {"edge_color", "edge_size", "edge_opacity", "edge_image"}
    | {"edge_sequence", "edge_delta", "edge_first_order_node", "edge_num_walks"}
)


def _advised_name(name: str) -> str:
    """Return the name with the prefix `edge_` that a message recommends for values of the events in `name`.

    This is a name that nothing reads without being asked. It does not contain "index", because PyG joins the columns
    of such a tensor, and the messages ask for one row per event.
    """
    words = [word for word in name.split("_") if "index" not in word]
    advised = "_".join(["edge", *words])
    if advised != f"edge_{name}" or advised in _SPECIAL_EDGE_ATTRS:
        advised = f"{advised}_values"
    return advised


def _has_entry_per_event(values: Any, num_events: int) -> bool:
    """Return whether there are as many entries as events. A text is a single value, whatever its length."""
    if isinstance(values, (str, bytes, dict, set, frozenset)):
        return False
    if isinstance(values, torch.Tensor):
        return values.dim() > 0 and values.size(0) == num_events
    if hasattr(values, "shape"):
        return tuple(values.shape[:1]) == (num_events,)
    return hasattr(values, "__len__") and len(values) == num_events


def _can_follow_events(values: Any) -> bool:
    """Return whether `values` is a dense tensor, an array, a list or a tuple.

    These are the values that can be sorted, cut and repeated like the events.
    """
    if isinstance(values, torch.Tensor):
        return values.layout == torch.strided and not values.is_nested
    return isinstance(values, np.ndarray) or type(values) in (list, tuple)


def _can_be_reordered(values: Any) -> bool:
    """Return whether `_take` can put the values, which have one entry per event, into another order."""
    if isinstance(values, torch.Tensor):
        return not values.is_nested and values.layout in (torch.strided, torch.sparse_coo)
    return isinstance(values, (np.ndarray, list, tuple, TensorFrame, pd.Index, pd.Series, pd.DataFrame))


def _whole_number(text: str) -> int:
    """Return the whole number in a text such as "2" or "2.0", exactly if it is written as an integer."""
    try:
        return int(text)
    except ValueError:
        return int(float(text))


def _select(values: Any, index: slice | torch.Tensor) -> Any:
    """Return the values at the given positions, which are a slice, a tensor of indices or a mask."""
    if isinstance(index, torch.Tensor):
        if type(values) in (list, tuple):
            positions = index.nonzero().ravel() if index.dtype == torch.bool else index
            return type(values)(values[i] for i in positions.tolist())
        if isinstance(values, np.ndarray):
            # numpy takes a tensor with a single element for an integer and would return a scalar
            return values[to_numpy(index)]
    return values[index]


def _is_in_time_order(time: torch.Tensor) -> bool:
    """Return whether no event is earlier than the one before it. A time that is NaN is in no order."""
    return bool((time[:-1] <= time[1:]).all())


def _round_up(limit: int | float) -> int | float:
    """Return a limit for times of the type int64 that PyTorch compares with them exactly.

    This is the smallest whole number that is not less than `limit`. A time in whole numbers is before `limit` if and
    only if it is before this number. PyTorch would compare such times with a decimal limit in its default float type,
    in which times in seconds since 1970 are rounded to multiples of 128.

    Args:
        limit: A whole or decimal number of any size. Infinity and NaN are returned as they are. A number outside the
            range of int64 gives infinity or the smallest number of int64, because no time is beyond it.
    """
    if isinstance(limit, (torch.Tensor, np.generic)):
        # Python compares its own numbers exactly
        limit = limit.item()
    if not -math.inf < limit < math.inf:
        # infinity or NaN, also as `np.longdouble`, which `item` does not turn into a number of Python
        return float(limit)
    int_range = torch.iinfo(torch.int64)
    # An `np.longdouble` is rounded up with integers of Python, which are exact. In a comparison with it, numpy rounds the
    # largest number of int64 to 2**63, and `math.ceil` turns it into a float first.
    numerator, denominator = limit.as_integer_ratio()
    whole = -(-numerator // denominator)
    return math.inf if whole > int_range.max else max(whole, int_range.min)


def _storage_order(data: Data) -> torch.Tensor:
    """Return the positions of the events of `data` in the order in which a temporal graph stores them.

    The events are ordered by time, and simultaneous events keep their order. This is the only place that defines
    the order. Code that knows the values of the events in the order of `data` takes them at these positions to
    get them in the order of the graph that is constructed from `data`.
    """
    return torch.argsort(data.edge_time, stable=True)


def _has_both_directions(edge_index: torch.Tensor, num_nodes: int, time: torch.Tensor | None = None) -> bool:
    """Return whether every edge has an opposite edge, and with `time` one at the same time.

    `torch_geometric.utils.is_undirected` sorts the edges with an algorithm that is not stable, so it cannot
    compare the times of many contacts between the same two nodes.
    """
    if time is not None and bool((time[1:] < time[:-1]).any()):
        order = torch.argsort(time, stable=True)
        edge_index, time = edge_index[:, order], time[order]
    key, opposite_key = edge_index[0] * num_nodes + edge_index[1], edge_index[1] * num_nodes + edge_index[0]
    key, order = torch.sort(key, stable=True)
    opposite_key, opposite_order = torch.sort(opposite_key, stable=True)
    return torch.equal(key, opposite_key) and (time is None or torch.equal(time[order], time[opposite_order]))


class TemporalGraph(BaseGraph):
    """Class representing a temporal graph with time-stamped edges.

    A temporal graph is no [`Graph`][pathpyG.Graph], because functions for static graphs would ignore the times of its
    events. It is converted with `to_time_aggregated_graph`. Both classes derive from [`BaseGraph`][pathpyG.BaseGraph],
    which defines what they share: `n`, `nodes`, `device`, `to`, `node_attrs`, `edge_attrs`, `is_directed`,
    `is_undirected` and `has_self_loops`.

    Info:
        The [`data`][torch_geometric.data.Data] attribute is a PyG Data object that contains the following attributes:

        - `edge_index`: [Edge index][torch_geometric.EdgeIndex] tensor of shape `(2, num_edges)` representing directed edges.
        - `edge_time`: [Tensor][torch.Tensor] of shape `(num_edges,)` containing timestamps for each edge. It is an
            edge attribute, so `edge_attrs()` lists it.

    Attributes:
        data (Data): PyG Data object containing temporal edges and attributes.
        mapping (IndexMap): Mapping from node IDs to indices.
        edge_to_index (dict): Mapping from edge tuples to their indices.
        tedge_to_index (dict): Mapping from temporal edge tuples to their indices.
    """

    # Whether the graph is undirected and every event had its reverse event at the same time when the times were set.
    # A graph that was pickled by an earlier version does not know it and has this value of the class.
    _has_paired_events: bool = False

    def __init__(self, data: Data, mapping: IndexMap | None = None) -> None:
        """Creates an instance of a temporal graph from a PyG `Data` object.

        Args:
            data: PyG `Data` object containing edges saved in `edge_index` and timestamps in `edge_time`. The
                timestamps are a one-dimensional tensor, numpy array or list with one number per event.
                The object itself is not changed. The graph sorts the events by time in a copy. Attributes set
                on `data` afterwards do not reach the graph. The graph can share tensors with `data`, for example
                node attributes, so a write into such a tensor reaches both.
            mapping: Optional mapping from node IDs to indices.

        Raises:
            ValueError: If the data has no `edge_time`, or if it has an attribute `time`. Also if `edge_time` is
                not one-dimensional, or if the number of timestamps differs from the number of events.

        Example:
            ```py
            import torch
            from torch_geometric.data import Data

            import pathpyG as pp

            d = Data(edge_index=torch.tensor([[0, 0, 1], [1, 2, 2]]), edge_time=torch.tensor([0, 1, 2]))
            t = pp.TemporalGraph(d)
            print(t)
            ```
        """
        super().__init__(data, mapping=mapping)
        self._check_name_of_timestamps()
        if not isinstance(self.data.edge_index, EdgeIndex):
            self.data.edge_index = EdgeIndex(
                data=self.data.edge_index.contiguous(), sparse_size=(self.data.num_nodes, self.data.num_nodes)
            )

        self.data.edge_time = self._as_timestamps(self.data.edge_time)
        # PyG recognises the values of the events by their number, whatever the name of the attribute, but it
        # looks at the last dimension if the name contains "index"
        self._constructed_event_attrs = self.data.edge_attrs()
        self._sort_events([*self._constructed_event_attrs, *self._event_attrs()])
        self._has_paired_events = self._are_events_paired()

    def _check_name_of_timestamps(self) -> None:
        """Raise a ValueError unless the data has the timestamps in `edge_time` and no attribute `time`."""
        has_edge_time, has_time = "edge_time" in self.data, "time" in self.data
        if has_edge_time and has_time:
            raise ValueError(
                "the data has the attributes `edge_time` and `time`, but a TemporalGraph takes the timestamps of its "
                "events from `edge_time` only. Remove `time` from the data, for example with `del data.time`, or give "
                "it another name."
            )
        if has_time:
            raise ValueError(
                "a TemporalGraph needs the timestamps of its events in the attribute `edge_time`, but the data has them "
                "in `time`. Use Data(edge_index=..., edge_time=data.time) instead."
            )
        if not has_edge_time:
            raise ValueError(
                "a TemporalGraph needs the timestamps of its events in the attribute `edge_time`, which the data does "
                "not have. Use Data(edge_index=..., edge_time=...) with one timestamp per event."
            )

    def _as_timestamps(self, values: Any) -> torch.Tensor:
        """Return a tensor, an array or a list of timestamps as a tensor on the device of the graph.

        The values keep their type. The numbers of a list get the type that numpy gives them, so that decimal numbers
        have double precision, as in `from_edge_list`.

        Raises:
            ValueError: If `values` is not one-dimensional or does not hold one number per stored event.
        """
        if not isinstance(values, torch.Tensor):
            try:
                # a copy, because PyTorch takes no array that is read backwards and warns about one that is read-only
                values = torch.from_numpy(np.array(values, order="C"))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "`edge_time` must be a one-dimensional tensor, numpy array or list with one number per event"
                ) from error
        if values.dim() != 1:
            raise ValueError(
                f"`edge_time` must be one-dimensional with one timestamp per event, got the shape {tuple(values.shape)}"
            )
        num_events = self.data.edge_index.size(1)
        if len(values) != num_events:
            raise ValueError(
                f"`edge_time` must have one timestamp per event, got {len(values)} for {num_events} events"
            )
        return values.to(self.data.edge_index.device)

    def _event_dim(self, name: str) -> int | None:
        """Return the dimension in which an attribute has one value per event, or None if it has none.

        The rule is that of `_edge_dim`: an attribute has one row per event, or one column per event if its name
        contains "index". It applies to the values that can be sorted, cut and repeated like the events.
        """
        return self._edge_dim(name) if _can_follow_events(self.data[name]) else None

    def _event_attrs(self) -> list[str]:
        """Return the attributes besides `edge_time` that hold one value per stored event.

        These are attributes with the prefix `edge_`, and others that the constructor found to belong to the
        events. Any other attribute without the prefix belongs to the graph.
        """
        # a graph that was pickled by an earlier version does not have these names
        constructed_event_attrs = self.__dict__.get("_constructed_event_attrs", [])
        attrs = []
        for edge_attr in {*self.edge_attrs(), *constructed_event_attrs} - {"edge_index", "edge_time"}:
            if edge_attr in self.data and self._event_dim(edge_attr) is not None:
                attrs.append(edge_attr)
        return attrs

    def _sort_events(self, edge_attrs: list[str], time: torch.Tensor | None = None) -> None:
        """Bring the stored events and the given attributes into the order of `_storage_order`.

        Args:
            edge_attrs: Names of the attributes that move with the events.
            time: New timestamps in the order of the stored events. If None, the events keep theirs.
        """
        time = self.data.edge_time if time is None else time
        sorted_idx = _storage_order(Data(edge_index=self.data.edge_index, edge_time=time))
        sorted_values: dict[str, Any] = {"edge_time": time[sorted_idx]}
        known_dims = {}
        # slicing an EdgeIndex discards its metadata and fails in `torch.inference_mode`, so slice the tensor inside it
        is_undirected = self.is_undirected()
        for edge_attr in {*edge_attrs, "edge_index"} - {"edge_time"}:
            if edge_attr.startswith("node_"):
                # PyG takes a list for an edge attribute if there are as many events as nodes
                continue
            if edge_attr == "edge_index":
                sorted_values["edge_index"] = EdgeIndex(
                    data=_as_tensor(self.data.edge_index)[:, sorted_idx].contiguous(),
                    sparse_size=(self.data.num_nodes, self.data.num_nodes),
                    is_undirected=is_undirected,
                )
            else:
                values = self.data[edge_attr]
                dim = self._edge_dim(edge_attr)
                is_other_type = not _can_follow_events(values) and not isinstance(values, tuple)
                if dim is None and is_other_type and _has_entry_per_event(values, len(sorted_idx)):
                    # a value of another type, such as a pandas index or a subclass of list
                    dim = 0
                if dim is not None:
                    sorted_values[edge_attr] = _take(values, sorted_idx, dim)
                    if self._known_edge_dims.get(edge_attr, (None, 0))[0] is values:
                        known_dims[edge_attr] = (sorted_values[edge_attr], dim)
        # nothing is written before all values are sorted, so that an error leaves the graph as it was
        for name, values in sorted_values.items():
            self.data[name] = values
        self._known_edge_dims = {**self._known_edge_dims, **known_dims}
        self._forget_positions()

    def _forget_positions(self) -> None:
        """Drop the mappings, which refer to the previous positions and times of the events."""
        for mapping in ("edge_to_index", "tedge_to_index", "_tedge_to_indices"):
            self.__dict__.pop(mapping, None)

    def _set_times(self, time: torch.Tensor) -> None:
        """Give the stored events new timestamps and bring them into storage order, with the values of the events.

        All checks come first, so that an error leaves the graph as it was. They do not depend on whether the new
        times are in order already.

        Args:
            time: One timestamp per stored event. The graph keeps a copy.
        """
        is_sorted = _is_in_time_order(time)
        moving_attrs = self._moving_attrs(is_sorted)
        if is_sorted:
            self.data.edge_time = time.clone()
            self._forget_positions()
        else:
            self._sort_events(moving_attrs, time)
        self._has_paired_events = self._are_events_paired()

    def _has_value_per_event(self, name: str) -> bool:
        """Return whether an attribute of any type has one entry per stored event.

        A value that an operation copied to this graph as a value of the whole graph has none, whatever its length.
        """
        values = self.data[name]
        if self._copied_values.get(name) is values:
            return False
        is_nested = isinstance(values, torch.Tensor) and values.is_nested
        if isinstance(values, (torch.Tensor, np.ndarray, TensorFrame)) and not is_nested:
            return self._edge_dim(name) is not None
        # other kinds of tuples, such as a named tuple or a `torch.Size`, are a single value
        is_single_value = isinstance(values, tuple) and type(values) is not tuple
        return not is_single_value and _has_entry_per_event(values, self.num_events)

    def _is_value_of_graph(self, name: str) -> bool:
        """Return whether an attribute belongs to the graph and not to its nodes or events.

        Such an attribute stays valid for a part of the events, because the nodes stay the same.

        An attribute with the prefix `edge_` belongs to the graph unless it has one value per event. An attribute
        without a prefix can also hold one value per node, such as `x`. If it has one value per event, it belongs to
        the events if the constructor or a sum sorted it with them, or if the graph has another number of nodes than
        events. The length of a value without a prefix says nothing if there is at most one event. The `e_id` that the
        loaders of PyG add always belongs to the events.
        """
        if name.startswith("node_") or name in ("num_nodes", "e_id", "edge_index", "edge_time"):
            return False
        if name.startswith("edge_"):
            return not self._has_value_per_event(name)
        if self.num_events < 2 or not self._has_value_per_event(name):
            return True
        # a graph that was pickled by an earlier version does not have these names
        return self.num_events == self.n and name not in self.__dict__.get("_constructed_event_attrs", [])

    def _copy_values_of_graph(self, result: BaseGraph) -> None:
        """Set the attributes that belong to the whole graph on the result of an operation, and note them there.

        This is done after the constructor of `result` has run, because the constructor could take a value for one of
        the edges or events by its length. The values are shared and not copied. An attribute that the operation has
        computed, such as the `edge_count` of the time-aggregated graph, is not replaced.
        """
        values = {
            name: value for name, value in self.data if name not in result.data and self._is_value_of_graph(name)
        }
        for name, value in values.items():
            result.data[name] = value
        result._copied_values = values

    def _has_only_rows_per_event(self, name: str) -> bool:
        """Return whether an attribute without a prefix has one row per event where `_edge_dim` expects columns.

        If the name contains "index" or is "face", PyG looks only at the last dimension, so it does not see these rows.
        """
        values = self.data[name]
        if self._copied_values.get(name) is values:
            return False
        is_index = ("index" in name or name == "face") and not name.startswith(("node_", "edge_"))
        is_array = isinstance(values, (torch.Tensor, np.ndarray)) and not getattr(values, "is_nested", False)
        return (
            is_index and is_array and _has_entry_per_event(values, self.num_events) and self._edge_dim(name) is None
        )

    def _moving_attrs(self, is_sorted: bool) -> list[str]:
        """Return the attributes that move with the events when new timestamps change the order.

        These are the attributes with one value per event that have the prefix `edge_`, those without it that the
        constructor or a sum took for values of the events, and `e_id`, which the loaders of PyG add.

        Args:
            is_sorted: Whether the events stay where they are, because the new timestamps are in order.

        Raises:
            ValueError: If the values of the events cannot be reordered, or if it is not clear what an attribute
                belongs to.
        """
        if self.num_events < 2:
            return []
        moving, unclear = [], []
        # a graph that was pickled by an earlier version does not have these names
        known = {"e_id", *self.__dict__.get("_constructed_event_attrs", [])}
        # PyG returns the names in an arbitrary order
        for name in sorted(self.data.keys()):
            if self._has_only_rows_per_event(name):
                # also if the constructor knows the name, because it then found the events in the columns
                unclear.append(name)
                continue
            if name in ("edge_index", "edge_time") or name.startswith("node_") or not self._has_value_per_event(name):
                continue
            if not name.startswith("edge_") and name not in known:
                unclear.append(name)
            elif _can_be_reordered(self.data[name]):
                moving.append(name)
            else:
                raise ValueError(
                    f"the attribute '{name}' has one value per event, but a value of type "
                    f"{type(self.data[name]).__name__} cannot be put into the order of the new timestamps. Store it as "
                    "a dense tensor, a numpy array or a list, or remove it from the graph first."
                )
        return moving + self._moving_attrs_of_unclear(unclear, is_sorted)

    def _moving_attrs_of_unclear(self, names: list[str], is_sorted: bool) -> list[str]:
        """Return which attributes without the prefix `edge_` move with the events, although only their length fits.

        This is the only place that decides about such attributes. At present none of them moves: they are refused.
        If the graph has as many nodes as events, their length says nothing, and they stay where they are.

        Args:
            names: Attributes with as many entries as events that the graph does not know as values of the events.
            is_sorted: Whether the events stay where they are, so that there is nothing to warn about.

        Raises:
            ValueError: If there is such an attribute and the graph has another number of nodes than events.
        """
        for name in names:
            if self.n != self.num_events:
                raise ValueError(
                    f"the attribute '{name}' has as many entries as the graph has events, but the library cannot tell "
                    "whether it holds one value per event, which has to move with the events when their timestamps "
                    f"change. If it belongs to the events, store it as a tensor, a numpy array or a list with one entry "
                    f"or row per event under a name with the prefix 'edge_', such as '{_advised_name(name)}'. Then, or if "
                    f"it does not belong to them, remove '{name}' from the graph before this call, with "
                    f"`del t.data['{name}']`."
                )
            if not is_sorted and name not in _PYG_NODE_ATTRS:
                warnings.warn(
                    f"The attribute '{name}' was taken for a node attribute and not sorted with the events, because "
                    "the graph has as many nodes as events. If it belongs to the events, store it with one entry or row "
                    "per event under a name with the prefix 'edge_' before their timestamps change, for example with "
                    f'`t["{_advised_name(name)}"] = values`.',
                    stacklevel=_stacklevel_of_caller(),
                )
        return []

    def _can_sort(self, name: str) -> bool:
        """Return whether the present value of an attribute that the constructor sorted can be sorted with the events.

        The value that the constructor sorted can have been replaced by one of another kind.
        """
        if name not in self.data or not _can_be_reordered(self.data[name]):
            return False
        return isinstance(self.data[name], list) or self._edge_dim(name) is not None

    def _in_time_order(self, weight: str | None = None) -> "TemporalGraph":
        """Return this graph if its events are stored in time order, and otherwise a sorted copy.

        Timestamps that are written into `data.edge_time` past the graph leave the events where they are. Code
        that needs the order of time takes the edge index, the timestamps and the event graph from the graph
        returned here.

        Args:
            weight: Name of an attribute that holds one value per event although it has no prefix `edge_`.
        """
        # the time helpers of PyG, such as `Data.is_sorted_by_time`, know only an attribute with the name `time`
        if _is_in_time_order(self.data.edge_time):
            return self
        graph = copy(self)
        event_attrs = self._event_attrs()
        # the constructor also sorts values of other kinds, such as sparse tensors
        event_attrs += [attr for attr in self.__dict__.get("_constructed_event_attrs", []) if self._can_sort(attr)]
        if weight is not None and weight in self.data and weight not in event_attrs:
            event_attrs.append(weight)
        graph._sort_events(event_attrs)
        return graph

    @cached_property
    def tedge_to_index(self) -> dict[tuple, int]:
        """Mapping from temporal edge tuples to their indices, created on first use."""
        source, target = to_numpy(self.data.edge_index).tolist()
        return {edge: i for i, edge in enumerate(zip(source, target, self.data.edge_time.tolist()))}

    @cached_property
    def _tedge_to_indices(self) -> dict[tuple, list[int]]:
        """Mapping from temporal edge tuples to the indices of all equal events, created on first use."""
        source, target = to_numpy(self.data.edge_index).tolist()
        indices: dict[tuple, list[int]] = {}
        for i, edge in enumerate(zip(source, target, self.data.edge_time.tolist())):
            indices.setdefault(edge, []).append(i)
        return indices

    def _events_at(self, event: tuple) -> list[int]:
        """Return the positions of all events equal to `event`, which holds two node indices and a time.

        The mapping of the events is created on first use, and timestamps can be written into `data` past
        the graph afterwards. Its answer is therefore compared with the stored events, and the mapping is
        created again if a position is at another time or if the event is missing. An event that became
        equal to a known one only by such a write is not noticed.
        """
        v, w, t = event
        indices = self._tedge_to_indices.get(event, [])
        if indices:
            is_current = all(self.data.edge_time[i].item() == t for i in indices)
        else:
            source, target = _as_tensor(self.data.edge_index)
            between = (source == v) & (target == w)
            # Python compares the times exactly and with numbers of any size, as the mapping does
            is_current = not isinstance(between, torch.Tensor) or t not in self.data.edge_time[between].tolist()
        if not is_current:
            del self.__dict__["_tedge_to_indices"]
            indices = self._tedge_to_indices.get(event, [])
        return indices

    @staticmethod
    def from_edge_list(
        edge_list: Iterable[Tuple[str, str, Union[int, float]]],
        is_undirected: bool = False,
        mapping: Optional[IndexMap] = None,
        device: Optional[torch.device] = None,
    ) -> "TemporalGraph":
        """Create a temporal graph from a list of tuples containing edges with timestamps.

        Edges can be given as string or integer tuples. If strings are used and no mapping is given,
        a mapping of node IDs to indices will be automatically created based on a lexicographic ordering of
        node IDs. Nodes that are contained in the mapping but not in any edge will be isolated nodes.

        The timestamps are stored as integers if the first one is a Python integer and all of them are whole
        numbers that fit into a signed 64-bit integer, and as floating-point numbers otherwise.

        Args:
            edge_list: Iterable of temporal edges in the format (source, destination, timestamp).
            is_undirected: Whether the edge list contains all bidirectional edges
            mapping: optional mapping of string IDs to node indices
            device: The device on which to create the tensors (CPU or GPU).

        Returns:
            TemporalGraph: An instance of the TemporalGraph class.

        Examples:
            Create a temporal graph from an edge list:

            >>> import pathpyG as pp
            >>> edge_list = [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
            >>> g = pp.TemporalGraph.from_edge_list(edge_list)
        """
        # handle empty graph
        if len(edge_list) == 0:  # type: ignore[arg-type]
            return TemporalGraph(
                data=Data(
                    edge_index=torch.empty((2, 0), dtype=torch.long, device=device),
                    edge_time=torch.empty((0,), dtype=torch.long, device=device),
                    num_nodes=0 if mapping is None else mapping.num_ids(),
                ),
                mapping=IndexMap() if mapping is None else mapping,
            )

        edge_array = np.array(edge_list)

        # As before, the first timestamp decides the type: integers if it is a Python integer, and
        # floating-point numbers otherwise. Integers are given up if a later timestamp is not a whole
        # number, which used to be cut off, or does not fit into a signed 64-bit integer.
        times = edge_array[:, 2]
        if not isinstance(edge_list[0][2], int):  # type: ignore[index]
            times = times.astype(np.double)
        elif times.dtype.kind in "iub":
            # numpy uses unsigned integers for whole numbers between 2**63 and 2**64
            times = times.astype(np.int_ if int(times.max()) < 2**63 else np.double)
        else:
            as_float = times.astype(np.double)
            if times.dtype.kind == "f" and np.any(np.abs(as_float) >= 2**53):
                # numpy has turned a list with a floating-point number into such numbers. This rounds whole
                # numbers of this size, so they are taken from the list once more.
                times = np.array([edge[2] for edge in edge_list], dtype=object)
            if not np.all(np.mod(as_float, 1) == 0):
                times = as_float
            else:
                try:
                    # exact also for large integers that numpy holds as text or as objects
                    times = times.astype(np.int_)
                except (ValueError, OverflowError):
                    # a whole number written as text, for example "2.0", or one that does not fit
                    try:
                        times = np.array([_whole_number(time) for time in times], dtype=np.int_)
                    except OverflowError:
                        times = as_float
        ts = torch.tensor(times, device=device)

        if mapping is None:
            mapping = infer_mapping(edge_array[:, :2])

        num_nodes = mapping.num_ids()

        edge_index = EdgeIndex(
            mapping.to_idxs(edge_array[:, :2].T, device=device),
            sparse_size=(num_nodes, num_nodes),
            is_undirected=is_undirected,
        )

        return TemporalGraph(
            data=Data(
                edge_index=edge_index,
                edge_time=ts,
                num_nodes=num_nodes,
            ),
            mapping=mapping,
        )

    @property
    def temporal_edges(self) -> list:
        """Return all temporal edges as a list of tuples (source, destination, timestamp).

        Returns:
            list: A list of tuples representing temporal edges in the format (source, destination, timestamp).

        Examples:
            Get the list of temporal edges:

            >>> import pathpyG as pp
            >>> g = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
            >>> print(g.temporal_edges)
            [('a', 'b', 1), ('b', 'c', 2), ('c', 'a', 3)]

            Iterate over temporal edges:
            >>> for edge in g.temporal_edges:
            ...     print(edge)
            ('a', 'b', 1)
            ('b', 'c', 2)
            ('c', 'a', 3)
        """
        edge_ids = self.mapping.to_ids(self.data.edge_index)
        if isinstance(edge_ids, torch.Tensor):
            edge_ids = to_numpy(edge_ids)
        edge_ids = edge_ids.tolist()
        times = to_numpy(self.data.edge_time).tolist()
        return list(zip(edge_ids[0], edge_ids[1], times))

    @property
    def num_events(self) -> int:
        """Return the number of stored events.

        This is the number of entries of `temporal_edges` and of every attribute with one value per event.
        A contact of an undirected graph is stored as two events, one in each direction, and counts twice.
        A self-loop is stored once and counts once.

        Returns:
            int: number of stored events

        Examples:
            >>> import pathpyG as pp
            >>> t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "c", 3)])
            >>> t.num_events
            3

            The undirected graph has two events for each contact between two nodes:

            >>> t.to_undirected().num_events
            5
        """
        # not `data.num_edges`, because `data` can hold an attribute of this name with another number
        return self.data.edge_index.size(1)

    @property
    def start_time(self) -> Union[int, float]:
        """Return the timestamp of the first event in the temporal graph.

        Raises:
            ValueError: If the graph has no events.
        """
        self._check_has_events("start_time")
        return self.data.edge_time.min().item()

    @property
    def end_time(self) -> Union[int, float]:
        """Return the timestamp of the last event in the temporal graph.

        Raises:
            ValueError: If the graph has no events.
        """
        self._check_has_events("end_time")
        return self.data.edge_time.max().item()

    def _check_has_events(self, name: str) -> None:
        """Raise a ValueError if there are no events and therefore no time for the property `name`."""
        if self.num_events == 0:
            raise ValueError(
                f"the temporal graph has no events, so it has no `{name}`. Check that `num_events` is not 0 first."
            )

    def shuffle_time(self) -> None:
        """Randomly shuffle the temporal order of edges by randomly permuting timestamps.

        Every event keeps its nodes and its attributes and gets a new timestamp. In an undirected graph, the
        contacts exchange their timestamps, so both directions of a contact keep a common one.

        The events are sorted by their new timestamps, and their values move with them, as if the timestamps were
        assigned with `t["edge_time"] = values`. Tensors that were taken from the graph before the call are in the
        previous order of the events.

        Raises:
            ValueError: If an attribute of the graph cannot be sorted with the events. This includes an attribute
                without the prefix `edge_` that has as many entries as events but is not known to belong to them,
                unless the graph has as many nodes as events. The graph is not changed then.
        """
        time = self.data.edge_time
        if self.is_undirected():
            contact, num_contacts = self._contacts()
            contact_time = time.new_empty(num_contacts)
            contact_time[contact] = time
            self._set_times(contact_time[torch.randperm(num_contacts)][contact])
        else:
            self._set_times(time[torch.randperm(len(time))])

    def _contacts(self) -> Tuple[torch.Tensor, int]:
        """Return the contact that each event belongs to, and the number of contacts.

        The k-th event `(u, v, t)` and the k-th event `(v, u, t)` are the two directions of one contact.
        A self-loop, or an event whose opposite direction is missing, is a contact on its own.
        """
        source, target = _as_tensor(self.data.edge_index)
        time = torch.unique(self.data.edge_time, return_inverse=True)[1]
        # number the events with the same nodes, direction and time
        _, group, group_size = unique_rows(torch.stack([source, target, time]), dim=1)
        order = torch.argsort(group, stable=True)
        repetition = torch.empty_like(group)
        repetition[order] = torch.arange(len(group), device=group.device) - cumsum(group_size)[group[order]]
        contacts, contact, _ = unique_rows(
            torch.stack([torch.minimum(source, target), torch.maximum(source, target), time, repetition]), dim=1
        )
        return contact, contacts.size(1)

    def _are_events_paired(self) -> bool:
        """Return whether the graph is undirected and every event has its reverse event at the same time.

        The time of an event can be unknown (NaN), so such an event only needs a reverse event at any time.
        """
        if not self.is_undirected():
            return False
        edge_index, time = _as_tensor(self.data.edge_index), self.data.edge_time
        is_known = ~time.isnan()
        if not _has_both_directions(edge_index[:, is_known], self.n, time[is_known]):
            return False
        return bool(is_known.all()) or _has_both_directions(edge_index, self.n)

    def _check_times_of_contacts(self, time: torch.Tensor) -> None:
        """Raise a ValueError if the two events of a contact of an undirected graph would get different times.

        The contacts are those of the stored times. If the new times were written into the stored tensor before, they
        have already split such a contact, so the result is checked as well. This is done only if every event had its
        reverse event at the same time before, because the graph has no other contacts that a write could split.

        Args:
            time: New timestamps in the order of the stored events. Two times that are NaN count as equal.
        """
        if not self.is_undirected():
            return
        contact, num_contacts = self._contacts()
        time_of_contact = time.new_empty(num_contacts)
        time_of_contact[contact] = time
        other_time = time_of_contact[contact]
        is_split = (time != other_time) & ~(time.isnan() & other_time.isnan())
        if bool(is_split.any()):
            first, second = (contact == contact[is_split][0]).nonzero().ravel().tolist()
            v, w, t = self.temporal_edges[first]
            raise ValueError(
                f"the values of `edge_time` split a contact of the undirected graph: the event from {v!r} to {w!r} at "
                f"time {t} and its reverse event would get the times {time[first].item()} and "
                f"{time[second].item()}. Give both events of a contact the same time, in the order of `temporal_edges`."
            )
        if not self._has_paired_events:
            return
        # an event whose time is or was unknown has no reverse event that the times could tell
        is_known = ~(time.isnan() | self.data.edge_time.isnan())
        known_edge_index, known_time = _as_tensor(self.data.edge_index)[:, is_known], time[is_known]
        if _has_both_directions(known_edge_index, self.n, known_time):
            return
        # an unknown time can leave the other event of its contact without a counterpart, whose time is then free
        if _has_both_directions(known_edge_index, self.n):
            source, target = known_edge_index.tolist()
            events = list(zip(source, target, known_time.tolist()))
            number = Counter(events)
            v, w, t = next((v, w, t) for v, w, t in events if number[v, w, t] > number[w, v, t])
            raise ValueError(
                f"the values of `edge_time` split a contact of the undirected graph: the event from "
                f"{self.mapping.to_id(v)!r} to {self.mapping.to_id(w)!r} at time {t} would have no reverse event at the "
                "same time. Give both events of a contact the same time, in the order of `temporal_edges`. If the values "
                'were changed in the tensor that t["edge_time"] returns, start from t["edge_time"].clone() instead, '
                "because a write into this tensor changes the graph."
            )

    def _select_edges(self, index: Union[slice, torch.Tensor], timed: bool = True) -> EdgeIndex:
        """Return the edge index of the selected events, which is undirected if it holds both directions of all contacts.

        A batch can hold only one direction of a contact, and `TemporalGraph` does not check that both exist.

        Args:
            index: Positions of the events as a slice or a mask.
            timed: Whether both directions must have the same time.
        """
        edge_index, time = _as_tensor(self.data.edge_index)[:, index], self.data.edge_time[index]
        is_undirected = self.is_undirected() and _has_both_directions(edge_index, self.n, time if timed else None)
        return EdgeIndex(edge_index.contiguous(), sparse_size=(self.n, self.n), is_undirected=is_undirected)

    def _with_attributes(self, data: Data, index: Union[slice, torch.Tensor]) -> "TemporalGraph":
        """Return a temporal graph of the selected events in `data` with the attributes of this graph.

        Other attributes with the prefix `edge_` are cut to the selected events if they hold one value per event, in
        their rows or, if the name contains "index", in their columns. The result notes this dimension, because the
        shape of the cut value need not tell it. A value of another type with as many entries as events, for example a
        pandas object, is indexed as it is. The values of the whole graph, for example a text, are kept as they are,
        with the prefix `edge_` or without a prefix. The result notes them as well.

        Args:
            data: The edge index and the timestamps of the selected events, and the number of nodes.
            index: Positions of the selected events in this graph as a slice or a mask.
        """
        num_events = self.data.edge_index.size(1)
        for node_attr in self.node_attrs():
            data[node_attr] = self.data[node_attr]
        # The constructor sorts the selected events. The values of the events are put into that order
        # here, because the constructor sees only the selected events and could take another dimension of a
        # value for the one of the events.
        positions = torch.arange(num_events, device=data.edge_time.device)[index]
        positions = positions[_storage_order(data)]
        edge_attrs: dict[str, Any] = {}
        known_dims = {}
        for edge_attr in self.edge_attrs():
            # `data` has the times of the selected events
            if edge_attr == "edge_time" or not self._has_value_per_event(edge_attr):
                continue
            values = self.data[edge_attr]
            dim = self._event_dim(edge_attr)
            if dim is None:
                # a sparse tensor with one column per event is kept as it is
                edge_attrs[edge_attr] = values[index] if _has_entry_per_event(values, num_events) else values
            elif dim == 0 or values.ndim == 1:
                edge_attrs[edge_attr] = _select(values, positions)
            else:
                edge_attrs[edge_attr] = _take(values, positions, dim)
            if dim is not None and isinstance(values, (torch.Tensor, np.ndarray)):
                known_dims[edge_attr] = (edge_attrs[edge_attr], dim)
        graph = TemporalGraph(data=data, mapping=self.mapping)
        for edge_attr, values in edge_attrs.items():
            graph.data[edge_attr] = values
        graph._known_edge_dims = known_dims
        self._copy_values_of_graph(graph)
        return graph

    def to_time_aggregated_graph(self, *, edge_reduce: dict[str, str] | None = None) -> Graph:
        """Return a static graph with one edge for each pair of nodes that has an event, and the number of events.

        The result has all nodes, the node attributes and the attributes of the whole graph, such as a title. Its
        edges are sorted by source and target. The edge attribute `edge_count` holds the number of events of each pair
        as a whole number. A layer of `torch_geometric` needs decimal numbers as edge weights, so pass it
        `s.data.edge_count.float()` for the result `s`. The result is undirected if this graph is undirected and both
        directions of every pair have the same number of events, whatever their times. Each direction then carries the
        number of contacts.

        The attributes of the events, whose names have the prefix `edge_`, are left out with a warning, unless
        `edge_reduce` has a rule for them. This does not depend on whether any pair has more than one event. The
        timestamps `edge_time` are left out without a warning. With the rule "min", the result has the time of the
        first event of each pair. An attribute with the prefix `edge_` that has no value per event, such as one text
        for the graph, is kept as it is.

        For the events in a time window, use `t.get_window(start, end).to_time_aggregated_graph()`.

        Args:
            edge_reduce: Dictionary from the name of an event attribute to the rule that combines the values of the
                events of a pair: "sum", "mean", "min", "max", "mul", or "first" for the value of the first event. A
                rule is also applied to a pair with one event. "first" accepts values of any type, the other rules
                need a tensor or a numeric array. In an undirected graph, the rule is applied to each direction on
                its own. The combined values have the type of the values of the events, with two exceptions for whole
                numbers and booleans: "sum" and "mul" give int64 (but an array of type uint64 keeps its type), and
                "mean" gives float64, or float32 on the GPU of a Mac, which has no float64.

        Returns:
            Graph: The time-aggregated graph.

        Raises:
            TypeError: If `edge_reduce` is not a dictionary.
            KeyError: If `edge_reduce` has a rule for a name that is no attribute with one value per event.
            ValueError: If a rule is unknown or does not fit the values. Also if the events have an attribute
                `edge_count` already and there is no rule for it. With a rule, the result has the combined counts
                and not the number of events.

        Examples:
            >>> import torch
            >>> import pathpyG as pp
            >>> t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("a", "b", 3)])
            >>> t["edge_weight"] = torch.tensor([10, 20, 30])
            >>> g = t.to_time_aggregated_graph(edge_reduce={"edge_weight": "sum"})
            >>> print(g.edges, g["edge_count"].tolist(), g["edge_weight"].tolist())
            [('a', 'b'), ('b', 'c')] [2, 1] [40, 20]

            The graph of the events before time 3:

            >>> g = t.get_window(1, 3).to_time_aggregated_graph(edge_reduce={"edge_weight": "sum"})
            >>> print(g.edges, g["edge_count"].tolist(), g["edge_weight"].tolist())
            [('a', 'b'), ('b', 'c')] [1, 1] [10, 20]
        """
        return self._aggregate_events(self._check_rules_of_aggregation(edge_reduce), warn=True)

    def _values_of_events(self) -> dict[str, Any]:
        """Return the attributes with the prefix `edge_` that have one value per event, with `edge_time`."""
        return {name: self.data[name] for name in self.edge_attrs() if self._has_value_per_event(name)}

    def _check_rules_of_aggregation(self, edge_reduce: dict[str, str] | None) -> dict[str, str]:
        """Return the checked rules for `_aggregate_events`, or raise the errors of `to_time_aggregated_graph`."""
        values = self._values_of_events()
        rules = check_edge_reduce(edge_reduce, values)
        must_count_edges(values, rules, merges=True)
        return rules

    def _warn_about_left_out_values(self, rules: dict[str, str], call: str = "t.to_time_aggregated_graph({})") -> None:
        """Warn about the values of the events that the aggregation leaves out, because they have no rule.

        Args:
            rules: The rules for the other attributes.
            call: The call that the user has to change, with `{}` in place of the argument `edge_reduce`.
        """
        values = self._values_of_events()
        left_out = [name for name in values if name != "edge_time" and name not in rules]
        if left_out:
            names = ", ".join(f"'{name}'" for name in left_out)
            rule = "sum" if _is_numeric(values[left_out[0]]) else "first"
            example = call.format(f'edge_reduce={{"{left_out[0]}": "{rule}"}}')
            warnings.warn(
                f"The time-aggregated graph has one edge per pair of nodes. These attributes of the events are left "
                f"out, because there is no rule that combines their values: {names}. To keep an attribute, pass a "
                f"rule for it, for example {example}.",
                stacklevel=_stacklevel_of_caller(),
            )

    def _aggregate_events(self, rules: dict[str, str], warn: bool) -> Graph:
        """Return the time-aggregated graph, as described in `to_time_aggregated_graph`.

        Args:
            rules: The rules that `_check_rules_of_aggregation` has returned for this graph, or for the graph that
                this one is a window of.
            warn: Whether to warn about the attributes that are left out.
        """
        if warn:
            self._warn_about_left_out_values(rules)
        # the first event of a pair is the earliest one, also if timestamps were written into `data` past the graph
        events = self._in_time_order()
        edge_index = events._select_edges(slice(None), timed=False)
        pairs, pair_of_event, num_events = unique_rows(edge_index, dim=1)
        data = Data(
            edge_index=EdgeIndex(
                pairs, sparse_size=(self.n, self.n), sort_order="row", is_undirected=edge_index.is_undirected
            ),
            num_nodes=self.n,
        )
        for node_attr in self.node_attrs():
            data[node_attr] = self.data[node_attr]
        graph = Graph(data, self.mapping)
        # the constructor would refuse or reorder values that have no entry per edge
        if "edge_count" not in rules:
            graph.data["edge_count"] = num_events
        known_dims = {}
        for name in events.edge_attrs():
            if name in rules:
                dim = events._edge_dim(name)
                # values of other types, such as a pandas object, have one row per event
                merged = merge_values(events.data[name], pair_of_event, pairs.size(1), rules[name], dim or 0)
                graph.data[name] = merged
                if dim is not None and isinstance(merged, (torch.Tensor, np.ndarray)):
                    known_dims[name] = (merged, dim)
        # the merged values can have as many rows as columns, like those of a window
        graph._known_edge_dims = known_dims
        self._copy_values_of_graph(graph)
        return graph

    def to_undirected(self) -> "TemporalGraph":
        """Return an undirected version of a directed graph.

        This method adds the opposite direction of every event, at the same time and with the same edge
        attributes. A self-loop is its own opposite direction and is not repeated. Node attributes are kept,
        and attributes of the graph itself, without the prefix `node_` or `edge_`, are not.
        An undirected graph already has both directions, so the result is a copy with the same events.

        Warning:
            Every event of the directed graph becomes one contact of its own. If the graph contains both
            `(a, b, t)` and `(b, a, t)`, the undirected graph has two contacts between `a` and `b` at time `t`.

        Example:
            ```py
            import pathpyG as pp

            g = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
            g_u = g.to_undirected()
            print(g_u)
            ```
        """
        edge_index = _as_tensor(self.data.edge_index)
        num_events = edge_index.size(1)
        # the event that each event of the undirected graph takes its time and attributes from
        origin = torch.arange(num_events, device=edge_index.device)
        is_complete = self.is_undirected() and _has_both_directions(edge_index, self.n, self.data.edge_time)
        if not is_complete:
            reversed_events = (edge_index[0] != edge_index[1]).nonzero().ravel()
            edge_index = torch.cat([edge_index, edge_index[:, reversed_events].flip([0])], dim=1)
            origin = torch.cat([origin, reversed_events])

        data = Data(
            edge_index=EdgeIndex(edge_index, sparse_size=(self.n, self.n), is_undirected=True),
            edge_time=self.data.edge_time[origin],
            num_nodes=self.n,
        )
        for node_attr in self.node_attrs():
            data[node_attr] = self.data[node_attr]
        undirected = TemporalGraph(data=data, mapping=self.mapping)

        event_attrs = self._event_attrs()
        # the constructor sorted the events
        origin = origin[_storage_order(data)]
        if event_attrs and not is_complete:
            # If the graph contains both `(a, b, t)` and `(b, a, t)`, the opposite of one event equals the other
            # event. Both directions of a contact, as `_contacts` pairs them, take their values from one event.
            contact, num_contacts = undirected._contacts()
            source, target = undirected.data.edge_index.as_tensor()
            origin_of_contact = origin.new_empty(num_contacts)
            # an event at the time NaN has no opposite event, so its contact can lack the direction chosen below
            origin_of_contact[contact] = origin
            origin_of_contact[contact[source <= target]] = origin[source <= target]
            origin = origin_of_contact[contact]
        for edge_attr in self.edge_attrs():
            if edge_attr == "edge_time":
                # both directions of a contact have their time already
                continue
            values = self.data[edge_attr]
            dim = self._event_dim(edge_attr)
            if dim is not None:
                is_in_rows = dim == 0 or values.ndim == 1
                undirected.data[edge_attr] = _select(values, origin) if is_in_rows else _take(values, origin, dim)
            elif _can_follow_events(values) or not _has_entry_per_event(values, num_events):
                # a value for the whole graph is kept as it is
                undirected.data[edge_attr] = values
        return undirected

    def get_batch(self, start_idx: int, end_idx: int) -> "TemporalGraph":
        """Return a batch of temporal edges based on start and end indices.

        Return an instance of the TemporalGraph that captures all time-stamped
        edges in a given batch defined by start and (non-inclusive) end, where start
        and end refer to the index of the first and last event in the time-ordered list of events.

        In an undirected graph, the two directions of a contact are two events of this list. The batch
        is undirected if it holds both directions of all its contacts, and directed otherwise.

        All nodes, the node attributes and the attributes without a prefix are kept. The latter belong to the whole
        graph, for example a title or the values `x` of the nodes, and both graphs share them. The values of edge
        attributes are cut to the selected events, and an attribute with the prefix `edge_` that has no value per event
        is kept as it is. An attribute without the prefix `edge_` that has one value per event is left out, and so is
        the `e_id` of the loaders of PyG. If the graph has as many nodes as events, or a single event, the length does
        not tell what an attribute belongs to, and it is kept with all its values.

        Args:
            start_idx: The starting index of the batch (inclusive).
            end_idx: The ending index of the batch (exclusive).

        Examples:
            Get a batch of temporal edges:

            >>> import pathpyG as pp
            >>> g = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
            >>> batch = g.get_batch(0, 2)
            >>> print(batch.temporal_edges)
            [('a', 'b', 1), ('b', 'c', 2)]
        """
        graph = self._in_time_order()
        index = slice(start_idx, end_idx)
        # Create new Data object with the selected batch of edges and times
        data = Data(edge_index=graph._select_edges(index), edge_time=graph.data.edge_time[index], num_nodes=self.n)
        return graph._with_attributes(data, index)

    def get_window(self, start_time: int | float, end_time: int | float) -> "TemporalGraph":
        """Return a time window of temporal edges based on start and end timestamps.

        Return an instance of the TemporalGraph that captures all time-stamped
        edges in a given time window defined by start and (non-inclusive) end, where start
        and end refer to the time stamps. The window of an undirected graph is undirected. It is directed only if the two
        directions of a contact in the window have different times.

        The limits can be decimal numbers, also if the timestamps are whole numbers, which are compared with them
        exactly. If the timestamps are decimal numbers, the limits are rounded to their type first. In float32, for
        example, the timestamp 0.7 is stored as 0.69999999, and the limit 0.7 stands for the same number. So the
        window that starts at 0.7 has this event, and the window that ends at 0.7 does not.

        All nodes, the node attributes and the attributes without a prefix are kept. The latter belong to the whole
        graph, for example a title or the values `x` of the nodes, and both graphs share them. The values of edge
        attributes are cut to the selected events, and an attribute with the prefix `edge_` that has no value per event
        is kept as it is. An attribute without the prefix `edge_` that has one value per event is left out, and so is
        the `e_id` of the loaders of PyG. If the graph has as many nodes as events, or a single event, the length does
        not tell what an attribute belongs to, and it is kept with all its values.

        Args:
            start_time: The starting timestamp of the window (inclusive).
            end_time: The ending timestamp of the window (exclusive).

        Examples:
            Get a time window of temporal edges:

            >>> import pathpyG as pp
            >>> g = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "a", 3)])
            >>> window = g.get_window(0, 2)
            >>> print(window.temporal_edges)
            [('a', 'b', 1)]
        """
        # The time helper of PyG for this, `Data.snapshot`, cannot handle numpy arrays as edge attributes.
        time = self.data.edge_time
        if not time.is_floating_point():
            # a smaller type cannot hold every limit
            time, start_time, end_time = time.long(), _round_up(start_time), _round_up(end_time)
        # PyTorch rounds a limit to the type of decimal times, so it equals a time that was given as the same number
        edge_mask = (time >= start_time).logical_and(time < end_time)
        # Create a new Data object with the selected edges and times, which its graph sorts by time
        data = Data(
            edge_index=self._select_edges(edge_mask), edge_time=self.data.edge_time[edge_mask], num_nodes=self.n
        )
        return self._with_attributes(data, edge_mask)

    def __getitem__(self, key: Union[tuple, str]) -> Any:
        """Return node, edge, temporal edge, or graph attribute.

        The timestamps of the events are the edge attribute `edge_time`.

        Args:
            key: name of attribute to be returned

        Raises:
            KeyError: If there is no such attribute, also for the name `time`, or no such event.
        """
        self._check_name_in_key(key)
        if isinstance(key, tuple) and key[0] in self.edge_attrs():
            # TODO: Get item for non-temporal edges will only return the last occurence of the edge
            #       This is a limitation and should be fixed in the future.
            if len(key) == 3:
                return self.data[key[0]][self.edge_to_index[self.mapping.to_idx(key[1]), self.mapping.to_idx(key[2])]]
            else:
                t = key[3].item() if isinstance(key[3], torch.Tensor) else key[3]
                event = self.mapping.to_idx(key[1]), self.mapping.to_idx(key[2]), t
                indices = self._events_at(event)
                if not indices:
                    raise KeyError(event)
                return self.data[key[0]][indices[-1]]
        return super().__getitem__(key)

    @staticmethod
    def _check_name_in_key(key: Union[tuple, str]) -> None:
        """Raise a KeyError that names `edge_time` if the key asks for an attribute `time`."""
        if key == "time" or (isinstance(key, tuple) and key[:1] == ("time",)):
            raise KeyError("a TemporalGraph has no attribute `time`. The timestamps of its events are in `edge_time`.")

    def __setitem__(self, key: Union[tuple, str], val: Any) -> None:
        """Store node, edge, temporal edge, or graph attribute.

        Timestamps assigned to `edge_time` refer to the events in the order of `temporal_edges`. They are a tensor,
        a numpy array or a list, and the graph keeps a copy. They can be assigned only for all events at once. In an
        undirected graph, both events of a contact need the same time.

        The assignment sorts the events by their new times at once, and simultaneous events keep their order. The
        values of the events move with them: attributes with the prefix `edge_` that have one value per event, and
        attributes without it that the constructor took for values of the events. Values that are assigned
        afterwards refer to the new order. Any other attribute without the prefix that has as many entries as
        events is refused, because it is not clear whether it belongs to the events. If the graph has as many nodes
        as events, it stays as it is, with a warning unless PyG uses the name for node attributes, such as `x`.

        Timestamps that are written into `data.edge_time` directly are neither checked nor sorted. `t["edge_time"]`
        returns the stored tensor, so clone it before you change it: `times = t["edge_time"].clone()`.

        The key `(attribute, v, w, t)` sets the value of the event from `v` to `w` at time `t`. Equal events
        cannot be told apart, so all of them get the value. In an undirected graph, the event from `w` to `v`
        at time `t` gets it as well.

        The key `(attribute, v, w)` sets the value of the last stored event from `v` to `w`. In an undirected
        graph, the event from `w` to `v` at the same time gets it as well.

        Args:
            key: name of attribute to be stored
            val: value of attribute

        Raises:
            KeyError: If there is no event from `v` to `w` at time `t`, or if the name of the attribute is `time`.
            ValueError: If the number of values of a node or of an edge attribute is wrong, or if the values of
                `edge_time` are not one-dimensional. Also if the key asks for the timestamp of a single event, or
                if the two events of a contact of an undirected graph would get different times, or if an
                attribute of the graph cannot be sorted with the events. The graph is not changed then.
        """
        self._check_name_in_key(key)
        if isinstance(key, tuple) and key[:1] == ("edge_time",):
            raise ValueError(
                "the timestamps of a TemporalGraph can be assigned only as a whole, because they define the order of the "
                'events. Use t["edge_time"] = values with one timestamp per event, in the order of `t.temporal_edges`.'
            )
        if isinstance(key, tuple) and len(key) > 3 and key[0] in self.edge_attrs():
            v, w, t = self.mapping.to_idx(key[1]), self.mapping.to_idx(key[2]), key[3]
            if isinstance(t, torch.Tensor):
                t = t.item()
            if self.data.edge_time.is_floating_point():
                # round the time in the same way as the stored timestamps
                t = torch.tensor(t, dtype=self.data.edge_time.dtype).item()
            indices = self._events_at((v, w, t))
            if not indices:
                raise KeyError(f"There is no event from {key[1]!r} to {key[2]!r} at time {key[3]!r}")
            if self.is_undirected() and v != w:
                indices = indices + self._events_at((w, v, t))
            for i in indices:
                self.data[key[0]][i] = val
            return
        if isinstance(key, tuple) and key[0] in self.edge_attrs():
            v, w = self.mapping.to_idx(key[1]), self.mapping.to_idx(key[2])
            last = self.edge_to_index[v, w]
            self.data[key[0]][last] = val
            if self.is_undirected():
                # the last event from `w` to `v` can belong to another contact if the events are not sorted by time
                opposite = self._events_at((w, v, self.data.edge_time[last].item()))
                if opposite:
                    self.data[key[0]][opposite[-1]] = val
            return
        if key == "edge_time":
            time = self._as_timestamps(val)
            self._check_times_of_contacts(time)
            self._set_times(time)
            return
        super().__setitem__(key, val)

    def __add__(self, other: "TemporalGraph", *, reduce: str = "sum") -> "TemporalGraph":
        """Return a temporal graph with the events of this graph and of `other` in the order of time.

        Nodes with the same ID are the same node, and the result has the nodes of both graphs. If the graphs have
        no node IDs, nodes with the same index are the same node. An event that both graphs have appears twice in
        the result. Events at the same time are in the order of the graphs.

        The values of the edge attributes stay with their events. An attribute without the prefix `edge_` is also
        sorted with the events if it has one value per event in both graphs. The one exception is that both graphs and
        the sum have as many nodes as events, because the values can then belong to the nodes. They are left as they
        are, with a warning unless PyG uses the name for node attributes, such as `x`.

        A tensor with two or more dimensions is always joined in its columns if its name contains `index` or is
        `face`, as PyG does it. If such a tensor has one row per event, the sum mixes up its values or raises a
        `RuntimeError`. A tensor with one row per event needs another name.

        The sum leaves out the attributes without a prefix that a window or a batch has from the graph it was taken
        from, such as a title. An attribute that only one of the two graphs has raises an `AttributeError`.

        The sum of two undirected graphs is undirected. The sum of a directed and an undirected graph is directed and
        has each undirected contact in both directions; a warning says so.

        Args:
            other: Other temporal graph to be combined with this graph
            reduce: Reduction method for node attributes of nodes that are present in both graphs.
                Can be one of "sum", "mean", "mul", "min", "max". Default is "sum".

        Raises:
            TypeError: If `other` is not a temporal graph.

        Examples:
            >>> import pathpyG as pp
            >>> t1 = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 4)])
            >>> t2 = pp.TemporalGraph.from_edge_list([("c", "d", 2)])
            >>> (t1 + t2).temporal_edges
            [('a', 'b', 1), ('c', 'd', 2), ('b', 'c', 4)]
        """
        if not isinstance(other, BaseGraph):
            # Python then raises its usual TypeError for operands that cannot be added
            return NotImplemented
        if not isinstance(other, TemporalGraph):
            raise TypeError(
                f"a TemporalGraph can only be added to another TemporalGraph, got {type(other).__name__}. To add a "
                "static graph, convert the temporal graph with to_time_aggregated_graph() first; the aggregated "
                "graph has one edge per pair of nodes, and its edge attribute edge_count holds the number of events."
            )
        _warn_if_directedness_differs(self, other)
        data, mapping = self._add_data(other, reduce)
        graph = TemporalGraph(data, mapping=mapping)
        graph._sort_attrs_of_summands(data, self, other)
        return graph

    def _is_left_out_of_sums(self, name: str) -> bool:
        """Return whether a sum leaves out an attribute that an operation copied to this graph.

        A sum joins the attributes with the prefix `edge_`, which windows and batches had before they had the others.
        """
        return not name.startswith("edge_")

    def _sort_attrs_of_summands(self, data: Data, first: "TemporalGraph", second: "TemporalGraph") -> None:
        """Sort the values of events in the sum as the two graphs know them, or warn that it is not clear.

        The constructor of the sum sees only the joined values. If the sum has as many events as nodes, it takes
        values of events without the prefix `edge_` for values of nodes and does not sort them. It can also sort
        values that have as many rows as the sum has events by chance, such as the two rows of an attribute with
        one column per event. The two graphs know better, because PyG joined their values in the dimension of the
        events.

        Args:
            data: The data that this graph, the sum, was constructed from. Its events are in the order of the graphs.
            first: The first summand.
            second: The second summand.
        """

        def has_value_per_event(graph: "TemporalGraph", attr: str, dim: int) -> bool:
            values = graph.data[attr]
            size = values.size(dim) if isinstance(values, torch.Tensor) else len(values)
            return size == graph.data.edge_index.size(1)

        order = _storage_order(data)
        is_reordered = not torch.equal(order, torch.arange(len(order), device=order.device))
        known = set(self._constructed_event_attrs)
        for attr in sorted({*data.keys()} & {*first.data.keys()} & {*second.data.keys()} - {"edge_index", "edge_time"}):
            if attr.startswith("node_") or not isinstance(data[attr], (torch.Tensor, list)):
                continue
            # the dimension in which PyG joined the values; it joins lists and tuples to a list
            dim = data.__cat_dim__(attr, data[attr]) if isinstance(data[attr], torch.Tensor) else 0
            if not isinstance(dim, int):
                continue
            if not (has_value_per_event(first, attr, dim) and has_value_per_event(second, attr, dim)):
                # these are no values of the events, whatever the size of the joined values
                self.data[attr] = data[attr]
                self._constructed_event_attrs = [name for name in self._constructed_event_attrs if name != attr]
                continue
            # the loaders of PyG add an `e_id`, which is always an attribute of the events
            belongs_to_events = (
                attr.startswith("edge_")
                or attr == "e_id"
                or attr in known
                or any(attr in summand._event_attrs() or summand.num_events != summand.n for summand in (first, second))
            )
            if belongs_to_events:
                self.data[attr] = _take(data[attr], order, dim)
                if attr not in known:
                    self._constructed_event_attrs = [*self._constructed_event_attrs, attr]
            elif is_reordered and attr not in _PYG_NODE_ATTRS:
                warnings.warn(
                    f"The attribute '{attr}' was taken for a node attribute and not sorted with the events, because both "
                    "graphs have as many nodes as events. If it belongs to the events, store it in both graphs with one "
                    "entry or row per event under a name with the prefix 'edge_', for example with "
                    f'`t["{_advised_name(attr)}"] = values`, and add them again.',
                    stacklevel=_stacklevel_of_caller(),
                )

    def _summary(self) -> str:
        """Return a one-line summary of the temporal graph, with the time of its events if it has any."""
        summary = "Temporal Graph with {0} nodes, {1} unique edges and {2} events".format(
            self.data.num_nodes, unique_rows(self.data.edge_index, dim=1)[0].size(dim=1), self.num_events
        )
        return f"{summary} in [{self.start_time}, {self.end_time}]" if self.num_events > 0 else summary
