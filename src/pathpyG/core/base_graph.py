"""Common base class of static and temporal graphs."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from copy import copy
from functools import cached_property
from pprint import pformat
from typing import TYPE_CHECKING, Any, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch_geometric
import torch_geometric.utils
from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.typing import TensorFrame

from pathpyG.core.index_map import IndexMap
from pathpyG.utils import to_numpy

if sys.version_info >= (3, 11):
    from typing import Self
else:
    # installed with PyTorch
    from typing_extensions import Self


def _to_device(value: Any, device: torch.device | str) -> Any:
    """Move a tensor, or the tensors in a list, a tuple or a dictionary, and return everything else as it is.

    The constructor of another type of list or tuple is not known, so such a value is returned as it is as well.
    """
    if isinstance(value, (torch.Tensor, torch.nn.utils.rnn.PackedSequence)):
        return value.to(device)
    if isinstance(value, dict):
        moved_values = {key: _to_device(entry, device) for key, entry in value.items()}
        if all(moved_values[key] is entry for key, entry in value.items()):
            return value
        # a copy keeps the type of the dictionary
        moved_dict = copy(value)
        for key, entry in moved_values.items():
            moved_dict[key] = entry
        return moved_dict
    is_named_tuple = isinstance(value, tuple) and hasattr(value, "_fields")
    if type(value) in (list, tuple) or is_named_tuple:
        moved = [_to_device(entry, device) for entry in value]
        if all(new is old for new, old in zip(moved, value)):
            return value
        # the constructor of a named tuple can be replaced, but `_make` always takes all fields
        return value._make(moved) if is_named_tuple else type(value)(moved)
    return value


def _as_tensor(edge_index: torch.Tensor) -> torch.Tensor:
    """Return a plain tensor view of an edge index that may be a `torch_geometric.EdgeIndex`."""
    return edge_index.as_tensor() if isinstance(edge_index, EdgeIndex) else edge_index


def _stacklevel_of_caller() -> int:
    """Return the `stacklevel` for a warning, so that it points at the line outside of pathpyG that caused it.

    A user can reach the code that warns directly or through other functions of pathpyG, for example through the
    constructor of a subclass. The number is valid in the function that calls this one.
    """
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").partition(".")[0] == "pathpyG":
        level, frame = level + 1, frame.f_back
    return level


def _take(values: Any, index: torch.Tensor, dim: int = 0) -> Any:
    """Return the values at the given positions of a tensor, an array, a list, a tuple or a pandas object.

    Args:
        values: values of an attribute
        index: positions of the values to return, in this order
        dim: dimension of a tensor or an array that `index` refers to
    """
    if isinstance(values, list) and type(values) is not list:
        entries = [values[i] for i in index.tolist()]
        try:
            taken = type(values)(entries)
        except Exception:
            taken = None
        if taken is None or len(taken) != len(entries):
            # the constructor of the subclass takes other arguments, which a copy of the object holds
            taken = copy(values)
            taken[:] = entries
        return taken
    if isinstance(values, (list, tuple)):
        return type(values)(values[i] for i in index.tolist())
    if isinstance(values, np.ndarray):
        return np.take(values, to_numpy(index), axis=dim)
    if isinstance(values, torch.Tensor):
        return values.index_select(dim, index)
    if isinstance(values, (pd.Index, pd.Series, pd.DataFrame)):
        taken = values.take(to_numpy(index))
        if not isinstance(values, pd.Index) and values.index.equals(pd.RangeIndex(len(values))):
            # these labels are the positions of the rows, and pandas looks up a number in the labels
            taken = taken.reset_index(drop=True)
        return taken
    # any other container that PyG accepts, such as a `TensorFrame`, has one row per value
    return values[index]


def _num_entries(values: Any) -> int | None:
    """Return the number of rows of a tensor or an array, or of values in a list or a tuple."""
    if isinstance(values, np.ndarray):
        # an array without a dimension is a single number and has no entries
        return values.shape[0] if values.ndim > 0 else None
    # a named tuple or a `torch.Size` is a single value and no container of the values of the nodes or edges
    if isinstance(values, list) or type(values) is tuple:
        return len(values)
    return values.size(0)


def _of_aggregated(call: str) -> str:
    """Return the text for a member that only the static graph has, with the call on the aggregated graph of `t`."""
    return f"Use t.to_time_aggregated_graph(){call} instead."


# Members that were removed: for each class and name, what a user of the object writes instead. An entry also
# holds for the subclasses of the class. `t` and `g` in the texts stand for the temporal and the static graph.
_REMOVED_NAMES: dict[str, dict[str, str]] = {
    "TemporalGraph": {
        "m": "Use t.num_events instead, which counts both stored events of an undirected contact.",
        "edges": "Use [(u, v) for u, v, _ in t.temporal_edges] instead.",
        "degrees": _of_aggregated('.degrees(edge_attr="edge_count")'),
        "in_degrees": _of_aggregated('.degrees(mode="in", edge_attr="edge_count")'),
        "out_degrees": _of_aggregated('.degrees(mode="out", edge_attr="edge_count")'),
        "sparse_adj_matrix": _of_aggregated('.sparse_adj_matrix(edge_attr="edge_count")'),
        "laplacian": _of_aggregated('.laplacian(edge_attr="edge_count")'),
        "transition_probabilities": _of_aggregated('.transition_probabilities(edge_attr="edge_count")'),
        "to_weighted_graph": _of_aggregated(""),
        "to_static_graph": (
            "Use t.to_time_aggregated_graph() instead, and t.get_window(start, end).to_time_aggregated_graph() for a "
            "time window."
        ),
        "from_edge_index": (
            "Use pp.TemporalGraph(Data(edge_index=edge_index, edge_time=times, num_nodes=n)) instead."
        ),
        "successors": _of_aggregated(".successors(node)"),
        "predecessors": _of_aggregated(".predecessors(node)"),
        "is_edge": _of_aggregated(".is_edge(v, w)"),
        "get_successors": _of_aggregated(".get_successors(i)"),
        "get_predecessors": _of_aggregated(".get_predecessors(i)"),
    },
}


class BaseGraph(ABC):
    """What static and temporal graphs have in common: nodes, node IDs, attributes and the device.

    [`Graph`][pathpyG.Graph] and [`TemporalGraph`][pathpyG.TemporalGraph] derive from this class. It is meant for
    annotations and for `isinstance` checks that accept both, and it cannot be instantiated.

    How edges are listed and counted differs between static and temporal graphs, so the members for this
    are defined by the subclasses.

    Attributes:
        data (Data): PyG Data object containing edges and attributes.
        mapping (IndexMap): Mapping from node IDs to indices.

    Examples:
        >>> import pathpyG as pp
        >>> g = pp.Graph.from_edge_list([("a", "b"), ("b", "c")])
        >>> t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
        >>> isinstance(g, pp.BaseGraph), isinstance(t, pp.BaseGraph)
        (True, True)
    """

    data: Data
    mapping: IndexMap

    # Node-level attributes that subclasses manage themselves; they are not reported
    # by `node_attrs()` and are not accepted by a plain `Graph`.
    _internal_node_attrs: frozenset[str] = frozenset()

    # The attributes that an operation copied to this graph as values of the whole graph. They remain such values as
    # long as they are not replaced, also if their length equals the number of edges. The dictionary is never changed
    # in place, because this one belongs to the class.
    _copied_values: dict[str, Any] = {}

    # For each attribute that an operation cut to a part of the edges, the value and its dimension with one entry per
    # edge. The value may have as many rows as columns by chance, so its shape does not tell this dimension. The entry
    # counts as long as the value is not replaced. The dictionary is never changed in place, like the one above.
    _known_edge_dims: dict[str, tuple[Any, int]] = {}

    # Names of the tensors that a subclass stores on the graph itself and not in `data`.
    _index_tensors: tuple[str, ...] = ()

    def __init__(self, data: Data, *, mapping: Optional[IndexMap] = None) -> None:
        """Store a shallow copy of the data and the mapping. Only the constructors of the subclasses call this.

        Args:
            data: PyG `Data` object with the edges and the attributes. The object itself is not changed.
            mapping: `IndexMap` object that maps node indices to node IDs
        """
        self.mapping = IndexMap() if mapping is None else mapping
        # the edges are sorted in a shallow copy, so that the data object of the caller stays as it is
        self.data = copy(data)

    # Type checkers do not see this method, because they would then accept every name.
    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            """Raise an AttributeError, which names the replacement if the name was removed from the class.

            Python calls this method only if it does not find the name.
            """
            for cls in type(self).__mro__:
                if name in vars(cls):
                    # a property of this name exists and has raised an AttributeError itself
                    break
                replacement = _REMOVED_NAMES.get(cls.__name__, {}).get(name)
                if replacement is not None:
                    text = f"{cls.__name__}.{name} no longer exists. {replacement}"
                    # without the object, Python does not append a similar name as a suggestion
                    raise AttributeError(text, name=name, obj=None)
            # This lookup fails again, with the usual text and the suggestion of Python. A property that raised the
            # error is evaluated a second time.
            return super().__getattribute__(name)

    def __copy__(self) -> Self:
        """Return a shallow copy, which has its own data object but shares the tensors in it with this graph.

        Attributes that are assigned to the copy do not reach this graph, and the other way round. A write into a
        shared tensor, such as `g["edge_x", v, w] = value`, reaches both. `copy.deepcopy` copies the tensors as well.
        """
        graph = object.__new__(type(self))
        graph.__dict__.update(self.__dict__)
        # the two graphs also remember their lookups separately, and these refer to the edges in `data`
        graph.data = copy(self.data)
        return graph

    @abstractmethod
    def to_undirected(self) -> BaseGraph:
        """Return an undirected version of this graph."""

    @cached_property
    def edge_to_index(self) -> dict[tuple, int]:
        """Mapping from edge tuples to their indices, created on first use."""
        source, target = to_numpy(self.data.edge_index).tolist()
        return {edge: i for i, edge in enumerate(zip(source, target))}

    @property
    def device(self) -> torch.device:
        """Return the device on which the graph is stored."""
        return self.data.edge_index.device

    def to(self, device: torch.device | str) -> Self:
        """Move all tensors to the given device.

        Args:
            device: torch device to which all tensors shall be moved, or its name, for example `"cpu"`

        Returns:
            The graph itself
        """
        self._move_data(device)
        for name in self._index_tensors:
            setattr(self, name, getattr(self, name).to(device))
        return self

    def _move_data(self, device: torch.device | str) -> None:
        """Move every tensor in `data` to the given device, whatever the name of its attribute."""
        edge_index = self.data.edge_index
        for attr in self.data.keys():
            value = self.data[attr]
            self.data[attr] = _to_device(value, device)
            self._take_over_notes(attr, self, value)
        if isinstance(edge_index, EdgeIndex) and not isinstance(self.data.edge_index, EdgeIndex):
            # in `torch.inference_mode`, PyG returns the moved edge index as a plain tensor
            self.data.edge_index = EdgeIndex(
                self.data.edge_index,
                sparse_size=edge_index.sparse_size(),
                sort_order=edge_index.sort_order,
                is_undirected=edge_index.is_undirected,
            )

    def _take_over_notes(self, name: str, graph: BaseGraph, value: Any) -> None:
        """Note about an attribute of this graph what `graph` has noted about the value that it is a copy of.

        The notes say that an operation copied the value as one of the whole graph, or in which dimension it cut the
        value to its edges. They count for one object only, so a moved or cloned value needs notes of its own.

        Args:
            name: Name of the attribute, which this graph has.
            graph: The graph that has the notes. It can be this graph.
            value: The value of the attribute in `graph` before it was moved or cloned.
        """
        if graph._copied_values.get(name) is value:
            self._copied_values = {**self._copied_values, name: self.data[name]}
        known_value, dim = graph._known_edge_dims.get(name, (None, 0))
        if known_value is value:
            self._known_edge_dims = {**self._known_edge_dims, name: (self.data[name], dim)}

    def node_attrs(self) -> List[str]:
        """Return a list of node attributes.

        This method returns a list containing the names of all node-level attributes,
        ignoring attributes that a subclass manages internally (such as the `node_sequence`
        of a [`HigherOrderGraph`][pathpyG.HigherOrderGraph]).

        Returns:
            list: list of node attributes, in the order in which they were added
        """
        attrs = []
        # `data.keys()` returns the names in another order in every run
        for k, _ in self.data:
            if k not in self._internal_node_attrs and k.startswith("node_"):
                attrs.append(k)
        return attrs

    def edge_attrs(self) -> List[str]:
        """Return a list of edge attributes.

        This method returns a list containing the names of all edge-level attributes,
        ignoring the special `edge_index` attribute. For a [`TemporalGraph`][pathpyG.TemporalGraph], the list
        contains `edge_time`, the timestamps of the events.

        Returns:
            list: list of edge attributes, in the order in which they were added
        """
        attrs = []
        # `data.keys()` returns the names in another order in every run
        for k, _ in self.data:
            if k != "edge_index" and k.startswith("edge_"):
                attrs.append(k)
        return attrs

    @property
    def nodes(self) -> list:
        """Return indices or IDs of all nodes in the graph.

        This method returns a list object that contains all nodes.
        If an IndexMap is used, nodes are returned as string IDs.
        If no IndexMap is used, nodes are returned as integer indices.

        Returns:
            list: list of all nodes using IDs or indices (if no mapping is used)
        """
        node_list = self.mapping.to_ids(np.arange(self.n)).tolist()
        if self.mapping.has_tuple_ids:
            return list(map(tuple, node_list))
        return node_list

    def __getitem__(self, key: Union[tuple, str]) -> Any:
        """Return an attribute, or the value of a node attribute for one node.

        Subclasses add the values of single edges.

        Args:
            key: name of attribute to be returned, or a tuple of the name of a node attribute and a node
        """
        if not isinstance(key, tuple):
            if key in self.data.keys():
                return self.data[key]
            else:
                raise KeyError(key + " is not a graph attribute")
        elif key[0] in self.node_attrs():
            return self.data[key[0]][self.mapping.to_idx(key[1])]
        else:
            raise KeyError(key[0] + " is not a node or edge attribute")

    def __setitem__(self, key: Union[tuple, str], val: Any) -> None:
        """Store an attribute, or the value of a node attribute for one node.

        Subclasses add the values of single edges.

        Args:
            key: name of attribute to be stored, or a tuple of the name of a node attribute and a node
            val: value of attribute. For a whole attribute with the prefix `node_` or `edge_`, this is a tensor, a
                numpy array, a list or a tuple with one entry per node or per stored edge.

        Raises:
            ValueError: If the number of entries differs from the number of nodes or of stored edges.
        """
        if not isinstance(key, tuple):
            if key.startswith("node_"):
                if _num_entries(val) != self.n:
                    raise ValueError("Attribute must have same length as number of nodes")
            elif key.startswith("edge_"):
                # an undirected edge is stored in both directions, so this is not `m`
                if _num_entries(val) != self.data.edge_index.size(1):
                    raise ValueError("Attribute must have same length as number of edges")
            self.data[key] = val
        elif key[0] == "edge_index":
            raise KeyError(
                "edge_index is no edge attribute, and the nodes of a single edge cannot be changed. Create a new graph."
            )
        elif key[0].startswith(("node_", "edge_")):
            # the subclasses set the values of the edge attributes that exist
            if key[0].startswith("edge_") or key[0] not in self.data.keys():
                raise KeyError(
                    "Attribute does not yet exist. Setting the value of a specific node attribute"
                    + "requires that the attribute already exists."
                )
            self.data[key[0]][self.mapping.to_idx(key[1])] = val
        else:
            raise KeyError("node and edge specific attributes should be prefixed with 'node_' or 'edge_'")

    def _node_pairs(self) -> list:
        """Return source and target of every stored edge or event, in the order in which they are stored."""
        edge_list = self.mapping.to_ids(self.data.edge_index.t()).tolist()
        if self.mapping.has_tuple_ids:
            return [tuple(map(tuple, x)) for x in edge_list]
        return list(map(tuple, edge_list))

    @property
    def n(self) -> int:
        """Return number of nodes.

        Returns:
            int: number of nodes in the graph
        """
        return self.data.num_nodes

    def is_directed(self) -> bool:
        """Return whether graph is directed. A graph whose edge index is a plain tensor is directed.

        Returns:
            bool: True if graph is directed, False otherwise
        """
        return not self.is_undirected()

    def is_undirected(self) -> bool:
        """Return whether graph is undirected.

        Returns:
            bool: True if graph is undirected, False otherwise
        """
        return isinstance(self.data.edge_index, EdgeIndex) and self.data.edge_index.is_undirected

    def has_self_loops(self) -> bool:
        """Return whether graph contains self-loops.

        Returns:
            bool: True if graph contains self-loops, False otherwise
        """
        return self.data.has_self_loops()

    def _edge_dim(self, name: str) -> int | None:
        """Return the dimension in which an attribute has one entry per stored edge, or None if it has none.

        The stored edges of a temporal graph are its events. The size decides, as in PyG, so that this is also a
        dimension for a node attribute if the graph has as many nodes as stored edges. What an operation has noted
        about the value comes first: a value of the whole graph has no such dimension, and a value that was cut to
        these edges keeps the one in which it was cut.
        """
        value = self.data[name]
        if self._copied_values.get(name) is value:
            return None
        # not `data.num_edges`, because `data` can hold an attribute of this name with another number
        num_edges = self.data.edge_index.size(1)
        known_value, known_dim = self._known_edge_dims.get(name, (None, 0))
        if known_value is not None and known_value is value and value.shape[known_dim] == num_edges:
            return known_dim
        if isinstance(value, (torch.Tensor, np.ndarray)) and value.ndim > 0:
            # PyG looks at the last dimension if the name contains "index", also if there is one row per edge. The two
            # rows of an `edge_label_index` are the sources and the targets of node pairs, also if there are two edges.
            has_node_pairs = name == "edge_label_index" and value.shape[0] == 2
            if name.startswith("edge_") and not has_node_pairs and value.shape[0] == num_edges:
                return 0
            dim = self.data.__cat_dim__(name, value)
            if isinstance(dim, int) and value.shape[dim] == num_edges:
                return dim
        # other kinds of tuples, such as a named tuple or a `torch.Size`, are a single value
        elif type(value) in (list, tuple) or isinstance(value, TensorFrame):
            if len(value) == num_edges:
                return 0
        return None

    def _data_for_sum(self) -> Data:
        """Return a copy of the data that can be joined with those of another graph.

        PyG joins only data with the same attributes, so the copy always has the number of nodes. The values of the
        whole graph that an operation copied to this one are left out: PyG would append one to the other, or raise an
        error if they are neither tensors nor lists.
        """
        data = self.data.clone()
        data.num_nodes = self.n
        for name, value in self._copied_values.items():
            if name in self.data and self.data[name] is value and self._is_left_out_of_sums(name):
                del data[name]
        return data

    def _is_left_out_of_sums(self, name: str) -> bool:
        """Return whether a sum leaves out an attribute that an operation copied to this graph."""
        return True

    def _add_data(self, other: BaseGraph, reduce: str = "sum") -> tuple[Data, IndexMap]:
        """Combine the data of this graph with that of `other`, remapping node indices to a joint mapping.

        Args:
            other: Other graph to be combined with this graph
            reduce: Reduction method for node attributes of nodes that are present in both graphs.

        Returns:
            The combined `Data` object and the joint `IndexMap`.
        """
        d1 = self._data_for_sum()
        m1 = self.mapping

        d2 = other._data_for_sum()
        m2 = other.mapping

        nodes = np.concatenate([m1.to_ids(np.arange(self.n)), m2.to_ids(np.arange(other.n))])
        mapping = IndexMap(np.unique(nodes, axis=0).tolist())
        d1.edge_index = mapping.to_idxs(m1.to_ids(d1.edge_index), device=d1.edge_index.device)
        d2.edge_index = mapping.to_idxs(m2.to_ids(d2.edge_index), device=d2.edge_index.device)

        d = d1.concat(d2)
        d.num_nodes = mapping.num_ids()
        # a temporal graph does not check that both directions of its contacts exist
        is_undirected = (
            self.is_undirected()
            and other.is_undirected()
            and torch_geometric.utils.is_undirected(d.edge_index, num_nodes=d.num_nodes)
        )
        d.edge_index = EdgeIndex(d.edge_index, sparse_size=(d.num_nodes, d.num_nodes), is_undirected=is_undirected)

        # If both graphs contain node attributes, reduce them using the specified method
        for k in d1.keys():
            if k not in self._internal_node_attrs and k.startswith("node_"):
                if isinstance(d[k], torch.Tensor):
                    d[k] = torch_geometric.utils.scatter(
                        d[k],
                        mapping.to_idxs(
                            np.concatenate([m1.to_ids(np.arange(self.n)), m2.to_ids(np.arange(other.n))]),
                            device=d[k].device,
                        ),
                        dim_size=d.num_nodes,
                        reduce=reduce,
                    )
                else:
                    raise ValueError("Node attribute " + k + " is not a tensor and cannot be reduced.")
        return d, mapping

    @abstractmethod
    def _summary(self) -> str:
        """Return a one-line summary of the graph."""

    def _attribute_summary(self) -> str:
        """Return a pretty-printed summary of node-, edge- and graph-level attributes."""
        attr = self.data.to_dict()
        attr_types = {}
        for k in attr:
            t = type(attr[k])
            if t == torch.Tensor:
                attr_types[k] = str(t) + " -> " + str(attr[k].size())
            else:
                attr_types[k] = str(t)

        attribute_info: dict[str, dict[str, str]] = {
            "Node Attributes": {},
            "Edge Attributes": {},
            "Graph Attributes": {},
        }
        for a in self.node_attrs():
            attribute_info["Node Attributes"][a] = attr_types[a]
        for a in self.edge_attrs():
            attribute_info["Edge Attributes"][a] = attr_types[a]
        for a in self.data.keys():
            if not self.data.is_node_attr(a) and not self.data.is_edge_attr(a):
                attribute_info["Graph Attributes"][a] = attr_types[a]
        return pformat(attribute_info, indent=4, width=160)

    def __str__(self) -> str:
        """Return a string representation of the graph."""
        return self._summary() + "\n" + self._attribute_summary()
