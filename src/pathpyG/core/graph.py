"""Graph module of pathpyG core package."""

from __future__ import annotations

import logging
import sys
import warnings
from copy import copy
from functools import cached_property
from pprint import pformat
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import torch
import torch_geometric
import torch_geometric.utils
from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.data.storage import N_KEYS
from torch_geometric.typing import TensorFrame
from torch_geometric.utils import scatter, to_undirected

from pathpyG.core.index_map import IndexMap
from pathpyG.utils import to_numpy

logger = logging.getLogger(__name__)

# Names that PyG gives to node attributes: the keys it knows as such, the targets of `Data`, and the masks
# of `torch_geometric.transforms.RandomNodeSplit`, for which PyG has no list.
_PYG_NODE_ATTRS = frozenset(N_KEYS) | {"y", "train_mask", "val_mask", "test_mask"}


def infer_mapping(edge_array: np.ndarray) -> IndexMap:
    """Infer an `IndexMap` from the node IDs occurring in an array of edges.

    IDs are ordered lexicographically, except for IDs that are entirely numeric strings,
    which are ordered numerically so that e.g. `2` precedes `10`.

    Args:
        edge_array: array of edges whose entries are node IDs.
    """
    node_ids = np.unique(edge_array)
    if np.issubdtype(node_ids.dtype, str) and np.char.isnumeric(node_ids).all():
        node_ids = np.sort(node_ids.astype(int)).astype(str)
    return IndexMap(node_ids)


def _as_tensor(edge_index: torch.Tensor) -> torch.Tensor:
    """Return a plain tensor view of an edge index that may be a `torch_geometric.EdgeIndex`."""
    return edge_index.as_tensor() if isinstance(edge_index, EdgeIndex) else edge_index


def _to_device(value: Any, device: torch.device) -> Any:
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
    """Return the values at the given positions of a tensor, an array, a list or a tuple.

    Args:
        values: values of an attribute
        index: positions of the values to return, in this order
        dim: dimension of a tensor or an array that `index` refers to
    """
    if isinstance(values, (list, tuple)):
        return type(values)(values[i] for i in index.tolist())
    if isinstance(values, np.ndarray):
        return np.take(values, to_numpy(index), axis=dim)
    if isinstance(values, torch.Tensor):
        return values.index_select(dim, index)
    # any other container that PyG accepts, such as a `TensorFrame`, has one row per value
    return values[index]


class Graph:
    """A graph object storing nodes, edges, and attributes.

    An object than be be used to store directed or undirected graphs with node
    and edge attributes. Data on nodes and edges are stored in an underlying instance of
    [`torch_geometric.data.Data`][torch_geometric.data.Data].

    A `Graph` is always a first-order graph, i.e. its nodes are entities rather than paths.
    Only [`HigherOrderGraph`][pathpyG.HigherOrderGraph], whose nodes are paths of first-order
    nodes, has an `order`.

    Info:
        The `data` attribute is a PyG Data object that contains the following attributes:

        - `edge_index`: [Edge index][torch_geometric.EdgeIndex] of the graph.

    Attributes:
        data (Data): PyG Data object containing edges and attributes.
        mapping (IndexMap): Mapping from node IDs to indices.
        edge_to_index (dict): Mapping from edge tuples to their indices.
        row_ptr (torch.Tensor): CSR row pointer for efficient successor retrieval.
        col (torch.Tensor): CSR column indices for efficient successor retrieval.
        col_ptr (torch.Tensor): CSC column pointer for efficient predecessor retrieval.
        row (torch.Tensor): CSC row indices for efficient predecessor retrieval.
    """

    # Node-level attributes that subclasses manage themselves; they are not reported
    # by `node_attrs()` and are not accepted by a plain `Graph`.
    _internal_node_attrs: frozenset[str] = frozenset()

    def __init__(self, data: Data, mapping: Optional[IndexMap] = None):
        """Generate graph instance from a pyG `Data` object.

        Generate a Graph instance from a `torch_geometric.Data` object that contains an EdgeIndex as well as
        optional node-, edge- or graph-level attributes. An optional mapping can be used to transparently map
        node indices to string identifiers.

        The names of edge attributes should start with `edge_` and those of node attributes with `node_`.
        If the edges have to be sorted, the edge attributes are reordered with them. An attribute without a
        prefix is treated as follows:

        - It is reordered if it has one value per stored edge, where an undirected edge is stored in both
          directions, and a warning recommends the prefix. This also happens to an attribute of the whole graph
          that has this length by coincidence.
        - If the graph has as many nodes as stored edges, the length does not tell nodes and edges apart. The
          attribute is then taken for a node attribute and left as it is, with a warning unless PyG uses the
          name for node attributes, such as `x` or `train_mask`. It is still reordered if its name contains `edge`.
        - `e_id` is always an edge attribute if it has one value per stored edge.

        Args:
            data: A pyG Data object containing an EdgeIndex and additional attributes. The object itself is
                not changed. The graph sorts the edges in a copy. Attributes set on `data` afterwards do not
                reach the graph. The graph can share tensors with `data`, for example node attributes, so a
                write into such a tensor reaches both.
            mapping: `IndexMap` object that maps node indices to string identifiers

        Example:
            ```py
            import pathpyG as pp
            from torch_geometric.data import Data
            from torch_geometric import EdgeIndex

            data = Data(edge_index=EdgeIndex([[1, 1, 2], [0, 2, 1]], sparse_size=(3, 3)))
            g = pp.Graph(data)

            g = pp.Graph(data, mapping=pp.IndexMap(["a", "b", "c"]))
            ```

        Raises:
            ValueError: If `data` carries a `node_sequence`, i.e. describes a higher-order graph, or if the edges
                have to be sorted and an edge attribute does not have one value per stored edge.
        """
        if "node_sequence" in data and "node_sequence" not in self._internal_node_attrs:
            logger.error("A Graph is a first-order graph and cannot carry a node_sequence")
            raise ValueError(
                "a Graph is a first-order graph and cannot carry a `node_sequence`; "
                "use HigherOrderGraph for graphs whose nodes are paths"
            )

        if mapping is None:
            self.mapping = IndexMap()
        else:
            self.mapping = mapping

        # the edges are sorted in a shallow copy, so that the data object of the caller stays as it is
        data = copy(data)

        # set num_nodes property
        if "num_nodes" not in data and "edge_index" in data:
            data.num_nodes = data.edge_index.max().item() + 1
            logger.debug("Inferred number of nodes from edge_index, n = %s", data.num_nodes)

        # turn edge index tensor into EdgeIndex object
        if not isinstance(data.edge_index, EdgeIndex):
            data.edge_index = EdgeIndex(data=data.edge_index, sparse_size=(data.num_nodes, data.num_nodes))

        if (
            data.edge_index.get_sparse_size(dim=0) != data.num_nodes
            or data.edge_index.get_sparse_size(dim=1) != data.num_nodes
        ):
            logger.error("Sparse size of edge_index does not match number of nodes, n = %s", data.num_nodes)
            raise ValueError("sparse size of EdgeIndex must match number of nodes!")

        self.data = data

        # sort EdgeIndex and validate
        data.edge_index, sorted_idx = data.edge_index.sort_by("row")
        # an edge index that is already sorted is returned without a permutation
        if sorted_idx is not None:
            self._reorder_edge_attrs(sorted_idx)

        data.edge_index.validate()

        ((self.row_ptr, self.col), _) = self.data.edge_index.get_csr()
        ((self.col_ptr, self.row), _) = self.data.edge_index.get_csc()

    def _reorder_edge_attrs(self, sorted_idx: torch.Tensor) -> None:
        """Reorder all attributes with one value per edge in the same way as the edges.

        Args:
            sorted_idx: previous position of each edge
        """
        is_reordered = not torch.equal(sorted_idx, torch.arange(len(sorted_idx), device=sorted_idx.device))
        # PyG returns the names in an arbitrary order
        for name in sorted(self.data.keys()):
            if name == "edge_index" or name.startswith("node_"):
                continue
            # The loaders of PyG add an `e_id`. A `time` is no such name, because it can hold the times of nodes.
            is_edge_name = name.startswith("edge_") or name == "e_id"
            if not is_edge_name and not is_reordered:
                continue
            dim = self._edge_dim(name)
            if dim is None:
                self._check_edge_attr_size(name)
                continue
            if not is_edge_name:
                if self.data.num_nodes == len(sorted_idx) and "edge" not in name:
                    if name not in _PYG_NODE_ATTRS:
                        warnings.warn(
                            f"The attribute '{name}' was taken for a node attribute and not sorted with the edges, because "
                            "the graph has as many nodes as stored edges. The prefix 'edge_' makes it an edge attribute.",
                            stacklevel=_stacklevel_of_caller(),
                        )
                    continue
                warnings.warn(
                    f"The attribute '{name}' was reordered together with the edges, because it has one value per edge. "
                    "Use the prefix 'edge_' for the names of edge attributes.",
                    stacklevel=_stacklevel_of_caller(),
                )
            self.data[name] = _take(self.data[name], sorted_idx, dim)

    def _check_edge_attr_size(self, name: str) -> None:
        """Refuse an attribute with the prefix `edge_` that has a wrong number of values.

        Single values are accepted, and so are the names that PyG uses for pairs of nodes which are no edges
        of the graph, i.e. `edge_label` and names that contain `index`.
        """
        value = self.data[name]
        if not name.startswith("edge_") or name == "edge_label" or "index" in name:
            return
        is_array = isinstance(value, (torch.Tensor, np.ndarray)) and value.ndim > 0
        if is_array or type(value) in (list, tuple):
            num_edges = self.data.edge_index.size(1)
            raise ValueError(
                f"the edge attribute '{name}' must have one value for each of the {num_edges} stored edges, "
                f"got {len(value)}; an undirected edge is stored in both directions"
            )

    @cached_property
    def edge_to_index(self) -> dict[tuple, int]:
        """Mapping from edge tuples to their indices, created on first use."""
        source, target = to_numpy(self.data.edge_index).tolist()
        return {edge: i for i, edge in enumerate(zip(source, target))}

    @staticmethod
    def from_edge_index(
        edge_index: torch.Tensor, mapping: Optional[IndexMap] = None, num_nodes: int | None = None
    ) -> Graph:
        """Construct a graph from a [Tensor][torch.Tensor] containing an edge index.

        An optional mapping can be used to transparently map node indices to string identifiers.

        Args:
            edge_index:  torch.Tensor or torch_geometric.EdgeIndex object containing an edge_index
            mapping: `IndexMap` object that maps node indices to string identifiers
            num_nodes: optional number of nodes (default: None). If None, the number of nodes is taken
                from `mapping`, or - if no mapping is given - inferred based on the maximum node index in
                the edge index, i.e. there will be no isolated nodes.

        Examples:
            You can create a graph from an edge index tensor as follows:

            >>> import torch
            >>> import pathpyG as pp
            >>> g = pp.Graph.from_edge_index(torch.LongTensor([[1, 1, 2], [0, 2, 1]]))
            >>> print(g)
            Directed graph with 3 nodes and 3 edges ...

            You can also include a mapping of node IDs:

            >>> g = pp.Graph.from_edge_index(
            ...     torch.LongTensor([[1, 1, 2], [0, 2, 1]]), mapping=pp.IndexMap(["a", "b", "c"])
            ... )
            >>> print(g.mapping)
            a -> 0
            b -> 1
            c -> 2
        """
        if num_nodes is None and mapping is not None:
            num_nodes = mapping.num_ids()

        if not num_nodes:
            d = Data(edge_index=edge_index)
        else:
            if mapping is not None and mapping.num_ids() != num_nodes:
                logger.error("Number of node IDs in mapping must match num_nodes")
                raise ValueError("Number of node IDs in mapping must match num_nodes")
            d = Data(edge_index=edge_index, num_nodes=num_nodes)
        return Graph(d, mapping=mapping)

    @staticmethod
    def from_edge_list(
        edge_list: Iterable[Tuple[str, str]],
        is_undirected: bool = False,
        mapping: Optional[IndexMap] = None,
        device: Optional[torch.device] = None,
    ) -> Graph:
        """Generate a Graph based on an edge list.

        Edges can be given as string or integer tuples. If strings are used and no mapping is given,
        a mapping of node IDs to indices will be automatically created based on a lexicographic ordering of
        node IDs. Nodes that are contained in the mapping but not in any edge will be isolated nodes.

        Args:
            edge_list: Iterable of edges represented as tuples
            is_undirected: Whether the edge list contains all bidorectional edges
            mapping: optional mapping of string IDs to node indices
            device: optional torch device where tensors shall be stored

        Examples:
            >>> import pathpyG as pp
            >>> l = [("a", "b"), ("a", "c"), ("b", "c")]
            >>> g = pp.Graph.from_edge_list(l)
            >>> print(list(g.edges))
            [('a', 'b'), ('a', 'c'), ('b', 'c')]
        """
        # without edges, all nodes come from the mapping
        if len(edge_list) == 0:  # type: ignore[arg-type]
            if mapping is None:
                mapping = IndexMap()
            num_nodes = mapping.num_ids()
            edge_index = EdgeIndex(
                torch.empty((2, 0), dtype=torch.int32, device=device),
                sparse_size=(num_nodes, num_nodes),
                is_undirected=is_undirected,
            )
            return Graph(Data(edge_index=edge_index, num_nodes=num_nodes), mapping=mapping)

        if mapping is None:
            mapping = infer_mapping(np.array(edge_list))

        num_nodes = mapping.num_ids()

        edge_index = EdgeIndex(
            mapping.to_idxs(edge_list, device=device).T.contiguous(),  # type: ignore[arg-type]
            sparse_size=(num_nodes, num_nodes),
            is_undirected=is_undirected,
        )
        return Graph(Data(edge_index=edge_index, num_nodes=num_nodes), mapping=mapping)

    def to_undirected(self) -> Graph:
        """Return an undirected version of this directed graph.

        This method creates a new undirected Graph from the current graph instance by
        adding all directed edges in opposite direction.

        Examples:
            >>> import pathpyG as pp
            >>> g = pp.Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a")])
            >>> g_u = g.to_undirected()
            >>> print(g_u)
            Undirected graph with 3 nodes and 3 edges
            {'Edge Attributes': {}, 'Graph Attributes': {'num_nodes': "<class 'int'>"}, 'Node Attributes': {}}
        """
        # create undirected edge index by coalescing the directed edges and keep
        # track of the original edge index for the edge attributes
        attr_idx = torch.arange(self.data.num_edges, device=self.data.edge_index.device)
        edge_index, attr_idx = to_undirected(
            self.data.edge_index,
            edge_attr=attr_idx,
            num_nodes=self.data.num_nodes,
            reduce="min",
        )

        data = Data(
            edge_index=EdgeIndex(
                data=edge_index, sparse_size=(self.data.num_nodes, self.data.num_nodes), is_undirected=True
            ),
            num_nodes=self.data.num_nodes,
        )
        # Note that while the torch_geometric.transforms.ToUndirected function would do this automatically,
        # we do it manually since the transform cannot handle numpy arrays as edge attributes.
        # make sure to copy all node and (undirected) edge attributes
        for node_attr in self.node_attrs():
            data[node_attr] = self.data[node_attr]
        for edge_attr in self.edge_attrs():
            if edge_attr != "edge_index":
                data[edge_attr] = _take(self.data[edge_attr], attr_idx)

        return Graph(data, self.mapping)

    def to_weighted_graph(self) -> Graph:
        """Coalesces multi-edges to single-edges with an additional weight attribute.

        If the graph contains multiple edges between the same nodes, this method will coalesce
        them into a single edge with an additional weight attribute called `edge_weight` that
        contains the number of coalesced edges. The method returns a new graph instance with
        the coalesced edges, which is undirected if this graph is undirected.

        Returns:
            Graph: Graph with coalesced edges
        """
        i, w = torch_geometric.utils.coalesce(
            _as_tensor(self.data.edge_index),
            torch.ones(self.data.edge_index.size(1), device=self.data.edge_index.device),
        )
        n = self.data.num_nodes
        edge_index = EdgeIndex(i, sparse_size=(n, n), is_undirected=self.is_undirected())
        return Graph(Data(edge_index=edge_index, edge_weight=w, num_nodes=n), mapping=self.mapping)

    @property
    def device(self) -> torch.device:
        """Return the device on which the graph is stored."""
        return self.data.edge_index.device

    def to(self, device: torch.device) -> Graph:
        """Move all tensors to the given device.

        Args:
            device: torch device to which all tensors shall be moved

        Returns:
            Graph: self
        """
        self._move_data(device)

        self.row = self.row.to(device)
        self.row_ptr = self.row_ptr.to(device)
        self.col = self.col.to(device)
        self.col_ptr = self.col_ptr.to(device)

        return self

    def _move_data(self, device: torch.device) -> None:
        """Move every tensor in `data` to the given device, whatever the name of its attribute."""
        edge_index = self.data.edge_index
        for attr in self.data.keys():
            self.data[attr] = _to_device(self.data[attr], device)
        if isinstance(edge_index, EdgeIndex) and not isinstance(self.data.edge_index, EdgeIndex):
            # in `torch.inference_mode`, PyG returns the moved edge index as a plain tensor
            self.data.edge_index = EdgeIndex(
                self.data.edge_index,
                sparse_size=edge_index.sparse_size(),
                sort_order=edge_index.sort_order,
                is_undirected=edge_index.is_undirected,
            )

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
        ignoring the special `edge_index` attribute.

        Returns:
            list: list of edge attributes, in the order in which they were added
        """
        attrs = []
        # `data.keys()` returns the names in another order in every run
        for k, _ in self.data:
            if k != "edge_index" and k.startswith("edge_"):
                attrs.append(k)
        return attrs

    def _edge_dim(self, name: str) -> int | None:
        """Return the dimension in which an attribute has one entry per stored edge, or None if it has none.

        The size decides, as in PyG, so that this is also a dimension for a node attribute if the graph has
        as many nodes as stored edges.
        """
        value = self.data[name]
        # not `data.num_edges`, because `data` can hold an attribute of this name with another number
        num_edges = self.data.edge_index.size(1)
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

    @property
    def edges(self) -> list:
        """Return all edges in the graph.

        This method returns a list object that contains all edges, where each
        edge is a tuple of two elements. If an IndexMap is used to map node
        indices to string IDs, edges are returned as tuples of string IDs.
        If no mapping is used, edges are returned as tuples of integer indices.

        Returns:
            list: list object yielding all edges using IDs or indices (if no mapping is used)
        """
        edge_list = self.mapping.to_ids(self.data.edge_index.t()).tolist()
        if self.mapping.has_tuple_ids:
            return [tuple(map(tuple, x)) for x in edge_list]
        return list(map(tuple, edge_list))

    def get_successors(self, row_idx: int) -> torch.Tensor:
        """Return a tensor containing the indices of all successor nodes for a given node identified by an index.

        Args:
            row_idx:   Index of node for which predecessors shall be returned.

        Returns:
            tensor: tensor containing indices of all successor nodes of the node indexed by `row_idx`
        """
        if row_idx + 1 < self.row_ptr.size(0):
            row_start = self.row_ptr[row_idx]
            row_end = self.row_ptr[row_idx + 1]
            return self.col[row_start:row_end]
        else:
            return torch.tensor([], device=self.data.edge_index.device)

    def get_predecessors(self, col_idx: int) -> torch.Tensor:
        """Return a tensor containing the indices of all predecessor nodes for a given node identified by an index.

        Args:
            col_idx:   Index of node for which predecessors shall be returned.

        Returns:
            tensor: tensor containing indices of all predecessor nodes of the node indexed by `col_idx`
        """
        if col_idx + 1 < self.col_ptr.size(0):
            col_start = self.col_ptr[col_idx]
            col_end = self.col_ptr[col_idx + 1]
            return self.row[col_start:col_end]
        else:
            return torch.tensor([], device=self.data.edge_index.device)

    def successors(self, node: Union[int, str] | tuple) -> list:
        """Return all successors of a given node.

        This method returns a generator object that yields all successors of a
        given node. If an IndexMap is used, successors are returned
        as string IDs. If no mapping is used, successors are returned as indices.

        Args:
            node:   Index or string ID of node for which successors shall be returned.

        Returns:
            list: list with all successors of the node identified
                by `node` using ID or index (if no mapping is used)
        """
        node_list = self.mapping.to_ids(self.get_successors(self.mapping.to_idx(node))).tolist()  # type: ignore

        if self.mapping.has_tuple_ids:
            return list(map(tuple, node_list))
        return node_list

    def predecessors(self, node: Union[str, int] | tuple) -> list:
        """Return the predecessors of a given node.

        This method returns a generator object that yields all predecessors of a
        given node. If a `node_id` mapping is used, predecessors will be returned
        as string IDs. If no mapping is used, predecessors are returned as indices.

        Args:
            node:   Index or string ID of node for which predecessors shall be returned.

        Returns:
            list: list with all predecessors of the node identified
                by `node` using ID or index (if no mapping is used)
        """
        node_list = self.mapping.to_ids(self.get_predecessors(self.mapping.to_idx(node))).tolist()  # type: ignore

        if self.mapping.has_tuple_ids:
            return list(map(tuple, node_list))
        return node_list

    def is_edge(self, v: Union[str, int], w: Union[str, int]) -> bool:
        """Return whether edge $(v,w)$ exists in the graph.

        If an index to ID mapping is used, nodes are assumed to be string IDs. If no
        mapping is used, nodes are assumed to be integer indices.

        Args:
            v: source node of edge as integer index or string ID
            w: target node of edge as integer index or string ID

        Returns:
            bool: True if edge exists, False otherwise
        """
        row = self.mapping.to_idx(v)
        row_start = self.row_ptr[row]
        row_end = self.row_ptr[row + 1]  # type: ignore[operator]

        return self.mapping.to_idx(w) in self.col[row_start:row_end]

    def sparse_adj_matrix(self, edge_attr: Any = None) -> Any:
        """Return sparse adjacency matrix representation of (weighted) graph.

        Args:
            edge_attr: the edge attribute that shall be used as edge weight

        Returns:
            scipy.sparse.coo_matrix: sparse adjacency matrix representation of graph
        """
        if edge_attr is None:
            return torch_geometric.utils.to_scipy_sparse_matrix(self.data.edge_index.as_tensor(), num_nodes=self.n)
        else:
            return torch_geometric.utils.to_scipy_sparse_matrix(
                self.data.edge_index.as_tensor(), edge_attr=self.data[edge_attr], num_nodes=self.n
            )

    @property
    def in_degrees(self) -> Dict[str, float]:
        """Return unweighted in-degrees of nodes in directed network.

        Returns:
            dict: dictionary containing in-degrees of nodes
        """
        return self.degrees(mode="in")  # type: ignore[return-value]

    @property
    def out_degrees(self) -> Dict[str, float]:
        """Return unweighted out-degrees of nodes in directed network.

        Returns:
            dict: dictionary containing out-degrees of nodes
        """
        return self.degrees(mode="out")  # type: ignore[return-value]

    def degrees(
        self, mode: str = "in", edge_attr: str | None = None, return_tensor: bool = False
    ) -> Union[Dict[str, float], torch.Tensor]:
        """Return (weighted) degrees of nodes.

        Args:
            mode: `in` or `out` to calculate in- or out-degree for
                directed networks, ignored for undirected networks
            edge_attr: Optional numerical edge attribute that will
                be used to compute weighted degrees
            return_tensor: if True the function returns a degree tensor, if False (default)
                a dictionary will be returned that can be indexed by nodes

        Returns:
            dict: dictionary containing node degrees

        Raises:
            ValueError: If the graph is directed and `mode` is neither `in` nor `out`.
        """
        # both modes are the same in an undirected graph, where the mode is ignored
        if mode not in ("in", "out") and self.is_directed():
            raise ValueError(f"mode must be 'in' or 'out', got {mode!r}")

        if mode == "in":
            if not edge_attr:
                d = torch_geometric.utils.degree(self.data.edge_index[1], num_nodes=self.n, dtype=torch.int)
            else:
                edge_weight = getattr(self.data, edge_attr, None)
                d = scatter(edge_weight, self.data.edge_index[1], dim=0, dim_size=self.data.num_nodes, reduce="sum")
        else:
            if not edge_attr:
                d = torch_geometric.utils.degree(self.data.edge_index[0], num_nodes=self.n, dtype=torch.int)
            else:
                edge_weight = getattr(self.data, edge_attr, None)
                d = scatter(edge_weight, self.data.edge_index[0], dim=0, dim_size=self.data.num_nodes, reduce="sum")
        if return_tensor:
            return d
        else:
            return {node: degree.item() for node, degree in zip(self.nodes, d)}

    def transition_probabilities(self, edge_attr: str | None = None) -> torch.Tensor:
        """Compute transition probabilities based on (weighted) outdegrees.

        Args:
            edge_attr: Optional name of numerical edge attribute that will
               be used to calculate weighted out-degrees for the visitation probabilities.

        Returns:
            tensor: Transition probabilities.
        """
        weighted_outdegree = self.degrees(mode="out", edge_attr=edge_attr, return_tensor=True)
        source_ids = self.data.edge_index[0]
        edge_weight = torch.ones(self.data.num_edges, device=self.data.edge_index.device)
        if edge_attr is not None:
            edge_weight = getattr(self.data, edge_attr, None)  # type: ignore[assignment]
        return edge_weight / weighted_outdegree[source_ids]

    def laplacian(self, normalization: Any = None, edge_attr: str | None = None) -> Any:
        """Return Laplacian matrix for a given graph.

        This wrapper method will use [`torch_geometric.utils.get_laplacian`][torch_geometric.utils.get_laplacian]
        to return a Laplacian matrix representation of a given graph. The matrix has one row and one column
        for every node.

        Self-loops are ignored. If `normalization` is "sym" or "rw", a node without outgoing edges has 1 on the
        diagonal. The normalized matrix of `networkx` differs in both points: it keeps self-loops and has 0 on the
        diagonal of such a node. Without normalization, a self-loop does not change the matrix.
        The number of zero eigenvalues of an undirected graph equals its number of connected components only
        for `normalization=None`.

        Args:
            normalization: normalization parameter passed to pyG `get_laplacian`
                function: None, "sym" or "rw"
            edge_attr: optinal name of numerical edge attribute that shall
                be passed to pyG `get_laplacian` function as edge weight

        Returns:
            scipy.sparse.coo_matrix: Laplacian matrix representation of graph
        """
        if edge_attr is None:
            index, weight = torch_geometric.utils.get_laplacian(
                self.data.edge_index.as_tensor(), normalization=normalization, num_nodes=self.n
            )
            return torch_geometric.utils.to_scipy_sparse_matrix(index, weight, num_nodes=self.n)
        else:
            index, weight = torch_geometric.utils.get_laplacian(
                self.data.edge_index.as_tensor(),
                normalization=normalization,
                edge_weight=self.data[edge_attr],
                num_nodes=self.n,
            )
            return torch_geometric.utils.to_scipy_sparse_matrix(index, weight, num_nodes=self.n)

    def __getitem__(self, key: Union[tuple, str]) -> Any:
        """Return node, edge, or graph attribute.

        Args:
            key: name of attribute to be returned
        """
        if not isinstance(key, tuple):
            if key in self.data.keys():
                return self.data[key]
            else:
                raise KeyError(key + " is not a graph attribute")
        elif key[0] in self.node_attrs():
            return self.data[key[0]][self.mapping.to_idx(key[1])]
        elif key[0] in self.edge_attrs():
            return self.data[key[0]][self.edge_to_index[self.mapping.to_idx(key[1]), self.mapping.to_idx(key[2])]]
        else:
            raise KeyError(key[0] + " is not a node or edge attribute")

    def __setitem__(self, key: str, val: torch.Tensor) -> None:
        """Store node, edge, or graph attribute.

        The values of an edge attribute refer to the edges in the order of `edges`, which lists both
        directions of an undirected edge and a self-loop once.

        Args:
            key: name of attribute to be stored
            val: value of attribute
        """
        if not isinstance(key, tuple):
            if key.startswith("node_"):
                if val.size(0) != self.n:
                    raise ValueError("Attribute must have same length as number of nodes")
                self.data[key] = val
            elif key.startswith("edge_"):
                # an undirected edge is stored in both directions, so this is not `m`
                if val.size(0) != self.data.edge_index.size(1):
                    raise ValueError("Attribute must have same length as number of edges")
                self.data[key] = val
            else:
                self.data[key] = val
        elif key[0].startswith("node_"):
            if key[0] not in self.data.keys():
                raise KeyError(
                    "Attribute does not yet exist. Setting the value of a specific node attribute"
                    + "requires that the attribute already exists."
                )
            self.data[key[0]][self.mapping.to_idx(key[1])] = val
        elif key[0].startswith("edge_"):
            if key[0] not in self.data.keys():
                raise KeyError(
                    "Attribute does not yet exist. Setting the value of a specific node attribute"
                    + "requires that the attribute already exists."
                )
            v, w = self.mapping.to_idx(key[1]), self.mapping.to_idx(key[2])
            self.data[key[0]][self.edge_to_index[v, w]] = val
            # an undirected edge is stored in both directions, which share the value
            if self.is_undirected() and (w, v) in self.edge_to_index:
                self.data[key[0]][self.edge_to_index[w, v]] = val
        else:
            raise KeyError("node and edge specific attributes should be prefixed with 'node_' or 'edge_'")

    @property
    def n(self) -> int:
        """Return number of nodes.

        Returns:
            int: number of nodes in the graph
        """
        return self.data.num_nodes

    @property
    def m(self) -> int:
        """Return number of edges.

        Returns the number of edges in the graph. For an undirected graph, the number of
        undirected edges (accounting for self-loops) is returned, i.e. in an undirected
        graph the directed edges (a,b) and (b,a) will be counted only once.

        Returns:
            int: number of edges in the graph
        """
        if self.is_directed():
            return self.data.num_edges
        else:
            num_self_loops = (self.data.edge_index[0] == self.data.edge_index[1]).sum().item()
            num_edges_wo_self_loops = self.data.edge_index.size(1) - int(num_self_loops)
            return int(num_edges_wo_self_loops / 2 + num_self_loops)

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

    def __add__(self, other: Graph, reduce: str = "sum") -> Graph:
        """Combine Graph object with other Graph object.

        The semantics of this operation depends on the optional IndexMap
        of both graphs. If no IndexMap is included, the two underlying data objects
        are concatenated, thus merging edges from both graphs while leaving node indices
        unchanged. If both graphs include IndexMaps that assign node IDs to indices,
        indices will be adjusted, creating a new mapping for the union of node Ids in both graphs.

        Node IDs of graphs to be combined can be disjoint, partly overlapping or non-overlapping.

        The sum of two undirected graphs is undirected. The sum of a directed and an undirected graph is directed
        and has each undirected edge in both directions; a warning says so.

        Args:
            other: Other graph to be combined with this graph
            reduce: Reduction method for node attributes of nodes that are present in both graphs.
                Can be one of "sum", "mean", "mul", "min", "max". Default is "sum".

        Examples:
            Adding two graphs without node IDs:

            >>> import pathpyG as pp
            >>> g1 = pp.Graph.from_edge_index(torch.tensor([[0, 1, 1], [1, 2, 3]]))
            >>> g2 = pp.Graph.from_edge_index(torch.tensor([[0, 2, 3], [3, 2, 1]]))
            >>> print(g1 + g2)
            Directed graph with 4 nodes and 6 edges
            {'Edge Attributes': {}, 'Graph Attributes': {'num_nodes': "<class 'int'>"}, 'Node Attributes': {}}

            Adding two graphs with identical node IDs:

            >>> g1 = pp.Graph.from_edge_list([("a", "b"), ("b", "c")])
            >>> g2 = pp.Graph.from_edge_list([("a", "c"), ("c", "b")])
            >>> print(g1 + g2)
            Directed graph with 3 nodes and 4 edges
            {'Edge Attributes': {}, 'Graph Attributes': {'num_nodes': "<class 'int'>"}, 'Node Attributes': {}}

            Adding two graphs with non-overlapping node IDs:

            >>> g1 = pp.Graph.from_edge_list([("a", "b"), ("b", "c")])
            >>> g2 = pp.Graph.from_edge_list([("c", "d"), ("d", "e")])
            >>> print(g1 + g2)
            Directed graph with 5 nodes and 4 edges
            {'Edge Attributes': {}, 'Graph Attributes': {'num_nodes': "<class 'int'>"}, 'Node Attributes': {}}

            Adding two graphs with partly overlapping node IDs:

            >>> g1 = pp.Graph.from_edge_list([("a", "b"), ("b", "c")])
            >>> g2 = pp.Graph.from_edge_list([("b", "d"), ("d", "e")])
            >>> print(g1 + g2)
            Directed graph with 5 nodes and 4 edges
            {'Edge Attributes': {}, 'Graph Attributes': {'num_nodes': "<class 'int'>"}, 'Node Attributes': {}}
        """
        if self.is_directed() != other.is_directed():
            warnings.warn(
                "The sum of a directed and an undirected graph is directed, and each undirected edge appears in it "
                "in both directions.",
                stacklevel=_stacklevel_of_caller(),
            )
        data, mapping = self._add_data(other, reduce)
        if "time" not in data or not torch.is_tensor(data.time) or data.time.size()[:1] != (data.edge_index.size(1),):
            return Graph(data, mapping=mapping)
        # The sum of temporal graphs has one timestamp per edge. The constructor cannot tell timestamps of edges
        # from values of nodes with the same name, so it gets them under the name of an edge attribute.
        event_time = "edge_time of the sum"
        data[event_time] = data.time
        del data["time"]
        graph = Graph(data, mapping=mapping)
        graph.data.time = graph.data[event_time]
        del graph.data[event_time]
        return graph

    def _add_data(self, other: Graph, reduce: str = "sum") -> tuple[Data, IndexMap]:
        """Combine the data of this graph with that of `other`, remapping node indices to a joint mapping.

        Args:
            other: Other graph to be combined with this graph
            reduce: Reduction method for node attributes of nodes that are present in both graphs.

        Returns:
            The combined `Data` object and the joint `IndexMap`.
        """
        d1 = self.data.clone()
        m1 = self.mapping

        d2 = other.data.clone()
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

    def _summary(self) -> str:
        """Return a one-line summary of the graph, to be overridden by subclasses."""
        if self.is_undirected():
            return "Undirected graph with {0} nodes and {1} edges".format(self.n, self.m)
        return "Directed graph with {0} nodes and {1} edges".format(self.n, self.m)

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
