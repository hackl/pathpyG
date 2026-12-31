"""Event graph representation of a temporal graph and related operations."""

from __future__ import annotations

import logging
import math
from typing import Any, Tuple, Union

import numpy as np
import torch
from torch_geometric import EdgeIndex
from torch_geometric.data import Data
from torch_geometric.utils import cumsum

from pathpyG.core.graph import Graph
from pathpyG.core.index_map import IndexMap
from pathpyG.core.temporal_graph import TemporalGraph, _is_in_time_order, _select

logger = logging.getLogger(__name__)


def _copy_attr(value: Any) -> Any:
    """Return an independent copy of an attribute value, leaving immutable values as they are."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _latest_continuation(time: torch.Tensor, delta: float | int) -> torch.Tensor:
    """Return the latest timestamp at which an event at each of the given times can be continued.

    The result has the type of `time`, so that no precision is lost for large timestamps, such as
    Unix time. The rounding errors of decimal timestamps are tolerated: an event at time 0.8 continues
    an event at time 0.7 for `delta=0.1`, although `0.7 + 0.1 < 0.8` in floating-point arithmetic.

    Args:
        time: Timestamps of the events to continue.
        delta: Maximum time difference between an event and its continuation.
    """
    if time.numel() == 0:
        return time
    if time.is_floating_point():
        tolerance = 2 * torch.finfo(time.dtype).eps * (time.abs() + abs(delta))
        return time + delta + tolerance
    # The difference of integers is an integer, so the decimals of `delta` do not matter. The limit
    # keeps an infinite `delta`, which connects all events, in the range of the timestamps.
    limit = torch.iinfo(time.dtype).max - int(time.max())
    return time + math.floor(min(delta, limit))


class EventGraph(Graph):
    """A directed acyclic graph whose nodes are time-stamped events.

    Each event is a temporal edge of an underlying temporal graph. The `node_sequence`
    node attribute of shape `(num_events, 2)` holds the source and target first-order
    node of each event, and `node_time` holds its timestamp.
    """

    # The event graph manages the first-order edge of each event itself.
    _internal_node_attrs: frozenset[str] = frozenset({"node_sequence"})

    # Attributes that are constructed explicitly when lifting a temporal graph and that
    # must therefore not be overwritten by propagated attributes.
    _RESERVED_ATTRS = frozenset({"edge_index", "num_nodes", "node_sequence", "node_time"})

    def __init__(
        self,
        data: Data,
        delta: int,
        first_order_mapping: IndexMap | None = None,
        n_first_order: int | None = None,
        mapping: IndexMap | None = None,
    ) -> None:
        """Create an EventGraph from a `Data` object carrying per-event `node_time`."""
        if "node_time" not in data:
            raise ValueError("EventGraph requires a per-event `node_time` node attribute.")

        super().__init__(data, mapping=mapping)

        self.delta = delta
        self.first_order_mapping = first_order_mapping if first_order_mapping is not None else IndexMap()
        if n_first_order is not None:
            self._n_first_order = int(n_first_order)
        else:
            self._n_first_order = int(self.data.node_sequence.max().item()) + 1

        ei = self.data.edge_index
        self.data.edge_delta = self.data.node_time[ei[1]] - self.data.node_time[ei[0]]

        self._temporal_graph: TemporalGraph | None = None
        # whether `node_weight` holds the weights that the events had in a temporal graph
        self._has_event_weights = False

    @staticmethod
    def build_edge_index(temporal_graph: TemporalGraph, delta: float | int = 1):
        """Build the event-graph edge index by lifting a temporal graph to second order.

        Each temporal edge of `temporal_graph` becomes an event (node); two events are
        connected when the second can continue the first within the time window `delta`.

        Args:
            temporal_graph: Temporal graph to lift.
            delta: Maximum time difference between events to consider them connected.

        Returns:
            Edge index of the second-order temporal event graph. Its edges are ordered by the time of
            the first event, then by the index of the first and of the second event.

        Raises:
            ValueError: If the number of nodes times the number of timestamps exceeds the range of int64.
        """
        edge_index, time = temporal_graph.data.edge_index, temporal_graph.data.edge_time
        if isinstance(edge_index, EdgeIndex):
            edge_index = edge_index.as_tensor()
        num_events, device = edge_index.size(1), edge_index.device
        if num_events == 0 or delta <= 0:
            # A continuation takes place strictly later than the event it continues.
            return torch.empty((2, 0), dtype=torch.long, device=device)
        if not time.is_floating_point():
            time = time.long()

        # Replace the timestamps by their ranks. An event of rank r can be continued by the events with
        # a rank from r + 1 up to, but not including, `window_end[r]`.
        unique_time, rank = torch.unique(time, sorted=True, return_inverse=True)
        window_end = torch.searchsorted(unique_time, _latest_continuation(unique_time, delta), right=True)

        # Sort the events by source node and time, using a single integer as sort key. The possible
        # continuations of an event then form one block, whose bounds are found by binary search.
        source, target = edge_index[0], edge_index[1]
        num_ranks = unique_time.numel() + 1
        if (int(edge_index.max()) + 1) * num_ranks > torch.iinfo(torch.long).max:
            raise ValueError(
                "the temporal graph has too many nodes and timestamps to build its event graph "
                f"({unique_time.numel()} distinct timestamps)"
            )
        key, by_source_and_time = torch.sort(source * num_ranks + rank, stable=True)
        block_start = torch.searchsorted(key, target * num_ranks + rank + 1)
        block_end = torch.searchsorted(key, target * num_ranks + window_end[rank])
        num_continuations = block_end - block_start

        # Expand the blocks to one pair (event, continuation) per edge of the event graph.
        event = torch.arange(num_events, device=device).repeat_interleave(num_continuations)
        offset = torch.arange(event.numel(), device=device) - cumsum(num_continuations)[event]
        continuation = by_source_and_time[block_start[event] + offset]

        if bool((rank[1:] < rank[:-1]).any()):
            # The events are not stored in temporal order, for example after new timestamps were written
            # into the data object, so neither are the pairs found above.
            position = torch.empty_like(rank)
            position[torch.argsort(rank, stable=True)] = torch.arange(num_events, device=device)
            order = torch.argsort(continuation, stable=True)
            order = order[torch.argsort(position[event[order]], stable=True)]
            event, continuation = event[order], continuation[order]
        return torch.stack([event, continuation])

    @staticmethod
    def lift_attrs(temporal_graph: TemporalGraph) -> dict[str, Any]:
        """Map the attributes of a temporal graph to attributes of the lifted event graph.

        Since every temporal edge becomes an event, edge attributes of the temporal graph
        become node attributes of the event graph and are renamed from `edge_x` to `node_x`
        accordingly. Node attributes refer to first-order nodes, which have no counterpart
        among the events, so they are dropped. Graph attributes are kept unchanged.

        Attributes that are constructed explicitly while lifting (`edge_index`, `num_nodes`,
        `node_sequence` and the timestamps in `edge_time`) are excluded.

        Args:
            temporal_graph: Temporal graph whose attributes shall be lifted.

        Returns:
            dict: mapping from attribute names in the event graph to their values.
        """
        attrs: dict[str, Any] = {}
        # `data.keys()` returns the names in another order in every run
        for key, _ in temporal_graph.data:
            if key in EventGraph._RESERVED_ATTRS or key == "edge_time":
                continue
            if key.startswith("node_"):
                # attributes of first-order nodes have no counterpart in the event graph
                continue
            if key.startswith("edge_"):
                event_key = "node_" + key[len("edge_") :]
                if event_key in EventGraph._RESERVED_ATTRS:
                    raise ValueError(f"edge attribute '{key}' would be lifted to reserved attribute '{event_key}'")
                attrs[event_key] = _copy_attr(temporal_graph.data[key])
            else:
                # graph-level attributes are kept as they are
                attrs[key] = _copy_attr(temporal_graph.data[key])
        return attrs

    @classmethod
    def from_temporal_graph(cls, temporal_graph: TemporalGraph, delta: int = 1) -> "EventGraph":
        """Build an EventGraph from a temporal graph by lifting its edges into events.

        Attributes of the temporal graph are propagated to the event graph as described in
        [`lift_attrs`][pathpyG.core.event_graph.EventGraph.lift_attrs]. The events are numbered in
        the order of their timestamps. This differs from the order in which `temporal_graph` stores them after
        new timestamps were written into its `data`. Values with one entry per event follow their
        events: attributes with the prefix `edge_`, and attributes that the constructor of the temporal graph
        took for values of the events, such as `weight`. Any other attribute without a prefix belongs to
        the graph and is copied unchanged.
        """
        temporal_graph = temporal_graph._in_time_order()
        ho_index = cls.build_edge_index(temporal_graph, delta)
        m = temporal_graph.data.edge_time.size(0)  # number of events (== number of first-order edges)
        node_sequence = temporal_graph.data.edge_index.as_tensor().t().contiguous()  # [m, 2]
        node_time = temporal_graph.data.edge_time.clone()  # [m]

        # Build an event mapping with IDs of the form "a->b@t" for each edge node
        node_ids = {i: temporal_graph.mapping.to_id(i) for i in torch.unique(node_sequence).tolist()}
        event_ids = [f"{node_ids[u]}->{node_ids[v]}@{t}" for (u, v), t in zip(node_sequence.tolist(), node_time.tolist())]
        mapping = IndexMap(event_ids)

        data = Data(
            edge_index=ho_index,
            num_nodes=m,
            node_sequence=node_sequence,
            node_time=node_time,
        )
        for key, value in cls.lift_attrs(temporal_graph).items():
            data[key] = value

        event_graph = cls(
            data,
            delta=delta,
            first_order_mapping=temporal_graph.mapping,
            n_first_order=temporal_graph.n,
            mapping=mapping,
        )

        # Attach a clone of the temporal graph since we already have it
        clone = TemporalGraph(temporal_graph.data.clone(), mapping=temporal_graph.mapping)
        for key, value in temporal_graph.data:
            # the clone of a window has to know as well which values belong to the whole graph
            clone._take_over_notes(key, temporal_graph, value)
        event_graph._temporal_graph = clone
        event_graph._has_event_weights = "edge_weight" in temporal_graph.data

        return event_graph

    def _summary(self) -> str:
        """Return a one-line summary of the event graph."""
        return "Event Graph (delta={0}) with {1} first-order nodes, {2} events and {3} edges in [{4}, {5}]".format(
            self.delta,
            self.n_first_order,
            self.num_events,
            self.m,
            self.start_time,
            self.end_time,
        )

    def __len__(self):
        """Return the number of events in the graph."""
        return self.n

    def to(self, device: torch.device | str) -> "EventGraph":
        """Move the event graph and its underlying temporal graph to the given device."""
        super().to(device)
        self.data.node_sequence = self.data.node_sequence.to(device)
        if self._temporal_graph is not None:
            self._temporal_graph.to(device)
        return self

    def to_temporal_graph(self) -> TemporalGraph:
        """Return the underlying temporal graph, reconstructing it if necessary."""
        if self._temporal_graph is None:
            self._temporal_graph = self._build_temporal_graph()
        return self._temporal_graph

    def _build_temporal_graph(self, **edge_attrs: Any) -> TemporalGraph:
        """Return a new temporal graph of the events that this event graph holds, sorted by time.

        `to_temporal_graph` returns an object that the caller can change, so code that combines the events with the
        edges of this graph takes them from here.

        Args:
            edge_attrs: Edge attributes with one value per event, in the order of the events of this graph.
        """
        return TemporalGraph(
            Data(
                edge_index=self.data.node_sequence.t().contiguous(),  # [2, num_events]
                edge_time=self.data.node_time.clone(),
                num_nodes=self.n_first_order,
                **edge_attrs,
            ),
            mapping=self.first_order_mapping,
        )

    def _event_weights(self) -> dict[str, Any]:
        """Return the weights that the events had in a temporal graph as an edge attribute, or nothing.

        Any other attribute with the name `node_weight` does not count as weights of the events.
        """
        has_weights = self.__dict__.get("_has_event_weights")
        if has_weights is None:
            # an event graph that was pickled by an earlier version, which took the weights from the temporal graph
            has_weights = self._temporal_graph is not None and "edge_weight" in self._temporal_graph.data
        return {"edge_weight": self.data["node_weight"]} if has_weights and "node_weight" in self.data else {}

    def _edge_index_in_time_order(self) -> torch.Tensor:
        """Return the edge index for the events as `to_temporal_graph` numbers them, by their timestamps.

        The events of an event graph that is constructed from a `Data` object can have any order.
        """
        edge_index, time = self.data.edge_index.as_tensor(), self.data.node_time
        if _is_in_time_order(time):
            return edge_index
        position = edge_index.new_empty(self.n)
        position[torch.argsort(time, stable=True)] = torch.arange(self.n, device=position.device)
        return position[edge_index]

    @property
    def n_first_order(self) -> int:
        """Number of distinct first-order nodes underlying the events."""
        return self._n_first_order

    @property
    def num_events(self) -> int:
        """Number of events (nodes) in the event graph."""
        return self.n

    @property
    def start_time(self) -> Union[int, float]:
        """Return the timestamp of the first event in the event graph."""
        return self.data.node_time.min().item()

    @property
    def end_time(self) -> Union[int, float]:
        """Return the timestamp of the last event in the event graph."""
        return self.data.node_time.max().item()

    def event_time(self, i: int) -> int:
        """Return the timestamp of the i-th event."""
        return self.data.node_time[i].item()

    def edge_delta_map(self) -> dict[tuple[int, int], int]:
        """Return a mapping from each transition edge (src, dst) to its time delta."""
        return {
            tuple(c): d
            for c, d in zip(
                self.data.edge_index.as_tensor().t().tolist(),
                self.data.edge_delta.tolist(),
            )
        }

    def shortest_paths(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return first-order shortest-path distances and predecessors respecting delta."""
        from pathpyG.algorithms.temporal import temporal_shortest_paths

        return temporal_shortest_paths(temporal_graph=None, delta=self.delta, event_graph=self)

    def reduce_delta(self, decrement: int = 1) -> "EventGraph":
        """Return a new EventGraph with a reduced time window `delta - decrement`.

        The events are unchanged, so node and graph attributes are carried over as they are,
        while edge attributes are restricted to the edges that remain for the smaller `delta`.
        """
        new_delta = self.delta - decrement
        if new_delta < 0:
            raise ValueError(f"decrement={decrement} exceeds current delta={self.delta}")

        ei = self.data.edge_index
        mask = self.data.node_time[ei[1]] <= _latest_continuation(self.data.node_time[ei[0]], new_delta)
        new_edge_index = ei[:, mask].contiguous()

        data = Data(
            edge_index=new_edge_index,
            num_nodes=self.n,
            node_sequence=self.data.node_sequence.clone(),
            node_time=self.data.node_time.clone(),
        )
        for key, _ in self.data:
            if key in self._RESERVED_ATTRS:
                continue
            if key.startswith("edge_"):
                data[key] = _select(self.data[key], mask)
            else:
                data[key] = _copy_attr(self.data[key])

        return EventGraph(
            data,
            delta=new_delta,
            first_order_mapping=self.first_order_mapping,
            n_first_order=self.n_first_order,
            mapping=self.mapping,
        )
