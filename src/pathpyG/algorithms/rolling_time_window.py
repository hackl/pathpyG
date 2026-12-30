"""Rolling time window analysis of temporal graphs."""

from typing import Iterator

from pathpyG.core.graph import Graph
from pathpyG.core.temporal_graph import TemporalGraph


class RollingTimeWindow:
    """The time-aggregated graphs of a time window that moves over a temporal graph.

    A `for` loop over the object yields one static graph for each position of the window. Each graph is what
    [`get_window`][pathpyG.TemporalGraph.get_window] followed by
    [`to_time_aggregated_graph`][pathpyG.TemporalGraph.to_time_aggregated_graph] returns: it has all nodes of the
    temporal graph, one edge for each pair of nodes with an event in the window, and the number of these events in the
    edge attribute `edge_count`. A window without events gives a graph with all nodes and no edges.

    The first window starts at the first event. The start then moves by `step_size`, and the last window starts no
    later than the last event. A temporal graph without events gives no window.

    Every loop starts at the first window, so the object can be used in several loops, also nested ones. Use
    `it = iter(windows)` for one pass that goes on where it stopped, for example after a `break`.

    A loop reads the times of the first and the last event when it starts, and each window has the events that the
    temporal graph holds when the window is reached.

    Attributes:
        graph (TemporalGraph): The temporal graph.
        window_size (int | float): The width of the window.
        step_size (int | float): The time by which the start of the window moves.
        return_window (bool): Whether a loop also yields the start and the end of each window.
        edge_reduce (dict): The rules that combine the values of event attributes, empty if there are none.
    """

    def __init__(
        self,
        graph: TemporalGraph,
        window_size: int | float,
        *,
        step_size: int | float = 1,
        return_window: bool = False,
        edge_reduce: dict[str, str] | None = None,
    ) -> None:
        """Initialize a rolling time window over a temporal graph.

        The attributes of the events, whose names have the prefix `edge_`, are left out of every window, unless
        `edge_reduce` has a rule for them. One warning names them here, and the loops do not repeat it. The timestamps
        `edge_time` are left out without a warning.

        Args:
            graph: The temporal graph.
            window_size: The width of the window in units of time. A window has the events from its start up to, but
                not including, its end.
            step_size: The time by which the start of the window moves from one window to the next.
            return_window: Whether to yield a tuple of the graph and the window `(start, end)` instead of the graph.
            edge_reduce: Dictionary from the name of an event attribute to the rule that combines the values of the
                events of a pair of nodes in a window, as in `to_time_aggregated_graph`.

        Raises:
            TypeError: If `graph` is no temporal graph, or if `edge_reduce` is not a dictionary.
            KeyError: If `edge_reduce` has a rule for a name that is no attribute with one value per event.
            ValueError: If `window_size` or `step_size` is not positive. If a rule is unknown or does not fit the
                values. Also if the events have an attribute `edge_count` already and there is no rule for it.

        Examples:
            >>> import pathpyG as pp
            >>> t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 2), ("b", "c", 5), ("c", "a", 6)])
            >>> windows = pp.algorithms.RollingTimeWindow(t, 3, step_size=2, return_window=True)
            >>> for g, (start, end) in windows:
            ...     print(start, end, g.edges, g["edge_count"].tolist())
            1 4 [('a', 'b')] [2]
            3 6 [('b', 'c')] [1]
            5 8 [('b', 'c'), ('c', 'a')] [1, 1]

            Stop at a window and go on later:

            >>> it = iter(windows)
            >>> for g, (start, end) in it:
            ...     if g.is_edge("b", "c"):
            ...         break
            >>> [window for _, window in it]
            [(5, 8)]
        """
        if not isinstance(graph, TemporalGraph):
            raise TypeError(
                f"RollingTimeWindow needs a TemporalGraph, whose events have times, and not a {type(graph).__name__}."
            )
        for name, size in (("window_size", window_size), ("step_size", step_size)):
            # written like this, the check also refuses NaN
            if not size > 0:
                raise ValueError(f"{name} must be a positive number, got {size}.")
        self.graph = graph
        self.window_size = window_size
        self.step_size = step_size
        self.return_window = return_window
        self.edge_reduce = graph._check_rules_of_aggregation(edge_reduce)
        graph._warn_about_left_out_values(self.edge_reduce, "RollingTimeWindow(t, window_size, {})")

    def __iter__(self) -> Iterator[Graph | tuple[Graph, tuple[int | float, int | float]]]:
        """Return a new iterator that starts at the first window.

        Yields:
            The time-aggregated graph of each window, or a tuple of the graph and the window `(start, end)` if
            `return_window` is set.
        """
        if self.graph.num_events == 0:
            return
        start, last = self.graph.start_time, self.graph.end_time
        while start <= last:
            end = start + self.window_size
            window = self.graph.get_window(start, end)  # type: ignore[arg-type]  # the limits can be decimal numbers
            # the constructor has warned about the attributes that are left out
            graph = window._aggregate_events(self.edge_reduce, warn=False)
            yield (graph, (start, end)) if self.return_window else graph
            start += self.step_size
