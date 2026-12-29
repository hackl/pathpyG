"""The graph zoo: small graphs and temporal graphs as plain data.

Nothing here imports pathpyG. An entry names every node in index order, so isolated nodes and
their position are part of the entry. An undirected edge or contact is listed once.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class GraphSpec:
    """A static graph: all node IDs in index order and the edges as pairs of IDs."""

    name: str
    nodes: tuple[Any, ...]
    edges: tuple[tuple[Any, Any], ...]
    directed: bool

    @property
    def has_self_loops(self) -> bool:
        """Whether an edge connects a node with itself."""
        return any(u == v for u, v in self.edges)

    @property
    def has_parallel_edges(self) -> bool:
        """Whether two edges connect the same pair of nodes (in the same direction, if directed)."""
        keys = self.edges if self.directed else tuple(tuple(sorted(e, key=repr)) for e in self.edges)
        return any(count > 1 for count in Counter(keys).values())

    @property
    def is_simple(self) -> bool:
        """Whether the graph has neither self-loops nor parallel edges."""
        return not self.has_self_loops and not self.has_parallel_edges

    def __str__(self) -> str:
        """Return the name, which pytest shows as the ID of a test case."""
        return self.name


@dataclass(frozen=True)
class TemporalSpec:
    """A temporal graph: all node IDs in index order and the events as (source, target, time)."""

    name: str
    nodes: tuple[Any, ...]
    events: tuple[tuple[Any, Any, float], ...]
    directed: bool

    @property
    def has_duplicate_events(self) -> bool:
        """Whether the same event (source, target, time) occurs more than once."""
        return any(count > 1 for count in Counter(self.events).values())

    def __str__(self) -> str:
        """Return the name, which pytest shows as the ID of a test case."""
        return self.name


def _both(name: str, nodes: str | tuple, edges: Iterable[tuple]) -> list[GraphSpec]:
    """Return the directed and the undirected graph with the same nodes and edge list."""
    nodes, edges = tuple(nodes), tuple(edges)
    return [GraphSpec(f"{name}_d", nodes, edges, True), GraphSpec(f"{name}_u", nodes, edges, False)]


_TOY_EDGES = (
    ("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "g"), ("g", "d"), ("d", "f"), ("b", "d"),
)  # fmt: skip

STATIC: tuple[GraphSpec, ...] = (
    *_both("empty", "", []),
    *_both("one_node", "a", []),
    *_both("two_isolated", "ab", []),
    *_both("edge", "ab", [("a", "b")]),
    *_both("path3", "abc", [("a", "b"), ("b", "c")]),
    *_both("triangle", "abc", [("a", "b"), ("b", "c"), ("c", "a")]),
    *_both("star", "cwxyz", [("c", "w"), ("c", "x"), ("c", "y"), ("c", "z")]),
    # two shortest paths from a to d
    *_both("diamond", "abcd", [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]),
    *_both("complete4", "abcd", [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "d")]),
    # the isolated node has the last index, the case in which sizes taken from the edges are wrong
    *_both("isolated_last", "abcd", [("a", "b"), ("b", "c")]),
    *_both("isolated_first", "abcd", [("b", "c"), ("c", "d")]),
    *_both("two_components", "abcde", [("a", "b"), ("b", "c"), ("d", "e")]),
    *_both("self_loop", "abc", [("a", "a"), ("a", "b"), ("b", "c")]),
    *_both("parallel", "abc", [("a", "b"), ("a", "b"), ("b", "c")]),
    *_both("toy", "abcdefg", _TOY_EDGES),
    # integer IDs that differ from the node indices
    *_both("int_ids", (10, 20, 30, 40), [(10, 20), (20, 30), (30, 40), (10, 30)]),
    # directed only
    GraphSpec("bidirectional_d", tuple("abc"), (("a", "b"), ("b", "a"), ("b", "c")), True),
    # weakly connected, not strongly connected, no directed cycle
    GraphSpec("two_sources_d", tuple("abc"), (("a", "b"), ("c", "b")), True),
    # a directed cycle with a tail, so that the strongly connected components differ in size
    GraphSpec("cycle_tail_d", tuple("abcd"), (("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")), True),
)

TEMPORAL: tuple[TemporalSpec, ...] = (
    TemporalSpec("t_one_event", tuple("ab"), (("a", "b", 1),), True),
    TemporalSpec("t_chain", tuple("abcd"), (("a", "b", 1), ("b", "c", 2), ("c", "d", 3)), True),
    # the second event follows only if delta is at least 4
    TemporalSpec("t_gap", tuple("abc"), (("a", "b", 1), ("b", "c", 5)), True),
    # events at the same time do not follow each other
    TemporalSpec("t_same_time", tuple("abc"), (("a", "b", 1), ("b", "c", 1), ("c", "a", 2)), True),
    TemporalSpec(
        "t_branch",
        tuple("abcde"),
        (("a", "b", 1), ("b", "c", 2), ("b", "d", 2), ("c", "e", 3), ("d", "e", 3)),
        True,
    ),
    # a walk passes the nodes a and b more than once
    TemporalSpec("t_revisit", tuple("abc"), (("a", "b", 1), ("b", "a", 2), ("a", "b", 3), ("b", "c", 4)), True),
    TemporalSpec("t_self_loop", tuple("abc"), (("a", "a", 1), ("a", "b", 2), ("b", "c", 3)), True),
    TemporalSpec("t_duplicate", tuple("abc"), (("a", "b", 1), ("a", "b", 1), ("b", "c", 2)), True),
    TemporalSpec("t_float_times", tuple("abc"), (("a", "b", 0.5), ("b", "c", 1.25), ("c", "a", 2.0)), True),
    # an integer first time stamp followed by decimal ones
    TemporalSpec("t_int_then_float", tuple("abc"), (("a", "b", 1), ("b", "c", 1.5), ("c", "a", 2.5)), True),
    TemporalSpec("t_isolated_last", tuple("abcd"), (("a", "b", 1), ("b", "c", 2)), True),
    # the events are not given in the order of their time stamps
    TemporalSpec("t_unsorted", tuple("abcd"), (("c", "d", 3), ("a", "b", 1), ("b", "c", 2)), True),
    # the example of the documentation
    TemporalSpec(
        "t_toy",
        tuple("abcd"),
        (("b", "c", 2), ("a", "b", 1), ("c", "d", 3), ("d", "a", 4), ("b", "d", 2), ("d", "a", 6), ("a", "b", 7)),
        True,
    ),
    TemporalSpec(
        "t_dense",
        tuple("abcde"),
        (
            ("a", "b", 1),
            ("c", "d", 1),
            ("b", "c", 2),
            ("d", "e", 2),
            ("b", "e", 3),
            ("c", "a", 3),
            ("e", "a", 4),
            ("a", "c", 4),
            ("c", "b", 5),
            ("a", "d", 5),
            ("d", "b", 6),
            ("b", "a", 7),
            ("e", "c", 7),
            ("c", "e", 8),
            ("a", "e", 9),
            ("e", "d", 9),
            ("d", "a", 10),
            ("b", "d", 11),
            ("d", "c", 12),
            ("c", "a", 12),
        ),
        True,
    ),  # fmt: skip
    TemporalSpec("t_chain_u", tuple("abcd"), (("a", "b", 1), ("b", "c", 2), ("c", "d", 3)), False),
    TemporalSpec(
        "t_toy_u",
        tuple("abcd"),
        (("b", "c", 2), ("a", "b", 1), ("c", "d", 3), ("d", "a", 4), ("b", "d", 2), ("d", "a", 6), ("a", "b", 7)),
        False,
    ),
)


def static(
    *,
    directed: bool | None = None,
    simple: bool | None = None,
    self_loops: bool | None = None,
    parallel_edges: bool | None = None,
    min_nodes: int = 0,
    min_edges: int = 0,
) -> list[GraphSpec]:
    """Return the static zoo entries that match every given property."""
    return [
        spec
        for spec in STATIC
        if (directed is None or spec.directed == directed)
        and (simple is None or spec.is_simple == simple)
        and (self_loops is None or spec.has_self_loops == self_loops)
        and (parallel_edges is None or spec.has_parallel_edges == parallel_edges)
        and len(spec.nodes) >= min_nodes
        and len(spec.edges) >= min_edges
    ]


def temporal(*, directed: bool | None = None, duplicates: bool | None = None) -> list[TemporalSpec]:
    """Return the temporal zoo entries that match every given property."""
    return [
        spec
        for spec in TEMPORAL
        if (directed is None or spec.directed == directed)
        and (duplicates is None or spec.has_duplicate_events == duplicates)
    ]


def by_name(name: str) -> GraphSpec | TemporalSpec:
    """Return the zoo entry with the given name."""
    for spec in (*STATIC, *TEMPORAL):
        if spec.name == name:
            return spec
    raise KeyError(name)
