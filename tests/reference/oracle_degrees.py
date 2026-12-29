"""Degrees of the zoo graphs, counted from the edge list. Origin of every value: brute force."""

from __future__ import annotations

from typing import Any

from .zoo import GraphSpec


def degrees(spec: GraphSpec, mode: str) -> dict[Any, int]:
    """Count the edges at every node.

    Directed: the edges that end at the node (`mode="in"`) or start at it (`mode="out"`).
    Undirected: the edges at the node, each parallel edge counted, and a self-loop counted once.
    Counting a self-loop once is the convention pathpyG has today; networkx counts it twice.
    """
    count = {node: 0 for node in spec.nodes}
    for source, target in spec.edges:
        if spec.directed:
            count[target if mode == "in" else source] += 1
        else:
            count[source] += 1
            if source != target:
                count[target] += 1
    return count
