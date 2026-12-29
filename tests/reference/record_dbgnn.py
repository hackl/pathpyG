"""Record the inputs and outputs of the De Bruijn graph neural network in recorded/dbgnn.json.

Run from the root of the repository: `.venv/bin/python -m tests.reference.record_dbgnn`
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from . import adapter_dbgnn, oracle_dbgnn, zoo
from .oracle_dbgnn import WalksSpec

FILE = Path(__file__).parent / "recorded" / "dbgnn.json"

ORDERS = (1, 2, 3, 4)
MAPPINGS = ("last", "first", "both")
HIDDEN_DIMS = [5, 4, 3]
NUM_CLASSES = 2

#: Self-loops (a, a), a path that repeats (a, a, a), a fractional weight, and an isolated last node f.
SIX_NODES = WalksSpec(
    "six_nodes",
    tuple("abcdef"),
    (
        (tuple("abcde"), 2.0),
        (tuple("aaaab"), 1.0),
        (tuple("ecdbc"), 0.5),
        (tuple("bcdea"), 3.0),
        (tuple("de"), 1.0),
    ),
)

#: The recorded inputs with their delta (None for walks).
INPUTS: tuple[tuple[WalksSpec | zoo.TemporalSpec, float | None], ...] = (
    (SIX_NODES, None),
    (zoo.by_name("t_toy"), 3),
)


def describe_input(spec: WalksSpec | zoo.TemporalSpec, delta: float | None) -> dict[str, Any]:
    """Return the input itself as plain data."""
    if isinstance(spec, WalksSpec):
        return {"nodes": list(spec.nodes), "walks": [{"path": list(path), "weight": w} for path, w in spec.walks]}
    return {
        "nodes": list(spec.nodes),
        "events": [list(event) for event in spec.events],
        "directed": spec.directed,
        "delta": delta,
    }


def results(spec: WalksSpec | zoo.TemporalSpec, delta: float | None, order: int) -> dict[str, Any]:
    """Return what pathpyG gives for one input and one order."""
    inputs = adapter_dbgnn.dbgnn_inputs(spec, order, delta)
    feature_order = oracle_dbgnn.de_bruijn_nodes(spec, order, delta)
    layout = oracle_dbgnn.parameter_layout(len(spec.nodes), len(feature_order), HIDDEN_DIMS, NUM_CLASSES)
    parameters = oracle_dbgnn.parameter_values([entry["shape"] for entry in layout])
    result = {
        key: inputs[key]
        for key in ("edges", "weights", "higher_order_nodes", "higher_order_edges", "higher_order_weights")
    }
    result["parameters"] = layout
    result["bipartite_edges"], result["output"] = {}, {}
    for mapping in MAPPINGS:
        result["bipartite_edges"][mapping] = adapter_dbgnn.dbgnn_inputs(spec, order, delta, mapping)["bipartite_edges"]
        output = adapter_dbgnn.dbgnn_output(
            spec, order, delta, mapping, HIDDEN_DIMS, NUM_CLASSES, parameters, feature_order
        )
        # 12 decimals hide the last bits, which depend on the processor
        result["output"][mapping] = [[round(number, 12) for number in output[node]] for node in spec.nodes]
    return result


def origin() -> str:
    """Return the version and the commit of the library that is being recorded."""
    root = Path(__file__).parents[2]

    def git(*arguments: str) -> str:
        return subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True, text=True).stdout.strip()

    version = re.search(r'^version = "(.+)"$', (root / "pyproject.toml").read_text(encoding="utf-8"), re.MULTILINE)
    changed = " with uncommitted changes in src" if git("status", "--porcelain", "--", "src") else ""
    return f"recorded from pathpyG {version.group(1)}, commit {git('rev-parse', '--short=8', 'HEAD')}{changed}"


def main() -> None:
    """Write the file."""
    recorded = {
        "origin": origin(),
        "confirmed_by": {
            "edges, weights, higher_order_nodes, higher_order_edges, higher_order_weights": "brute force",
            "bipartite_edges": "brute force",
            "parameters": "formula",
            "output": "formula, computed with numpy",
            "the index order of higher_order_nodes, and the order of the edges": "recorded",
        },
        "conventions": {
            "edges": "pairs [source, target] of positions in the list of nodes of the input",
            "higher_order_edges": "pairs [source, target] of positions in higher_order_nodes",
            "bipartite_edges": "pairs [position in higher_order_nodes, position in nodes]",
            "output": "one row per node of the input, one column per class; evaluation mode, no final activation",
        },
        "network": {
            "layer_widths": HIDDEN_DIMS,
            "classes": NUM_CLASSES,
            "features": "one-hot at both orders, numbered as in nodes and higher_order_nodes",
            "parameter_formula": oracle_dbgnn.PARAMETER_FORMULA,
            "precision": "float64",
        },
        "inputs": {
            spec.name: {
                **describe_input(spec, delta),
                "orders": {str(order): results(spec, delta, order) for order in ORDERS},
            }
            for spec, delta in INPUTS
        },
    }
    FILE.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
