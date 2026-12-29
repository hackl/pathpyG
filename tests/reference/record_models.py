"""Record the results of the multi-order models of the data in `docs/data`.

Run from the root of the repository:

    .venv/bin/python -m tests.reference.record_models

Before anything is written, the oracles compute the same results from the data files, and the script
stops if one of them disagrees. Every recorded value is therefore confirmed as well.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import adapter_models, oracle_models
from .checks import assert_same

DATA_FOLDER = Path(__file__).parents[2] / "docs" / "data"
RECORDED = Path(__file__).parent / "recorded" / "models.json"
RECORDED_FROM = "recorded from pathpyG 0.3.1, commit 146c2dbd"
CONFIRMED_BY = {
    "graph per order": "brute force",
    "total weight of the observations": "brute force",
    "likelihood (log)": "formula",
    "evidence (log)": "formula",
    "free parameters": "formula",
    "free parameters, normalized per first node": "formula",
    "selected order": "formula",
}
#: Path weights are kept in single precision, and the relative error of a transition frequency of
#: about 1e-7 carries over to the likelihood. The models of temporal graphs use double precision.
TOLERANCE = {"walks": 1e-6, "events": 1e-9}


@dataclass(frozen=True)
class DataFile:
    """A data file and the model that is built from it; `delta` is None for a file of walks."""

    name: str
    max_order: int
    delta: int | None = None
    header: bool = False

    @property
    def path(self) -> Path:
        """The path of the file."""
        return DATA_FOLDER / self.name

    @property
    def tolerance(self) -> float:
        """The tolerance for floating-point results."""
        return TOLERANCE["walks" if self.delta is None else "events"]

    def __str__(self) -> str:
        """Return the name of the file."""
        return self.name


# delta: that of the benchmarks for the last three files, and that of the tutorial on higher-order models for the ants
DATA_FILES = (
    DataFile("tube_paths_train.ngram", max_order=5),
    DataFile("ants_1_1.tedges", max_order=4, delta=30),
    DataFile("temporal_clusters.tedges", max_order=5, delta=1, header=True),
    DataFile("manufacturing_email.tedges", max_order=3, delta=3600),
    DataFile("sociopatterns_highschool_2013.tedges", max_order=3, delta=900),
)


def summary(results: dict[str, Any]) -> dict[str, Any]:
    """Replace the layers by their size, their total weight and checksums over all their edges."""
    layers = []
    for order, layer in sorted(results["graph per order"].items()):
        entry = {
            "order": order,
            "nodes": len(layer["nodes"]),
            "edges": len(layer["edges"]),
            "total weight": sum(layer["edges"].values()),
            "checksum": oracle_models.checksum(layer["edges"]),
        }
        if "distinct_walks" in layer:
            entry["distinct walks"] = sum(layer["distinct_walks"].values())
            entry["checksum of the distinct walks"] = oracle_models.checksum(layer["distinct_walks"])
        layers.append(entry)
    return {**results, "graph per order": layers}


def expected_results(file: DataFile) -> dict[str, Any]:
    """Compute the results from the data file with the oracles, without pathpyG."""
    orders = range(file.max_order + 1)
    if file.delta is None:
        walks = oracle_models.read_walks(file.path)
        nodes = sorted({node for walk, _ in walks for node in walk})
        layers = {order: oracle_models.path_layer(nodes, walks, order) for order in orders}
    else:
        events = oracle_models.read_events(file.path, file.header)
        nodes = sorted({node for event in events for node in event[:2]})
        walks = oracle_models.temporal_observations(events, file.delta, file.max_order)
        layers = {order: oracle_models.temporal_layer(nodes, events, file.delta, order, walks) for order in orders}
    transitions = list(layers[1]["edges"])
    likelihood = [oracle_models.log_likelihood(walks, order) for order in orders]
    evidence = [oracle_models.log_evidence(nodes, walks, transitions, order, prior=1.0) for order in orders]
    parameters, per_node = (
        [oracle_models.degrees_of_freedom_by_matrix(nodes, transitions, order, per_history) for order in orders]
        for per_history in (True, False)
    )
    return {
        "graph per order": layers,
        "total weight of the observations": sum(weight for _, weight in walks),
        "likelihood (log)": likelihood,
        "evidence (log)": evidence,
        "free parameters": parameters,
        "free parameters, normalized per first node": per_node,
        "selected order": {
            "likelihood ratio": oracle_models.selected_order(
                lambda low, high: oracle_models.p_value(likelihood, parameters, low, high) < 0.01,
                file.max_order,
                "largest_significant",
            ),
            "bayesian": oracle_models.selected_order(
                lambda low, high: evidence[high] > evidence[low], file.max_order, "dominates_all_lower_orders"
            ),
        },
    }


def results(file: DataFile) -> dict[str, Any]:
    """Return what pathpyG computes for a data file, in the form that is recorded."""
    return summary(adapter_models.model_results_of_file(file.path, file.max_order, file.delta, file.header))


def main() -> None:
    """Compute, confirm and write the results of all data files."""
    data = {}
    for file in DATA_FILES:
        data[file.name] = results(file)
        assert_same(data[file.name], summary(expected_results(file)), file.tolerance, file.name)
        data[file.name]["settings"] = {"delta": file.delta, "max_order": file.max_order}
        print(f"{file}: confirmed")
    content = {"origin": RECORDED_FROM, "confirmed_by": CONFIRMED_BY, "data": data}
    RECORDED.write_text(json.dumps(content, sort_keys=True, indent=1) + "\n")


if __name__ == "__main__":
    main()
