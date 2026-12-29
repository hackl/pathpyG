# Changelog

Notable changes to this fork of [pathpyG](https://github.com/pathpy/pathpyG). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The fork has its own version numbers, and below 1.0.0 they count steps of the work. A version may
break existing code; when it does, its entry starts with a section "Breaking changes" and points to
the [migration guide](docs/migration.md). 0.3.2 is the last version that runs code written for 0.3.0.
1.0.0 is reserved for the final release.

## [Unreleased]

### Added

- Reference tests in `tests/reference/` compare pathpyG with results that do not come from pathpyG:
  networkx, brute-force counts and closed formulas on a set of small graphs, and recorded results of
  the higher-order models and of `DBGNN` for the data in `docs/data`. An error that pathpyG has today
  is listed there as a known failure, together with the version that fixes it.
- A CI job reports every change of the public interface since the last version tag.
- The specification of release 0.3.3: [design decisions](docs/design_decisions.md) with the team's
  decisions, the fork's choices and the progress of the work; [the interface](docs/interface.md)
  with every public name in 0.3.2 and in 0.3.3; the [migration guide](docs/migration.md); and the
  [design principles](docs/design_principles.md). No code changes yet.

### Changed

- The README says that this repository is an independent fork and how to install one of its versions.

## [0.3.1] - 2026-12-29

Faster creation of graphs and higher-order models. A model of order 4 for 82,614 e-mails takes 0.1 s
instead of 11 s.

### Changed

- Building an event graph takes milliseconds instead of seconds for temporal graphs with many
  timestamps. `EventGraph.build_edge_index` sorts the events once instead of comparing them with all
  others for every timestamp. This speeds up everything that uses time-respecting paths, such as
  `MultiOrderModel.from_temporal_graph`.
- Merging identical higher-order nodes and edges is several times faster, which speeds up creating
  higher-order graphs from any data. The new function `pathpyG.utils.unique_rows` replaces
  `torch.unique` with the argument `dim`.
- `MultiOrderModel.degrees_of_freedom` counts the possible paths of each order without creating them.
  `estimate_order` and `likelihood_ratio_test` now need little time and memory for dense graphs and high
  orders, for which they could run out of memory.
- Creating a `Graph` or `TemporalGraph` with many edges is faster, because the mappings `edge_to_index`
  and `tedge_to_index` are created when they are first used.
- The development environment and the tests use version 2.8.1 of PyG.

### Fixed

- A decimal `delta` was rounded to single precision, so that events further apart than `delta` were
  connected in temporal graphs with large timestamps, such as Unix time. Decimal timestamps whose
  difference is exactly `delta` are now always connected; rounding errors decided this before.
- `TemporalGraph.tedge_to_index` follows `shuffle_time` instead of keeping the old timestamps.

## [0.3.0] - 2026-12-29

The starting point for independent work on the fork. It contains upstream's development branch
(commit `e4e16890`), which calls itself 1.0.0rc1, and two pull requests that are still drafts
upstream: 343 (model selection) and 303 (SQLite). Most of these changes are the work of upstream's
developers. The list compares with version 0.2.0 on upstream's `main` branch.

### Added

- `HigherOrderGraph`: a De Bruijn graph of any order, created from paths, a temporal graph, an event
  graph or a first-order graph. The layers of a `MultiOrderModel` are now `HigherOrderGraph` objects.
- `EventGraph`: the graph of the events in a temporal graph, linked if one can continue the other
  within `delta`. `MultiOrderModel.from_event_graph` builds a model from it.
- Model selection for temporal graphs, and Bayesian model selection with
  `estimate_order(method="bayesian")`, `log_evidence` and `bayes_factor`.
- `extract_causal_paths`, `extract_time_respecting_walks` and `walk_counts` for the walks in a
  temporal graph, and `PathData.from_walks`.
- Generative models for temporal graphs: `temporal_clusters` and `higher_order_block_walks`.
- `pp.io.read_sql` and `pp.io.write_sql` for graphs in SQLite files.
- `pp.io.example_data` for the example data sets of the tutorials.
- Interactive plots in marimo notebooks.
- Tutorials on higher-order graphs, event graphs, temporal model selection and graph learning.
- Installation and tests on macOS.

### Changed

- `MultiOrderModel.get_mon_log_likelihood` is now `log_likelihood`, and `get_mon_dof` is now
  `degrees_of_freedom`.
- `estimate_order` and `likelihood_ratio_test` use the data stored in the model and no longer take
  the paths as an argument. `estimate_order` can return order 0.
- In models of temporal graphs, `edge_weight` counts how often an edge occurs in the observed walks.
  The number of distinct time-respecting walks is in `edge_num_walks`.
- `MultiOrderModel.from_temporal_graph` calls its first argument `graph` instead of `g`.
- Time stamps given as text or dates become whole seconds since the first time stamp. Before, the
  unit depended on the pandas version. Give `delta` in seconds for such data.
- The tutorials are marimo notebooks instead of Jupyter notebooks, and marimo replaces Jupyter as a
  dependency.

### Removed

- `lift_order_temporal`: use `EventGraph.build_edge_index`.
- `MultiOrderModel.iterate_lift_order`: use `lift_order_step` from `pathpyG.algorithms.lift_order`.
- `generate_bipartite_edge_index`: use `HigherOrderGraph.bipartite_edge_index`.
- `Graph.order`: a `Graph` always has order 1, and `HigherOrderGraph` has the property `order`.
- The `mode` argument of `MultiOrderModel.from_path_data`, and with it the "diffusion" mode.
- The `num_nodes` argument of `TemporalGraph.from_edge_list`: pass a `mapping` that contains the
  isolated nodes.

### Fixed

- The likelihood of a multi-order model ignored the edge weights of the intermediate orders.
- Edge attributes got a wrong shape if the edge index was already sorted.
- Isolated nodes that only appear in the mapping were dropped.
- `TemporalGraph` sorted numeric node names differently from `Graph`.
- Events with the same time stamp keep their order when a temporal graph is sorted by time.

[Unreleased]: https://github.com/hackl/pathpyG/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/hackl/pathpyG/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/hackl/pathpyG/compare/02c0dc6a...v0.3.0
