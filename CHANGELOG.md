# Changelog

Notable changes to this fork of [pathpyG](https://github.com/pathpy/pathpyG). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The fork has its own version numbers. A patch version (0.X.Y) is a small step with fixes and
additions, and existing code keeps working. A new minor version (0.X.0) completes a series of steps
and may break existing code. 1.0.0 is reserved for the final release.

## [Unreleased]

### Added

- Reference tests in `tests/reference/` compare pathpyG with results that do not come from pathpyG:
  networkx, brute-force counts and closed formulas on a set of small graphs, and recorded results of the
  higher-order models and of `DBGNN` for the data in `docs/data`. An error that pathpyG has today is
  listed there as a known failure, together with the version that fixes it.
- A CI job reports every change of the public interface since the last version tag.

### Changed

- `Graph(data)` and `TemporalGraph(data)` leave the `Data` object of the caller as it is. Before, the
  constructor sorted the edges, and the timestamps of a temporal graph, inside that object. `graph.data`
  is now a copy that shares its tensors with the object, so an attribute that is set on the object
  afterwards no longer reaches the graph.
- On an undirected graph, `graph["edge_x"] = values` expects one value for each stored edge, as many as
  `graph.data.edge_index` has columns: both directions of an edge, and a self-loop once. Before, it
  expected `m` values, which are too few, and refused the right number.
- What is made from an undirected temporal graph is undirected: the result of `get_window`, of
  `to_undirected`, of the weighted `to_static_graph` and of a sum, and the result of `get_batch` if the
  batch holds both directions of all its contacts. `m` of these results counts a contact once. It
  counted every contact twice.
- Input that gave a wrong result without a message is refused:
    - `TemporalGraph(data)` and `graph["time"] = ...` raise a `ValueError` unless there is one timestamp
      for each event. Three events with two timestamps became two events.
    - `graph["edge_x", v, w, t] = x` raises a `KeyError` if there is no event from `v` to `w` at time
      `t`.
    - `PathData.append_walk`, `append_walks` and `from_walks` raise a `ValueError` for a walk without
      nodes, for numbers of walks and weights that differ, and for node counts that do not add up. A
      walk without nodes removed an edge of another walk in `append_walks` or made later calls fail.
- Creating graphs, event graphs and models takes as long as before. Some calls take longer, because they
  now check or sort what they took for granted. For 200,000 events or edges on an Apple M-series CPU:
  `to_undirected()` 67 ms instead of 4 ms; on an undirected temporal graph, `shuffle_time()` 33 ms
  instead of 0.4 ms, `to_static_graph()` 37 ms instead of 20 ms and `get_window` 2 ms instead of 0.6 ms;
  the sum of two undirected graphs 105 ms instead of 71 ms. After `shuffle_time()` or
  `graph["time"] = ...`, each `get_batch` puts the events in time order first and takes 9 ms instead of
  0.8 ms. `TemporalGraph(graph.data, graph.mapping)` returns the same graph with its events stored in
  time order, and batches of it are as fast as before.
- The README says that this repository is an independent fork and how to install one of its versions.

### Fixed

Temporal graphs:

- After `shuffle_time()` and after `graph["time"] = ...`, all results follow the new timestamps. Before,
  two orders of the events were mixed: of 20 shuffled graphs with five events, only one gave the right
  second-order model. This concerned `get_batch`, `EventGraph.from_temporal_graph`,
  `MultiOrderModel.from_temporal_graph` and `from_event_graph`, `temporal_shortest_paths` with an event
  graph, `extract_time_respecting_walks` and `extract_causal_paths`.
- `shuffle_time()` gives both directions of a contact of an undirected graph the same new timestamp.
  Each direction got its own.
- `temporal_shortest_paths`, `temporal_closeness_centrality` and `temporal_betweenness_centrality` are
  right for undirected temporal graphs. They took `m`, the number of contacts, for the number of events.
  For the contacts a–b at time 1 and b–c at time 2, the closeness of c was infinite.
- `TemporalGraph.from_edge_list` keeps decimal timestamps that follow an integer one. With integer node
  IDs, the timestamps `1, 2.5` became `1, 2`, and with text IDs they raised a `ValueError`. Whole
  numbers beyond 2**53, such as nanoseconds since 1970, stay exact next to a decimal number. Whole
  numbers that do not fit into 64 bits are stored as floating-point numbers; they became the largest
  integer or raised an `OverflowError`.
- `graph["edge_x", v, w, t] = x` sets the value of the event at time `t`. The time was ignored, and the
  last event from `v` to `w` got the value, also if there was no event at time `t`. In an undirected
  graph the opposite direction of the contact gets the value too, also with the key `("edge_x", v, w)`.
  Reading `graph["edge_x", v, w, t]` accepts a tensor with one element as time.
- `TemporalGraph.to_undirected()` returns an undirected graph and keeps the attributes of nodes and
  events. `is_undirected()` was `False` for the result, the attributes were dropped, and a self-loop was
  stored twice.
- `to_static_graph()` keeps all nodes and their attributes. Nodes at the end of the node list without an
  event in the time window were lost or raised a `ValueError`, and an empty time window or a graph
  without events raised a `RuntimeError`. `RollingTimeWindow` failed in the same cases.
- Windows and batches cut every attribute with the prefix `edge_` that holds one value for each event,
  whether it is a tensor, an array, a list or a tuple. A list raised a `TypeError`, and an array of a
  batch with one event became a single number. A text or another value for the whole graph is kept.
- The sum of two temporal graphs keeps every timestamp with its edge. The edges were sorted and the
  timestamps were not.

Graphs:

- The sum of two undirected graphs is undirected. It was directed, so `m` was doubled.
- `graph["edge_x", v, w] = x` sets both directions of an undirected edge. Only one direction changed.
- `to_weighted_graph()` works for undirected graphs and returns an undirected graph. It raised an
  `IndexError`.
- `to(device)` moves every tensor of a graph, also tensors without the prefix `node_` or `edge_` and
  tensors in lists, tuples and dictionaries. In `torch.inference_mode()` the edge index stays an
  `EdgeIndex`.
- A graph whose edge index was replaced by a plain tensor counts as directed. Most methods raised an
  `AttributeError`.
- Temporal graphs can be used in `torch.inference_mode()` after `shuffle_time()`.
- A sum with a graph without edges no longer raises a `ValueError`, because `IndexMap.to_idxs` returns
  integers for an empty list of IDs.
- `pp.layout` accepts a list with one weight for each stored edge of an undirected graph with
  self-loops. It raised a `ValueError`.

Paths and models:

- `PathData.get_walk` returns the ID of a walk with a single node in one piece. The walk `("node1",)`
  came back as `("n", "o", "d", "e", "1")`, and an integer ID raised a `TypeError`.
- `read_csv_path_data` skips blank lines. They raised an `IndexError` or were read as one more walk.
- `lift_order_edge_index` and `lift_order_edge_index_weighted` return the right line graph for edges
  that are not sorted by source node.
- The log-likelihood of walks that a model gives no probability is `-inf`. It was `NaN` if all
  transitions of a history have the weight zero.

### Known problems

- A `RollingTimeWindow` can be iterated once: a second loop over the same object is empty. Version 0.3.3
  changes this.
- Assign new timestamps with `graph["time"] = ...`. After a write into `graph.data.time`, reading or
  setting the value of a single event can miss an event that became equal to another one by that write.
- Give attributes of the events the prefix `edge_`. An attribute without it is recognised by its length:
  in a temporal graph with as many nodes as events it counts as values of the nodes and does not follow
  the events when they are sorted by time. Windows and batches contain only attributes with the prefix
  `edge_` or `node_`. Both were so before.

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
