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
    - `Graph(data)` raises a `ValueError` if an attribute with the prefix `edge_` does not have one
      value for each stored edge, which in an undirected graph means for both directions of an edge. A
      tensor with too many values was cut without a message. Single numbers, texts, `edge_label` and
      names that contain `index` are not checked, and neither is a graph whose edge index is marked as
      sorted.
    - `Graph.degrees()` and the degree statistics raise a `ValueError` for an unknown `mode` of a
      directed graph. Every unknown mode gave the out-degrees, also `Graph.degrees(mode="total")` and
      `degree_sequence(g, mode="indegree")`. An undirected graph still ignores the mode.
    - `molloy_reed` and `k_regular_random` raise a `ValueError` if the number of `node_ids` differs from
      the number of nodes or if an ID occurs twice, and now also for a single node with a degree above 0
      and for a negative degree. Before, the IDs were ignored, nodes with the same ID became one node,
      and `molloy_reed([2])` never ended. `is_graphic_erdos_gallai` returns `False` for a single node
      with a degree above 0 and for a negative degree; it returned `True` for `[2]`.
    - `generate_degree_sequence` no longer returns negative degrees: for eight nodes and a normal
      distribution with mean 2 and standard deviation 1, about 5 of 100 sequences had one. It raises a
      `ValueError` after 100,000 sequences with a negative degree or, for a single node, a degree above
      0, where it returned such a sequence or never ended.
    - `katz_index` raises a `ValueError` that names the limit if `beta` is 1 / (largest eigenvalue of
      the adjacency matrix) or more, because the sum behind the index is infinite then. It returned a
      meaningless number or raised a `RuntimeError`: for the complete undirected graph of four nodes,
      where the limit is 1/3, `beta=0.5` gave -0.667. The limit holds for the whole graph, so a pair of
      nodes is refused even if its own sum is finite.
    - `LeichtHolmeNewman_index` raises a `ValueError` for an `alpha` of 1 or more, and for a graph
      without a closed walk, such as a directed graph without a cycle or self-loop, where the index is
      not defined. For such an `alpha` it returned a meaningless number or raised a `RuntimeError`.
      Without a closed walk, the number could change from call to call: for the directed tree a→b, a→c,
      b→d, b→e, the nodes a and e and `alpha=0.5`, it was between about 5,000 and 250,000.
    - A centrality from `networkx` raises a `ValueError` if the call names an edge attribute that cannot
      be used: one with the prefix `edge_` that does not have a single value for each stored edge, or
      one without `edge` in its name if the graph has as many nodes as stored edges, because its values
      may be in another order than the edges. Before, the attribute was ignored.
- Three situations that gave no message now give a `UserWarning`:
    - `Graph(data)` sorts the edges, and the data has an attribute with one value for each stored edge
      and neither the prefix `edge_` nor `node_`. The warning names the attribute and says whether it
      was moved with the edges. It is moved (see Fixed), unless the graph has as many nodes as stored
      edges; then only a name that contains `edge` is moved, and names that PyTorch Geometric uses for
      nodes, such as `x` or `y`, stay in place without a warning. `e_id` always moves with the edges,
      without a warning.
    - A directed and an undirected graph are added. The sum is directed and has each undirected edge in
      both directions, as before.
    - A centrality from `networkx`, such as `degree_centrality` or `closeness_centrality`, is called for
      a graph with parallel edges. The edges are merged for these functions, as before, while
      `Graph.degrees()` counts each of them. `TemporalGraph.to_static_graph()` returns parallel edges if
      there are several events from one node to another; `to_static_graph(weighted=True)` does not.
- A vector for the whole graph that has, by coincidence, one value for each stored edge moves with the
  edges as well: for the edges 2→0, 0→1, 1→2, 0→2, `graph_vector = [1, 0, 1, 2]` stayed as it was and is
  now `[0, 2, 1, 1]`, with the warning above.
- The results of `betweenness_centrality` and `temporal_betweenness_centrality` are plain dictionaries
  in the order of `graph.nodes`. Reading the value of a node that does not exist raises a `KeyError`; it
  gave 0.
- With the same random seed, `watts_strogatz(..., undirected=False)` can return another graph than
  before if `allow_duplicate_edges` or `allow_self_loops` is `False`. The other random graph models draw
  the same edges as before; with `multi_edges=True` or `multiedge=True` the repeated edges are now kept.
- Creating graphs, event graphs and models takes as long as before. Some calls take longer, because they
  now check or sort what they took for granted. For 200,000 events or edges on an Apple M-series CPU:
  `to_undirected()` 67 ms instead of 4 ms; on an undirected temporal graph, `shuffle_time()` 33 ms
  instead of 0.4 ms, `to_static_graph()` 37 ms instead of 20 ms and `get_window` 2 ms instead of 0.6 ms;
  the sum of two undirected graphs 105 ms instead of 71 ms. After `shuffle_time()` or
  `graph["time"] = ...`, each `get_batch` puts the events in time order first and takes 9 ms instead of
  0.8 ms. `TemporalGraph(graph.data, graph.mapping)` returns the same graph with its events stored in
  time order, and batches of it are as fast as before.
- Some functions are much faster and a few are slower. For a graph with 2,000 nodes and 20,000 edges on
  an Apple M-series CPU: `avg_clustering_coefficient` takes about 0.05 to 0.1 seconds instead of 4 to 5,
  and `largest_connected_component` 2 to 4 milliseconds instead of 10 to 20.
  `mean_neighbor_degree(mode="out", exclude_backlink=True)` looks up the reverse of every edge and takes
  about 1 millisecond instead of 0.1, and for a million edges about 0.07 seconds instead of 0.002.
  `LeichtHolmeNewman_index` computes the largest eigenvalue with an exact method: one call takes about
  2.4 seconds instead of 2.0 for a random directed graph of this size, and about 2.8 seconds instead of
  1.1 for an undirected ring of 4,000 nodes. `katz_index` takes as long as before if `beta` times the
  largest degree is below 1; otherwise it computes this eigenvalue too, which adds about 0.2 seconds for
  an undirected graph of this size.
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
- When `Graph(data)` sorts the edges, the values of an edge attribute without the prefix `edge_` stay
  with their edges. For the edges 2→0, 0→1, 1→2, 0→2 with `weight = [20, 1, 12, 2]`, the edge 0→1 got
  the weight 20 and now has 1. This also changes weighted degrees and Laplacians of such graphs, and it
  holds for sums of graphs. A graph with as many nodes as stored edges is the exception (see Known
  problems).
- Lists and tuples can be edge attributes of `Graph(data)` and of a sum of graphs. With the prefix
  `edge_` they raised a `TypeError`, unless the edge index was marked as sorted.
- `Graph(data)` accepts attributes with the prefix `edge_` that are not values of the edges: a single
  number, a text, an `edge_label` of any length and an `edge_label_index`. They raised an error, or an
  `edge_label` that was too long was cut. In a graph with two edges, the two rows of `edge_label_index`
  could be swapped.
- An attribute with the prefix `edge_` of a graph with a single edge stays a list or an array with one
  value. It was replaced by its only value, so that the colour `red` of the only edge of a CSV file was
  read as `r`. This concerned `Graph(data)`, `read_csv_graph` and `df_to_graph`. A table with a single
  edge and a text column can be read as an undirected graph, and `to_undirected()` works for such a
  graph; both raised a `TypeError`. If the only edge is a self-loop, `to_undirected()` still replaces
  the attribute by its value.
- `Graph.from_edge_list([])` keeps the nodes of the given `mapping` and the value of `is_undirected`.
  The graph had no nodes and was directed.
- `Graph.laplacian()` has one row and one column for every node. The last nodes were missing if they had
  no edge or only a self-loop: for the edge a–b and a node c without edges, the matrix was 2 × 2. With
  `normalization="sym"` or `"rw"`, the diagonal of a node without outgoing edges is 1.
- `largest_connected_component` keeps the attributes with the prefix `node_` or `edge_` that have one
  value for each node or edge; all attributes were dropped. It returns a graph with one node if no
  component is larger, where it returned a graph without nodes, and it works for higher-order graphs,
  for which it raised a `ValueError`. The result of a temporal graph is still a static graph, and
  attributes without a prefix are left out.

Paths and models:

- `PathData.get_walk` returns the ID of a walk with a single node in one piece. The walk `("node1",)`
  came back as `("n", "o", "d", "e", "1")`, and an integer ID raised a `TypeError`.
- `read_csv_path_data` skips blank lines. They raised an `IndexError` or were read as one more walk.
- `lift_order_edge_index` and `lift_order_edge_index_weighted` return the right line graph for edges
  that are not sorted by source node.
- The log-likelihood of walks that a model gives no probability is `-inf`. It was `NaN` if all
  transitions of a history have the weight zero.

Centralities:

- `betweenness_centrality` agrees with `networkx` (`normalized=False`); its values did so for 72 of 120
  random graphs. Three errors are repaired:
    - Each shortest path of an undirected graph counts once and not from both of its ends: for the path
      a–b–c, the betweenness of b was 2 and is now 1. With `sources`, each path from a source counts as
      half, as in `networkx`.
    - A node that shortest paths from one source reach over several neighbours got its share once for
      each of them. For the directed edges a→b, a→c, b→d, c→d and d→e, the betweenness of d was 4 and is
      now 3.
    - Parallel edges count as one edge. Each of them counted as a path of its own.
- `betweenness_centrality` and `temporal_betweenness_centrality` return a value for every node. Nodes
  that no other node reaches were missing from the first, and nodes at which no event starts from the
  second. With integer node IDs, the keys of the temporal result are Python integers, so that
  `json.dumps` accepts it.
- The centralities from `networkx` treat an undirected graph as undirected. It was passed on as a
  directed graph with two edges for each edge. For the path a–b–c, `degree_centrality` gave b the value
  2 and now gives 1, and `laplacian_centrality` gave a the value 0.583 and now gives 0.6.
  `subgraph_centrality`, `information_centrality`, `second_order_centrality`,
  `communicability_betweenness_centrality` and the current-flow centralities of nodes raised an error
  for every undirected graph and now work; all but the first need a connected graph. For an undirected
  graph without node IDs, `edge_betweenness_centrality` returns one value for each edge instead of one
  for each direction. In `degree_centrality`, `networkx` counts an undirected self-loop twice, while
  `Graph.degrees()` counts it once. `laplacian_centrality` of an undirected graph whose edges are all
  self-loops is `nan`.
- The centralities from `networkx` use an edge attribute that the call names, for example
  `closeness_centrality(g, distance="edge_weight")`. The name was ignored without a message: for the
  edges a→b, a→c, b→d and c→d with the weights 1, 10, 1 and 1, the closeness of c was 0.333 and is now
  0.033. If parallel edges are merged, the last of them gives the value. If the two directions of an
  undirected edge have different values, the direction from the lower to the higher node index gives it.

Random graph models:

- `erdos_renyi_gnp_likelihood` uses the number of edges as the exponent of the link probability; it used
  the number of nodes. `erdos_renyi_gnp_log_likelihood` returns the natural logarithm; it used the
  logarithm to base 10. For a path of three nodes and `p=0.3`, the likelihood was 0.0189 and is now
  0.063, and its logarithm was -1.2007 and is now -2.7646. For `p=0` and a graph without edges, or `p=1`
  and a complete graph, the logarithm is 0 instead of `nan`.
- A random graph without edges keeps its nodes, and an undirected one stays undirected.
  `erdos_renyi_gnp(100, 0)`, `erdos_renyi_gnm(100, 0)` and `stochastic_block_model` with all
  probabilities 0 returned a graph with 0 nodes.
- `erdos_renyi_gnm` and `erdos_renyi_gnm_randomize` with `multi_edges=True` return exactly `m` edges.
  Repeated edges were counted but stored once: `erdos_renyi_gnm(3, 20, directed=True, multi_edges=True)`
  had at most 6 edges.
- `erdos_renyi_gnm_randomize` and `erdos_renyi_gnp_randomize` work for graphs whose nodes have no IDs,
  such as those of `Graph.from_edge_index`. They raised a `ValueError`.
- `molloy_reed`, `molloy_reed_randomize` and `k_regular_random` keep nodes of degree 0 and the given
  order of the nodes. For the degrees `[0, 2, 2, 2, 0]` the graph had 3 nodes, and for the degrees
  `[3, 1, 1, 1]` with the IDs z, a, b, c the nodes were sorted, so that the degrees no longer matched
  the given sequence by position.
- `molloy_reed` with `multiedge=True` keeps parallel edges, so that every node has the given degree.
  They were merged at the end: graphs with 100 nodes of degree 6 had 290 to 298 edges instead of 300.
  With `relax=True` as well, they are still merged.
- `watts_strogatz` with `undirected=False` gives every node `s` outgoing edges, also with
  `allow_duplicate_edges=False` or `allow_self_loops=False`. An edge that replaced a parallel edge or a
  self-loop could start at the wrong node: for `n=8`, `s=3`, `p=0.5` and both options `False`, 331 of
  400 graphs had wrong out-degrees. With `allow_self_loops=False` the call ends also if `s` is at least
  `n`, except for a single node.
- `max_edges` is exact for very large undirected graphs. The result was rounded for some graphs with
  more than 134 million nodes.

Statistics:

- `degree_assortativity` of a directed graph is the correlation between the degrees of the source and
  the target along the edges, for the modes `in`, `out` and `total`. The formula for undirected graphs
  was used, which gave values outside the range from -1 to 1: for the edges a→b, b→c, c→d and a→c the
  results were -5.0, -4.0 and -6.14 and are now -0.30, 0.58 and -0.87.
- `degree_assortativity` returns `nan` where the coefficient is not defined: if the graph has no edges,
  or if the degrees at one end of the edges are all equal. It raised a `ZeroDivisionError`, for example
  for an undirected triangle, or returned an impossible number. It is computed in double precision: for
  an undirected graph with 298 nodes of degree 50 and two of degree 51 the result was -0.0067 and is now
  0.0129.
- `mean_neighbor_degree` with `exclude_backlink=True` and mode `out` subtracts 1 from the out-degree of
  a neighbor in a directed graph only if an edge leads back. It subtracted 1 for every edge, so that the
  result could be negative: for the single edge a→b it was -1 and is now 0.
- `mean_neighbor_degree` is right for graphs with a node of very high degree. The product of two degrees
  overflowed, in an undirected graph for a degree above 46,340: for a star with 50,000 leaves the result
  was -17,949.2 and is now 25,000.5.
- `local_clustering_coefficient`, `avg_clustering_coefficient` and `closed_triads` ignore self-loops and
  count parallel edges once. For an undirected triangle a, b, c with a self-loop at a, the coefficient
  of b was 1.5 and is now 1.
- `local_clustering_coefficient` accepts a tuple ID also as a list or as an array, for example an
  element of `g.mapping.node_ids`. It raised a `TypeError`.

Node similarities:

- `cosine_similarity` compares the outgoing edges of two nodes of a directed graph also if one of them
  has no incoming edge; the result was 0. For the edges a→b, a→c and d→b, the similarity of a and d was
  0 and is now 0.707. It is 0 for every pair in which a node has no outgoing edge; it could be `nan`.
- `adamic_adar_index` counts the different neighbors of a common neighbor. It counted parallel edges
  several times.
- `LeichtHolmeNewman_index` returns the same, right value in every call. For some graphs the result
  changed from call to call or the call failed at random: for the complete undirected graph of four
  nodes with `alpha=0.5`, about 70 of 100 calls raised a `RuntimeError`, and now every call returns
  1.143. A graph with fewer than four nodes no longer raises a `TypeError` for this reason.
- `katz_index` and `LeichtHolmeNewman_index` calculate in double precision. The results change from
  about the seventh digit, and more if `beta` or `alpha` is close to its limit: for the complete
  undirected graph of four nodes and `beta=0.3333`, the Katz index of two nodes was 2499.40 and is now
  2499.81, the exact value.

### Known problems

- A `RollingTimeWindow` can be iterated once: a second loop over the same object is empty. Version 0.3.3
  changes this.
- Assign new timestamps with `graph["time"] = ...`. After a write into `graph.data.time`, reading or
  setting the value of a single event can miss an event that became equal to another one by that write.
- Give attributes of edges and events the prefix `edge_`. An attribute without it is recognised by its
  length. In a graph with as many nodes as stored edges, or a temporal graph with as many nodes as
  events, it counts as values of the nodes: it does not follow the edges when they are sorted, so its
  values can end up on the wrong edges. `Graph(data)` now warns about it, unless the name is one that
  PyTorch Geometric uses for nodes, such as `y`. This includes the timestamps in
  `Graph(temporal_graph.data)`. Windows and batches contain only attributes with the prefix `edge_` or
  `node_`.
- With parallel edges, `graph["edge_x", v, w]` reads and sets only the value of the last one.
  `Graph.to_undirected()` keeps the value of the first of several edges that it merges, drops attributes
  without a prefix, and raises a `TypeError` for an edge attribute that is a list.
- `laplacian`, `sparse_adj_matrix`, `connected_components` and `largest_connected_component` still raise
  an `AttributeError` if the edge index of the graph was replaced by a plain tensor.
- The normalized Laplacian ignores self-loops and has 1 on the diagonal of a node without outgoing
  edges, where `networkx` keeps self-loops and has 0. The number of its zero eigenvalues therefore does
  not count nodes without edges as components.
- The centralities from `networkx` expect the index of a node, not its ID, in arguments such as `u`.
  With text IDs most calls raise an error, but `load_centrality(g, v="b")` returns 0 and
  `harmonic_centrality(g, nbunch=["b"])` an empty result. With integer IDs it can return the value of
  another node: for the directed path 1→2→3, `closeness_centrality(g, u=2)` gives the value of node 3.
- A centrality from `networkx` ignores the name of an edge attribute that the graph does not have, for
  example after a typing error, and returns the result without weights. An attribute `weight` is used
  only if the call names it, also in `laplacian_centrality`, where `networkx` uses it by default.
- `temporal_betweenness_centrality` counts a path once for each visit of a node. For the events a→b, b→b
  and b→c at the times 1, 2 and 3 with `delta=1`, the only path from a to c visits b twice, and the
  betweenness of b is 2.
- `mean_neighbor_degree(exclude_backlink=True)` does not mean the same in every mode of a directed
  graph. Mode `out` leaves out an edge that leads back; `in` and `total` subtract 1 for every edge. In a
  directed graph the clustering coefficient takes only the successors of a node as its neighbors, which
  differs from `networkx`. Version 0.3.3 settles both.
- `adamic_adar_index` is infinite if a common neighbor has only one neighbor itself. This now includes a
  common neighbor whose parallel edges all lead to the same node. `LeichtHolmeNewman_index` raises a
  `RuntimeError` if the graph has a node without edges. `katz_index` and `LeichtHolmeNewman_index` do
  not check negative parameters.
- `watts_strogatz` for undirected graphs with `allow_duplicate_edges=False` or `allow_self_loops=False`
  may never end if the graph is small and dense; for a single node and `allow_self_loops=False` it never
  ends, also if directed. In an undirected graph a node can end up with fewer than `s` edges, whatever
  the options. `generate_degree_sequence` never ends for a distribution without negative degrees that
  allows no possible sequence, such as `{1: 1.0}` for three nodes.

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
