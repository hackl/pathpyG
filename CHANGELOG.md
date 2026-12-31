# Changelog

Notable changes to this fork of [pathpyG](https://github.com/pathpy/pathpyG). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The fork has its own version numbers, and below 1.0.0 they count steps of the work. A version may break
existing code; when it does, its entry starts with a section "Breaking changes" that gives the new call
for every old one. 0.3.2 is the last version that runs code written for 0.3.0. 1.0.0 is reserved for the
final release.

## [Unreleased]

### Breaking changes

- `TemporalGraph` is no longer a subclass of `Graph`. Both derive from the new class `BaseGraph`, so
  `isinstance(t, pp.Graph)` is `False` for a temporal graph `t`, and code that branches on it takes the
  other branch without an error. Use `isinstance(g, pp.BaseGraph)` where both are meant, and
  `isinstance(g, pp.TemporalGraph)` for temporal graphs. `EventGraph` and `HigherOrderGraph` are still
  subclasses of `Graph`. The annotation of the result of `read_sql` is now `Graph | TemporalGraph`, so a
  type checker can ask for such a check.
- A temporal graph no longer has fifteen members that it inherited from `Graph`. They ignored the times
  of the events; the last five in the table always failed, with an `AttributeError`. In the table, `t` is
  a temporal graph and `s = t.to_time_aggregated_graph()` is its static graph, with one edge for each
  pair of nodes and the number of events in `edge_count`. `Data` is `torch_geometric.data.Data`.

  | Old call | New call |
  | --- | --- |
  | `t.m` | `t.num_events` |
  | `t.edges` | `[(u, v) for u, v, _ in t.temporal_edges]` |
  | `t.degrees()` | `s.degrees(edge_attr="edge_count")` |
  | `t.in_degrees` | `s.degrees(mode="in", edge_attr="edge_count")` |
  | `t.out_degrees` | `s.degrees(mode="out", edge_attr="edge_count")` |
  | `t.sparse_adj_matrix()` | `s.sparse_adj_matrix(edge_attr="edge_count")` |
  | `t.laplacian()` | `s.laplacian(edge_attr="edge_count")` |
  | `t.transition_probabilities()` | `s.transition_probabilities(edge_attr="edge_count")` |
  | `t.to_weighted_graph()` | `s` |
  | `t.from_edge_index(edge_index)` | `pp.TemporalGraph(Data(edge_index=edge_index, edge_time=times, num_nodes=n))` |
  | `t.successors(node)` | `s.successors(node)` |
  | `t.predecessors(node)` | `s.predecessors(node)` |
  | `t.is_edge(v, w)` | `s.is_edge(v, w)` |
  | `t.get_successors(i)` | `s.get_successors(i)` |
  | `t.get_predecessors(i)` | `s.get_predecessors(i)` |

  Some of the new calls do not give the same result as the old ones:
    - `num_events` counts both stored events of an undirected contact, where `m` counted the contact
      once. `pp.Graph(Data(edge_index=t.data.edge_index, num_nodes=t.n), mapping=t.mapping).m` is the
      number of contacts.
    - `sparse_adj_matrix` has the same numbers, but whole ones, such as 2 instead of 2.0. Functions of
      `scipy` that need decimal numbers get them with `.astype(float)`.
    - `transition_probabilities` has one value for each edge of `s`, in the order of `s.edges`. It had
      one value for each event.
    - `TemporalGraph.from_edge_index` returned a static graph without times. For such a graph, use
      `pp.Graph.from_edge_index(edge_index)`.
    - `s` has the node attributes of `t`. The result of `to_weighted_graph` had none.

  `s` has an edge attribute of `t` only if `edge_reduce` has a rule for it. For an old call that names
  one, such as `t.degrees(edge_attr="edge_cost")` or `t.sparse_adj_matrix("edge_cost")`, add up its values:
  `t.to_time_aggregated_graph(edge_reduce={"edge_cost": "sum"}).degrees(edge_attr="edge_cost")`. For one
  value of `transition_probabilities` for each event, build the static graph with one edge for each event
  and call the method on it:
  `pp.Graph(Data(edge_index=t.data.edge_index, edge_cost=t["edge_cost"], num_nodes=t.n), t.mapping)`.
  The values are then in the order of the `edges` of this graph.
- The sum `t1 + t2` of two temporal graphs is a `TemporalGraph` with the events of both in the order of
  time; events at the same time are in the order of the graphs. It was a static `Graph` with the
  timestamps in the attribute `time`, and its edges and their attributes were not in time order. Code
  that made a temporal graph from the sum with `pp.TemporalGraph(total.data, total.mapping)` still
  works, but no longer needs to. `total.edges` and `total.m` fail like those of every temporal graph.
  The method `t1.__add__(t2, reduce="mean")` takes `reduce` only by its name.

  Functions that accept both kinds of graph treat the sum as a temporal graph. `pp.plot` shows its events
  over time, which the matplotlib and tikz backends cannot draw, so a file name such as `"sum.png"` or
  `"sum.tex"` raises a `ValueError`. `write_csv` and `write_sql` write the events in the order of time,
  with the times in a column `t`. For a static graph with one edge for each event, as the sum was, write
  `pp.Graph(Data(edge_index=total.data.edge_index, num_nodes=total.n), mapping=total.mapping)`; it has none
  of the attributes, unless you pass them to `Data` as well.
- The sum of a temporal and a static graph raises a `TypeError` in both orders. It raised an error that
  did not name the cause, in most cases an `AttributeError`, or, if the static graph had an attribute
  `time`, returned a static graph. A temporal graph plus something that is no graph, such as a number,
  raises the usual `TypeError` of Python and no longer an `AttributeError`.
- Functions for static graphs raise a `TypeError` for a temporal graph. This holds for all functions of
  `pathpyG.statistics`, for the functions for components, shortest paths and random graphs and
  `WeisfeilerLeman_test` in `pathpyG.algorithms`, for `map_to_nodes` and all centralities of a static
  graph, and for `HigherOrderGraph.from_graph` and `HigherOrderGraph.bipartite_edge_index`. Before, most
  of them ignored the times, and some, such as `betweenness_centrality` and
  `avg_clustering_coefficient`, failed with an `AttributeError`. A centrality from `networkx`, such as
  `closeness_centrality`, raised a `NotImplementedError`; code that catches it has to catch the
  `TypeError`. `pp.plot`, `pp.layout` and the functions of `pathpyG.io` accept temporal graphs as before.
- To call such a function, convert the temporal graph. `t.to_time_aggregated_graph()` has one edge for
  each pair of nodes, so a function that counts edges can give another number than 0.3.2. The graph with
  one edge for each event gives the results of 0.3.2, for example in `mean_degree(g)` with
  `g = pp.Graph(Data(edge_index=t.data.edge_index, num_nodes=t.n), mapping=t.mapping)`, unless the
  function uses or returns attributes, which this graph does not have. Pass those that are needed to
  `Data`, for example `edge_weight=t["edge_weight"]` or `node_x=t["node_x"]`.
  `HigherOrderGraph.from_graph` added up the `edge_weight` of the events, and
  `largest_connected_component` kept all attributes of nodes and edges. For
  `HigherOrderGraph.from_graph`, the aggregated graph with `edge_reduce={"edge_weight": "sum"}` gives the
  same weights; if the events have no `edge_weight`, pass `weight="edge_count"`.
- `t["edge_index", u, v] = x` raises a `KeyError` for a temporal graph. It replaced the source nodes of
  all events if the event from `u` to `v` was the first one, the target nodes of all events if it was
  the second one, and raised an `IndexError` for any other event. In an undirected graph, it replaced
  both if the two events of the contact were the first two.

These entries give other results without an error:

- The timestamps of a temporal graph are the edge attribute `edge_time`. They were in `time`. There is no
  second name for them: `t["time"]` raises a `KeyError` that names `edge_time`, but `t.data.time` is `None`
  without an error, and `t.data.time = values` only adds an attribute that nothing uses.

  | Old | New |
  | --- | --- |
  | `t["time"]`, `t.data.time` | `t["edge_time"]`, `t.data.edge_time` |
  | `t["time"] = values`, `t.data.time = values` | `t["edge_time"] = values` |
  | `Data(edge_index=edge_index, time=times)` | `Data(edge_index=edge_index, edge_time=times)` |

    - `t.edge_attrs()` contains `edge_time`, so a loop over all edge attributes also meets the timestamps.
    - The methods of PyG for times look for the name `time`: `t.data.is_sorted_by_time()` is always `True`,
      `t.data.sort_by_time()` and `t.data.up_to()` change nothing, and `t.data.snapshot()` needs
      `attr="edge_time"`. The loaders of PyG need `edge_time` as the name of the time attribute.
    - An `EventGraph` still has its times in `node_time`, and written tables still have them in the column
      `t`. A static graph can have an attribute `time` as before.
    - A temporal graph that an earlier version pickled still has `time`, and what needs the times raises
      an `AttributeError`. Build it again with
      `pp.TemporalGraph(Data(edge_index=t.data.edge_index, edge_time=t.data["time"], num_nodes=t.n), t.mapping)`,
      and pass its other attributes in the same way.
- `t["edge_time"] = values` and `t.shuffle_time()` sort the events by their new times at once, together with
  their values. Events at the same time keep their order. In 0.3.2, the events stayed where they were.
    - Tensors that were taken from the graph before no longer line up with its events.
    - Values that are assigned afterwards have to be in the new order of `t.temporal_edges`. Assign them
      before the times, or build a new graph from a `Data` object with both.
    - With the same seed, the first call of `shuffle_time()` gives every event the same time as in 0.3.2. A
      second call on the same graph gives other times, because the events are in another order.
    - A direct write into `t.data.edge_time` neither sorts nor checks the events.
- `TemporalGraph.to_static_graph()` is replaced by `to_time_aggregated_graph()`. The new method always
  returns one edge for each pair of nodes with an event, sorted by source and target. The number of events
  is in `edge_count`, and it is a whole number. The old method counted in `edge_weight`, with decimal
  numbers, and only with `weighted=True`. The old name raises an `AttributeError`. In the table, `Data` is
  `torch_geometric.data.Data`.

  | Old call | New call |
  | --- | --- |
  | `t.to_static_graph(weighted=True)` | `t.to_time_aggregated_graph()` |
  | `t.to_static_graph(weighted=True, time_window=(start, end))` | `t.get_window(start, end).to_time_aggregated_graph()` |
  | `t.to_static_graph()`, with one edge for each event | `pp.Graph(Data(edge_index=t.data.edge_index, num_nodes=t.n), mapping=t.mapping)` |
  | `s["edge_weight"]`, `s.data.edge_weight` | `s["edge_count"]`, `s.data.edge_count` |
  | `pp.HigherOrderGraph.from_graph(s)` | `pp.HigherOrderGraph.from_graph(s, weight="edge_count")` |
  | `pp.plot(s)` | `pp.plot(s, edge_size=s["edge_count"].tolist())` |

  These old calls still run on the new graph `s`, but give something else:
    - `s.data.edge_weight` is `None`. `s["edge_weight"]` raises a `KeyError`.
    - `HigherOrderGraph.from_graph(s)` counts every pair of nodes once.
    - A plot of `s` draws all edges with the default width.
    - `s.m`, `s.degrees()` and other functions that count edges count pairs of nodes and not events. For
      the number of events, pass `edge_attr="edge_count"` where the function has this argument, or use the
      graph with one edge for each event from the table.
    - `s["edge_count", u, v] = 2.7` stores 2, because the counts are whole numbers. `edge_weight` kept 2.7.

  A layer of `torch_geometric` needs decimal numbers as edge weights. Pass it `s.data.edge_count.float()`,
  because `s.data.edge_count` raises a `RuntimeError`. The same holds for the graph that
  `HigherOrderGraph.from_graph(s, weight="edge_count")` returns: its `edge_weight` has whole numbers now, so a
  layer needs `edge_weight.float()`.

  The graph from the table has no node attributes, which `to_static_graph()` kept. Pass them to `Data` in
  the same way, for example `node_x=t["node_x"]`.
- The static graph of a time window of an undirected graph is directed if the two directions of a contact in
  the window have different times. `to_static_graph(time_window=...)` and `RollingTimeWindow` returned an
  undirected graph. `get_window()` was already directed in this case, and the static graph of the whole
  temporal graph is still undirected. Such times can come only from the `Data` object that the graph was
  built from, or from a direct write into `t.data.edge_time`.
- The graphs of `RollingTimeWindow` are time-aggregated graphs, too. They have the number of events in
  `edge_count` as a whole number, `edge_weight` is missing, and a plot of a window draws all edges with
  the default width.
- Every loop over a `RollingTimeWindow` starts at the first window. Two loops over the same object, also
  nested ones, no longer disturb each other. In 0.3.2, a second loop was empty, and a loop after a `break`
  went on with the next window. For this, use `it = iter(windows)` and loop over `it`.
  `zip(windows, windows)` now gives every window twice, side by side; for pairs of consecutive windows,
  use `zip(it, it)`.
- `get_window()` and `get_batch()` keep the attributes without a prefix, for example a title, a label `y` or
  the values `x` of the nodes. They dropped them without a message. The values are shared with the graph, so
  a write into such a tensor changes both. Two kinds of attributes are left out: `e_id`, and an attribute
  without the prefix `edge_` that has one value for each event. In a graph with as many nodes as events, or
  with one event, the length does not tell which kind it is, and all values are kept. Give values of the
  events the prefix `edge_`, so that they are cut to the window. A printed window or batch also lists
  `num_nodes`.

These arguments and names are different or removed:

- `RollingTimeWindow(graph, window_size, *, step_size=1, return_window=False, edge_reduce=None)`:

  | Old | New |
  | --- | --- |
  | `RollingTimeWindow(t, 10, 5)` | `RollingTimeWindow(t, 10, step_size=5)` |
  | `RollingTimeWindow(t, 10, 5, True)` | `RollingTimeWindow(t, 10, step_size=5, return_window=True)` |
  | `RollingTimeWindow(temporal_graph=t, window_size=10)` | `RollingTimeWindow(t, 10)` |
  | `weighted=True` | leave it out |
  | `weighted=False` | no replacement; every window has one edge for each pair of nodes and `edge_count` |
  | `next(windows)` | `it = iter(windows)`, then `next(it)` |
  | `windows.g` | `windows.graph` |
  | `windows.weighted` | removed |
  | `windows.current_time` | `return_window=True`, which gives the start and the end of each window |

These calls raise an error now:

- `TemporalGraph(data)` raises a `ValueError` if the data has `time` instead of `edge_time`, or both. The
  text says what to write.
- A table with a column `time` or `edge_time` beside the column with the timestamps cannot be read as a
  temporal graph, because the column would replace the timestamps. `df_to_temporal_graph`,
  `read_csv_temporal_graph`, `read_sql` with `time_name`, `read_netzschleuder_graph` with `time_attr` and
  `add_edge_attributes` for a temporal graph raise a `ValueError`. Rename or remove the column. Tables of
  static graphs can have such a column.
- New timestamps raise a `ValueError` in the cases below. The graph is not changed then.
    - The two events of a contact of an undirected graph would get different times. Before, this split the
      contact without a message.
    - The timestamp of a single event is set, as in `t["edge_time", u, v] = x` or
      `t["edge_time", u, v, t0] = x`. Assign the times of all events with `t["edge_time"] = values`.
    - An attribute without the prefix `edge_`, such as `t["cost"]`, was assigned after the construction and
      has as many entries as the graph has events. It is not clear whether it has to move with the events.
      Store it as `t["edge_cost"]`, or remove it with `del t.data["cost"]`. If the graph has as many nodes as
      events, the attribute stays where it is, with a warning unless PyG uses the name for nodes, such as
      `x`. This also holds for `shuffle_time()`.
    - An attribute of the events has a type that cannot be sorted, such as a `deque`. Store it as a tensor, an
      array or a list. This also holds for `shuffle_time()`.
- `RollingTimeWindow` raises a `TypeError` for anything but a temporal graph, and a `ValueError` for a
  `window_size` or `step_size` that is not positive. In 0.3.2, `step_size=0` never ended and `window_size=0`
  gave graphs without edges.
- If the events have an attribute `edge_count` already, for example from a table with a column `count`,
  `to_time_aggregated_graph()` and `RollingTimeWindow` raise a `ValueError` until a rule says how to combine
  the counts: `edge_reduce={"edge_count": "sum"}`. The result then has the combined counts and not the number
  of events.

### Added

- `BaseGraph`, the common base class of `Graph` and `TemporalGraph`, for annotations and `isinstance`
  checks that accept both. It has what all graphs share, such as `n`, `nodes`, `mapping`,
  `node_attrs()`, `edge_attrs()`, `is_directed()`, `has_self_loops()` and `to()`, and cannot be
  instantiated. It is an abstract class, so a subclass of `Graph` or `TemporalGraph` with a metaclass of
  its own has to derive that metaclass from `abc.ABCMeta`.
- `TemporalGraph.num_events`, the number of stored events. This is the length of `temporal_edges` and the
  number of values of every attribute with one value for each event. A contact of an undirected graph
  counts twice, once for each direction, and a self-loop once.
- Reading one of the fifteen removed names, or `to_static_graph`, from a temporal graph raises an
  `AttributeError` that says
  what to write instead, for example "TemporalGraph.m no longer exists. Use t.num_events instead, which
  counts both stored events of an undirected contact." `hasattr` returns `False` for these names. A name
  that is read from the class, such as `pp.TemporalGraph.from_edge_index`, gives the usual error of
  Python.
- The annotations of `pp.plot`, `pp.layout`, `write_csv`, `write_sql`, `graph_to_df`,
  `add_node_attributes` and `add_edge_attributes` name `BaseGraph` for the graph, and the annotation of
  `to()` also accepts the name of a device, such as `"cpu"`. Nothing changes when the code runs.
- The test dependencies include `pytest-xdist`. `pytest -n auto` runs the tests on all cores of the
  machine, and CI runs them this way. A plain `pytest` runs them on one core, as before.
- `TemporalGraph.to_time_aggregated_graph()`, the static graph with one edge for each pair of nodes that has
  an event. It has all nodes, the node attributes, the attributes of the whole graph such as a title, and the
  number of events in `edge_count`. In an undirected graph, each direction has the number of contacts.
- The argument `edge_reduce` of `to_time_aggregated_graph()` and `RollingTimeWindow` combines the attributes of
  the events, for example `t.to_time_aggregated_graph(edge_reduce={"edge_weight": "sum"})`. The rules are
  `"sum"`, `"mean"`, `"min"`, `"max"`, `"mul"` and `"first"`, the value of the first event, which works for
  every kind of value, also for text. `{"edge_time": "min"}` gives the time of the first event of each pair.
  An unknown rule raises a `ValueError` and an unknown attribute a `KeyError`.
- An attribute of the events without a rule is left out with a warning that names it and shows a call that
  keeps it. `to_static_graph()` left them out without a message. `RollingTimeWindow` gives the warning once,
  when it is created. The timestamps are left out without a warning.
- The timestamps of a temporal graph can be given and assigned as a tensor, a numpy array or a list. The
  constructor accepted only tensors. The graph keeps a copy of times that are assigned.
- A printed temporal graph lists `edge_time` under the edge attributes.

### Fixed

- In the sum of two temporal graphs, an attribute without the prefix `edge_` that has one value for each
  event in both graphs stays with its events, also if the sum has as many events as nodes. In that case,
  the values could end up at the wrong events, with a warning. The warning is left for the one case in
  which the numbers do not tell whether the values belong to the events or to the nodes: both graphs and
  the sum have as many events as nodes. The values of a tensor are then left as they are, without a
  warning if PyG uses the name for node attributes, such as `x`. The prefix `edge_` avoids this. For all
  other sums, where the values were moved correctly, the warning is gone.

  An attribute without the prefix `node_` that does not have one value for each event in both graphs is
  joined and not sorted. 0.3.2 could sort the joined values with the edges if there were as many as
  events, and otherwise raised a `ValueError` if the name had the prefix `edge_`, was not `edge_label`
  and did not contain `index`.
- A temporal graph keeps an attribute that has one column for each event with its events. PyG stores an
  attribute in this way, like `edge_index`, if its name contains `index` or is `face`. The constructor
  and the sum of two temporal graphs sort its columns with the events, `get_window` and `get_batch`
  select them, `to_undirected` repeats them for the opposite direction, and new timestamps sort them
  with the events. In 0.3.2, the constructor took the rows for the events, except for a name without
  the prefix `edge_` in a graph with as many events as nodes. It raised an `IndexError` if there were
  fewer rows than events. Otherwise it kept only as many rows as events, without a message, and in
  another order if the events were not given in time order. The sum of two graphs that were constructed
  with such an attribute could lose rows in the same way or raise a `RuntimeError`. `get_window`,
  `get_batch` and `to_undirected` returned such an attribute with the prefix `edge_` as it was, with the
  columns of all events. For an `edge_label_index` of two events, they took the two rows for the events.

  The rule is that of `Graph`. With the prefix `edge_` and as many rows as events, the attribute has one
  row for each event. This also holds for a window or a batch that has as many events as the attribute
  has rows: the next call on it takes the rows for its events. The two rows of an `edge_label_index` are
  always the sources and the targets of node pairs; if there are not as many pairs as events, they stay
  as they are. Without the prefix `edge_`, the attribute is treated like every other attribute without
  it: `to_undirected` does not keep it, and `get_window` and `get_batch` leave it out. In a graph with as
  many events as nodes, the constructor does not take it for values of the events, `get_window` and
  `get_batch` keep all its columns, and new timestamps leave it as it is, with a warning. If it was
  assigned after the construction of any other graph, new timestamps raise a `ValueError`.

  The sum always joins a tensor with two or more dimensions in its columns if its name contains `index`
  or is `face`, as PyG does and as in 0.3.2. If such a tensor has one row for each event, the sum mixes
  up its values or raises a `RuntimeError`. Give a tensor with one row for each event another name.
- The constructor of `TemporalGraph` sorts a sparse tensor in COO layout that has one row for each event
  with the events, or one column for each event if its name contains `index`. It raised a
  `NotImplementedError`. Tensors in other sparse layouts, such as CSR, still raise an error. A sparse
  tensor whose name contains `adj` or `edge_index` is a matrix of the nodes for PyG and is not sorted.
- The constructor of `TemporalGraph` accepts two more kinds of values with as many entries as events. A
  subclass of `list` is sorted with the events, like a list, and stays an object of the subclass. A
  tuple of another kind, such as a named tuple or a `torch.Size`, is one value and stays as it is. Both
  raised a `TypeError`, or were replaced by their only entry in a graph with one event. The other
  methods treat such a value with the prefix `edge_` as 0.3.2 treated one that was assigned after the
  construction: `get_window` cannot select from it, `get_batch` returns a plain list or a part of the
  tuple, and `to_undirected` does not keep it.
- `Graph.to_undirected` keeps an edge attribute that is a subclass of `list` also if the constructor of
  the subclass cannot be called with the entries alone. The result is then a copy of the object with
  the entries of the new edges. It raised an error if the constructor needs more arguments, and lost
  the entries if the constructor takes its first argument for something else.
- A temporal plot no longer changes the window of the layout for the plots that follow. The first
  temporal plot of a session that computed a layout wrote the length of its graph into the default of
  `layout_window_size`, which means "all time steps". Later plots took that length as their window: a
  graph with twelve nodes and eleven time steps had one position for each node when it was plotted
  first, and nine positions for each node, between which the nodes move, when it was plotted after a
  graph with three time steps. A list given as `layout_window_size` with a negative entry was changed
  in the same way, and a tuple with a negative entry raised a `TypeError`. Now the default and the list
  stay as they are, a tuple is accepted, and the window of a plot does not depend on the plots before it.
- A temporal graph without events, for example an empty time window, can be printed. `start_time` and
  `end_time` of such a graph raise a `ValueError` that says that there are no events, and
  `RollingTimeWindow` gives no window for it. All of them raised a `RuntimeError` of PyTorch.
- `Graph.laplacian(edge_attr=...)` works with whole numbers and with `True` and `False` for every
  normalization. `normalization="sym"` raised a `RuntimeError` for them. Without normalization or with
  `"rw"`, small types such as `uint8` and `bool` could give wrong numbers, or an error for `bool`. The matrix
  has decimal numbers now, also without normalization, where it had whole numbers for whole-number weights.
- `MultiOrderModel.from_event_graph()` and `HigherOrderGraph.from_event_graph()` use the events of the event
  graph. Before, the model changed if the temporal graph that `event_graph.to_temporal_graph()` returned was
  shuffled or got other weights.
- `get_window()` and `RollingTimeWindow` compare decimal limits with whole-number times exactly. They compared
  them in float32, so for times in seconds since 1970, a window of 60.0 seconds, as in
  `t.get_window(start, start + 60.0)` or `RollingTimeWindow(t, 60.0)`, often had no events or the wrong ones.
  For small times and a step such as 0.1, single events were in the wrong window. Decimal times are compared
  with the limits as before.
- An attribute with the prefix `edge_` that has no value for each event, such as two colors for the whole graph,
  stays as it is in a window of a window. If the first window had as many events as the attribute has values,
  the second one cut it.
- The sum of a temporal graph and one of its windows or batches works also if the graph stores its number of
  nodes, as every graph from `from_edge_list()` does. It raised an `AttributeError`. It still does if the graph has
  an attribute without the prefix `edge_` or `node_`, such as a title.
- `Graph.m`, `Graph.to_undirected()` and `Graph.transition_probabilities()` are right for a graph with an
  attribute called `num_edges`. They took this attribute for the number of edges.
- The graph that `largest_connected_component` returns remembers that an edge attribute has one column
  for each edge, as PyG stores an attribute whose name contains `index`. A second call on the result, for
  example for the strongly connected component of a weakly connected one, cut the rows of such an
  attribute if the graph had as many edges as the attribute has rows, without a message.

### Known problems

- An aggregated graph `s` keeps an attribute with the prefix `edge_` that belongs to the whole graph, such as
  two colors in `s.data.edge_palette`. Three functions still take it for values of the edges. Remove it before
  the call, with `del s.data["edge_palette"]`.
    - `Graph.to_undirected()` raises an error, for example an `IndexError`. If a list or a tensor has at
      least as many entries as the graph has edges, the result has a selection of them without a message.
    - `pp.io.graph_to_df()` raises an `AttributeError` or a `ValueError`. If the value has exactly as many
      entries as the graph has edges, or is a tensor with a single number, the table has it as a column
      without a message.
    - `pp.io.write_csv()` raises the same errors and writes the same column.
- `Graph.to_undirected()` takes the rows of an attribute for the values of the edges, also if it has one column
  per edge, which the aggregation can produce for a name with "index", such as `edge_pair_index`.
- The results of `TemporalGraph.to_undirected()` and of the sum of two windows do not know which values belonged
  to the whole graph, or that an attribute had one column per event. If the result has as many events as such an
  attribute has entries or rows, it takes these for the values of its events.

## [0.3.2] - 2026-12-30

Repairs for errors that gave a wrong result or lost data without a message, and for the security
problems of the plots, of `read_sql` and of the import. Functions keep their names and arguments; the
only names that are removed are three of `pathpyG.utils.logger`. Some calls that gave a wrong or unsafe
result now raise an error or give a warning, and so do a few that worked, such as SQL in the table names
of `read_sql`. The section "Changed" lists these errors and warnings and other new behaviour, "Fixed"
lists the results that are different now, and "Known problems" lists what is not repaired yet.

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
- Input that gave a wrong result without a message, or an error that did not name the cause, is refused:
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
    - An edge table with a column `index` or `edge_index`, the name under which a graph stores its
      edges, raises a `ValueError` that names the column. For the edges a→b, b→c, c→a,
      `add_edge_attributes(table.reset_index(), g)` replaced the edges, and `g.edges` was
      `[('a',), ('b',), ('c',)]`. The readers refused almost every such table before too, but the
      message did not name the column. SQLite tables that pandas wrote without `index=False` usually
      have this column.
    - The same holds for the names with which higher-order graphs and event graphs store what their
      nodes stand for: `sequence` in the node table of both and `time` in the node table of an event
      graph, each also with its prefix. Other graphs accept these names as before.
    - A column `delta` or `edge_delta` in the edge table of an event graph raises a `ValueError` if it
      would change a waiting time. A column `delta = 50` made `edge_delta_map()` return 50 for every
      edge. A column that repeats the stored values is accepted and the stored values are kept, so the
      table that `graph_to_df` returns for an event graph can be given back with more columns as before,
      also after it was written to a CSV file and read again. A column `first_order_node` or
      `edge_first_order_node` for a graph of order 0 is checked in the same way; its rows must have the
      order of the edges.
    - A table with two columns that would get the same name in the graph, such as `weight` and
      `edge_weight` or `size` and `node_size`, raises a `ValueError` that names both. The values of the
      first column were lost.
    - `add_edge_attributes` raises a `ValueError` for a temporal graph in which a pair of nodes has
      several events, unless `time_attr` names the column with the timestamps. Events got the values of
      other events: for the events (a, b, 1), (a, b, 5), (b, c, 7) the values 1, 2, 3 became 2, 2, 3.
      Such a call now needs `time_attr` also if all events of a pair have the same value, where the
      result was right for rows in the order of the graph.
    - `add_edge_attributes` raises a `ValueError` if a table has the right number of rows but not one
      row for each edge, and names the nodes of such an edge. A table that named one edge twice and
      another one not at all was accepted: for the edges a→b, b→c, c→a and the rows a→b 1, a→b 2, b→c 3,
      the edges got the values 1, 1, 2.
    - `add_node_attributes` raises a `ValueError` for a table with the column `index` if only some nodes
      of the graph have an ID and these IDs are not 0, 1, 2, ... in this order. The values could be
      shifted: with the edges 1→2 and 2→3 and `num_nodes=4`, node 1 got the value of row 0.
    - A number with decimals in a column that is read as whole numbers, because its first value is a
      text such as `"1"`, raises a `ValueError` that names the column and the value. The values
      `"1", 2.7, 3` became 1, 2, 3. SQLite columns without a declared type can hold such values.
    - The readers of temporal graphs (`df_to_temporal_graph`, `read_csv_temporal_graph`, `read_sql` and
      `read_netzschleuder_graph`) raise a `ValueError` for a table in which a row has no timestamp. The
      message names the column and shows how to remove such rows. An event without a time got the time
      `nan`: with `delta=5`, the events (a, b, 1), (b, c, missing), (c, d, 3) gave the path a→b→c. For
      text and dates, the readers raised an error before too, but it did not name the cause.
    - `time_rescale=0` raises a `ValueError`. The timestamps became infinite, and a timestamp 0, such as
      the first one of a table with dates, became `nan`. Infinity and `nan` as `time_rescale` raise a
      `ValueError` too; they turned every timestamp into 0, -1 or `nan`.
    - `read_netzschleuder_graph` raises a `ValueError` if the edges have no attribute with the name in
      `time_attr`, and lists their attributes. If the record had an attribute `t`, its values were used
      after a typing error in `time_attr`.
    - `read_netzschleuder_graph` raises a `ValueError` for a record with an edge to a node that the
      record does not have. For two nodes and the single edge 0→5, it returned a graph in which node 5
      had the name of node 1.
    - `write_sql` raises a `ValueError` if `edge_table` and `node_table` name the same table, and writes
      nothing. SQLite does not distinguish the upper and lower case of the letters A to Z in the names
      of tables, so `"edges"` and `"EDGES"` are refused too. With the same spelling for both, the nodes
      replaced the edges without a message, and the edges were lost. With `"edges"` and `"EDGES"`, the
      call failed after the edges were written, so that an existing file had the new edges next to the
      old nodes.
    - In a TikZ plot, `node_color` and `edge_color` raise a `ValueError` for a color with `#` that does
      not have 3, 4, 6 or 8 hexadecimal digits. With 5, 7 or more than 8 digits, the color was black or
      almost black: `node_color="#12345"` drew almost black nodes. Other wrong codes, such as `#12` or
      `#gg0000`, raised a `ValueError` before too, but it did not name the argument.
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
- The readers of temporal graphs give a `UserWarning` in three situations that gave no message. Except
  for the corrections under Fixed, the timestamps are the same as before:
    - `time_rescale` leaves a remainder that is cut off. The times 5, 10, 15 with `time_rescale=10`
      still become 0, 1, 1. The warning says how many timestamps are concerned, because events can
      become equal, and equal events are dropped unless `multiedges=True`.
    - A date loses a fraction of a second. Dates still become whole seconds since the first one, so
      events at 00:00:00.100, .500, .900 and 00:00:01.100 have the times 0, 0, 0, 1.
    - `timestamp_format` is another format than the default and the column holds numbers. The format is
      used only for text, so the days 20240131 and 20240201 in a CSV file stay these numbers with
      `timestamp_format="%Y%m%d"` and are 70 units apart. As text, they are 86,400 seconds apart.
- `read_netzschleuder_graph` with `time_attr` returns an undirected `TemporalGraph` if the record is
  undirected, as it does without `time_attr`. Each contact is stored in both directions, and `g.m`
  counts it once. Before, each contact was one directed event: the contacts 0–1 at time 20 and 1–2 at
  time 40 gave no event from 2 to 1. Code that adds the opposite events itself no longer needs to do so.
  A contact that the file names as 0, 1 and as 1, 0 at the same time counts once and has the attributes
  of the first row, unless `multiedges=True`.
- `df_to_graph` and `df_to_temporal_graph` leave the data frame of the caller unchanged (see Fixed). A
  table without a header therefore keeps its column names 0, 1, 2, and `df["v"]` after the call raises a
  `KeyError`.
- If `add_edge_attributes` or `add_node_attributes` refuses one column of a table, it stores none of
  them. The columns before it were stored.
- Timestamps given as whole numbers stay whole numbers with `time_rescale=1.0`, as with
  `time_rescale=1`. They became decimal numbers with the same values, and values above 2**53 were
  rounded. Dates and text still become decimal numbers with `time_rescale=1.0`.
- Importing pathpyG no longer configures logging, so a program keeps its own settings, and no file is
  written. The import replaced the handlers of the root logger, set its level to `ERROR`, switched off
  every logger that existed before, and created the file `pathpyG.log` in the current folder. A
  `logging.basicConfig(...)` before the import was undone, and one after it had no effect without
  `force=True`. In a folder without write permission, the import raised a `PermissionError`. Warnings
  that the program or another library logs were hidden after the import and appear again. A program that
  relied on the old settings has to configure logging itself. The first video does not change the root
  logger either: manim would add its own handler to a root logger without handlers and set its level to
  `INFO`, and pathpyG prevents that. A file `logging.toml` in the current folder is no longer read (see
  Security); a program that used such a file for its settings has to load it itself with
  `logging.config.fileConfig`.
- The log messages of pathpyG are silent until a program asks for them, for example with
  `logging.basicConfig(level=logging.INFO)` before or after the import. Setting only the level of the
  root logger, which was enough in release 0.3.1, no longer shows them. To write them to a file, add a
  `logging.FileHandler` to the logger `pathpyG` and set the level of this logger to `logging.INFO`. A
  program that calls `logging.config.fileConfig` or `logging.config.dictConfig` after the import must
  set `disable_existing_loggers` to `False`; otherwise Python switches off the loggers of pathpyG,
  unless the configuration names the logger `pathpyG`.
- Every module logs under its own name, such as `pathpyG.io.pandas`. All these loggers are below the
  logger `pathpyG`, so its level and its handlers apply to all messages of the library. Before, the
  messages went to the root logger, together with those of other libraries. `pathpyG.logger` is now the
  logger `pathpyG`. It was a logger with the name `pathpyg`, which had no influence on these messages,
  so `logging.getLogger("pathpyg")` has to be changed to `logging.getLogger("pathpyG")`. A program that
  writes its own messages with `pathpyG.logger` has to configure logging to see them:
  `pathpyG.logger.info("text")` printed the text and wrote it to `pathpyG.log`, and is now silent.
- Messages about a result that may differ from what was asked for are now warnings of the type
  `UserWarning` that name the line of the caller. Release 0.3.1 had them as log records, which its
  settings did not show, except for the failed GIF conversion. A program that turns warnings into
  errors, for example with `warnings.simplefilter("error")` or with `filterwarnings = error` in pytest,
  now gets an exception where release 0.3.1 continued. These calls warn:
    - `read_sql`, if the edge table has no column with the name in `time_name`, for example after a
      typing error or if only upper and lower case differ. It still returns a static graph.
    - `write_sql`, before it replaces a table in an existing file. The warning names the tables and says
      that all other tables are kept. The log record said that the file would be overwritten, also for a
      file with neither of the two tables, for which there is no warning now. As before, only these two
      tables are replaced.
    - `extract_causal_paths`, if `max_length` cuts off a path. The warning counts only these paths. The
      log record counted every path that had reached `max_length`: for the events (a, b, 1), (b, c, 2),
      (c, d, 3), (x, y, 1), (y, z, 2) and `max_length=2` it named 2 paths, and the warning names 1,
      because x→y→z is complete. The paths that are returned are the same.
    - `temporal_clusters` with an `order` of 2 or more, if nodes have no outgoing edge.
    - The constructor of `HigherOrderGraph`, if the mapping has more or fewer IDs than the graph has
      nodes. For a graph of order 1, too few IDs raise a `ValueError`, as before, unless
      `first_order_mapping` or `n_first_order` is given.
    - `from_temporal_graph` and `from_event_graph` of `MultiOrderModel` and of `HigherOrderGraph`, if
      there is no time-respecting walk of the needed length, so that no edge has a weight above 0.
    - `MultiOrderModel.log_likelihood`, if `data` is a model for walks of another length, or if a model
      from path data is compared with one from a temporal graph.
    - Plots with the manim backend, if a temporal graph has the same event several times. The warning
      names the times, and the edge is drawn once, as before. They also warn if the conversion to a GIF
      fails, for example because FFmpeg is not installed; `pp.plot` then still ends with a
      `FileNotFoundError`, as before.
- Errors are no longer logged before they are raised. In release 0.3.1 the text of most errors was also
  printed to the standard output and written to `pathpyG.log`, even if the program handled the
  exception. A program that looked for errors there has to catch the exception instead.
- The message that the matplotlib backend draws straight instead of curved edges, because the arrowheads
  are too long, is now a log record of the level `INFO`; it had the level `WARNING`. It no longer
  appears for time-unfolded plots, whose edges are straight anyway. The plots are the same.
- `read_sql` takes the names in `edge_table` and `node_table` literally (see Security); only the upper
  and lower case of the letters A to Z still does not matter. These forms worked before and now raise
  the error "no such table": SQL in the name, such as `"edges WHERE weight > 0"` or a query in
  parentheses; the name of the database in front, such as `"main.edges"`, for which `"edges"` is enough;
  a name that already has quotation marks or brackets, such as `'"my edges"'` or `"[my edges]"`, which
  is now written `"my edges"`; and a space, a line break or a semicolon before or after the name, such
  as `"edges "`. To read a part of a table, select the rows with `pandas.read_sql_query`, rename the two
  columns of the edges to `v` and `w`, and pass the data frame to `df_to_graph`, or rename the column
  with the timestamps to `t` as well and use `df_to_temporal_graph`. A view in the database can be read
  by its name, as before.
- With `d3js_local=False` in the plot call or `d3js_local = false` in the `[visualisation]` table of the
  configuration, a saved HTML file now loads d3 from jsDelivr, as the setting says, and needs the
  internet when it is opened. The same holds for the page that `show()` opens in the browser if
  `interactive` is `false` in the `[environment]` table. The setting was ignored there, and the page
  contained d3 (see Security). Remove the setting to get a page that works offline.
- `to_html()` of a d3.js plot no longer depends on an earlier `save()` or `show()`. Without the setting
  `d3js_local`, it always returns a page that loads d3 from jsDelivr. Before,
  `pp.plot(g, filename="plot.html").to_html()` returned a page that contained d3. Pass `d3js_local=True`
  to `pp.plot` for a page without remote code.
- The two texts that `to_json()` of a d3.js plot returns, and the same data in the source of the HTML
  page, contain the characters `<`, `>` and `&` as `\u003c`, `\u003e` and `\u0026` (see Security). The
  values are the same after `json.loads`. Only code that searches or compares this text has to be
  adapted.
- A local file for `node_image` that is not a PNG, JPEG, GIF, WebP, BMP, AVIF or SVG image raises an
  `AttributeError` that names the file (see Security). This includes images in other formats, such as
  ICO, TIFF or a compressed SVG file (`.svgz`), which were embedded before; convert them first. The
  check looks at the start of the content, not at the name of the file, and is made for every plot
  backend.
- Sizes, opacities and the margin of a TikZ plot must be numbers or numbers with a TeX unit, such as
  `2`, `"2"` or `"2mm"`. `node_size` must be a number and not a text; a text raised a `TypeError`
  before. Any other value raises a `ValueError` that names the argument and the value, also if a `.tex`
  file is saved. Expressions such as `edge_size="1+1"` or `margin="1/2"` worked and are refused now,
  because they are TeX code (see Security): give the result, for example 0.5. A value such as
  `edge_size="thick"` could be saved as a `.tex` file, and for a PDF file it raised an `AttributeError`
  without a text. Missing values are not refused (see Known problems).
- In a TikZ plot, every node and every edge needs a color. A missing one, as in
  `node_color=["red", None, "blue"]`, raises a `ValueError`. Before, the `.tex` file of this example was
  saved but could not be compiled, and saving a PDF file raised an `AttributeError`.
- The name of a node is no longer read as a formula in TikZ plots and manim videos (see Fixed). A node
  `x_1` was drawn as x with the subscript 1, `x^2` with a superscript, and in a manim video `\alpha` as
  the Greek letter. The names are now shown as they are written. For a formula in a TikZ picture, save
  the plot as a `.tex` file and change the label there, for example `$x\_1$` to `$x_1$`.
- The TikZ names of some nodes in saved `.tex` files are different. This matters only if you add your
  own TikZ code to such a file. A name is kept if it has only the letters a to z and A to Z and digits,
  or several such parts joined by the arrow `->`, such as `a`, `10` and `a->b`. Every other node, such
  as `x_1` or `New York`, is called `node--` with a number, such as `node--0`; its own name was used
  before. In a time-unfolded plot, the time follows a kept name after a hyphen: node a at time 0 is
  called `a-0`; it was `a0`. A node with another name gets one number for each time there. The label of
  a node is now written in braces, `label={$a$}` instead of `label=$a$`, which changes the text of the
  file but not the picture.
- TikZ pictures are compiled without shell commands (see Security). An option in `latex_class_options`
  that needs one, such as `convert`, has no effect, and the call does not report it. Other options, such
  as `border=2mm`, work as before.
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
- `add_edge_attributes` is faster for large static graphs: for a table with 200,000 rows and integer
  node IDs it takes about two thirds of the time, and with the rows in random order a little more than
  half. With `time_attr` it takes about as long as before, and for a few rows about 0.2 ms instead of
  0.05. Reading a table of this size with a column of dates takes about twice as long, about 75 ms
  instead of 36 on an Apple M-series CPU, and with a decimal `time_rescale` about 10 percent longer. If
  timestamps with decimals give quotients above 2**45 (about 3.5e13), it takes about 60 percent longer.
  `read_netzschleuder_graph` with `time_attr` takes about twice as long for an undirected record,
  because it stores twice as many events. Other tables of this size are not read more slowly.
- The README says that this repository is an independent fork and how to install one of its versions.

### Removed

- `path`, `loggingfile_name` and `loggingfile_path` of `pathpyG.utils.logger`, which described the
  logging file that is no longer used, and the file `logging.toml` in the package.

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
  graph; both raised a `TypeError`.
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

Tables and attributes:

- `add_node_attributes` and `add_edge_attributes` store every value at the node, edge or event that its
  row names. This holds for every order of the rows, and in `read_sql` for the node table. Unless the
  rows had the order of the graph, the values could land on the wrong nodes and edges: the rows (b, 20),
  (c, 30), (a, 10), (d, 40) gave a the value 30, b 10, c 20 and d 40, and 14 of the 24 orders of four
  rows were wrong. Attributes should be added again if the rows of the table were not in the order of
  `g.nodes` or `g.edges`. A graph sorts its edges, so this can also concern a table in the order of the
  edge list from which the graph was made.
- In `add_edge_attributes`, parallel edges and equal events get their own values: the first row of a
  pair of nodes belongs to its first stored edge, the second row to the second one. Several of them
  could get the same value: for the edges a→b, a→b, b→c the values 1, 2, 3 became 2, 2, 3.
- `add_edge_attributes` accepts tables for undirected graphs, static and temporal: either one row per
  edge, whose values count for both directions, or one row for each stored edge, as `graph_to_df` writes
  them. The first form raised an `IndexError` or stored too few values, and the second one was refused.
  For the result of `TemporalGraph.to_undirected()`, the first form was refused, and the second one gave
  wrong values for most orders of the rows.
- `add_edge_attributes` with `time_attr` compares with the current timestamps of a graph, also after a
  new tensor was assigned to `g.data.time`. It could compare with the old ones.
- `df_to_graph` and `df_to_temporal_graph` no longer change the data frame that they read. With the
  times 50 and 100, a call with `time_rescale=10` wrote 5 and 10 into the table, and the same call again
  gave the times 0 and 1.
- `graph_to_df`, `temporal_graph_to_df`, `write_csv` and `write_sql` write the attributes in the order
  in which the graph stores them, and `Graph.edge_attrs()` and `Graph.node_attrs()` return them in this
  order. The order changed from run to run, so that the columns of a file without a header could not be
  told apart.
- `Graph.to_undirected()` and `EventGraph.reduce_delta` accept edge attributes that are lists or tuples;
  they raised a `TypeError`. `reduce_delta` also works for an event graph with one edge and an attribute
  that is a list, a tuple or a numpy array. It raised an `IndexError`, or stored the value itself if the
  edge was removed.
- If `read_sql` or `read_netzschleuder_graph` renames a column to `v`, `w` or `t` and the table has
  another column with this name, the error names both columns. Before, it did not name the cause.

Timestamps:

- Without `time_rescale`, the readers of temporal graphs keep the decimals of timestamps that are
  numbers. Every such time was rounded down: the events a→b at the times 0.1, 0.5 and 0.9 became one
  event at the time 0. An infinite timestamp stays infinite; it became `nan`. Results for tables with
  decimal timestamps should be computed again.
- `time_rescale` divides whole timestamps exactly by the number that it stands for: the decimal number
  as it is written, with up to 15 digits, or a simple fraction such as 2 / 3. The times 1, 2, 3 with
  `time_rescale=0.1` became 9, 19, 29 and are now 10, 20, 30, and the time 10 with
  `time_rescale=1 / 0.7` became 6 and is now 7. The time 1699999999999999999 with `time_rescale=1e9` was
  rounded up to 1700000000 and is now 1699999999. The quotients are still rounded down. For timestamps
  with decimals, a quotient that is whole up to rounding errors counts as whole: 0.3 with
  `time_rescale=0.1` gave 2 and now gives 3. This covers the rounding of numbers as they are written.
  Times from a calculation, such as 100.1 - 100, can be further from a multiple and are then rounded
  down as before, with the warning. For a column of integers and an integer `time_rescale`, the results
  are the same as before. The docstring of `df_to_temporal_graph` describes the precision; see also
  Known problems.
- A date with a fraction of a second is never rounded up to the next second. The time
  `2024-04-30 23:59:59.999999999`, counted from 2024-01-01, became 10454400 seconds and is now 10454399.

netzschleuder:

- In a graph from `read_netzschleuder_graph`, the ID of every node is its position in the record, so
  that names and other attributes belong to the right node and `g.nodes` works. A node without edges
  shifted them: for the nodes zero, one, two, three and the edges 1→2 and 2→3, node 1 had the name zero,
  and `g.nodes` raised an `IndexError`. Records in which a node before the last ones has no edge should
  be read again.
- `list_netzschleuder_records` joins several parameters with `&` and encodes their values. With
  `tags="Temporal", full="true"` it sent one parameter `tags` with the value `Temporal?full=true`. A
  list gives one parameter for each item: `tags=["x", "y"]` sent the text of the list and now sends
  `tags=x&tags=y`. Give the values as plain text: a value that is already encoded is encoded twice.

Databases:

- `read_sql` reads tables whose names contain spaces, hyphens or other special characters, begin with a
  digit or are words of SQL, such as `"my edges"`, `"2024-edges"` or `"order"`. `write_sql` could write
  such tables, but `read_sql` raised an error for them or, in some cases, read another table (see
  Security).
- `read_sql` closes the database at once also after an error, for example for a table that does not
  exist. The connection could stay open for some time after the error.

Plots:

- Labels in TikZ plots show the name of a node as it is written, also in higher-order and time-unfolded
  plots. `node_1` was drawn with 1 as a subscript and `New York` without the space. Names such as `50%`,
  `a&b`, `a,b`, `#1`, `1.5` or `Zürich` stopped the compiler, so that saving a PDF file raised an
  `AttributeError`; they work now. Some letters still do not work (see Known problems).
- Labels in manim videos show the name of a node as it is written. `node_1` was drawn with 1 as a
  subscript, `New York` without the space, `50%` without the percent sign and `a&b` as ab. Names such as
  `#1`, `$x$` or `Zürich` stopped the rendering with a `ValueError`; they work now.
- Edges in TikZ plots start and end at the right nodes, whatever the names are. For the edges 30:1→60:1
  and 60:1→90:1, both edges started in empty space, and in a graph with the nodes `a` and `a.north`, the
  edges of `a.north` were drawn from `a`. In time-unfolded plots with ten or more time steps, two nodes
  could be mixed up if the name of one is the name of the other followed by digits, such as `1` and `11`
  or `a` and `a1`: the edge from node 1 at time 10 was drawn from node 11 at time 0. Pictures with such
  names should be made again.
- A TikZ plot can be saved more than once, for example
  `p = pp.plot(g, backend="tikz", filename="a.tex")` and then `p.save("b.pdf")`. Every call of `save` or
  `to_tex` after the first one raised an `AttributeError`.
- If a TikZ plot cannot be saved or shown, the program stays in its working directory, the temporary
  folder is removed and an existing `.tex` file keeps its content. Before, the program could stay in a
  temporary folder, for example after a failed SVG file, and the next file with a relative name was
  saved there. An existing `.tex` file was emptied if an argument such as `width` was not valid.
- If a manim video cannot be rendered, converted or saved, the program returns to its working directory
  and the temporary folder is removed. The folder was left behind, and after an error during the
  rendering, the program stayed in it.
- Showing a d3.js plot no longer fails if jsDelivr accepts the connection but does not answer in time or
  closes it; the plot then uses the copy of d3 in the package. Before, `pp.plot(g)` raised a
  `TimeoutError` or a `ConnectionResetError`. Without any connection, the copy was used before too.
- Showing a d3.js plot contacts jsDelivr only if the choice depends on it. With `d3js_local` set, or if
  `show()` opens the plot in the browser because `interactive` is `false` in the `[environment]` table
  of the configuration, no request is sent. Before, every call of `show()` sent one.
- Saving a d3.js plot as an HTML file works with a system text encoding such as Latin-1 or the usual one
  of Windows; the file is always written as UTF-8. With such an encoding,
  `pp.plot(g, filename="plot.html")` raised a `UnicodeEncodeError` and left an empty file.

Error messages:

- The errors of the plot functions say what is wrong. The exception had no text for an unknown
  `backend`, a backend that cannot be imported, an invalid color, a `layout` or `layout_window_size` of
  a wrong type, a missing image file, and a list of sizes, opacities or images with the wrong number of
  values: `pp.plot(g, backend="unknown")` raised an empty `KeyError`, and the reason was only in the
  log. It now contains `The backend <unknown> was not found.`
- If `latexmk` or `dvisvgm` fails, the `AttributeError` contains the output of the program. The
  exception was empty, and the output was only in the log. If TeX had cut a character such as `ü` in two
  in its output, a `UnicodeDecodeError` was raised and the message of TeX was lost.
- If a kind of plot is not supported by a backend, the `ValueError` names the backend. For a static
  graph and `backend="manim"`, the log named matplotlib.
- Four other errors contain what only the log said: a `Graph` whose edge index does not fit the number
  of nodes names this number, `temporal_clusters` names the step at which a walk cannot continue,
  `MultiOrderModel.log_likelihood` names the node that the model does not know, and
  `EventGraph.from_temporal_graph` names the number of distinct timestamps if the graph has too many
  nodes and timestamps.

### Security

- Importing pathpyG no longer reads a file `logging.toml` from the current folder. Such a file could run
  any Python code during the import, so it was enough to start Python in a folder that someone else had
  prepared and to import pathpyG.
- Text from a graph can no longer run as a script in a d3.js plot. A node name, a color, a size or an
  image address with HTML code in it, for example from a CSV file of someone else, could end the script
  of the page and start its own when the page was opened. The same was possible with additional keyword
  arguments of `pp.plot` and with values of the configuration. This concerned static, temporal,
  time-unfolded and higher-order plots, in saved files and in notebooks. Labels look as before: a node
  `<b>x</b>` is shown with its tags. A node with the name `<!--<script>` gave an empty page and is now
  drawn. HTML files and notebook outputs from earlier versions stay as they are; create them again if
  the data came from others.
- Text from a graph can no longer run commands or add TeX code when a TikZ plot is saved. In release
  0.3.1, a prepared node name, or a prepared text in a column such as `edge_weight` or `edge_opacity` of
  a CSV file, could run any command on the computer when the plot was saved as a PDF file. With a
  prepared weight, the call ended without an error. Names are now escaped, and sizes, opacities, the
  margin and colors are checked (see Changed). A `.tex` file that release 0.3.1 saved from data of
  others can still contain such a command: save it again before you compile it.
- TikZ pictures are compiled with shell commands switched off, for PDF and for SVG files. For PDF files,
  they were switched on. `latex_class_options` is still used as TeX code, so do not take its value from
  others.
- The name of a node can no longer run LaTeX commands when a temporal graph is saved with the manim
  backend. A prepared name could write a file into the temporary folder of the rendering.
- `read_sql` reads the table of exactly the given name. Before, the names in `edge_table` and
  `node_table` were read as SQL, so a name from an untrusted source could return the rows of other
  tables in the same file. An ordinary name could give the wrong table too: `edge_table="edges old"`
  returned the table `edges` without a message, also if the file had a table `edges old`. A name that is
  not in the file now raises the error "no such table"; see Changed for calls that have to be adapted.
- A local file is embedded in a plot as a node image only if its content starts like a PNG, JPEG, GIF,
  WebP, BMP, AVIF or SVG image. Before, any file was embedded, also if its path was stored in the graph:
  a node table with the path of a private text file in the column `node_image` put the content of that
  file into the saved HTML page, and whoever got the page got the file. Any other file now raises an
  `AttributeError`.
- `d3js_local=True`, the setting for a plot that loads no code from the internet, works as an argument
  of `pp.plot` and in the `[visualisation]` table of the configuration. When a plot was shown, it was
  ignored there without a message, so a plot in a notebook still loaded d3 from jsDelivr; only the top
  level of the configuration, `pp.config["d3js_local"] = True`, had an effect. The argument now comes
  first, then the `[visualisation]` table, then the top level; `None` counts as not given. `to_html()`
  follows the setting too, where it ignored the top level unless the plot was saved or shown before. In
  a file `pathpyG.toml`, write `d3js_local = true` above the first table, or into a complete copy of the
  `[visualisation]` table, because a table in this file replaces the whole default table.
- Plots that load d3 from jsDelivr, as plots in notebooks do by default, name the exact release 7.9.0,
  which is also the release of the copy in the package. They asked for the newest release 7.x, so a new
  release of d3 reached every notebook without a change in pathpyG. Notebooks keep the old address in
  their saved output until they are run again.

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
  `Graph.to_undirected()` keeps the value of the first of several edges that it merges, and drops
  attributes without a prefix.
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
- A `time_rescale` with more than 15 digits that is no simple fraction, such as the result of
  `1 / 1234.567891`, is used as it is stored. A multiple of the number that was meant can therefore
  become one too low, as in release 0.3.1, now with a warning: the time 1000000 gives 1234567890, not
  1234567891.
- With a decimal `time_rescale` the timestamps are decimal numbers, which cannot hold every whole number
  above 2**53. The times 1700000000000000000 and 1700000000000000100 with `time_rescale=0.5` become
  equal without a message.
- For timestamps with decimals, `time_rescale` takes a quotient that is whole up to floating-point error
  for whole. A time that is only a few floating-point steps below a multiple is therefore rounded up to
  it. This concerns timestamps that use the full precision of a decimal number, such as
  3805373432584348.5: with `time_rescale=4950.0` it gives 768762309613, and the later time
  3805373432584349 gives 768762309612 with the warning.
- `read_sql` drops parallel edges and equal events without a message and has no option to keep them. If
  the edge table has no column with the name in `time_name`, for example after a typing error, it
  returns a static graph, with a warning.
- An undirected graph that is read from a table keeps one edge for each pair of nodes, also with
  `multiedges=True`. If the rows a, b and b, a have different values, only one of them is kept for both
  directions. This concerns `df_to_graph` and `read_csv_graph` with `is_undirected=True`, and
  `read_netzschleuder_graph` without `time_attr`.
- `df_to_graph(multiedges=True)` does not always keep the order of parallel edges, so that attributes
  from this table and from a later `add_edge_attributes` can belong to different rows. Put all
  attributes into the first table, or add columns to the table that `graph_to_df` returns.
- The CSV readers turn node IDs into numbers if all IDs in a column look like numbers, so the nodes `01`
  and `1` become one. To keep them apart, read the file with
  `pandas.read_csv(..., dtype={"v": str, "w": str})` and give the table to `df_to_graph` or
  `df_to_temporal_graph`.
- `write_csv` does not store whether a graph is undirected. `read_csv_temporal_graph` reads the file of
  an undirected temporal graph as a directed one with an event for each direction. For a static graph,
  use `read_csv_graph(..., is_undirected=True)`.
- A table without rows cannot be read, as before: `df_to_graph` raises an `IndexError` for an empty CSV
  file, `add_edge_attributes` for the table of an event graph without edges that comes from a CSV file,
  and `read_netzschleuder_graph` for a record without edges.
- Lists of decimal numbers in the text cells of a CSV file or a database, such as `"[0.1, 0.2]"`, are
  stored with 32 bits, about seven digits.
- A d3.js plot that is shown in a notebook, and the page that `to_html()` returns, still load d3 from
  jsDelivr unless `d3js_local` is set. Set `pp.config["d3js_local"] = True` after the import, or pass
  `d3js_local=True`, for plots without remote code. Saved HTML files contain d3 by default. Version
  0.3.3 changes this.
- A path or web address for a node image can come from the graph itself, from the node attribute
  `node_image`, which a column `node_image` or `image` of a node table sets. An image file on your disk
  is then embedded in the page without a message, and a web address is loaded by everyone who opens the
  page. Check this attribute before you plot data from others.
- `node_image` has to name an image for every node. With `node_image={"a": "a.png"}` for a graph with
  more nodes, or a node table with an empty cell in the column `node_image`, `pp.plot` raises an
  `AttributeError` that does not name the cause. A time-unfolded plot (`kind="unfolded"`) with node
  images raises the same error unless a dictionary names an image for every node at every time of the
  plot, such as `{("a", 0): "a.png", ("a", 1): "a.png", ...}`.
- Names with characters that pdfTeX does not know still stop the compiler if a TikZ plot is saved as a
  PDF or SVG file. These are Greek and Chinese letters, emojis, and also some letters and signs of
  European languages, such as `ą`, `ę`, `đ`, `ð`, `þ` and `«`. Use `show_labels=False`.
- A hyphen in a name is drawn as a minus sign in TikZ plots and manim videos. In TikZ plots of static
  graphs, `->` in a name is drawn as an arrow. In manim videos, a name with a character outside ASCII,
  such as `Zürich`, is drawn in another font than other names: upright instead of italic. An emoji in a
  name is not drawn. In TikZ plots and manim videos, a control character in a name still stops the
  program with an error if the labels are shown.
- A TikZ plot with labels cannot be compiled if the mean `node_size` is below about 1.7, because the
  size of the labels becomes 0. Use `show_labels=False` for such small nodes.
- A TikZ plot leaves out an edge whose size, weight or opacity is missing, for example because of an
  empty cell in a CSV file, and gives no message. With pandas 2, `nan` is written for the edge, and the
  picture cannot be compiled. A node with a missing size or opacity is left out too; if it has edges,
  the picture cannot be compiled.
- Colors with an opacity, such as `#ff0000ff` or `#f00f`, are accepted in TikZ plots but drawn black or
  almost black. Use `#ff0000` together with `node_opacity` or `edge_opacity`. Colors with three digits
  are drawn too dark in TikZ plots unless every digit is 0 or f: `#888` is drawn as (80, 80, 80) instead
  of (136, 136, 136). Write all six digits, `#888888`.
- The argument `curved` of `pp.plot` has no effect. The edges of a directed static graph are curved,
  except that the matplotlib backend draws all edges straight if the arrowheads are too long for one of
  them, which is common for 20 or more nodes. The edges of undirected graphs and time-unfolded plots are
  straight. For straight edges in a directed graph, set `p.config["curved"] = False` for the result `p`
  of `pp.plot` and call `p.save(filename)`.
- The matplotlib backend does not draw the self-loops of an undirected graph and gives a
  `RuntimeWarning` (`invalid value encountered in divide`). In a directed graph a self-loop has the
  length 0, and all other edges become straight.
- A `layout` that gives all nodes the same x value or the same y value, such as
  `{"a": (0, 0), "b": (1, 0)}`, gives no usable plot, in most cases without a message: the matplotlib
  backend draws nothing, a `.tex` file has no nodes, so that saving as PDF or SVG raises an
  `AttributeError`, and a d3.js page has `NaN` as the x or y coordinate. A graph with a single node
  gives an empty matplotlib picture too.
- The first plot with the manim backend sets the level of the logger `manim` to `WARNING`, and the
  import of manim, which happens at this plot unless the program has imported manim itself, sets the
  levels of the loggers `matplotlib` and `PIL` to `INFO`, also if the program had set other levels
  before. Levels that are set after this plot are kept.
- A plot with the manim backend leaves its settings in `manim.config`: a white background, a size of
  1920 x 1080 pixels, 60 frames per second, and a media folder and an output file in a folder that no
  longer exists. A program that renders its own manim scenes afterwards has to set these values again,
  including `manim.config.output_file = ""`; otherwise its video is written to a temporary folder, or
  manim raises a `FileNotFoundError`.
- Every plot with the matplotlib backend leaves its figure open and makes it the current figure, also if
  it is only saved to a file. Later `plt` calls of the program draw into this figure, and matplotlib
  gives a `RuntimeWarning` after more than 20 plots. Call `plt.close("all")` after such plots.
- `write_sql` replaces the two tables one after the other and does not undo the first step if the second
  one fails, for example if an attribute of the nodes has several values per node, which SQLite cannot
  store, or if `node_table` differs from the name in the file only in upper and lower case. The old
  edges are then lost, and the old nodes may be lost too. If an attribute of the edges has several
  values per edge, the first step fails and leaves an empty edge table. Write to a new file if the old
  content matters.
- `write_sql` does not store whether a graph is undirected or temporal. `read_sql` reads the file of an
  undirected graph as a directed one with an edge for each direction. For a static graph,
  `to_undirected()` makes it undirected again; for a temporal graph, it doubles every contact. The
  timestamps are in the column `t`, so the file of a temporal graph needs `time_name="t"`. Without
  `time_name`, `read_sql` returns a static graph without a message: the events (a, b, 1), (b, c, 2), (a,
  b, 3) become two edges.
- `read_sql` with `node_table` raises a `ValueError` if the node table does not have exactly the nodes
  that occur in the edges. A graph with a node without edges can therefore be written with `write_sql`
  but not read again with its node table; without `node_table`, the nodes without edges are missing.
- `read_sql` with the path of a file that does not exist creates an empty file there and raises the
  error "no such table".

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

[Unreleased]: https://github.com/hackl/pathpyG/compare/v0.3.2...HEAD
[0.3.2]: https://github.com/hackl/pathpyG/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/hackl/pathpyG/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/hackl/pathpyG/compare/02c0dc6a...v0.3.0
