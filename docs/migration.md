# From 0.3.2 to 0.3.3

Release 0.3.3 changes the public interface of pathpyG in one step.
Code written for 0.3.2 does not run unchanged: old names are not kept as aliases, and there are no deprecation warnings.
This page says what to change.
"Today" means release 0.3.2 as planned; it is not released yet.

> **Draft.** Release 0.3.3 is not implemented yet. This page describes the planned interface and grows with every block of the work.

The page begins with [five examples](#the-new-interface-in-five-examples) of the new interface.
Two parts follow:

- [Part 1: What to write instead](#part-1-what-to-write-instead) shows old calls and their replacements. Most of the old calls raise an error; the others are explained in part 2.
- [Part 2: Results that change without an error](#part-2-results-that-change-without-an-error) lists calls that still run and return something else. Read this part completely.

Where the new code can detect that a call means something else than in 0.3.2, it raises an error with a message that names the replacement.
Part 2 lists 116 names for which this is not always possible.
For some of them the old call fails, but its direct replacement gives another result.

## The new interface in five examples

### A graph

```python
import torch
import pathpyG as pp

g = pp.Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")], directed=False)
g.n, g.m                                   # 4 nodes, 4 edges
g.degrees()                                # {"a": 2, "b": 2, "c": 3, "d": 1}
pp.algorithms.betweenness_centrality(g)    # a dictionary with every node
pp.algorithms.betweenness_centrality(g, return_tensor=True)   # a tensor in index order

nx_graph = g.to_networkx()                 # for everything networkx offers
```

The edge list has one row per undirected edge.
`directed=False` is stated in the call and stored on the graph.

### A temporal graph

```python
t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2), ("c", "d", 3), ("b", "d", 7)])
t.num_events                               # 4
t["edge_time"]                             # tensor([1, 2, 3, 7])

static = t.get_window(1, 4).to_time_aggregated_graph()
static["edge_count", "a", "b"]             # tensor(1)
pp.algorithms.closeness_centrality(static)

pp.algorithms.temporal_betweenness_centrality(t, delta=1)
```

A temporal graph is not a `Graph` any more.
A static algorithm that gets one raises a `TypeError` that names `to_time_aggregated_graph()`.

### Paths and the choice of an order

```python
paths = pp.PathData(mapping=pp.IndexMap(["a", "b", "c", "d", "e"]))
paths.append_paths([("a", "c", "d"), ("b", "c", "e")], weights=[10.0, 10.0])
len(paths), paths[0]                       # 2, ("a", "c", "d")

model = pp.MultiOrderModel.from_path_data(paths, max_order=2)
pp.algorithms.estimate_order(model)        # 2
model.layers[2].nodes                      # [("a", "c"), ("b", "c"), ("c", "d"), ("c", "e")]
```

"path" replaces "walk" in every name, and model selection is a function that takes the model.
The nodes of a layer are tuples of first-order IDs.

### A De Bruijn graph neural network

```python
model = pp.MultiOrderModel.from_temporal_graph(t, delta=1, max_order=2)
data = model.to_hetero_data()              # node types "order_1" and "order_2"
data["order_1"].y = torch.tensor([0, 0, 1, 1])   # one class per first-order node

dbgnn = pp.nn.DBGNN(
    num_classes=2,
    num_features={"order_1": data["order_1"].num_nodes, "order_2": data["order_2"].num_nodes},
    hidden_dims=[16, 32, 8],
)
out = dbgnn(data)                          # one row per first-order node
```

The model reads a PyG `HeteroData` object.
Without node features it learns one vector per node, which computes the same as the identity matrices of 0.3.2 without storing them.

### A plot

```python
pp.plot(static, node_color={"a": "red"}, edge_size="edge_count", filename="graph.pdf")   # edge width: number of events
pp.plot(g, nod_color="red")                # UserWarning: unknown argument, did you mean node_color?
```

The edge width comes from an attribute only if the call names it.
A plot no longer changes the configuration of later plots.

## Part 1: What to write instead

Each pair shows a line of 0.3.2 and its replacement.
Most of the old lines raise an error in 0.3.3.
Where the old line still runs, the replacement gives the result of 0.3.2 or says what is different, and part 2 explains the difference.
The [interface page](interface.md) explains every name.
Some names on the right are proposed for private; a comment behind the call names the choice.
If the choice is confirmed, these names leave the public interface in pull request 5.2.

### `pathpyG`

```diff
- # pathpyG.toml in the current directory, read by the import
+ pp.config.load("pathpyG.toml")
- # import pathpyG printed messages and wrote pathpyG.log
+ logging.basicConfig(filename="pathpyG.log"); pp.logger.setLevel(logging.INFO)
- for x in pp.tqdm(items, "Reading"): ...
+ from tqdm.auto import tqdm
+ for x in tqdm(items, desc="Reading"): ...
```

### `pathpyG.core.graph`

```diff
- pp.Graph(data, pp.IndexMap(["a", "b"]))
+ pp.Graph(data, mapping=pp.IndexMap(["a", "b"]))
- pp.Graph.from_edge_index(edge_index, mapping)
+ pp.Graph.from_edge_index(edge_index, mapping=mapping)
- pp.Graph.from_edge_list([("a", "b"), ("b", "a")], is_undirected=True)
+ pp.Graph.from_edge_list([("a", "b")], directed=False)
- g.to_weighted_graph().data.edge_weight
+ g.to_simple_graph().data.edge_count
- g.to_undirected()  # reciprocal edges kept the value of one direction
+ g.to_undirected(edge_reduce={"edge_weight": "sum"})
- g1.__add__(g2, "mean")
+ g1.__add__(g2, reduce="mean")
- g["edge_weight", "a", "b"]  # value of the last parallel edge
+ g["edge_weight", "a", "b"][-1]  # on a multigraph
- g["edge_weight", "a", "b"] = 3  # multigraph: only the last parallel edge
+ g["edge_weight", "a", "b"] = 3  # sets all parallel edges; give one value each to keep them apart
- g.degrees("out")
+ g.degrees(mode="out")
- g.sparse_adj_matrix("edge_weight")
+ g.sparse_adj_matrix(edge_attr="edge_weight")
- g.laplacian("sym")
+ g.laplacian(normalization="sym")
- g.transition_probabilities("edge_weight")
+ g.transition_probabilities(edge_attr="edge_weight")
- g.data.edge_weight[g.edge_to_index[i, j]]
+ g["edge_weight", u, v]
```

### `pathpyG.core.temporal_graph`

```diff
- isinstance(t, pp.Graph)
+ isinstance(t, pp.BaseGraph)
- pp.TemporalGraph(Data(edge_index=ei, time=ts), mapping)
+ pp.TemporalGraph(Data(edge_index=ei, edge_time=ts), mapping=mapping)
- pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "a", 1)], is_undirected=True)
+ pp.TemporalGraph.from_edge_list([("a", "b", 1)], directed=False)
- t.to_static_graph().degrees(); t.to_static_graph(weighted=True, time_window=(0, 10))
+ t.to_time_aggregated_graph().degrees(edge_attr="edge_count"); t.get_window(0, 10).to_time_aggregated_graph()  # counts in edge_count
- torch.manual_seed(1); t.shuffle_time()
+ t.shuffle_time(seed=1)
- t["edge_weight", "a", "b"]  # value of the last event
+ t["edge_weight", "a", "b"][-1]
- t["time"] = new_times
+ t["edge_time"] = new_times
- t.data.time
+ t.data.edge_time
- t.data.edge_weight[t.tedge_to_index[i, j, 3]]
+ t["edge_weight", u, v, 3]
- t.data.edge_weight[t.edge_to_index[i, j]]
+ t["edge_weight", u, v]
- pp.TemporalGraph((t1 + t2).data, mapping=(t1 + t2).mapping)
+ t1 + t2
- t.m
+ t.num_events  # on an undirected graph twice the old number
- t.edges
+ [(u, v) for u, v, _ in t.temporal_edges]
- t.degrees()
+ t.to_time_aggregated_graph().degrees(edge_attr="edge_count")
- t.in_degrees
+ t.to_time_aggregated_graph().degrees(mode="in", edge_attr="edge_count")
- t.out_degrees
+ t.to_time_aggregated_graph().degrees(mode="out", edge_attr="edge_count")
- t.sparse_adj_matrix()
+ t.to_time_aggregated_graph().sparse_adj_matrix(edge_attr="edge_count")
- t.laplacian()
+ t.to_time_aggregated_graph().laplacian(edge_attr="edge_count")
- t.transition_probabilities()
+ t.to_time_aggregated_graph().transition_probabilities(edge_attr="edge_count")
- t.to_weighted_graph()
+ t.to_time_aggregated_graph()
- pp.TemporalGraph.from_edge_index(edge_index)
+ pp.TemporalGraph(Data(edge_index=edge_index, edge_time=times, num_nodes=n))
- t.successors("a")
+ t.to_time_aggregated_graph().successors("a")
- t.predecessors("a")
+ t.to_time_aggregated_graph().predecessors("a")
- t.is_edge("a", "b")
+ t.to_time_aggregated_graph().is_edge("a", "b")
```

### `pathpyG.core.event_graph`

```diff
- pp.EventGraph(data, 2, first_order_mapping=t.mapping, mapping=event_mapping)
+ pp.EventGraph(data, 2, first_order_mapping=t.mapping)
- pp.EventGraph.from_temporal_graph(t, 2)
+ pp.EventGraph.from_temporal_graph(t, delta=2)
- pp.EventGraph.build_edge_index(t, 2)
+ pp.EventGraph.from_temporal_graph(t, delta=2).data.edge_index
- pp.EventGraph.lift_attrs(temporal_graph=t)
+ pp.EventGraph.lift_attrs(graph=t)  # private if choice 513 is confirmed
- eg.event_time(i=0)
+ eg.event_time(0)  # or idx=0
- eg.reduce_delta(2)
+ eg.reduce_delta(decrement=2)
- dist, pred = eg.shortest_paths()
+ dist, pred = (x.cpu().numpy() for x in eg.shortest_paths())
- eg.mapping.to_idx('a->b@1')
+ eg.mapping.to_idx(('a', 'b', 1))
- pp.EventGraph.from_edge_list(edges)
+ pp.EventGraph.from_temporal_graph(pp.TemporalGraph.from_edge_list(events), delta=1)
- pp.EventGraph.from_edge_index(edge_index)
+ pp.Graph.from_edge_index(edge_index)  # what the old call returned; an event graph: pp.EventGraph(Data(edge_index=edge_index, node_sequence=seq, node_time=times), delta)
- eg.to_undirected()
+ pp.Graph.from_edge_index(eg.data.edge_index, num_nodes=eg.n).to_undirected()
- eg.to_weighted_graph()
+ eg  # already simple
```

### `pathpyG.core.higher_order_graph`

```diff
- pp.HigherOrderGraph(data, 2, first_order_mapping=g.mapping, mapping=ho_mapping)
+ pp.HigherOrderGraph(data, order=2, first_order_mapping=g.mapping)
- pp.HigherOrderGraph.from_graph(g)
+ pp.HigherOrderGraph.from_graph(g, weight="edge_weight")  # only if g has an edge_weight; otherwise the call stays from_graph(g)
- pp.HigherOrderGraph.from_temporal_graph(t, 2, 1)
+ pp.HigherOrderGraph.from_temporal_graph(t, delta=1, order=2)
- pp.HigherOrderGraph.from_event_graph(eg, 3)
+ pp.HigherOrderGraph.from_event_graph(eg, order=3)
- pp.HigherOrderGraph.from_path_data(paths, 2)
+ pp.HigherOrderGraph.from_path_data(paths, order=2)
- pp.HigherOrderGraph.from_node_weights(w, mapping)
+ pp.HigherOrderGraph.from_node_weights(w, first_order_mapping=mapping)
- pp.HigherOrderGraph.aggregate(ei, seq, mapping, aggr="mean")
+ pp.HigherOrderGraph.aggregate(ei, seq, first_order_mapping=mapping, reduce="mean")
- h.to_first_order("first")
+ h.to_first_order(projection="first")
- h.bipartite_edge_index(g)
+ torch.stack([torch.arange(h.n, device=h.device), h.data.node_sequence[:, -1]])
- h1.node_id(0)  # 'a'
+ h1.mapping.to_id(0)  # ('a',)
- h1.__add__(h2, "mean")
+ h1.__add__(h2, reduce="mean")
- h1.mapping.to_idx('a')
+ h1.mapping.to_idx(('a',))
- pp.HigherOrderGraph.from_edge_list(edges)
+ pp.HigherOrderGraph.from_graph(pp.Graph.from_edge_list(edges))
- pp.HigherOrderGraph.from_edge_index(edge_index)
+ pp.HigherOrderGraph.from_graph(pp.Graph.from_edge_index(edge_index))
- h.to_undirected()
+ pp.Graph.from_edge_index(h.data.edge_index, num_nodes=h.n).to_undirected()
- h.to_weighted_graph()
+ h  # repeated paths are already counted in edge_weight
```

### `pathpyG.core.index_map`

```diff
- pp.IndexMap([1, "a"])  # both IDs silently became text
+ pp.IndexMap(["1", "a"])  # one type per map; mixed types raise a TypeError
- mapping.add_id(["a", "b"])
+ mapping.add_id(("a", "b"))
- mapping.add_ids(np.array([["a", "b"], ["b", "c"]]))
+ mapping.add_ids([("a", "b"), ("b", "c")])
- mapping.num_ids()
+ len(mapping)  # or mapping.num_ids
- mapping.to_id(-1)  # last ID
+ mapping.to_id(len(mapping) - 1)
- mapping.to_ids([0, 1])  # tuple IDs: array of shape (2, k)
+ mapping.to_ids([0, 1])  # shape (2,), each entry a tuple
- mapping.to_idx(["a", "b"])
+ mapping.to_idx(("a", "b"))
- mapping.to_idxs(nodes, device)
+ mapping.to_idxs(nodes, device=device)
- mapping.node_ids
+ np.array(list(mapping), dtype=object)  # or simply list(mapping)
- mapping.id_to_idx["a"]
+ mapping.to_idx("a")
- len(mapping.id_shape) > 1
+ mapping.has_tuple_ids
```

### `pathpyG.core.path_data`

```diff
- pp.PathData(g.mapping); pp.PathData(model.layers[1].mapping)
+ pp.PathData(mapping=g.mapping); pp.PathData(mapping=model.layers[1].first_order_mapping)
- paths.append_walk(("a", "c", "d"), 2.0)
+ paths.append_path(("a", "c", "d"), weight=2.0)
- paths.append_walks([["a", "c"], ["b", "c"]], [2.0, 1.0])
+ paths.append_paths([["a", "c"], ["b", "c"]], weights=[2.0, 1.0])
- pp.PathData.from_walks(nodes, num_nodes_per_walk=lengths, mapping=g.mapping)
+ pp.PathData.from_paths(nodes, num_nodes_per_path=lengths, mapping=g.mapping)
- paths.get_walk(0)
+ paths.get_path(0)  # or paths[0]
- paths.data.dag_weight
+ paths.data.path_weight
- paths.data.dag_num_edges
+ paths.data.path_num_edges
- paths.data.dag_num_nodes
+ paths.data.path_num_nodes
```

### `pathpyG.core.multi_order_model`

```diff
- model.layers[1].mapping.to_idx("a")
+ model.layers[1].mapping.to_idx(("a",))
- model.layers[2].data.edge_num_walks
+ model.layers[2].data.edge_num_paths
- model.walk_length
+ model.path_length
- pp.MultiOrderModel.from_path_data(paths, 2)
+ pp.MultiOrderModel.from_path_data(paths, max_order=2)
- pp.MultiOrderModel.from_temporal_graph(t, 1, 2, walk_length=3)
+ pp.MultiOrderModel.from_temporal_graph(t, delta=1, max_order=2, path_length=3)  # weight="edge_weight" to use weights
- pp.MultiOrderModel.from_event_graph(eg, 3, walk_length=4)
+ pp.MultiOrderModel.from_event_graph(eg, max_order=3, path_length=4)
- model.log_likelihood()
+ model.log_likelihood(1)  # a call without an order raises a TypeError
- model.degrees_of_freedom()
+ model.degrees_of_freedom(max(model.layers))
- model.likelihood_ratio_test(null_max_order=1, max_order=2)
+ pp.algorithms.likelihood_ratio_test(model, null_max_order=1, max_order=2)
- model.log_evidence(max_order=2)
+ pp.algorithms.log_evidence(model, 2)
- model.bayes_factor(null_max_order=1, max_order=2)
+ pp.algorithms.log_bayes_factor(model, null_max_order=1, max_order=2)
- model.estimate_order(max_order=2)
+ pp.algorithms.estimate_order(model, max_order=2)
- data = model.to_dbgnn_data(max_order=2, mapping="last")
+ data = model.to_hetero_data([1, 2], projection="last")
- from pathpyG.core.multi_order_model import ORDER_SELECTION_RULES
+ # write the text, for example order_selection="largest_significant"
- from pathpyG.core.multi_order_model import SELECTION_METHODS
+ # write the text, for example method="bayesian"
- from pathpyG.core.multi_order_model import NORMALIZATION_CONSTRAINTS
+ # write the text, for example normalization_constraints="per_history"
- from pathpyG.core.multi_order_model import DEFAULT_ORDER_SELECTION
+ # pp.algorithms.estimate_order(model)  # None selects the default rule
```

### `pathpyG.algorithms.temporal`

```diff
- dist, pred = pp.algorithms.temporal_shortest_paths(None, 1, event_graph=eg)
+ dist, pred = eg.shortest_paths()  # from a temporal graph: temporal_shortest_paths(t, delta=1)
- edge_index = pp.EventGraph.from_temporal_graph(t, delta=2).data.edge_index
- pp.algorithms.walk_counts(edge_index, num_events=t.m, max_length=2)
+ edge_index = pp.EventGraph.from_temporal_graph(t, delta=2).data.edge_index
+ pp.algorithms.path_counts(edge_index, num_events=t.num_events, max_length=2)
- pp.algorithms.extract_time_respecting_walks(t, delta=1, length=2)
+ pp.algorithms.extract_time_respecting_paths(t, delta=1, path_length=2)
- pp.algorithms.extract_causal_paths(t, delta=1, max_length=5)
+ pp.algorithms.extract_maximal_paths(t, delta=1, max_path_length=5)
```

### `pathpyG.algorithms.lift_order`

```diff
- aggregate_edge_index(edge_index, node_sequence, weight, aggr="mean")
+ aggregate_edge_index(edge_index, node_sequence, edge_weight=weight, reduce="mean")  # private if choice 511 is confirmed
- aggregate_node_attributes(edge_index, x, "mul")
+ aggregate_node_attributes(edge_index, x, aggr="mul")  # private if choice 511 is confirmed
- lift_order_edge_index(edge_index, n)
+ lift_order_edge_index(edge_index, num_nodes=n)
- lift_order_edge_index_weighted(edge_index, weight, n)
+ lift_order_edge_index_weighted(edge_index, weight, num_nodes=n)  # private if choice 511 is confirmed
- lift_order_step(edge_index, node_sequence, weight)
+ lift_order_step(edge_index, node_sequence, edge_weight=weight)  # private if choice 511 is confirmed
```

### `pathpyG.algorithms.centrality`

```diff
- betweenness_centrality(g, ["a"])
+ betweenness_centrality(g, sources=["a"])
- path_node_traversals(paths)
+ {v: c for v, c in path_node_traversals(paths).items() if c > 0}  # leaves out unvisited nodes; the old numbers if every path has the weight 1
- path_visitation_probabilities(paths)
+ t = path_node_traversals(paths); {v: c / sum(t.values()) for v, c in t.items()}  # the old numbers if every path has the weight 1
- map_to_nodes(g, c)
+ {g.mapping.to_id(i): value for i, value in c.items()}  # for a tensor t: dict(zip(g.nodes, t.tolist()))
- temporal_betweenness_centrality(t, 5)
+ temporal_betweenness_centrality(t, delta=5)
- temporal_closeness_centrality(t, 60)
+ temporal_closeness_centrality(t, delta=60)  # times (n - 1)**2 for the old numbers
- pp.algorithms.centrality.degree_centrality(g)
+ networkx.degree_centrality(g.to_networkx())
```

### `pathpyG.algorithms.components`

```diff
- n, labels = connected_components(g); labels[0]
+ n, labels = connected_components(g, return_tensor=True); labels[0]
- largest_connected_component(g, "strong")
+ largest_connected_component(g, connection="strong")
```

### `pathpyG.algorithms.shortest_paths`

```diff
- dist, pred = shortest_paths_dijkstra(g); pred == -9999
+ dist, pred = shortest_paths_dijkstra(g); pred == -1
- avg_path_length(g)
+ mean_path_length(g)
```

### `pathpyG.algorithms.generative_models`

```diff
- max_edges(100, True)
+ max_edges(100, directed=True)
- erdos_renyi_gnm(20, 40, pp.IndexMap(list(string.ascii_lowercase)), False, False, True)
+ erdos_renyi_gnm(20, 40, mapping=pp.IndexMap(list(string.ascii_lowercase[:20])), directed=True)
- erdos_renyi_gnm_randomize(g, True)
+ erdos_renyi_gnm_randomize(g, self_loops=True)
- erdos_renyi_gnp(20, 0.1, pp.IndexMap(list(string.ascii_lowercase)), False, True)
+ erdos_renyi_gnp(20, 0.1, mapping=pp.IndexMap(list(string.ascii_lowercase[:20])), directed=True)
- erdos_renyi_gnp_randomize(g, True)
+ erdos_renyi_gnp_randomize(g, self_loops=True)
- erdos_renyi_gnp_likelihood(0.1, g)
+ erdos_renyi_gnp_likelihood(g, 0.1)
- erdos_renyi_gnp_log_likelihood(0.1, g)
+ erdos_renyi_gnp_log_likelihood(g, 0.1)
- watts_strogatz(100, 4, 0.1, undirected=True, allow_self_loops=False, allow_duplicate_edges=False)
+ watts_strogatz(100, 4, 0.1)
- is_graphic_erdos_gallai(degrees=[1, 1])
+ is_graphic_erdos_gallai([1, 1])
- generate_degree_sequence(100, scipy.stats.zipf, a=3)
+ generate_degree_sequence(100, scipy.stats.zipf(a=3), seed=1)
- stochastic_block_model(M, z, my_map)
+ stochastic_block_model(M, z, mapping=my_map)
- molloy_reed([1, 2, 1], node_ids=["a", "b", "c"])
+ molloy_reed([1, 2, 1], mapping=pp.IndexMap(["a", "b", "c"]))
- np.random.seed(1); molloy_reed_randomize(g)
+ molloy_reed_randomize(g, seed=1)
- k_regular_random(2, node_ids=["a", "b", "c"])
+ k_regular_random(2, 3, mapping=pp.IndexMap(["a", "b", "c"]))
```

### `pathpyG.algorithms.temporal_generative_models`

```diff
- temporal_clusters(30, 560, 3, num_walks=1000, seed=0)
+ temporal_clusters(num_nodes=30, num_edges=560, num_clusters=3, num_paths=1000, seed=0)
- higher_order_block_walks(12, 3, 100, walk_length=4)
+ higher_order_block_paths(12, 3, 100, path_length=4)
```

### `pathpyG.algorithms.rolling_time_window`

```diff
- RollingTimeWindow(t, 10, 10, return_window=True)
+ RollingTimeWindow(t, 10, step_size=10, return_window=True)
- RollingTimeWindow(temporal_graph=t, window_size=10, weighted=True)
+ RollingTimeWindow(t, 10)
- next(windows)
+ next(iter(windows))  # keep the iterator in a variable to go on
- window = next(windows)
+ it = iter(windows); window = next(it)
- windows.g
+ windows.graph
- windows.weighted
+ # no replacement; every window has edge_count
- windows.current_time
+ for g, (start, end) in RollingTimeWindow(t, 10, return_window=True): ...  # start is the time
```

### `pathpyG.algorithms.weisfeiler_leman`

```diff
- WeisfeilerLeman_test(g1, g2, features_g1=f1, features_g2=f2)
+ weisfeiler_leman_test(g1, g2, features1=f1, features2=f2)
```

### `pathpyG.statistics.degrees`

```diff
- degree_sequence(g)
+ degree_sequence(g, return_tensor=True)
- degree_distribution(g, "in")
+ degree_distribution(g, mode="in")
- degree_raw_moment(g, 2, "in")
+ degree_raw_moment(g, 2, mode="in")
- degree_central_moment(g, 2, "in")
+ degree_central_moment(g, 2, mode="in")
- mean_degree(g, "in")
+ mean_degree(g, mode="in")
- degree_generating_function(g, 0.5, "in")
+ degree_generating_function(g, 0.5, mode="in")
- degree_assortativity(g, "in")
+ degree_assortativity(g, mode="in")
- mean_neighbor_degree(g, "out", True)
+ mean_neighbor_degree(g, mode="out", exclude_backlink=True)
```

### `pathpyG.statistics.clustering`

```diff
- local_clustering_coefficient(g, "a")
+ local_clustering_coefficient(g)["a"]
- avg_clustering_coefficient(g)
+ mean_clustering_coefficient(g)
- closed_triads(g=g, v="a")
+ closed_triads(g, "a")  # private if choice 512 is confirmed
```

### `pathpyG.statistics.node_similarities`

```diff
- LeichtHolmeNewman_index(g, "a", "b", 0.2)
+ leicht_holme_newman_index(g, "a", "b", 0.2)
```

### `pathpyG.nn.dbgnn`

```diff
- DBGNN(num_features=[g.n, g2.n], num_classes=2, hidden_dims=[16, 32, 8])
+ DBGNN(num_features={"order_1": g.n, "order_2": g2.n}, num_classes=2, hidden_dims=[16, 32, 8])
- data = model.to_dbgnn_data(); data.y = labels; out = net(data)
+ data = model.to_hetero_data([1, 2]); data["order_1"].y = labels; out = net(data)
```

### `pathpyG.io.pandas`

```diff
- g = pp.io.df_to_graph(df, is_undirected=True)
+ g = pp.Graph.from_dataframe(df, source_col="v", target_col="w", directed=False)
- t = pp.io.df_to_temporal_graph(df)
+ t = pp.TemporalGraph.from_dataframe(df.assign(t=pd.to_datetime(df["t"])), source_col="v", target_col="w", time_col="t")  # leave out assign(...) if t holds numbers
- df = pp.io.graph_to_df(g)
+ edges, nodes = g.to_dataframe()
- df = pp.io.temporal_graph_to_df(t)
+ edges, nodes = t.to_dataframe()
- pp.io.add_node_attributes(df, g)  # columns v and node_size
+ g["node_size"] = torch.tensor(df.set_index("v").loc[g.nodes, "node_size"].to_numpy())
- pp.io.add_edge_attributes(df, g)  # columns v, w and edge_x
+ g["edge_x"] = torch.tensor(df.set_index(["v", "w"]).loc[g.edges, "edge_x"].to_numpy())
+ # on an undirected graph the table needs a row for both directions
- g = pp.io.read_csv_graph("edges.csv")
+ g = pp.Graph.from_dataframe(pd.read_csv("edges.csv"), source_col="v", target_col="w")
- t = pp.io.read_csv_temporal_graph(file, header=False)
+ t = pp.TemporalGraph.from_dataframe(pd.read_csv(file, header=None).rename(columns={0: "source", 1: "target", 2: "time"}))  # dates: add .assign(time=lambda d: pd.to_datetime(d["time"]))
- pp.io.write_csv(g, path_or_buf="edges.csv")
+ edges, nodes = g.to_dataframe(); edges.to_csv("edges.csv", index=False)
- paths = pp.io.read_csv_path_data("tube.ngram", weight=True)
+ paths = pp.io.read_path_data("tube.ngram", has_weights=True)
```

### `pathpyG.io.sql`

```diff
- g = pp.io.read_sql("graph.db", node_table="nodes")
+ con = sqlite3.connect("graph.db"); g = pp.Graph.from_dataframe(pd.read_sql("SELECT * FROM edges", con), nodes=pd.read_sql("SELECT * FROM nodes", con), node_col="node_id")
- pp.io.write_sql(g, "graph.db")
+ con = sqlite3.connect("graph.db"); edges, nodes = g.to_dataframe(); edges.to_sql("edges", con, index=False); nodes.to_sql("nodes", con, index=False)
```

### `pathpyG.io.netzschleuder`

```diff
- pp.io.list_netzschleuder_records("https://my.server", tags="Temporal")
+ pp.io.list_netzschleuder_records(tags="Temporal", base_url="https://my.server")
- pp.io.read_netzschleuder_record("karate", "https://my.server")
+ pp.io.read_netzschleuder_record("karate", base_url="https://my.server")
- g = pp.io.read_netzschleuder_graph("sp_baboons", "observational", time_attr="time")
+ g = pp.io.read_netzschleuder("sp_baboons", "observational")
```

### `pathpyG.io.datasets`

```diff
- from pathpyG.io.datasets import EXAMPLE_DATA_URL; url = EXAMPLE_DATA_URL + name
+ url = pp.io.example_data(name)
```

### `pathpyG.utils.tensor`

```diff
- rows, inverse, counts = unique_rows(edge_index, 1)
+ rows, inverse, counts = unique_rows(edge_index, dim=1)
```

### `pathpyG.visualisations.plot_function`

```diff
- pp.plot(graph, "static", False, filename="net.png")
+ pp.plot(graph, kind="static", show_labels=False, filename="net.png")
- pp.plot(graph, backend=Backends.tikz)
+ pp.plot(graph, backend="tikz")
- Backends.is_backend("tikz")
+ "tikz" in pp.visualisations.list_backends()
- FORMATS[".png"]
+ pp.visualisations.list_formats()[".png"]
- PLOT_CLASSES["histogram"] = HistogramPlot
+ pp.visualisations.register_plot_kind("histogram", HistogramPlot)
```

### `pathpyG.visualisations.plot_backend`

```diff
- pp.plot(graph, backend="d3js").save("net.png")  # HTML in a .png file
+ pp.plot(graph, backend="d3js").save("net.html")
```

### `pathpyG.visualisations.network_plot`

```diff
- NetworkPlot(network=g)
+ NetworkPlot(graph=g)
- plot.network
+ plot.graph
- plot.node_args
+ plot.data["nodes"]  # holds the final values
- plot.edge_args
+ plot.data["edges"]  # holds the final values
- plot.attributes
+ list(plot.data["nodes"].columns), list(plot.data["edges"].columns)
```

### `pathpyG.visualisations.temporal_network_plot`

```diff
- TemporalNetworkPlot(network=t)
+ TemporalNetworkPlot(graph=t)
```

### `pathpyG.visualisations.layout`

```diff
- pp.layout(network=g, layout="spring", weight="edge_weight")
+ pp.layout(g, "spring", edge_attr="edge_weight")
- Layout(nodes, edge_index, "spring")
+ Layout(nodes, edge_index=edge_index, layout_type="spring")  # private if choice 510 is confirmed
```

### `pathpyG.visualisations.utils`

```diff
- inch_to_px(8.5, 300)
+ 8.5 * 300  # at 96 dpi: unit_str_to_float("8.5in", "px")
- px_to_inch(8.5, 300)
+ 8.5 / 300  # at 96 dpi: unit_str_to_float("8.5px", "in")
```


## Part 2: Results that change without an error

With these names, a call can run in 0.3.3 and give another result than in 0.3.2, either unchanged or after only the name was replaced.
The pull request in brackets behind a name is the main one for that name.
If a result changes in another pull request, the text names it.

Release 0.3.2 is not finished yet.
All entries of this part are compared with it once more when it is.

### Changed results in `pathpyG`

- **`config`** (pull request 5.1): A `pathpyG.toml` in the current directory is ignored without a message, so plots and progress bars use the default settings. The import cannot report this, because it does not look into the current directory any more.
- **`logger`** (pull request 5.1): Results do not change, but messages no longer appear on the standard output or in `pathpyG.log`, and settings made with `logging.getLogger("pathpyg")` have no effect.

### Changed results in `pathpyG.core.graph`

- **`Graph.from_edge_list`** (pull request 1.3): An empty edge list with a mapping now gives a graph with the nodes of the mapping; today the mapping is dropped and the graph has no nodes.
- **`Graph.to_undirected`** (pull request 1.4): Parallel edges are kept, so m and the degrees of an undirected version of a multigraph are higher than today, where all parallel edges collapse into one. If reciprocal edges merge, their attributes disappear with a warning; today the value of one direction is kept.
- **`Graph.__getitem__`** (pull request 1.5): On a graph with parallel edges the lookup returns a tensor with all values instead of the value of the last one; arithmetic with the result still runs.
- **`Graph.__setitem__`** (pull request 1.5): On a multigraph all parallel edges of the pair change; today only the last stored one does.
- **`Graph.degrees`** (pull request 3.2): `degrees(mode="total")` on a directed graph returns in-degree plus out-degree; today it silently returns the out-degree.
- **`Graph.laplacian`** (pull request 5.2): With `normalization="sym"` or `"rw"`, the values of a graph with self-loops change, because the self-loops are no longer removed (pull request 3.3).
- **`Graph.successors`** (pull request 3.3): On a multigraph every successor appears once; today it appears once per parallel edge, so `len(g.successors(u))` becomes smaller.
- **`Graph.predecessors`** (pull request 3.3): On a multigraph every predecessor appears once; today it appears once per parallel edge.

### Changed results in `pathpyG.core.temporal_graph`

- **`TemporalGraph`** (pull request 1.1): `isinstance(t, pp.Graph)` is now `False` for a temporal graph, so code that branches on it takes the other branch without an error.
- **`TemporalGraph.from_edge_list`** (pull request 1.3): Integer node IDs stay integers when the time stamps are decimal numbers. Today they become 1.0, 2.0 and so on, so the labels and `str(node)` change; a lookup of 1.0 raises a `KeyError`.
- **`TemporalGraph.temporal_edges`** (pull request 1.4): On an undirected graph with several contacts at the same time, the events of one time stamp stand in another order, and with them the columns of `edge_index` and the values of every edge attribute.
- **`TemporalGraph.to_static_graph`** (pull request 1.2): The old name fails, but after replacing the default call, m, `degrees()`, `transition_probabilities()` and everything computed from them count pairs of nodes instead of events. Pass `edge_attr="edge_count"` where a function has that option. `data.edge_weight` is `None` in the new graph and raises no error.
- **`TemporalGraph.to_undirected`** (pull request 1.4): If the graph already holds both directions of a contact at the same time, the result has fewer events than today, which changes counts and models built from it.
- **`TemporalGraph.__getitem__`** (pull request 1.5): `t["edge_x", u, v]` returns a tensor with the values of all events between u and v instead of the value of the last one.
- **`TemporalGraph.__setitem__`** (pull request 1.2):
    - `t["edge_time"] = values` reorders the events at once, so values assigned afterwards must follow the new order of `temporal_edges`; in 0.3.2 the events stay where they are after an assignment to time.
    - `t["edge_x", u, v] = value` sets all events of the pair instead of one of them and, as in 0.3.2, both directions on an undirected graph (pull request 1.5).
- **`TemporalGraph.edge_attrs`** (pull request 1.2): The list contains `edge_time`, so a loop over all edge attributes also processes the time stamps.
- **`TemporalGraph.data`** (pull request 1.2): Reading `t.data.time` returns `None` instead of the time stamps, so the code fails later or not at all. Assigning `t.data.time = values` still runs but creates an unused attribute; the time stamps do not change. The manim tutorial does this. An assignment to PyG's Data object cannot be checked.
- **`TemporalGraph.__add__`** (pull request 1.1): `t1 + t2` is a `TemporalGraph` instead of a `Graph`. Calls to static methods of the result raise an error, but type checks do not.
- **`TemporalGraph.m`** (pull request 1.1): The old name fails, but on an undirected graph `num_events` is twice the old `m`, because it counts both stored events of a contact.

### Changed results in `pathpyG.core.event_graph`

- **`EventGraph.__init__`** (pull request 2.2): Without `mapping=` the nodes were numbered 0..n-1; they are now tuples `(u, v, t)`.
- **`EventGraph.from_temporal_graph`** (pull request 2.2): The node IDs are tuples `('a', 'b', 1)` instead of texts `'a->b@1'`. Looking up an old text raises a `KeyError`, but comparisons such as `'a->b@1'` in `eg.nodes` are just `False`.
- **`EventGraph.shortest_paths`** (pull request 3.2): The diagonal of the predecessor matrix is -1 instead of the node itself. All other values are equal, but the containers are tensors, so for example `dist[0, 1]` is a tensor and not a number.

### Changed results in `pathpyG.core.higher_order_graph`

- **`HigherOrderGraph.__init__`** (pull request 2.2): Without `mapping=` the nodes of orders above 1 were numbered 0..n-1; they are now tuples of first-order IDs.
- **`HigherOrderGraph.from_graph`** (pull request 2.4): If the graph has an `edge_weight`, it is no longer used unless asked for: every edge counts once, and transition probabilities and likelihoods change. The node IDs are tuples (pull request 2.2).
- **`HigherOrderGraph.from_temporal_graph`** (pull request 2.4):
    - If the temporal graph has an attribute `edge_weight`, `edge_num_paths` (today `edge_num_walks`) no longer contains it unless asked for.
    - With an explicit `weight="edge_weight"` and order 2 or more, `edge_num_paths` is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events. A single path of events with weights 5 and 2 gives 5 today and 10 in 0.3.3.
    - The nodes of order 1 are tuples (pull request 2.2).
- **`HigherOrderGraph.from_event_graph`** (pull request 2.4): If the temporal graph behind the event graph has an `edge_weight`, `edge_num_paths` no longer contains it unless asked for. With an explicit `weight="edge_weight"`, `edge_num_paths` is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events.
- **`HigherOrderGraph.from_path_data`** (pull request 2.4): For order 1 the node IDs are `("a",)` instead of `"a"` (pull request 2.2). The edge weights are float64 instead of float32, so weights above 2^24 are exact, and code that mixes them with float32 tensors gets float64.
- **`HigherOrderGraph.aggregate`** (pull request 2.4): For order 1 the node IDs are `("a",)` instead of `"a"` (pull request 2.2).
- **`HigherOrderGraph.node_id`** (pull request 2.2): For order 1 it returns the tuple `("a",)` instead of the plain ID `"a"`.
- **`HigherOrderGraph.mapping`** (pull request 2.2): For order 1, IDs taken from `h1.mapping` or `h1.nodes` and the keys of `h1.degrees()` are `("a",)` instead of `"a"`, so comparing them with the first-order graph finds no match.

### Changed results in `pathpyG.core.index_map`

- **`IndexMap.to_id`** (pull request 2.1): On integer and float IDs the value is a Python number instead of a numpy scalar. It compares equal, but numpy methods such as `.item()` are missing.
- **`IndexMap.to_ids`** (pull request 2.1): With tuple IDs the result loses its last axis: `ids[0, 1]` used to be a component and now raises an `IndexError`, but `ids[0]`, `len(ids.shape)` and `.tolist()` return something else without an error (tuples instead of lists). With a map without IDs the input object itself came back, so a list compared as a list and a tensor stayed a tensor; both are arrays now.
- **`IndexMap.has_ids`** (pull request 2.2): For a higher-order graph over nodes without given IDs, `mapping.has_ids` was `True`, because the tuples counted as IDs, and is `False` now. The same holds for an event graph over such nodes.
- **`IndexMap.has_tuple_ids`** (pull request 2.2): `True` for layer 1 of a model and for every other `HigherOrderGraph` of order 1, and for event graphs; both are `False` today.
- **`IndexMap.node_ids`** (pull request 2.1): Reading fails, but an assignment to the old name can create an unused attribute without an error.
- **`IndexMap.id_to_idx`** (pull request 2.1): Reading fails, but an assignment to the old name can create an unused attribute without an error.
- **`IndexMap.id_shape`** (pull request 2.1): Reading fails, but an assignment to the old name can create an unused attribute without an error.
- **`IndexMap.__len__`** (pull request 2.1): An empty map is now false in a condition: `if mapping:` was always true for an `IndexMap` object. Write `if mapping is not None:`.
- **`IndexMap.__eq__`** (pull request 2.1): `mapping_1 == mapping_2` compared object identity until now and was `False` for two maps with equal IDs; it is `True` now.

### Changed results in `pathpyG.core.path_data`

- **`PathData.data.dag_weight`** (pull request 2.3, now `PathData.data.path_weight`): Reading the old field raises an `AttributeError`. Assigning to it (`paths.data.dag_weight = ...`) stores an extra field that nothing reads, without an error; `"dag_weight" in paths.data` is `False`. Sums of very large weights change, because they are no longer rounded to float32 (pull request 2.4).
- **`PathData.data.dag_num_edges`** (pull request 2.3, now `PathData.data.path_num_edges`): Reading the old field raises an `AttributeError`. Assigning to it (`paths.data.dag_num_edges = ...`) stores an extra field that nothing reads, without an error; `"dag_num_edges" in paths.data` is `False`.
- **`PathData.data.dag_num_nodes`** (pull request 2.3, now `PathData.data.path_num_nodes`): Reading the old field raises an `AttributeError`. Assigning to it (`paths.data.dag_num_nodes = ...`) stores an extra field that nothing reads, without an error; `"dag_num_nodes" in paths.data` is `False`.
- **`PathData.__len__`** (pull request 2.3): An object without paths is now false in a condition: `if paths:` was always true.

### Changed results in `pathpyG.core.multi_order_model`

- **`MultiOrderModel.layers`** (pull request 2.2): Lookups with the old ID raise a `KeyError`, but comparisons do not: `"a" in model.layers[1].nodes` is `False`, `.get("a")` on a result dictionary returns `None`, and combining results of layer 1 with those of the graph by node ID finds no common keys.
- **`MultiOrderModel.layers[k].data.edge_num_walks`** (pull request 2.3, now `MultiOrderModel.layers[k].data.edge_num_paths`): `"edge_num_walks" in layer.data` is `False` without an error, so code that falls back to `edge_weight` in that case uses other weights. The values change where the temporal graph has an attribute `edge_weight`, see `from_temporal_graph()` (pull request 2.4).
- **`MultiOrderModel.walk_length`** (pull request 2.3, now `MultiOrderModel.path_length`): Reading fails; assigning to the old name creates an unused attribute.
- **`MultiOrderModel.from_path_data`** (pull request 2.4): The nodes of layer 1 are `("a",)` instead of `"a"` (pull request 2.2). The weights of all layers are float64 instead of float32, so weights above 2^24 are exact, and code that mixes them with float32 tensors gets float64.
- **`MultiOrderModel.from_temporal_graph`** (pull request 2.3):
    - If the graph has an attribute `edge_weight` and `weight` is not given, `edge_num_paths` counts paths; today `edge_num_walks` is weighted (pull request 2.4). This changes the input of a `DBGNN`.
    - With `weight="edge_weight"`, `edge_num_paths` from order 2 on is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events (pull request 2.4). A single path of events with weights 5 and 2 gives 5 today and 10 in 0.3.3.
    - `edge_weight`, likelihoods and the selected order do not change in either case.
- **`MultiOrderModel.from_event_graph`** (pull request 2.3): If the underlying temporal graph has an attribute `edge_weight`, it is used automatically today, with no way to switch it off; now `edge_num_paths` counts paths unless `weight="edge_weight"` is given (pull request 2.4). With that argument, `edge_num_paths` from order 2 on is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events (pull request 2.4).
- **`MultiOrderModel.log_likelihood`** (pull request 2.5): Only for calls with a second model. If one of the two models has no given IDs, their nodes are matched by index today. In 0.3.3 they are always matched by ID. With integer IDs in another order the result changes; IDs of different types raise a `TypeError`.
- **`MultiOrderModel.degrees_of_freedom`** (pull request 2.5): Only for calls with `constraint_graph`. If the model or that graph has no given IDs, their nodes are matched by index today. In 0.3.3 they are always matched by ID. With integer IDs in another order the result changes; IDs of different types raise a `TypeError`.
- **`MultiOrderModel.to_hetero_data`** (pull request 4.4): The name is new, but two results differ from `to_dbgnn_data` with equal arguments: `edge_weight` is unweighted if the temporal graph has an `edge_weight` that was not asked for, and node features that a user stored as `model.layers[1].data.x` are no longer copied.

### Changed results in `pathpyG.algorithms.model_selection`

- **`MultiOrderModel.likelihood_ratio_test`** (pull request 2.5, now `likelihood_ratio_test`): Without additional parameters the p-value is 1.0; today it is NaN. The decision (`False`) stays the same. Matching of a `constraint_graph` by ID instead of by index: see `degrees_of_freedom`.
- **`MultiOrderModel.estimate_order`** (pull request 2.5, now `estimate_order`): With `method="bayesian"` the selected order can be lower than today if two orders have equal evidence, because rounding no longer decides. Matching of a `constraint_graph` by ID instead of by index: see `degrees_of_freedom`.

### Changed results in `pathpyG.algorithms.temporal`

- **`temporal_shortest_paths`** (pull request 3.2): The diagonal of the predecessor matrix is -1 instead of the node itself; code that follows predecessors until it meets the source must stop at the source or at -1, and -1 as an index selects the last node. The results are torch tensors instead of numpy arrays. Most code either works or fails loudly, but `dist.std()` and `dist.var()` divide by n-1 in torch and by n in numpy, and `dist.max(axis=0)` returns values together with positions.

### Changed results in `pathpyG.algorithms.centrality`

- **`betweenness_centrality`** (pull request 3.2): An ID that is not in the graph gives a `KeyError`; today it gives 0.0.
- **`path_node_traversals`** (pull request 3.2):
    - Nodes that no path visits are now in the dictionary with 0. The length of the result and its minimum or mean therefore change if there are such nodes.
    - If paths have weights other than 1, the values change, because the weights now count.
- **`path_visitation_probabilities`** (pull request 3.2):
    - Every value changes: today it is the share of all node visits, in 0.3.3 the share of all paths (pull request 3.3). For the single path a-b-a, node a has 0.67 today and 1.0 in 0.3.3. Nodes that no path visits are added with 0.
    - If paths have weights other than 1, the values change also because the weights now count.
- **`temporal_betweenness_centrality`** (pull request 3.2):
    - Where a shortest time-respecting path visits a node more than once, the value is smaller than in 0.3.2 (pull request 3.3).
    - Looking up an ID that is not in the graph used to give 0.0 (the result was a `defaultdict`) and is now a `KeyError`.
- **`temporal_closeness_centrality`** (pull request 3.2): With `delta=` given by name the call still runs, and every value is smaller by the factor (n - 1) squared (pull request 3.3). The order of the nodes stays the same.
- **`__getattr__`** (pull request 3.1):
    - The old call is always an error, but the replacement can give other numbers for a graph with parallel edges, because the forwarding merged them and `to_networkx()` keeps them.
    - On an undirected graph with parallel edges this holds for `degree_centrality`, `laplacian_centrality`, `information_centrality`, `current_flow_closeness_centrality`, the current-flow betweenness functions and `eigenvector_centrality_numpy`. On a directed one it holds for the degree centralities and `eigenvector_centrality_numpy`.

### Changed results in `pathpyG.algorithms.components`

- **`connected_components`** (pull request 3.2): `labels` was a numpy array in index order and is now a dictionary. `labels == 0` is then simply `False`, so `numpy.where(labels == 0)` finds nothing. Iterating over `labels` gives node IDs instead of component numbers. `labels[i]` with integer IDs looks up the node with ID `i`, not index `i`; with text IDs it raises a `KeyError`.

### Changed results in `pathpyG.algorithms.shortest_paths`

- **`shortest_paths_dijkstra`** (pull request 3.2): A missing predecessor is -1 instead of -9999. A comparison with -9999 is never true any more, and using the value as an index silently selects the last node, where -9999 usually raised an `IndexError`. The matrices are tensors: `dist.max(axis=1)` returns values and indices instead of an array.
- **`avg_path_length`** (pull request 3.2, now `mean_path_length`): After the renaming, a graph in which some pair has no path gives a finite number instead of inf (pull request 3.3). This includes most directed graphs.

### Changed results in `pathpyG.algorithms.generative_models`

- **`erdos_renyi_gnm`** (pull request 2.1): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). Without a mapping, `'3'` in `g.nodes` is `False`, because the ID is the integer 3; a lookup of `'3'` raises a `KeyError`.
- **`erdos_renyi_gnm_randomize`** (pull request 3.3): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). For a given graph with self-loops or parallel edges, the default result can now contain them; today it never does.
- **`erdos_renyi_gnp`** (pull request 2.1): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). Without a mapping, `'3'` in `g.nodes` is `False`, because the ID is the integer 3.
- **`erdos_renyi_gnp_randomize`** (pull request 3.3): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). For a given graph with parallel edges `p` is smaller than today. For a given graph with self-loops the default result can contain self-loops, and `p` changes.
- **`erdos_renyi_gnp_likelihood`** (pull request 3.3): After the migration, and for old calls that name both arguments: the value changes for an undirected graph with parallel edges or self-loops, which are counted in m today.
- **`erdos_renyi_gnp_log_likelihood`** (pull request 3.3): After the migration, and for old calls that name both arguments: the value changes for an undirected graph with parallel edges or self-loops, which are counted in m today.
- **`erdos_renyi_gnp_mle`** (pull request 3.3): The estimate changes for an undirected graph with parallel edges or self-loops, which are counted in m today.
- **`watts_strogatz`** (pull request 3.3): `watts_strogatz(n, s, p)` still runs, but the graph no longer contains self-loops and always has n * s edges; today parallel edges of an undirected graph are merged and edges are missing. With `multi_edges=True` parallel edges are kept. The graph for a given `torch.manual_seed()` can differ (pull requests 3.3 and 3.4).
- **`generate_degree_sequence`** (pull request 3.4): A script that calls `np.random.seed()` still runs but is no longer reproducible. For a continuous distribution the array holds integers instead of rounded floats.
- **`stochastic_block_model`** (pull request 2.1): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). Without a mapping, `'3'` in `g.nodes` is `False`, because the ID is the integer 3.
- **`molloy_reed`** (pull request 3.3): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4).
- **`molloy_reed_randomize`** (pull request 3.3): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). For a given graph with parallel edges the result can now contain parallel edges.
- **`k_regular_random`** (pull request 3.3): A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4).

### Changed results in `pathpyG.algorithms.temporal_generative_models`

- **`temporal_clusters`** (pull request 2.3):
    - A call without `seed` gives a new graph every time instead of always the same one (pull request 3.4).
    - The same `seed` gives another graph than in 0.3.2, because the ends of the paths are matched differently (pull request 3.3).
- **`higher_order_block_walks`** (pull request 2.3, now `higher_order_block_paths`): After the renaming, a call without seed gives a new graph every time instead of always the same one (pull request 3.4). With a seed the graph stays the same.

### Changed results in `pathpyG.algorithms.rolling_time_window`

- **`RollingTimeWindow`** (pull request 1.2): The default call still runs. The number of events of each pair is in `edge_count`, not in `edge_weight`; `window["edge_weight"]` raises a `KeyError`, but `window.data.edge_weight` is `None` without an error, because PyG defines this property, and a plot no longer uses it for the width of the edges.

### Changed results in `pathpyG.algorithms.weisfeiler_leman`

- **`WeisfeilerLeman_test`** (pull request 3.2, now `weisfeiler_leman_test`): After the renaming, iterating over or sorting the second and third result gives node IDs instead of colours, so `sorted(c1) == sorted(c2)` compares IDs. Use `c1.values()`.

### Changed results in `pathpyG.statistics.degrees`

- **`degree_sequence`** (pull request 3.2): The default result is a dictionary instead of a tensor. Iterating over it, `sum()`, `max()`, `min()`, `sorted()` and `list()` use the node IDs instead of the degrees, which runs without an error for integer IDs. `degrees[i]` looks up the node with ID i instead of index i. Tensor methods such as `.float()` raise an `AttributeError`.
- **`mean_degree`** (pull request 3.2): The value is computed in double precision, so the last digits differ.
- **`mean_neighbor_degree`** (pull request 3.2):
    - On an undirected graph with self-loops the value is slightly larger, because the sum is divided by the number of edge ends and not by 2m (pull request 3.3).
    - With `exclude_backlink=True` and `mode="total"` on a directed graph, the value is smaller if an edge has a reverse edge or is a self-loop (pull request 3.3); the modes `"in"` and `"out"` keep the values of 0.3.2.

### Changed results in `pathpyG.statistics.clustering`

- **`local_clustering_coefficient`** (pull request 3.2): The old call with a node is a `TypeError`. After the migration: for directed graphs the values change, because the definition changes from successors only to all orientations (pull request 3.3). For graphs with parallel edges the values change too, because 0.3.2 counts parallel edges in the degree (pull request 3.3). Undirected graphs without parallel edges keep the values of 0.3.2.
- **`avg_clustering_coefficient`** (pull request 3.2, now `mean_clustering_coefficient`): After the renaming: for directed graphs the values change, because the definition changes from successors only to all orientations (pull request 3.3). For graphs with parallel edges the values change too, because 0.3.2 counts parallel edges in the degree (pull request 3.3). Undirected graphs without parallel edges keep the values of 0.3.2.
- **`closed_triads`** (pull request 3.2): For directed graphs the set can contain more edges, because predecessors count as neighbours too (pull request 3.3).

### Changed results in `pathpyG.statistics.node_similarities`

- **`adamic_adar_index`** (pull request 3.2): Pairs with a common neighbour that has only one neighbour get a finite value instead of inf (pull request 3.3). In an undirected graph without self-loops this happens only for v = w. The value also changes if a common neighbour has parallel edges, because they are counted in its degree today and count as one in 0.3.3 (pull request 3.3).
- **`cosine_similarity`** (pull request 3.2): The value changes for a graph with parallel edges, which are counted in the adjacency matrix today and count as one in 0.3.3 (pull request 3.3).
- **`katz_index`** (pull request 3.2): The value changes for a graph with parallel edges, which are counted in the adjacency matrix today and count as one in 0.3.3 (pull request 3.3).
- **`LeichtHolmeNewman_index`** (pull request 3.2, now `leicht_holme_newman_index`): After the renaming: the value changes for a graph with parallel edges, which are counted in the adjacency matrix today and count as one in 0.3.3 (pull request 3.3).

### Changed results in `pathpyG.nn.dbgnn`

- **`DBGNN.__init__`** (pull request 4.4): Nothing changes with `model.eval()` and the same weights. During training without `x`, dropout must drop whole rows of the table, as it did with the one-hot matrix; the random numbers are drawn differently, so a training run with the same torch seed gives other weights.
- **`DBGNN.forward`** (pull request 4.4): The output changes for a temporal graph with an attribute `edge_weight` that is no longer used automatically (see `from_temporal_graph`). Outside this method: `data.y = labels` still runs on a `HeteroData` object but does not attach the labels to a node type, so `RandomNodeSplit` creates no masks for them; write `data["order_1"].y`.

### Changed results in `pathpyG.io.pandas`

- **`df_to_graph`** (pull request 4.2): The old name fails, but the replacement can give another graph for the same data. Repeated edges are kept and make the graph a multigraph; the old function dropped all but the first unless `multiedges=True` was given. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
- **`df_to_temporal_graph`** (pull request 4.2): The old name fails, but the replacement can give another graph for the same data. Dates become seconds since 1970 instead of seconds since the first time stamp, so every time stamp differs by a constant. Exact duplicates of an event (same nodes, same time) are kept; the old function dropped them unless `multiedges=True` was given. Decimal time stamps are kept as they are; up to 0.3.1 they were rounded down. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
- **`graph_to_df`** (pull request 4.2): The old name fails, but for an undirected graph the edge table of the replacement has one row per edge, where the old table had one row for each direction. This follows from choice 2, which reads one row as one undirected edge.
- **`temporal_graph_to_df`** (pull request 4.2): The old name fails, but for an undirected temporal graph the edge table of the replacement has one row per contact, where the old table had one row for each direction.
- **`add_edge_attributes`** (pull request 4.2): The old name fails, but a replacement that merges the tables with pandas' default (`how="inner"`) loses every edge that finds no partner, without an error; on an undirected graph this includes edges that the table names in the other direction.
- **`read_csv_graph`** (pull request 4.2): The old name fails, but the replacement can give another graph for the same file. Repeated edges are kept and make the graph a multigraph; the old function dropped all but the first unless `multiedges=True` was given. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
- **`read_csv_temporal_graph`** (pull request 4.2): The old name fails, but the replacement can give another graph for the same file. Dates become seconds since 1970 instead of seconds since the first time stamp, so every time stamp differs by a constant. Exact duplicates of an event are kept instead of dropped. Decimal time stamps are kept as they are; up to 0.3.1 they were rounded down. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
- **`write_csv`** (pull request 4.2): The old name fails, but for an undirected graph the new file has one row per edge instead of one row for each direction. Read it back with `directed=False`.

### Changed results in `pathpyG.io.sql`

- **`read_sql`** (pull request 4.2): The old name fails, but the replacement can give another graph for the same database. Repeated edges are kept and make the graph a multigraph; the old function always dropped all but the first. For a temporal graph, dates become seconds since 1970 instead of seconds since the first time stamp, so every time stamp differs by a constant. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
- **`write_sql`** (pull request 4.2): The old name fails, but for an undirected graph the edge table has one row per edge instead of one row for each direction.

### Changed results in `pathpyG.io.netzschleuder`

- **`read_netzschleuder_graph`** (pull request 4.3, now `read_netzschleuder`): The old name fails, but a call in which only the name is replaced can give another graph. Networks with a time column become a `TemporalGraph` unless `time_col=None` is given; without `time_attr` they were static. Parallel edges are kept; they were dropped unless `multiedges=True` was given, which changes the edge count, the degrees and everything computed from them. Undirected contact data becomes an undirected `TemporalGraph`; it was read as directed, which changes time-respecting paths and models. Time stamps given as text become seconds since 1970 instead of seconds since the first one.

### Changed results in `pathpyG.visualisations.plot_function`

- **`plot`** (pull request 5.2):
    - A graph with an attribute `edge_weight`, including every `HigherOrderGraph`, is drawn with the configured edge width; the old picture needs `edge_size="edge_weight"` (pull request 5.3).
    - `node={...}`, `edge={...}` and `layout_window_size` no longer carry over to later plots, so a later plot that relied on this looks different (pull request 5.3).
    - Dictionaries for a `HigherOrderGraph` or `EventGraph` are looked up by tuple ID: `node_color={("a", "b"): "red"}` was ignored and now applies (pull request 5.3).
    - `np.random.seed()` no longer fixes the positions of a spring or random layout; use `seed=` (pull request 3.4).
    - Temporal and unfolded plots begin at the first event instead of at time 0 (pull request 4.1), and an undirected temporal graph is drawn without arrowheads (pull request 5.3).
    - `filename=Path("net.png")` or `"NET.PNG"` wrote HTML into the file and now writes an image (pull request 5.4).
    - Without `show_labels=`, a graph whose IDs were not given by the user is drawn without labels (pull request 2.2). This now includes the random graph models and higher-order and event graphs over such nodes. Pass `show_labels=True` for the old picture.
    - Two changes give a warning and a different picture: `edge_weight=[...]` is no longer a second name for `edge_size`, and text keys such as `"a->b"` are no longer found (pull request 5.3).

### Changed results in `pathpyG.visualisations.pathpy_plot`

- **`PathPyPlot.__init__`** (pull request 5.3): Code in a subclass that changes `self.config["node"]` or `self.config["edge"]` no longer changes `pp.config`, so later plots keep their defaults.

### Changed results in `pathpyG.visualisations.network_plot`

- **`NetworkPlot`** (pull request 5.3): An attribute `edge_weight` no longer sets `data["edges"]["size"]`.
- **`NetworkPlot.__init__`** (pull request 5.3): A graph with the attribute `edge_weight` gets the configured edge width; write `edge_size="edge_weight"` for the old picture.

### Changed results in `pathpyG.visualisations.temporal_network_plot`

- **`TemporalNetworkPlot`** (pull request 5.3): Temporal plots start at the first event instead of at time 0 (pull request 4.1), so the empty lead-in disappears and `data["nodes"]["start"]` begins at the first time stamp. An attribute `edge_weight` no longer sets the edge width.
- **`TemporalNetworkPlot.__init__`** (pull request 5.3): A temporal graph with the attribute `edge_weight` gets the configured edge width; write `edge_size="edge_weight"` for the old picture. A given `layout_window_size` no longer changes `pp.config` for later plots. An undirected temporal graph is drawn without arrowheads.

### Changed results in `pathpyG.visualisations.unfolded_network_plot`

- **`TimeUnfoldedNetworkPlot`** (pull request 5.3): The grid starts at the first event (pull request 4.1), so the empty rows before it disappear. An attribute `edge_weight` no longer sets the edge width. An undirected temporal graph is drawn without arrowheads.

### Changed results in `pathpyG.visualisations.layout`

- **`layout`** (pull request 3.4): Without `seed=`, the random start comes from the global generator of torch: `np.random.seed()` no longer fixes the positions. Calls whose `seed` is a whole number keep their positions.
- **`Layout.__init__`** (pull request 3.4): `np.random.seed()` no longer fixes random positions.

### Changed results in `pathpyG.visualisations.utils`

- **`hex_to_rgb`** (pull request 5.3): Three-digit colours other than those built from 0 and f give different, now correct, values.
