# Design principles

These rules hold for every public name of pathpyG from release 0.3.3 on.
A new function follows them, and a signature that breaks one of them is a defect.
The [design decisions](design_decisions.md) say where each rule comes from.

> **Draft.** The rules describe the interface of 0.3.3, which is not implemented yet.

## Words

| Word | Meaning |
|---|---|
| graph | An object of the class `Graph` or of one of its subclasses: static topology. |
| temporal graph | A `TemporalGraph`: a set of events. It is not a `Graph`. |
| event | One time-stamped edge `(u, v, t)` of a temporal graph. |
| contact | One undirected interaction of a temporal graph. It is stored as two events with the same time. |
| stored edge | One column of `edge_index`. An undirected edge is two stored edges, a self-loop one. |
| path | A sequence of nodes in which each node follows the previous one along an edge. Nodes and edges may repeat, so in the terms of graph theory it is a walk. |
| order | The number of first-order nodes in a higher-order node. A node of order 2 is `("a", "b")`. |
| node ID | What the user calls a node: text, a number, or a tuple for a composite node. |
| node index | The position of a node, `0` to `n - 1`. Tensors use indices; everything else uses IDs. |

## Names of arguments

The same thing has the same name everywhere.
The table lists the names that four or more functions share, without general ones such as `name`, `key` and `value`.
Where functions differ in the type or the default, the cell lists every form, separated by semicolons, the most frequent one first.

| Name | Type | Default | Meaning | Number of functions |
|---|---|---|---|---|
| `graph` | `Graph`; `TemporalGraph`; `EventGraph`; `networkx.Graph`; `BaseGraph` | required | The graph the function works on; its class says whether static, temporal or event graphs are accepted. In `from_networkx` it is a networkx graph. | 59 |
| `device` | `torch.device` or `str` or `None`; `torch.device` or `str` | `None`; required | The device on which the tensors are created or to which they are moved; `None` means the default of torch. | 18 |
| `multi_edges` | `bool` or `None`; `bool` | `None`; `False` | Whether parallel edges are allowed; `None` means taken from the data, from the metadata (`read_netzschleuder`) or from the given graph (randomize functions). | 15 |
| `seed` | `int` or `torch.Generator` or `None` | `None` | Start of the random numbers: a whole number, a `torch.Generator`, or `None` for the global generator of torch. | 15 |
| `mapping` | `IndexMap` or `None` | `None` | The node IDs in index order; `None` gives the IDs 0 to n-1. | 14 |
| `directed` | `bool`; `bool` or `None` | `True`; `False`; `None` | Whether the edges have a direction; never taken from the data. `False` is the default only in the random graph models; `None` (`read_netzschleuder`) means taken from the metadata. | 13 |
| `delta` | `int` or `float` | `1`; required | Largest time difference between two events that can follow each other, in the unit of `edge_time`. | 11 |
| `return_tensor` | `bool` | `False` | Whether a per-node result is a tensor in index order instead of a dictionary by node ID. | 11 |
| `edge_index` | `torch.Tensor`; `torch.Tensor` or `None` | required; `None` | Tensor of shape (2, m) with the source and target index of every stored edge. | 10 |
| `node_col` | `str` | `"node"` | Name of the column with the node IDs in the node table, and in the table of paths. | 10 |
| `max_order` | `int`; `int` or `None` | required; `1`; `2`; `None` | Highest order that is built or compared. | 9 |
| `mode` | `Literal["in", "out", "total"]` | `"total"`; `"in"` | Which edges are counted in a directed graph: incoming, outgoing or all. The default is `"in"` in `Graph.degrees` and `"total"` in the statistics. | 9 |
| `v` | `Hashable` | required | ID of the first node of a pair. | 9 |
| `w` | `Hashable` | required | ID of the second node of a pair. | 9 |
| `pairs` | `Sequence[tuple[Hashable, Hashable]]` or `None` | `None` | Pairs of node IDs for which the measure is computed; `None` means all pairs. | 8 |
| `source_col` | `str` | `"source"` | Name of the column with the source nodes, or the common beginning of its columns for tuple IDs. | 8 |
| `target_col` | `str` | `"target"` | Name of the column with the target nodes, or the common beginning of its columns for tuple IDs. | 8 |
| `data` | `Data`; `HeteroData` | required | The PyG object with the tensors: Data for the graph classes, `HeteroData` for `DBGNN`. | 7 |
| `nodes` | `pd.DataFrame` or `None`; `Sequence` or `np.ndarray` or `torch.Tensor`; `list` | `None`; required | Data frame with one row per node in `from_dataframe`; several node IDs in `to_idxs` and Layout. | 7 |
| `weight` | `str` or `None`; `float`; `torch.Tensor` or `None` | `None`; `1.0` | Name of the edge attribute used as weight in the model constructors; the number itself in `append_path`; one value per edge in Layout. | 7 |
| `first_order_mapping` | `IndexMap` or `None` | `None` | IDs of the first-order nodes of an event graph or a higher-order graph. | 6 |
| `n` | `int` | required | Number of nodes in the random graph models; elsewhere the argument is `num_nodes`. | 6 |
| `order` | `int`; `int` or `None` | `2`; `1`; `None` | Order k of a higher-order graph: the number of nodes in each path. | 6 |
| `self_loops` | `bool`; `bool` or `None` | `False`; `None` | Whether self-loops are allowed; `None` in the randomize functions means as in the given graph. | 6 |
| `constraint_graph` | `Graph` or `None` | `None` | `Graph` that says which steps are possible at all; its nodes are matched by ID. | 5 |
| `edge_attr` | `str` or `None` | `None` | Name of the edge attribute used as weight; `None` means unweighted. | 5 |
| `edge_reduce` | `dict[str, str]` or `None` | `None` | A rule for each edge attribute that says how the values of merged edges are combined, one of sum, mean, min, max or mul. | 5 |
| `idx` | `int` | required | Index of one node, event or path, counted from 0. | 5 |
| `node` | `Hashable`; `object` | required | ID of an existing node. | 5 |
| `node_sequence` | `torch.Tensor` | required | Tensor of node indices: one row per higher-order node, or all paths one after the other in `from_paths`. | 5 |
| `num_nodes` | `int` or `None`; `int` | `None`; `30`; required | Number of nodes; `None` means taken from the data. | 5 |
| `paths` | `PathData`; `pd.DataFrame` | required | The path data the function works on; in `PathData.from_dataframe`, the table with one row per visited node. | 5 |
| `reduce` | `Literal["sum", "mean", "min", "max", "mul"]` | `"sum"` | How the values of merged nodes or edges are combined. | 5 |
| `edge_weight` | `torch.Tensor` or `None`; `torch.Tensor` | `None`; required | One weight per edge, as a tensor. | 4 |
| `edges` | `pd.DataFrame` | required | Data frame with one row per edge or event. | 4 |
| `model` | `MultiOrderModel` | required | The multi-order model the function works on. | 4 |
| `p` | `float` | required | Probability of an edge, or of rewiring an edge in `watts_strogatz`. | 4 |
| `path_length` | `int` or `None`; `int` | `None`; `1` | Number of edges (events) of a path; `None` means that the function chooses it. | 4 |
| `weight_col` | `str` or `None`; `str` | `"edge_weight"`; `"weight"` | Name of the column with the number of observations; `None` counts every path or row once. | 4 |

Further rules for names:

- A function name is lower case with underscores: `weisfeiler_leman_test`.
- A mean is `mean_`, not `avg_`.
- An attribute of nodes starts with `node_`, an attribute of edges or events with `edge_`. The time stamps are `edge_time`; a count written by an aggregation is `edge_count`.
- "path", never "walk", in a public name.

## Arguments by position and by name

The main inputs of a function are given by position: the object it works on, and any input without which the call has no meaning.
Three required arguments must be given by name.
Two of them are `null_max_order` and `max_order` in `likelihood_ratio_test()` and `log_bayes_factor()`, because two numbers in a row are easily exchanged.
The third is `delta` in `temporal_closeness_centrality()` and `temporal_shortest_paths()`, because every other function of a temporal graph takes `delta` by name.
Every option, that is every argument with a default, is behind a `*` and must be given by name.

```python
pp.MultiOrderModel.from_temporal_graph(t, delta=1, max_order=2)   # right
pp.MultiOrderModel.from_temporal_graph(t, 1, 2)                   # TypeError
```

Three arguments have a default and may still be given by position, because each is the main input of its function: `IndexMap(node_ids)`, `MultiOrderModel.to_hetero_data(orders)` and `read_netzschleuder(name, network)`.
A test checks that no other public function takes an option by position.

## Results

- **Per node:** a dictionary from node ID to value that contains every node. With `return_tensor=True` the result is a tensor in index order on the device of the graph. `layout()` is the exception: it returns only the dictionary, because drawing needs no tensor.
- **Per pair of nodes:** a function for one pair returns a plain number. The `pairwise_` functions return a tensor with one value per given pair, or an `n` by `n` tensor for all pairs.
- **Per edge:** a tensor with one value per stored edge.
- **A distribution:** `degree_distribution()` returns a tensor whose entry `k` is the share of nodes with degree `k`.
- **For the whole graph:** a plain Python number.
- **Distances and predecessors:** tensors, with `inf` for "no path" and `-1` for "no predecessor".
- **Matrices:** `sparse_adj_matrix()` and `laplacian()` return scipy matrices on the CPU and say so in their documentation.
- **A new graph:** a method that converts a graph returns a new object and leaves its input unchanged. The exceptions change the object in place and say so: `to(device)`, `shuffle_time()`, assignments with `g[...] = ...`.

Every function accepts a graph on any device and returns tensors on the device of the graph, also if it computes on the CPU inside.
A function that returns a scipy or networkx object cannot do this.
Its docstring has a section "Device" that says "CPU only".

## Counting

| Quantity | What it counts |
|---|---|
| `n` | Nodes, including isolated ones. |
| `m` of a `Graph` | Edges as the user sees them: an undirected edge once, parallel edges one by one, a self-loop once. |
| `g.data.num_edges` | Stored edges. Every edge attribute has this length. |
| `num_events` of a `TemporalGraph` | Stored events: an undirected contact twice. |
| `edge_count` | How many parallel edges or events were merged into one edge. An undirected contact counts once, although it is stored as two events. |

A degree counts parallel edges.
A distance, a shortest path, a set of neighbours, a clustering coefficient and a similarity ignore them.
Temporal betweenness is the exception: it counts events with the same `(u, v, t)` as separate paths.

## Weights

No function uses a weight of a `Graph` or a `TemporalGraph` unless the call names it.
The attribute `edge_weight` has no special meaning there.

| Where | Argument |
|---|---|
| Methods and functions of a graph | `edge_attr="edge_weight"`, the name of an edge attribute |
| Models of a temporal graph | `weight="edge_weight"`, the name of an edge attribute; it changes only `edge_num_paths` |
| `HigherOrderGraph.from_graph()` | `weight="edge_weight"`, the name of an edge attribute; it becomes the number of observations |
| Plots | `edge_size="edge_weight"`, the name of an edge attribute |

All of these are off by default.
There are two exceptions.
The weight of a path in a `PathData` is the number of times the path was observed, and the models and the path statistics always use it.
In a `HigherOrderGraph`, `edge_weight` is the number of observed paths, by which the model is defined.

## Random numbers

A function that draws random numbers takes `seed`, by name only.

| Value | Effect |
|---|---|
| a whole number | The same call gives the same result. |
| a `torch.Generator` | The numbers come from that generator, which moves on. |
| `None` | The numbers come from torch's global generator, so `torch.manual_seed()` fixes them. |

numpy's and Python's global generators have no effect on pathpyG.

## Errors

| Situation | Error |
|---|---|
| A node ID, an edge, an attribute name or a key that does not exist in the object | `KeyError` that names it. In a dictionary of colours or sizes given to a plot, an unknown node gives only a warning. |
| An index outside `0` to `n - 1`. For the paths of a `PathData`, in `paths[idx]` and `get_path(idx)`, negative numbers count from the end | `IndexError` |
| A value that is not allowed: a negative order, a list of the wrong length, an unknown name of a method or a plot kind, NaN or a repeated value as a node ID, an unknown record of netzschleuder | `ValueError` |
| An object of the wrong class, a method that the class does not support, or node IDs of mixed types or `None` | `TypeError`; for a `TemporalGraph` in a static algorithm it names the conversion |
| A file that does not exist, a record of netzschleuder that is restricted, a server that cannot be reached | `FileNotFoundError`, `PermissionError`, `ConnectionError` |
| Assigning a read-only attribute, such as `mapping` of an `EventGraph`, or using a removed name | `AttributeError` |
| A case that is not supported yet | `NotImplementedError` |
| A call that means something else than in 0.3.2 | `ValueError` or `TypeError` that names the replacement, if pathpyG can see it from the arguments. The other cases are in part 2 of the [migration guide](migration.md). |

What the user has to see without stopping the program is a warning through `warnings.warn`.
The logger `pathpyG` reports progress and details; it has only a `NullHandler`, which prints nothing, and the library writes no file.

## Public and private

A name is public if the `__all__` of its subpackage lists it: `pp.algorithms.betweenness_centrality`.
The path through the module, `pp.algorithms.centrality.betweenness_centrality`, keeps working but is not promised.
Everything else has a leading underscore.

Importing pathpyG has no side effects: it writes no file, reads nothing from the current directory and changes no logger.

## Stability

Below 1.0 a release of this fork may break existing code.
When it does, its entry in the changelog starts with a section "Breaking changes" and points to the migration guide.

From 1.0 on, a public name is removed or changed only after it has raised a `DeprecationWarning` for at least one minor version.
