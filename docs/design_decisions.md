# Design decisions for release 0.3.3

Release 0.3.3 of this fork changes the public interface of pathpyG in one step.
This page records the decisions of the team, the choices of this fork, and the progress of the work.
A choice changes only by an edit of this page.

Three pages belong together:

- this page: the decisions, the fork's choices, and the progress;
- [The interface of 0.3.3](interface.md): every public name with its signature in 0.3.2 and in 0.3.3;
- [From 0.3.2 to 0.3.3](migration.md): what a user of 0.3.2 has to change, and which results change without an error.

[Design principles](design_principles.md) holds the rules that every signature follows.

> **Draft.** Nothing on these pages is implemented yet.
> Every choice in section 2 is a proposal until its status says "confirmed" with the date.

## How to read this page

The work is divided into five blocks, each with four or five pull requests.
Pull request 3.2, for example, is the second one of block 3; [section 3](#3-progress) lists all of them.

The choices are confirmed in two steps:

- **Now:** the thirteen choices of [section 2.1](#21-choices-for-the-whole-library). They affect the whole library, and no code is written before they are confirmed.
- **At the start of each block:** the choices of that block, in sections 2.2 to 2.6.

Each choice says what 0.3.3 does and names the alternative.
It is a proposal until its status says "confirmed" with the date.
In section 2.1 the status stands under the heading of the choice.
In the tables of sections 2.2 to 2.6 it stands at the start of the proposal; a choice without a status there is proposed.
Three choices of single blocks (112, 309 and 335) are confirmed already, because they were decided together with fixes of release 0.3.2.

For each choice there are three possible answers: confirm the proposal, take the alternative, or name a change.
The page is then edited and the status is set.

A star (★) in a heading of section 2.1 marks a choice that needs a closer look.
Decisions (1 to 10) and conflicts between them (K1 to K8) come from the team and are in [section 1](#1-what-the-team-decided).
Choices (1 to 13, and from 101 on) come from this fork and are in [section 2](#2-choices-of-the-fork).

"Today" on these pages means release 0.3.2 as planned; it is not released yet.

## 1. What the team decided

The pathpyG team took ten decisions about the interface on 2026-11-25 and 2026-11-26, for a later release 1.0 of upstream.
Release 0.3.3 of the fork implements them.
The table gives each decision in a few sentences; the team's record has the full text and is not part of this repository.

| # | Decision |
|---|---|
| 1 | An abstract class `BaseGraph` holds what all graphs share: nodes, node IDs, attributes, device. `Graph` and `TemporalGraph` derive from it; `EventGraph` and `HigherOrderGraph` stay subclasses of `Graph`. A temporal graph becomes a static one only through `to_time_aggregated_graph()`. The documentation gets an overview of all graph and path classes. |
| 2 | Directedness is an attribute of the graph, set at construction and not inferred from the edge tensor. `EventGraph` and `HigherOrderGraph` are always directed. Every function handles directed and undirected graphs or raises a clear error. Parallel edges are allowed, and a second attribute says whether a graph is a multigraph; every function handles both cases. `to_time_aggregated_graph()` returns a simple graph whose edge attribute `edge_count` counts the events of each pair (choice 118 says how undirected contacts count); it has no time window. `Graph.to_simple_graph()` merges parallel edges. A graph declared simple that receives parallel edges gives a warning and becomes a multigraph; a graph declared a multigraph without parallel edges gives only a warning. Parallel edges are never merged automatically. |
| 3 | Every graph has a mapping; without given IDs the IDs are `0..n-1`. An unknown ID raises an error that names it. IDs are of one type per graph, and lookups return native Python values. Composite nodes are tuples: a node of order k is a tuple of k first-order IDs, an event is `(u, v, t)`. Texts such as `a->b->c` appear only in plots and in `print`. |
| 4 | A result per node is a dictionary over all nodes by default and a tensor in index order with `return_tensor=True`. |
| 5 | Every public function accepts a graph on any device and returns its result on the same device; a function that cannot do this is documented as CPU-only. The forwarding of unknown names to networkx is removed, and `to_networkx()` takes its place. |
| 6 | The word is "path", also where a path repeats nodes. `PathData` becomes a container like the graph classes. Model selection moves out of `MultiOrderModel` into functions. |
| 7 | The interface between the models and the neural networks is PyG's `HeteroData`: one node type per order, the De Bruijn edges of each order as an edge type, the projections between orders as another. |
| 8 | Data frames are the only conversion layer: each class gets `from_dataframe()` and `to_dataframe()`, and files and databases are left to pandas. `read_netzschleuder()` stays a function; it takes the graph attributes from the metadata of a record, checks them against the data, warns and corrects. The caller can override every value taken from the metadata. Attributes keep their names, with the prefix `node_` or `edge_`. If a record holds several networks, `network` must be given. |
| 9 | A plot never changes the global configuration. An unknown argument of `plot()` gives a warning. Users can register their own plot kinds and backends. `plot()` keeps returning the backend object. |
| 10 | Most helper functions stay public; the line between public and private is drawn again once decisions 1 to 9 are implemented. The team has not yet decided on an experimental area, a deprecation rule and the features of 1.0. |

Some of these decisions did not fit together.
The team listed eight such conflicts, resolved seven of them and left K2 open; K1 to K8 are their numbers in the team's record.

| # | Resolution |
|---|---|
| K1 | The lookup `g["attr", u, v]` is redesigned so that it works with parallel edges. `edge_to_index`, `tedge_to_index` and the internals of `IndexMap` become private. |
| K2 | Left open by the team. Upstream's pull request 343 adds model selection as methods and "walk" in public names, which contradicts decision 6; it has to be adapted before or after it is merged there. This fork already contains it, so pull requests 2.3 and 2.5 adapt it here. |
| K3 | The time stamps are the edge attribute `edge_time`, not `time`. |
| K4 | `read_netzschleuder()` takes `directed` and `multi_edges` only from the metadata of the record, then checks the data, warns and corrects. If a graph is declared simple and the data has parallel edges, a warning is given and the graph becomes a multigraph; the edges are not merged. |
| K5 | The device promise of decision 5 applies to the tensor form of a result. |
| K6 | The nodes of layer 1 of a model are tuples such as `("a",)`, while the same node of the first-order graph is `"a"`. The team accepts this difference. |
| K7 | In `Graph` and `TemporalGraph` the attribute `edge_weight` has no special meaning. The `weight=` parameter of the model constructors defaults to `None`, and plots no longer take the edge width from `edge_weight`. |
| K8 | `read_netzschleuder()` can return a `TemporalGraph`, which static algorithms refuse. The team accepts this. |

The record lists five further points as established practice that needs only the team's agreement, not a discussion: importing the library has no side effects; one `seed` parameter for everything random; `pip install pathpyG` installs PyTorch; options are keyword-only; one glossary of names.

## 2. Choices of the fork

The team left many details open.
This section fills them in.
**These choices are the fork's own and have not been discussed with the team.**
Where a choice repeats a decision of the team so that it can be read on its own, a line "Decided by the team" says so; only the rest is open.

Each choice has a number, which stays the same when choices are added or dropped.
Choices 1 to 13 are explained with examples; those of block 1 are numbered from 101, those of block 2 from 201, and so on.
A choice that moves to another block keeps its number.
The notes in [the interface](interface.md) name the choices on which a signature depends.
A choice that concerns no single name, such as 501, is described only here.
Every choice is a proposal until its status says "confirmed" with the date.

### 2.1 Choices for the whole library

These thirteen choices decide signatures or meaning across the whole library, so they are confirmed before any code is written.
A star marks a choice that needs a closer look, because it changes results or names that many users have in their code.

#### 1. Directedness is an argument and is never inferred

Status: proposed.

Every constructor of `Graph` and `TemporalGraph` takes `directed: bool = True`, except `Graph.from_networkx()`, which takes the directedness from the class of the networkx graph.
The value is stored on the graph and is never taken from the data.
`is_directed()` and `is_undirected()` return it.

```python
g = pp.Graph.from_edge_list([("a", "b"), ("b", "c")], directed=False)
g.is_undirected()        # True
(g + g).is_undirected()  # True; the result of an operation keeps the attribute
```

In 0.3.2 the argument is `is_undirected=True`; it becomes `directed=False`, and the old name raises a `TypeError`.
The random graph models keep `directed=False` as their default (choice 323).
`EventGraph` and `HigherOrderGraph` are always directed and have no such argument.

Decided by the team: directedness is stored on the graph and never inferred, and `EventGraph` and `HigherOrderGraph` are always directed.
Open: the name `directed` and its default `True`.
The alternative is to keep the argument `is_undirected=False`.

#### 2. ★ Undirected input has one row per edge

Status: proposed.

With `directed=False` each row of an edge list or a data frame is one undirected edge.
It is stored in both directions, a self-loop once.

```python
pp.Graph.from_edge_list([("a", "b"), ("b", "c")], directed=False)   # 2 edges
pp.Graph.from_edge_list([("a", "b"), ("b", "a")], directed=False)   # ValueError
pp.Graph.from_edge_list([("a", "b"), ("b", "a")], directed=False, multi_edges=True)   # 2 parallel edges
```

The second call raises an error, because every edge of the list, self-loops aside, also appears in the other direction equally often, and the call does not say `multi_edges=True`.
The message names the two ways out: one row per edge, or `multi_edges=True`.
In 0.3.2 the argument `is_undirected=True` asks for exactly such a list, and the project's own test fixtures are written that way.
Without the error these lists would be stored twice, and every degree would double without a message.

If only some edges appear in both directions, there is no error: these pairs become parallel edges, and `is_multigraph()` is `True`.
If the call says `multi_edges=False`, there is also a warning, as decision 2 asks.
An empty list, or one that holds only self-loops, raises no error.

A list that names every edge in both directions raises the error with `multi_edges=False` as well.
This goes one step beyond decision 2, which asks only for a warning when a graph that is declared simple gets parallel edges.
The reason is that the list would otherwise be stored twice.
The alternative for this case is the warning.

For a `TemporalGraph` each row is one contact, and only the reverse event at the same time counts as the other direction.

An edge index (a tensor) is taken as stored, in both directions.
The alternative is to accept both forms and to drop the second direction.
A list that names both directions could then no longer describe two parallel edges.

#### 3. ★ What `m` counts

Status: proposed.

`m` counts edges as the user sees them.
An undirected edge counts once, although it is stored in both directions.
Two parallel edges count as two.
A self-loop counts once.

A stored edge is one column of `edge_index`, so an undirected edge is two stored edges.
Every edge attribute has one value per stored edge.

```python
g = pp.Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "c")], directed=False)
g.m                # 3
g.data.num_edges   # 5: two directions each for a-b and b-c, the self-loop once
```

`m` already returns this today, so no value of `m` changes for the same stored edges.
`g.edges` lists the stored edges, both directions (choice 119), so its length is 5 here.
The alternative is that `m` counts stored edges, which doubles it on undirected graphs without self-loops.

#### 4. ★ A temporal graph has events, not edges

Status: proposed.

`TemporalGraph` loses `m` and `edges`.
`num_events` and the existing `temporal_edges` take their place.

An event is one time-stamped edge `(u, v, t)`.
In an undirected temporal graph, one interaction of two nodes is called a contact.
A contact is stored as two events, and `num_events` counts stored events.
It equals `len(t.temporal_edges)` and the length of every edge attribute.
The attribute `edge_count` of the aggregated graph counts a contact once (choice 118).

```python
t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)], directed=False)
t.num_events       # 4
t.temporal_edges   # [("a", "b", 1), ("b", "a", 1), ("b", "c", 2), ("c", "b", 2)]
t.m                # AttributeError
t.to_time_aggregated_graph().m   # 2
```

In 0.3.2 `t.m` is 2 for this graph, half the number of stored events, and before 0.3.2 several temporal algorithms confused the two numbers.
A test with 40 random graphs showed that storing a contact as two events does not change the order that model selection finds.
The alternative is that `num_events` counts an undirected contact once.

#### 5. Multigraphs

Status: proposed.

`multi_edges=None`, the default, declares nothing: the graph is a multigraph if its data has parallel edges, and there is no warning.
`True` or `False` is a declaration and is checked as in decision 2.
`is_multigraph()` returns the attribute.

No algorithm or statistic refuses a multigraph; only building an `EventGraph` needs distinct events (choice 7).
Degrees and matrices count parallel edges.
Distances and shortest paths, neighbour sets, clustering and similarities ignore them.
Temporal betweenness counts events with the same `(u, v, t)` as separate paths, as today.

```python
g = pp.Graph.from_edge_list([("a", "b"), ("a", "b"), ("b", "c")])
g.is_multigraph()              # True, found in the data
g.degrees(mode="out")["a"]     # 2
g.successors("a")              # ["b"]; in 0.3.2 ["b", "b"]
g.to_simple_graph()["edge_count", "a", "b"]   # tensor(2)
```

On a temporal graph only exact duplicates `(u, v, t)` are parallel edges; the same pair at another time is an ordinary event.

Decided by the team: every function handles multigraphs; what happens when the declared value and the data differ; and that only exact duplicates are parallel edges in a temporal graph.
Open: what `None` means in the constructors, and which algorithms count parallel edges.
The alternative for the default is `multi_edges=False`, which warns whenever the data has parallel edges.
The alternative for the algorithms is that distances, clustering and similarities count parallel edges as well.

#### 6. Node IDs

Status: proposed.

All IDs of a graph have one type.
numpy scalars are converted to Python values first; `True` is not `1`, and `1` is not `1.0`.
IDs of mixed types and `None` raise a `TypeError`, NaN raises a `ValueError`.
Composite nodes are tuples.
An unknown ID raises a `KeyError` that names it.

```python
pp.IndexMap(["a", "b"]).to_idx("c")   # KeyError: 'c'
pp.IndexMap([1, "a"])                 # TypeError; today both become text
g = pp.Graph.from_edge_index(torch.tensor([[0, 1], [1, 2]]))
g.nodes                               # [0, 1, 2]
g.mapping.to_idx(7)                   # KeyError: 7; in 0.3.2 a graph without given IDs returns 7
```

Decided by the team: one type per graph, tuples for composite nodes, native Python values, and an error that names an unknown ID.
Open: what counts as one type, and the kind of the errors.
The alternative for mixed types is to keep converting them to text.

#### 7. ★ Duplicate events

Status: proposed.

An `EventGraph` needs distinct events, because an event `(u, v, t)` is its own ID.
Building one from a temporal graph with exact duplicates raises an error, as today; the new message says how many duplicates there are and how to remove them (choice 123).
Models are not affected, because they work with indices.

```python
t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 1), ("b", "c", 2)])
t.is_multigraph()                                           # True
pp.MultiOrderModel.from_temporal_graph(t, max_order=2)      # works
pp.EventGraph.from_temporal_graph(t)                        # ValueError that counts the duplicates
```

The alternative is a fourth part in the ID, `(u, v, t, k)`, for every event of every graph.

#### 8. ★ An explicit `weight=` in a model of a temporal graph

Status: proposed.

The team decided that `weight=` defaults to `None`.
The fork adds what an explicit weight does: it reaches only `edge_num_paths`, the De Bruijn weights that `DBGNN` also reads.
There each path counts with the product of the weights of its events, and an edge holds the sum over all its paths.
`edge_weight`, the likelihoods and the order selection always count unweighted paths, and the docstrings say so.

`HigherOrderGraph.from_graph(g, weight=...)` is different.
A static graph has no observed paths, so there the weight is the number of observations and becomes `edge_weight`, as today; only the default changes to `None` (K7).

```python
t = pp.TemporalGraph.from_edge_list([("a", "b", 1), ("b", "c", 2)])
t["edge_weight"] = torch.tensor([5.0, 2.0])
model = pp.MultiOrderModel.from_temporal_graph(t, delta=1, max_order=2, weight="edge_weight")
model.layers[2].data.edge_weight      # tensor([1.], dtype=torch.float64): how often the path a-b-c is observed
model.layers[2].data.edge_num_paths   # tensor([10.]): 5 * 2
```

`weight=` changes only the second result.
If the same path is observed a second time, with weights 3 and 4, its product is added: `edge_num_paths` is then 5 * 2 + 3 * 4 = 22.

The other possible meaning is that a weight w counts as w copies of the event everywhere.
A test speaks against it.
For 12 random temporal graphs in which the next step does not depend on the previous one, order 1 is the right answer, and `estimate_order` found it for all 12.
When every event was listed twice, it chose order 2 for all 12.

In the models of a temporal graph two results change, both only in `edge_num_paths`:

- For a temporal graph that has the attribute `edge_weight`, a call without `weight=` counts paths without weights, in all orders. In 0.3.2 the weights are used automatically, because `weight="edge_weight"` is the default there.
- A call with an explicit weight, such as `weight="edge_weight"`, multiplies the weights of all events of a path, from order 2 on. In 0.3.2 the weight of a path is the weight of its first event: events with weights 5 and 2 give 5 in 0.3.2 and 10 in 0.3.3.

`HigherOrderGraph.from_graph()` changes as well.
For a graph that has the attribute `edge_weight`, a call without `weight=` counts every edge once, so `edge_weight` of the result, the transition probabilities and the likelihoods change.

An unknown name raises a `KeyError`; 0.3.2 ignores it and counts paths without weights.

The alternative is to keep the weight of the first event.

#### 9. ★ Path names

Status: proposed.

"walk" becomes "path" in every public name, and `dag_*` becomes `path_*`.

| 0.3.2 | 0.3.3 |
|---|---|
| `PathData.append_walk`, `append_walks`, `get_walk`, `from_walks` | `append_path`, `append_paths`, `get_path`, `from_paths` |
| `walk_counts` | `path_counts` |
| `extract_time_respecting_walks` | `extract_time_respecting_paths` |
| `extract_causal_paths` | `extract_maximal_paths` |
| `higher_order_block_walks` | `higher_order_block_paths` |
| argument `walk_length` | `path_length`, the number of edges of a path |
| arguments `num_walks`, `walk_separation`, `num_nodes_per_walk` | `num_paths`, `path_separation`, `num_nodes_per_path` |
| edge attribute `edge_num_walks` | `edge_num_paths` |
| `dag_weight`, `dag_num_edges`, `dag_num_nodes` | `path_weight`, `path_num_edges`, `path_num_nodes` |

Choice 216 covers the arguments `length` and `max_length` of the two extraction functions.

```python
paths = pp.PathData(mapping=pp.IndexMap(["a", "b", "c", "d"]))
paths.append_path(("a", "c", "d"), weight=2.0)
paths.get_path(0)                                              # ("a", "c", "d")
pp.algorithms.extract_maximal_paths(t, delta=1)                # t: a TemporalGraph
```

`extract_causal_paths` returns the time-respecting paths that cannot be extended at either end, whatever their length.
The new name `extract_maximal_paths` says this.

Decided by the team: the word "path".
Open: the single names.
The alternative for `extract_maximal_paths` is to keep the old name.

#### 10. Result types

Status: proposed.

A result per node is a dictionary over all nodes, or a tensor in index order with `return_tensor=True`.
A result for the whole graph is a plain Python number.
Distance and predecessor matrices are tensors with `inf` and `-1`.
`sparse_adj_matrix()` and `laplacian()` return scipy matrices and are documented as CPU-only.

```python
g = pp.Graph.from_edge_list([("a", "b"), ("b", "c")], directed=False)
pp.algorithms.betweenness_centrality(g)                       # {"a": 0.0, "b": 1.0, "c": 0.0}
pp.algorithms.betweenness_centrality(g, return_tensor=True)   # tensor([0., 1., 0.])
pp.statistics.mean_degree(g)                                  # 1.3333333333333333
```

Decided by the team: a dictionary by default, a tensor with `return_tensor=True`.
Open: all other results.
The type of these results changes:

- `shortest_paths_dijkstra()`, `temporal_shortest_paths()` and `EventGraph.shortest_paths()` return numpy arrays today and tensors in 0.3.3. The first one marks a missing predecessor with -9999 today.
- `degree_sequence()` returns a tensor today, `connected_components()` gives its labels as a numpy array, and the Weisfeiler-Leman test gives its colours as two lists (choice 316). In 0.3.3 all three give dictionaries.

The alternative for the distance and predecessor matrices is numpy arrays, as today.
`sparse_adj_matrix()` and `laplacian()` already return scipy matrices.

#### 11. ★ Column names of data frames

Status: proposed.

The columns are `source`, `target` and `time`; the node table has the column `node`.
A tuple ID takes one column per part: `source_0`, `source_1` for a node of order 2, and `source_u`, `source_v`, `source_t` for an event.
The same holds for a `Graph`, a `TemporalGraph` or a `PathData` whose own IDs are tuples: the edge table of a graph has the columns `source_0`, `source_1`, `target_0` and so on, and both tables of a `PathData` have `node_0`, `node_1` and so on.
Tuples of different lengths raise a `ValueError` that says so.
Reading the tables back gives tuples again.

`to_dataframe()` always returns a pair of tables: `(edges, nodes)` for a graph and `(paths, nodes)` for a `PathData` (choice 403).
A `PathData` has a node table too, so that nodes without a path are not lost; the alternative is the table of the paths alone.

```python
edges = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "time": [1, 2], "weight": [0.5, 2.0]})
t = pp.TemporalGraph.from_dataframe(edges)
t.edge_attrs()                 # ["edge_time", "edge_weight"]
edges, nodes = t.to_dataframe()
```

In 0.3.2 the columns are `v`, `w` and `t`.
Files with those names are read with `source_col="v", target_col="w", time_col="t"`; the tutorial data in `docs/data` is converted.

Decided by the team: an edge table and an optional node table, with column names that can be chosen.
Open: the default names, the columns of a tuple ID, and the tables of a `PathData`.
The alternative is to keep `v`, `w` and `t` as the defaults.

#### 12. ★ One `seed` argument

Status: proposed.

Every function that draws random numbers takes `seed: int | torch.Generator | None = None`, by keyword only.
`None` uses torch's global generator.
Some functions call scipy or networkx, which need a whole number: a given whole number is passed on unchanged, and for a `torch.Generator` or `None` a number is drawn from the generator.

```python
g1 = pp.algorithms.erdos_renyi_gnp(100, 0.1, seed=42)
g2 = pp.algorithms.erdos_renyi_gnp(100, 0.1, seed=42)   # the same graph as g1
t.shuffle_time(seed=1)                                  # t: a TemporalGraph
```

`torch.manual_seed()` therefore fixes everything that has no `seed` argument in the call.
`np.random.seed()` and `random.seed()` no longer affect pathpyG, which cannot be detected at the call.
Without a seed, `temporal_clusters()` and `higher_order_block_walks()` (now `higher_order_block_paths()`) return the same graph in every call today.
In 0.3.3 each call gives another graph, unless `seed=` or `torch.manual_seed()` is used.

The team's record lists one `seed` parameter as established practice.
Open: its type, and what `None` means.
The alternative is to keep the generator of each library where it is used today.

#### 13. Weights outside the models

Status: proposed.

No method, algorithm or statistic of a graph uses a weight unless the call names it.
Where a method or function of a graph offers weights, the argument is `edge_attr: str | None = None`.
In 0.3.3 these are `degrees()`, `sparse_adj_matrix()`, `laplacian()`, `transition_probabilities()` and `layout()`.
Algorithms and statistics of a graph stay unweighted for now (choice 311).

The model constructors keep the name `weight` (choice 8).
The weight of a path in a `PathData` is the number of times the path was observed, so it always counts (choice 310).

```python
g = pp.Graph.from_edge_list([("a", "b"), ("b", "c")])
g["edge_weight"] = torch.tensor([2.0, 3.0])
g.degrees(mode="out")                             # {"a": 1, "b": 1, "c": 0}: counts edges
g.degrees(mode="out", edge_attr="edge_weight")    # {"a": 2.0, "b": 3.0, "c": 0.0}: adds up weights
pp.plot(g)                                        # edge width from the configuration
pp.plot(g, edge_size="edge_weight")               # edge width from the attribute
```

The four methods of `Graph` already work this way in 0.3.2.
What changes: plots no longer take the edge width from `edge_weight`, and `weight` in `layout()` becomes `edge_attr` (choice 343).

Decided by the team: `edge_weight` has no special meaning (K7), so using it whenever a graph has it is ruled out.
Open: the name `edge_attr` everywhere.
The alternative is the name `weight`, as in the model constructors.

### 2.2 Block 1: class tree, time and graph attributes

The choices of a block are confirmed at the start of that block, together with its chapter of the migration guide.

Each block has two tables.
The first one lists the choices after which a call of 0.3.2 still runs, or runs after its name was replaced, and gives another result.
The second one lists all others.
The numbers run through both tables, so neither table alone is complete.

**Choices that change a result or the meaning of a call**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 102 | 1.1 | `t1 + t2` of two temporal graphs | `t1 + t2` returns a `TemporalGraph` with the events of both graphs in time order. In 0.3.2 it returns a static `Graph` with a stray attribute `time`.<br>*Reason:* The sum of two sets of events is again a set of events. | Remove it; the caller joins two data frames. |
| 108 | 1.2 | `edge_time` in `edge_attrs()` and in assignments | `edge_attrs()` lists `edge_time`. `t["edge_time"] = values` sorts the events again at once. Reading or setting `t["time"]` raises a `KeyError` that names `edge_time`.<br>*Reason:* It now has the `edge_` prefix like every edge attribute. `temporal_edges` and `get_batch()` promise the order of time. The price is that values assigned after new time stamps must follow the new order. | Hide `edge_time` in the list. For the assignment: leave the stored order alone, as 0.3.2 does, and sort only where the order of time is needed; or refuse it. |
| 116 | 1.4 | Attributes in `to_undirected()` and `to_simple_graph()` | An edge without a counterpart copies its attributes to the reverse edge. Only when edges really merge are other attributes dropped, with a warning that names them, unless the caller gives a rule such as `edge_reduce={"edge_weight": "sum"}`.<br>*Reason:* No value is lost without a message, and a rule is needed only where edges really merge: parallel edges, and in `to_undirected()` also an edge and its reverse edge. | Always ask for a rule; or keep the value of the first edge, as today. |
| 120 | 1.4 | `to_undirected()` on graphs with parallel edges | Edges are paired with reverse edges one to one; an unpaired edge is copied. Two edges a to b and one edge b to a give two parallel undirected edges.<br>*Reason:* It is the literal reading of "an edge without a counterpart", gives today's result on simple graphs, and a second call changes nothing. | Keep all three as networkx does, or collapse them to one as today. |
| 121 | 1.4 | `to_undirected()` on temporal graphs | `(a, b, t)` and `(b, a, t)` form one contact; every other event is copied to the reverse direction.<br>*Reason:* The same rule as for `Graph`. Today, data that already holds both directions is stored twice. | Double every event, as today. |
| 122 | 1.4 | Cutting undirected temporal graphs into batches | `get_batch(start_idx, end_idx)` counts stored events, and an undirected contact is two of them, stored next to each other. A call that would take only one of the two raises a `ValueError`. Without self-loops, even numbers for `start_idx` and `end_idx` are always allowed. For this the order of events with the same time changes on undirected graphs. The method stays public.<br>*Reason:* Half a contact is not a valid undirected graph. In today's order all reversed events of a time stamp come after the others, so most cuts would fail and the caller could not see which ones work. | Let the positions count contacts on an undirected graph; return a directed graph; or make the method private. |
| 125 | 1.5 | `g["attr", u, v]` with parallel edges | If `is_multigraph()` is `True`, always a tensor with the values of all edges from `u` to `v`, also when there is only one. On a simple graph a single value.<br>*Reason:* The kind of the result then depends on the graph and not on the single pair. | Always a tensor, also on a simple graph. |
| 126 | 1.5 | Assigning the attribute of one edge | `g["edge_x", u, v] = value` sets all parallel edges of the pair (or one value each) and, as since 0.3.2, both directions of an undirected edge. On a temporal graph it sets all events of the pair.<br>*Reason:* Today only the last stored parallel edge changes. The team has settled only reading. | Refuse the assignment when parallel edges exist. |
| 127 | 1.5 | Lookup without a time on a temporal graph | `t["edge_x", u, v]` always returns a tensor with all events of the pair in time order, even for one event. With a time stamp it returns one value, or all values if the graph has exact duplicates.<br>*Reason:* Otherwise the type of the result depends on the data of the pair. | A single value when the pair has only one event. |

**Other details**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 101 | 1.1 | Kind of base class | `BaseGraph` is an `abc.ABC` with shared code: data, mapping, `n`, nodes, device, one `to()`, attribute access.<br>*Reason:* `Graph` and `TemporalGraph` then share one implementation of these members. | A pure interface (`typing.Protocol`) without code. |
| 103 | 1.1 | A `TemporalGraph` given to a static algorithm | A `TypeError` that names `to_time_aggregated_graph()`, raised by one shared helper.<br>*Reason:* The team wants the conversion to be explicit (decision 1). | Convert automatically with a warning. |
| 104 | 1.1 | `has_self_loops()` on `BaseGraph` | `has_self_loops()` is a method of `BaseGraph`, so static and temporal graphs have it.<br>*Reason:* It works on temporal graphs today. The team's list of members does not name it. | On `Graph` only, which removes it from `TemporalGraph`. |
| 105 | 1.1 | `TemporalGraph.from_edge_index` | Removed; the constructor takes the tensors.<br>*Reason:* Today the inherited method returns a static `Graph`. The team has not said what replaces it. | A temporal version: `from_edge_index(edge_index, edge_time, *, mapping=None, num_nodes=None, directed=True, multi_edges=None)`. |
| 106 | 1.2 | Iteration of `RollingTimeWindow` | Every loop starts a new iterator, and `__next__` is removed. The last window starts no later than the last event, as today. The attributes `current_time` and `weighted` are removed, too, and `g` becomes `graph`.<br>*Reason:* Since 0.3.2 every loop starts at the first window, but two loops at the same time still share one position on the object. | Keep `__next__` on the object; or stop as soon as a window contains the last event. |
| 107 | 1.2 | Other event attributes in `to_time_aggregated_graph()` | The same argument `edge_reduce={name: rule}` as in `to_simple_graph()`; without a rule, other attributes are dropped with a warning. `edge_time` is left out without a warning.<br>*Reason:* The team left the rule for other attributes open. | No argument; other attributes are always dropped. |
| 118 | 1.2 | `edge_count` of the time-aggregated graph | In a directed temporal graph, `edge_count` is the number of events of each pair. In an undirected one it is the number of contacts: the two stored events of a contact count once, as in the weights of `to_static_graph(weighted=True)` today. `to_simple_graph()` counts merged edges by the same rule.<br>*Reason:* The numbers of 0.3.2 stay; only the name of the attribute changes, as the team decided. | It always counts stored events, so a contact counts twice. |
| 109 | 1.3 | `n`, `m` and degrees on `EventGraph` and `HigherOrderGraph` | As today, and documented: `n` counts events or higher-order nodes, `m` their edges.<br>*Reason:* Both classes stay subclasses of `Graph`, so these members exist and need a documented meaning. | Refuse them on these classes. |
| 110 | 1.3 | Changing directedness or the multigraph attribute later | Only through `to_undirected()` and `to_simple_graph()`, which return a new graph.<br>*Reason:* Directedness decides how the edges are stored. Changing only the attribute would leave a graph whose edges do not fit it. | Attributes that can be assigned. |
| 111 | 1.3 | An EdgeIndex marked as undirected meets the default `directed=True` | `Graph(...)`, `from_edge_index` and `TemporalGraph(...)` raise a `ValueError` that asks for `directed=False`. With `directed=False`, an edge index that lacks a reverse edge raises a `ValueError` that names `to_undirected()`.<br>*Reason:* Today the mark makes the graph undirected. With the new default the same call would silently give a directed graph. Taking it from the mark would contradict choice 1. | Ignore the mark and build a directed graph, or take the directedness from the mark. |
| 112 | 1.3 | Adding a directed and an undirected graph | **Confirmed on 2026-12-29 with the fixes of release 0.3.2.** A `ValueError` that names both ways out: `to_undirected()` for an undirected result, and building the undirected graph again as a directed one for a directed result.<br>*Reason:* The kind of the result would otherwise differ from that of one of the two graphs, and a warning is easily missed. 0.3.2 returns a directed graph and gives a warning. | The result is directed. |
| 113 | 1.3 | Inherited methods that make no sense on `EventGraph` and `HigherOrderGraph` | `from_edge_list`, `from_edge_index`, `from_networkx`, `to_undirected` and `to_simple_graph` raise a `TypeError` that names the right way; so does `+` on `EventGraph`.<br>*Reason:* Without an error these methods return a plain `Graph`, or a graph that breaks the rules of its class. | `NotImplementedError`; or let the two conversions keep returning a plain `Graph`. |
| 114 | 1.3 | When a temporal graph gets duplicates later | After `shuffle_time()` or new values for `edge_time`, `is_multigraph()` is determined again without a warning.<br>*Reason:* Otherwise a graph with duplicates says that it has none, and a lookup promises one value where there are several. | Keep the declared value, or warn each time. |
| 115 | 1.3 | Attributes that only one of two added graphs has | `ValueError` that names the attribute.<br>*Reason:* Today the call fails with an unclear `AttributeError`. | Drop the attribute with a warning. |
| 129 | 1.3 | An attribute with one value per edge but without the prefix `edge_` | A constructor raises a `ValueError` that names the attribute and the name with the prefix, for every attribute that `torch_geometric` counts as an edge attribute.<br>*Reason:* In 0.3.3 the prefix is how every method recognises an edge attribute: `edge_attrs()`, `to_undirected()`, the tables and `to_networkx()` would not know an attribute without it. The rule of `torch_geometric` goes by the length and cannot tell an edge attribute from a node attribute if a graph has as many nodes as stored edges. | Reorder it with the edges and give a warning, as 0.3.2 does. |
| 117 | 1.4 | An existing `edge_count` when edges are aggregated | An error that names the attribute.<br>*Reason:* A column `count` of a data set becomes `edge_count`, too. Adding to it or overwriting it would change data without a message. | Add the new count to it, or overwrite it. |
| 119 | 1.4 | What `edges` lists on an undirected graph | The stored edges, both directions, in the order of the edge attributes. `len(g.edges)` equals `g.data.num_edges`, not `m`. Such a list cannot be given back to `from_edge_list(..., directed=False)`, which expects one row per edge (choice 2); use `to_dataframe()` for that.<br>*Reason:* Choice 3 fixes `m` and the length of attributes, but not `edges`. This keeps today's behaviour. | Each undirected edge once, which matches `m` but no longer the attributes. |
| 123 | 1.4 | A way to remove exact duplicate events | A new method `TemporalGraph.to_simple_graph()`, which merges equal events `(u, v, t)` and writes no `edge_count`.<br>*Reason:* `EventGraph` refuses graphs with duplicates (choice 7), and shuffling creates them often: in a test run, 47 of 100 shuffles of the ten tutorial events had some. | No method in 0.3.3; the error of `EventGraph` then names `drop_duplicates()` of pandas. The method can be added later. |
| 124 | 1.4 | Name of the argument for the rules when edges are merged | `edge_reduce`, as in `edge_reduce={"edge_weight": "sum"}`, next to `reduce=` in `+` and in `aggregate`.<br>*Reason:* `edge_attrs` is already the method that lists the attributes, and in `HigherOrderGraph.aggregate` an argument that takes tensors. | `edge_attrs`, as in `edge_attrs={"edge_weight": "sum"}`. |
| 128 | 1.5 | Index out of range in `get_successors` and `get_predecessors` | An `IndexError`. This matters only if the two methods stay public (choice 513).<br>*Reason:* Today the result is an empty tensor of decimal numbers. | An empty int64 tensor. |


### 2.3 Block 2: node identity, paths and models

**Choices that change a result or the meaning of a call**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 201 | 2.1 | Return of `to_ids` and `to_id` | `to_ids` returns an array, and `to_id` returns one native Python value; for integer IDs `to_id` returns a `numpy.int64` today. Choice 202 says which kind of array `to_ids` returns.<br>*Reason:* The team decided that lookups return native Python values (decision 3). | Lists. |
| 202 | 2.1 | What `IndexMap.to_ids` returns | Always an array of dtype object with the shape of the input. Its entries are native Python values, and a tuple ID is one entry.<br>*Reason:* The team decided on native values, and only an object array can hold event IDs such as `("a", "b", 1)`. The cost is more memory and slower comparisons for large graphs. | Typed arrays for text and numbers, whose entries are numpy scalars, and object arrays only for tuples. |
| 210 | 2.2 | `mapping=` on `EventGraph` and `HigherOrderGraph` | Removed, because the IDs are derived from the tensors. Without `mapping=`, 0.3.2 numbers the nodes from 0; in 0.3.3 they get their tuple IDs.<br>*Reason:* The team decided that the tensors are the single source of the IDs (decision 3). | Keep it and check it against the derived IDs. |
| 211 | 2.2 | `has_ids` once every map has IDs | Keep it public. It means that the user gave the IDs. For derived tuple IDs it follows the first-order IDs.<br>*Reason:* Plots need this difference for their default labels. | Make it private. |
| 234 | 2.5 | Tests without additional parameters and equal evidence | The p-value is 1.0 and the lower order is kept if the higher order adds no parameter. Log evidences that differ by at most 1e-9 of their size count as equal, and the lower order wins.<br>*Reason:* Today the p-value is NaN, and rounding decides between orders of equal evidence. | p-value 0 if the likelihoods differ and 1 if not; an exact comparison of the evidences. |

**Other details**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 203 | 2.1 | Indices outside the range in `to_id` and `to_ids` | `IndexError`, also for negative indices.<br>*Reason:* Predecessor matrices use -1 for "no predecessor". Today -1 is translated into the last node without a message. | Allow negative indices as Python lists do. |
| 204 | 2.1 | `num_ids` | The method becomes a property, beside `len()`.<br>*Reason:* `num_paths` and `num_events` are properties. The old call with parentheses fails with a `TypeError`. | Keep the method; or remove it, because `len(mapping)` is enough. |
| 205 | 2.1 | How to read all IDs of a map | An `IndexMap` can be iterated: `list(mapping)`.<br>*Reason:* `node_ids` becomes private (K1), so another way to read all IDs is needed. | `mapping.to_ids(range(len(mapping)))`. |
| 206 | 2.1 | Arguments with a default that stay positional | Three exceptions to the keyword-only rule: `IndexMap(node_ids=None)`, `to_hetero_data(orders=None)` and `read_netzschleuder(name, network=None)`. A `range` given to `IndexMap` stands for the generated IDs, so no further argument is needed.<br>*Reason:* In each of them the argument is the main input. The signature of `read_netzschleuder` is fixed by decision 8. | No exception except `read_netzschleuder`. |
| 207 | 2.1 | Adding IDs to a map that a graph uses | A graph locks its map: after that, `add_id()` and `add_ids()` raise a `TypeError`. The maps that an `EventGraph` or a `HigherOrderGraph` derives are always locked. A `PathData` does not lock the map it is given, but a map that already belongs to a graph stays locked there, too.<br>*Reason:* The map would have more IDs than the graph has nodes, and an event graph shares its first-order map with the temporal graph. | Only a warning in the documentation. |
| 208 | 2.2 | Tuples as first-order IDs | Allowed. The graph class decides what a composite node is, not the type of the ID.<br>*Reason:* The team allows IDs of any hashable type (decision 3). | Refuse tuples as first-order IDs. |
| 209 | 2.2 | Label of an event | An event is shown as `a->b@1`. The `@` is a second separator in the configuration; choice 213 gives its name.<br>*Reason:* This is the text that 0.3.2 uses for an event. | The tuple as text, `('a', 'b', 1)`. |
| 212 | 2.2 | Can `mapping` be assigned? | Yes on `Graph` and `TemporalGraph`, with a check of the length. On `EventGraph` and `HigherOrderGraph` it is read-only.<br>*Reason:* Three tutorials assign `g.mapping`. Derived IDs cannot be replaced. | Read-only everywhere. |
| 213 | 2.2 | Name of the second separator | The configuration key `visualisation.time_separator` with the value `"@"`. It is also an argument of static plots.<br>*Reason:* An event is shown as `a->b@1` (choice 209), so the configuration needs a second separator. | `event_separator`, or a key without a plot argument. |
| 214 | 2.3 | `PathData` and `BaseGraph` | `PathData` does not derive from `BaseGraph`.<br>*Reason:* It holds paths and no graph, so directedness and parallel edges have no meaning for it. | Derive it, since it has nodes, a mapping and a device. |
| 215 | 2.3 | `PathData` without a mapping | `PathData()` uses the integers 0..n-1, with n one more than the largest integer seen, as integer paths behave today. Text IDs without a mapping raise an error that names `mapping=` and `from_dataframe`.<br>*Reason:* The alternative is more convenient for text, but the path (5, 3) would then have two nodes instead of six. The number of nodes enters the degrees of freedom and the Bayes factors, so existing integer code would give other results without an error. | Collect unknown IDs in the order in which they appear, for text and numbers alike. |
| 216 | 2.3 | One word for the length of a path in arguments | `extract_time_respecting_paths(path_length=)` and `extract_maximal_paths(max_path_length=)` count the edges of a path, which are its events: a-b-c has length 2. `path_counts(max_length=)` keeps its name because it counts something else, the events after the first one: 1 for a-b-c.<br>*Reason:* The argument is the same quantity as `path_length` in `MultiOrderModel.from_temporal_graph`, which choice 9 fixes. | Keep `length` and `max_length` in the two extraction functions. |
| 217 | 2.3 | First argument of `path_counts` | The argument is called `edge_index`.<br>*Reason:* The function takes the edge index of an event graph as a tensor and fails with an `EventGraph` object. | Keep `event_graph`. |
| 218 | 2.3 | Names for `dag_num_edges` and `dag_num_nodes` | `path_num_edges` and `path_num_nodes`, so that the two names match. `path_length` replaces only `walk_length`.<br>*Reason:* Choice 9 uses the name `path_length` for the argument. Two similar names are easier to remember. | Name the number of edges `path_length`. |
| 219 | 2.3 | Weights in `append_paths` | `weights` is keyword-only and optional; `None` gives every path the weight 1.<br>*Reason:* `append_path` and `from_paths` already have this default. | Keep it as a required second argument. |
| 220 | 2.3 | What indexing and iteration of `PathData` return | Tuples of node IDs without the weight, in both cases. A slice raises a `TypeError` for now.<br>*Reason:* The result type then never depends on the index, and slices can be added later without breaking code. The weights are in `paths.data.path_weight` in the same order. | Iterate over pairs of path and weight; let a slice return a `PathData`. |
| 221 | 2.3 | No `PathData.from_temporal_graph` | `PathData` gets no constructor `from_temporal_graph`.<br>*Reason:* There are two meanings, all paths of one length and maximal paths, and each has its own function that returns a `PathData`. | Add it as a constructor, which the team mentions as an example in the open details of decision 6. |
| 222 | 2.3 | Names of index and ID arguments | `idx` for an index everywhere (`get_path`, `paths[idx]`, `event_time`). `node` for the ID of an existing node; `node_id` and `node_ids` for IDs that are added to a map.<br>*Reason:* `to_id(idx)` and `node_id(idx)` use `idx` already, and `Graph.successors(node)` uses `node`. | Keep `i`; or `node_id` and `node_ids` for every ID. |
| 223 | 2.3 | Small members missing on `PathData` and `MultiOrderModel` | Add `PathData.n`, `PathData.nodes` and `MultiOrderModel.device`.<br>*Reason:* Every graph class has them, and the number of nodes enters the degrees of freedom. | Document `len(paths.mapping)`, `list(paths.mapping)` and `model.layers[1].device`. The members can also be added later. |
| 224 | 2.4 | Order of `delta` and `order` in the constructors | `HigherOrderGraph.from_temporal_graph(graph, *, delta=1, order=1)` and `MultiOrderModel.from_temporal_graph(graph, *, delta=1, max_order=1, ...)`: both keyword-only, so the order no longer matters.<br>*Reason:* The two classes take these arguments in different orders today. | Positional, in one agreed order. |
| 225 | 2.4 | `HigherOrderGraph.to_first_order()` | It keeps writing `edge_weight`, the number of observed paths.<br>*Reason:* In a `HigherOrderGraph` this number defines the model, and the first-order graph takes it over. | Write `edge_count`. |
| 226 | 2.4 | Argument `event_graph` of `MultiOrderModel.from_temporal_graph` | Remove it; `from_event_graph` is the public way. The internal code keeps a private helper that takes the edge index.<br>*Reason:* It is an edge index and not an `EventGraph`, it can contradict `delta`, and it repeats `from_event_graph`. Against the removal: with exact duplicate events an `EventGraph` cannot be built (choice 7), so a precomputed edge index could no longer be reused for such data. | Keep it as `event_edge_index=None`, a tensor. |
| 227 | 2.4 | Default order of the constructors from an event graph | Leave them: 1 for path data and temporal graphs, 2 for event graphs, in both classes.<br>*Reason:* Making them equal would change calls of `from_event_graph` without `max_order` silently. | 1 everywhere. |
| 228 | 2.4 | Name of the option of `to_first_order()` | `projection="last"` instead of `mode="last"`.<br>*Reason:* `to_hetero_data()` uses `projection` for the same choice, and `mode` means `"in"`, `"out"` or `"total"` elsewhere. | Keep `mode`. |
| 229 | 2.4 | Meaning of `weight=` in `from_event_graph` | The name in the temporal graph, such as `edge_weight`.<br>*Reason:* The call then reads like `from_temporal_graph`. Both model classes do the same. | The name in the event graph, `node_weight`. |
| 230 | 2.4 | One word for how values are combined | `reduce` in `HigherOrderGraph.aggregate` and `lift_order.aggregate_edge_index`, as in `+`; `aggr` only where `"src"` and `"dst"` are possible.<br>*Reason:* The two words mean the same thing in one class today. | Keep `aggr` in both. |
| 236 | 2.4 | Meaning of `edge_weight` inside a `HigherOrderGraph` | It stays the number of observed paths. The team left this open (K7).<br>*Reason:* The model is defined by these numbers. | Rename it, for example to `edge_count`, so that `edge_weight` has no special meaning in any class. |
| 231 | 2.5 | Order arguments of the likelihood and model selection functions | No defaults. `max_order` may be given by position in `log_likelihood`, `degrees_of_freedom` and `log_evidence`; `null_max_order` and `max_order` are required and keyword-only in `likelihood_ratio_test` and `log_bayes_factor`. A call without them raises a `TypeError`. `estimate_order` keeps `max_order=None` for the highest order.<br>*Reason:* Today `log_likelihood()` describes order 1 and `degrees_of_freedom()` the highest order. Combining the two, for example in an information criterion, is wrong without a message. Using the highest order everywhere would change results silently; no default is the change that fails loudly. | Keep today's defaults as keyword-only: 1 for the likelihood and the evidence, the highest order for the degrees of freedom, 0 against 1 for the two comparisons. |
| 232 | 2.5 | Name of the second model in `log_likelihood` | `other`, a second `MultiOrderModel` or `None`.<br>*Reason:* Everywhere else `data` is the PyG object that holds the tensors. | Keep the name `data`. |
| 233 | 2.5 | Name of `bayes_factor` | Rename it to `log_bayes_factor` while it moves.<br>*Reason:* It returns the natural logarithm. The matching option of `estimate_order` is already called `log_bayes_factor_threshold`. The value does not change. | Keep `bayes_factor`. |
| 235 | 2.5 | Module constants of `multi_order_model` | `ORDER_SELECTION_RULES`, `SELECTION_METHODS`, `NORMALIZATION_CONSTRAINTS` and `DEFAULT_ORDER_SELECTION` get an underscore.<br>*Reason:* The annotations and error messages show the allowed values. | Keep them public. |
| 237 | 2.5 | Where model selection lives | `likelihood_ratio_test`, `log_evidence`, `log_bayes_factor` and `estimate_order` become functions in `pathpyG.algorithms.model_selection`, also available as `pp.algorithms.estimate_order` and so on. They take the model as their first argument. `log_likelihood` and `degrees_of_freedom` stay methods.<br>*Reason:* The two methods describe the model itself; the functions compare orders, and more of them can follow. | A new module `pp.models`; or all six as functions. |


### 2.4 Block 3: algorithms and statistics

**Choices that change a result or the meaning of a call**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 310 | 3.2 | Weights of paths in the two path statistics | The weight of a path always counts: a path of weight w counts as w paths. No option `weighted` is added.<br>*Reason:* The weight of a path is the number of times the path was observed, and the models always use it. 0.3.2 ignores it: a-b with weight 2 and b-c with weight 1 give the visits a 1, b 2 and c 1, in 0.3.3 they give 2, 3 and 1. | Ignore the weights unless the caller asks for them with an option `weighted=True`. |
| 316 | 3.2 | Result and conditions of the Weisfeiler-Leman test | Colours as dictionaries by default and tensors with `return_tensor=True`; the two graphs may share node IDs; features for only one graph raise a `ValueError`; parallel edges count.<br>*Reason:* Colours are per-node results. Since every graph gets the IDs 0 to n-1 by default, the old ban on shared IDs would refuse any two graphs without given IDs. | Keep two lists; merge parallel edges. |
| 318 | 3.2 | Modes and default of `Graph.degrees()` | Accept `"in"`, `"out"` and `"total"` as the degree statistics do; other text raises a `ValueError`. The default stays `"in"`, while `degree_sequence()` and the other statistics keep `"total"`.<br>*Reason:* Today every unknown text, also `"total"`, silently gives the out-degree. On a directed graph `g.degrees()` and `degree_sequence(g)` are both dictionaries over all nodes, but hold different numbers. Making the defaults equal would change results without an error. | Give `Graph.degrees()` no default for `mode`, so that the two different defaults cannot be confused; or only `"in"` and `"out"`. |
| 319 | 3.2 | Diagonal of the predecessor matrices | -1 in `temporal_shortest_paths`, `EventGraph.shortest_paths` and `shortest_paths_dijkstra`.<br>*Reason:* Choice 10 gives all predecessor matrices one format, and a node has no predecessor on the path to itself. | Keep the node itself on the diagonal in the two temporal functions, as today. |
| 321 | 3.3 | Temporal closeness | The sum of 1/d over the other nodes, divided by n-1 (harmonic closeness), with the citation corrected. Today the code multiplies by n-1, so values reach 28 for 9 nodes.<br>*Reason:* The values then lie between 0 and 1 and can be compared between graphs of different size. | Keep today's values and document them. |
| 322 | 3.3 | `path_visitation_probabilities` | The share of paths that visit a node, as its docstring says.<br>*Reason:* The docstring, a comment in the code and the test give three different definitions today, so one has to be chosen. | The share of all visits, as the code and its test compute today. |
| 324 | 3.3 | Defaults of `watts_strogatz` | `self_loops=False` and `multi_edges=False`, as in the other models, and `p` is a required argument. The graph then always has exactly `n*s` edges.<br>*Reason:* The same option should have the same default in every model. Today the default loses edges in undirected graphs. Without rewiring, so without `p`, the model is only a ring. | Keep both allowed by default, as today, and `p=0.0` as an option. |
| 325 | 3.3 | Self-loops and parallel edges in the functions that end in `_randomize` | The default `None` means as in the given graph, for `self_loops` and for `multi_edges`.<br>*Reason:* A randomised version should be of the same kind as the original, and `None` already means taken from the data in the constructors. The degrees of a multigraph may also fit no simple graph. | `False`, as today. |
| 328 | 3.3 | Order of the arguments in the `G(n,p)` likelihoods, and graphs the model does not fit | `(graph, p)` instead of `(p, graph)`. Directed graphs are supported. Parallel edges count as one and self-loops are left out.<br>*Reason:* Every other function takes the graph first, and the old order gives a clear `TypeError`. The team decided that every function handles multigraphs (decision 2). | Keep `(p, graph)`. Give a graph with parallel edges or self-loops the likelihood 0, because the model cannot produce it. |
| 331 | 3.3 | Mean path length of a graph that is not connected | The mean over all pairs that are joined by a path; nan if there is none. `diameter()` stays inf.<br>*Reason:* Most directed graphs have some pair without a path, so inf says little. The value alone then no longer shows that the graph is not connected. | inf as today, or a `ValueError` as in networkx. |
| 333 | 3.3 | Similarities that are not defined for a pair | 0 if a node has no neighbour (overlap, cosine, Leicht-Holme-Newman); Jaccard stays 1 for two nodes without neighbours; a common neighbour with only one neighbour adds 0 to Adamic-Adar.<br>*Reason:* Keeps today's numbers where there are any and replaces only errors and inf. The cosine similarity does this since 0.3.2. | nan or a `ValueError`; 0 for Jaccard as in networkx. |
| 334 | 3.3 | Clustering of directed graphs | Triangles in any orientation (Fagiolo 2007, as in networkx).<br>*Reason:* It is the published definition and can be tested against networkx. Which definition is right has been unclear so far. | Today's definition, which looks only at successors, but documented. |
| 336 | 3.3 | Definition of `mean_neighbor_degree` and `exclude_backlink` | Follow every edge and take the degree of the node one arrives at; the result is the mean of these numbers. A node behind two parallel edges counts twice. `exclude_backlink=True` leaves out the edge just followed and one edge back, if there is one; further parallel edges still count. For a directed edge from i to j this is 1 less in mode `in`, 1 less in mode `out` if an edge from j to i exists, and both in mode `total`. A graph that stores every edge in both directions then gives the result of the undirected graph in the modes `in` and `out`, and twice that result in mode `total`, as it does without the option.<br>*Reason:* The first part fits the rule that degrees count parallel edges. For the second part, the graph a->b, b->a, b->c gives in the modes `in`, `out` and `total`: 0, 1/3 and 1/3 with the proposal; 0, 1 and 1 with the alternative; 0, 1/3 and 1 in 0.3.2. Compared with 0.3.2 only mode `total` changes, where an edge has a reverse edge or is a self-loop. | Ignore parallel edges. For `exclude_backlink=True`: leave out only the edge just followed (the excess degree), which is 1 less in the modes `in` and `total` and nothing in mode `out`. |
| 340 | 3.3 | Correction of `temporal_clusters` | The ends of the paths are matched differently, so the clusters become as strong as the docstring says, and the same seed gives another graph. The correction is made in pull request 3.3, with the other random graph models; pull request 2.3 only renames.<br>*Reason:* The clusters are weaker than documented today. A pull request that renames should change no result. | Make the correction in a pull request of its own in block 2. |
| 347 | 3.3 | Temporal betweenness of a path that visits a node several times | The path counts once for that node, so that a pair of nodes never contributes more than 1.<br>*Reason:* A value of betweenness is a share of paths; with one count per visit a single pair can contribute 2 or more, and contacts that go back and forth raise a node's value. Against it: Brunelli, Crescenzi and Viennot (arXiv:2501.12708) define the count per visit, the algorithm of Rymar et al. (arXiv:2105.13055) computes it, and no published algorithm counts once per path. A trial implementation of the proposal was several times slower than the count per visit. The numbers of the tutorial on temporal centralities change (ants, `delta` 20: 31 of 89 nodes). | One count per visit, as in 0.3.2. |
| 348 | 3.3 | Self-loops in the normalised Laplacian | Self-loops are kept, so that the random-walk Laplacian is the identity minus the matrix of the transition probabilities (`transition_probabilities()` gives its entries, one per stored edge).<br>*Reason:* `degrees()` and `transition_probabilities()` count self-loops, and the tutorial on network matrices gives the formula with them. The price is other numbers for graphs with self-loops, for example the second-order graphs of the `DBGNN` tutorial. | They are removed before normalising, as in 0.3.2 and in `torch_geometric`. |
| 345 | 3.4 | `seed` in plots | `pp.plot(g, seed=1)` fixes the layout of static and temporal plots. Other plot kinds do not know `seed` and give the warning for unknown arguments. As choice 12 says, a whole number is passed on to networkx and scipy unchanged.<br>*Reason:* A plot kind such as a histogram draws no random numbers. Passing whole numbers on keeps the positions of all tutorials that use `seed=1`. Today `plot(seed=1)` is accepted and has no effect. | `seed` in the signature of `plot()` for all kinds. Or draw the number from `torch.Generator().manual_seed(seed)` also for a given whole number, which changes the positions of all existing calls with a seed. |
| 346 | 3.4 | Free keyword arguments of `generate_degree_sequence` | Removed; the caller passes a scipy distribution with its parameters set, such as `scipy.stats.zipf(a=3)`. The result is always an integer numpy array.<br>*Reason:* Free keyword arguments accept any typing error up to scipy and offer a second way to set the seed. | Keep them and refuse `random_state`; or return a tensor. |

**Other details**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 301 | 3.1 | `to_networkx()` | A method of `Graph`, with `Graph.from_networkx()`. It keeps IDs, the graph class and all attributes under their pathpyG names.<br>*Reason:* The call then reads like the other conversions, such as `to_dataframe()`. | A function in `pp.io`. |
| 302 | 3.1 | Native centralities | Closeness in 0.3.3; the others through `to_networkx()`.<br>*Reason:* Every native measure has to be defined and tested for directed and undirected graphs, with and without parallel edges. | Also PageRank and eigenvector centrality now. |
| 303 | 3.1 | Definition of the native `closeness_centrality` | Exactly the default of networkx, so that no number changes compared with the forwarded call.<br>*Reason:* No silent change and an independent reference for the tests. The price is that the static and the temporal function follow different definitions. | Harmonic closeness divided by n - 1, the definition of `temporal_closeness_centrality`, so that static and temporal values can be compared. |
| 304 | 3.1 | An undirected edge whose two directions carry different values | `to_networkx()` and `to_dataframe()` raise a `ValueError` that names the attribute.<br>*Reason:* Both write an undirected edge once, so one value would be lost. | Write the value of one direction, with a warning. |
| 305 | 3.1 | Attributes that only some nodes or edges of a networkx graph have | `ValueError` that names the attribute.<br>*Reason:* Filling hides missing data and turns integers into decimals. | Fill the gaps with NaN. |
| 306 | 3.1 | Attributes with several columns in tables and networkx | Shape `(n, 1)` or `(m, 1)` is written as plain numbers; more columns become a list per node or edge and are read back. Attributes without the prefix `node_` or `edge_`, such as `x` and `y`, go to `.graph` in networkx. `to_dataframe()` cannot write them and gives a warning that names them.<br>*Reason:* The tutorials have such attributes, and `nx.pagerank` fails on weights such as [1.0]. A table that lacks an attribute without a message looks complete. | A `ValueError` that names the attribute for more than one column. For attributes without a prefix: leave them out of the tables without a message. |
| 307 | 3.2 | Pairwise measures (similarities) | A function of the graph and an optional list of pairs that returns a tensor; the functions for one pair stay as thin wrappers.<br>*Reason:* One call then computes the values of many pairs once. Today four of the measures repeat the whole computation for every pair. | Only a matrix for all pairs. |
| 308 | 3.2 | Argument `event_graph` of `temporal_shortest_paths` | Remove it; `EventGraph.shortest_paths()` covers that case.<br>*Reason:* Two arguments that exclude each other are one argument too many, and `delta` is ignored when an event graph is given. | Keep it as a keyword-only option. |
| 309 | 3.2 | Betweenness of an undirected graph when `sources` is given | **Confirmed on 2026-12-29 with the fixes of release 0.3.2.** Halved, as without `sources`, so that passing all nodes gives the default result.<br>*Reason:* networkx (`betweenness_centrality_subset`) does the same, and the values fit the default. 0.3.2 does this already. | Not halved, because each pair is then seen from one end only. |
| 311 | 3.2 | Weights in algorithms and statistics | No function of this area gets the option `edge_attr` in 0.3.3. All are documented as unweighted.<br>*Reason:* Choice 13 fixes the name but not which functions have it. The same name would mean a length in one function and a strength in another. Because options are keyword-only, it can be added later without breaking code. | Add `edge_attr` now to `shortest_paths_dijkstra`, diameter, `mean_path_length` and `closeness_centrality` (as edge length) and to `degree_sequence` and `mean_degree` (as strength). |
| 312 | 3.2 | Names and form of the pairwise functions | Eight functions with the prefix `pairwise_`, for example `pairwise_jaccard_similarity(graph, *, pairs=None)`. With `pairs` one value per pair, without it the dense n x n tensor.<br>*Reason:* Choice 307 fixes the form. Each function has exactly the arguments of its measure. | Plural names, or one function with an argument for the measure (then `beta` and `alpha` would apply only to some measures). The functions for many pairs can also be added later. |
| 313 | 3.2 | `local_clustering_coefficient` for one node | The argument `node` goes; the function returns all nodes, and one node is looked up in the result.<br>*Reason:* It is a per-node result and should have the same form as all others. The old call is a `TypeError`. | Keep (graph, node) and add a second function for all nodes. |
| 314 | 3.2 | The order `k` of the degree moments | Required second argument without a default.<br>*Reason:* The order is the actual argument. The first central moment is always 0, so the old default was useless there. | `k=1` as a keyword-only option. |
| 315 | 3.2 | Form of the degree distribution | Stays a tensor of length `d_max` + 1.<br>*Reason:* It is neither a per-node result nor a single number, so choice 10 does not cover it. | A dictionary {degree: share}. |
| 317 | 3.2 | Tie between several largest components | Return the component that contains the first node in index order.<br>*Reason:* The result is then the same on every machine. | Leave the choice undocumented. |
| 320 | 3.2 | Default of `delta` where it is required today | `delta` stays required in `temporal_closeness_centrality` and `temporal_shortest_paths`, and is given by name only.<br>*Reason:* With a default, contacts one hour apart that are stored in seconds find no continuation, and there is no error. In `ants_1_1.tedges` the second-order layer has 156 edges with `delta=1` and 1372 with `delta=20`. | The default 1, as in the other functions that take a `TemporalGraph`. |
| 323 | 3.3 | Default of `directed` in the random graph models | `directed=False` stays in `max_edges`, `erdos_renyi_gnm`, `erdos_renyi_gnp` and `watts_strogatz`. Choice 1 (`directed=True`) covers only the constructors of the graph classes.<br>*Reason:* The models are defined for undirected graphs, and networkx has the same default. Changing it would silently turn every random graph in existing code into a directed one. | `directed=True` everywhere, one default in the whole library. |
| 326 | 3.3 | One name for given node IDs in the random graph models | `mapping` everywhere, an `IndexMap` or `None`. `node_ids` disappears from `molloy_reed` and `k_regular_random`, and `n` becomes required in `k_regular_random`.<br>*Reason:* Five functions already use `mapping`, two use `node_ids` for the same thing. This has to match what the `Graph` constructors take. | `node_ids`: a plain list of IDs everywhere, which is easier to type and hides `IndexMap`. |
| 327 | 3.3 | The option `relax` of `molloy_reed` | Removed. `multi_edges=True` followed by `to_simple_graph()` gives the same graph.<br>*Reason:* It only repeats what two other calls do, and its documentation describes something else than the code. | Keep it as a keyword-only option. |
| 329 | 3.3 | `stochastic_block_model` with a matrix that is not symmetric | A `ValueError`. The model stays undirected.<br>*Reason:* Today only one half of the matrix is used without a message: for one test matrix the graph has 0 edges, for its transpose 4. | A new option `directed`, which can also be added later without breaking code. |
| 330 | 3.3 | `molloy_reed_randomize` for directed graphs and for graphs with self-loops | An explicit error in both cases (`NotImplementedError` and `ValueError`).<br>*Reason:* Decision 2 allows an explicit error, and a directed configuration model is a new feature. | Support for both in this release. |
| 332 | 3.3 | Numbers of a whole graph that are not defined (0 divided by 0) | nan, without an exception.<br>*Reason:* One rule for all. It replaces today's ZeroDivisionErrors and does not stop a loop over many graphs. `degree_assortativity` does this since 0.3.2. | A `ValueError` that says why. |
| 335 | 3.3 | Assortativity of a directed graph with `mode="total"` | **Confirmed on 2026-12-29 with the fixes of release 0.3.2.** For every edge, compare in-degree plus out-degree of the source with in-degree plus out-degree of the target.<br>*Reason:* This is the rule of the modes `in` and `out`. 0.3.2 does this already. | Use every edge a second time with source and target exchanged. |
| 337 | 3.3 | Leicht-Holme-Newman index of a directed graph | Keep in-degree plus out-degree, as today, and document it.<br>*Reason:* No change of numbers without a clear source. | Out-degree of v times in-degree of w, which fits the idea of the measure better; or refuse directed graphs, because the paper treats only undirected ones. |
| 338 | 3.3 | Argument name for a list of degrees | `degree_sequence` in `molloy_reed` and in `is_graphic_erdos_gallai`; a dictionary raises a `TypeError`.<br>*Reason:* The default result of `statistics.degree_sequence` is now a dictionary. Passed on, its integer node IDs would silently be read as degrees. | `degrees` in both. |
| 339 | 3.3 | Is a random graph with `multi_edges=True` always a multigraph? | Yes. It is declared a multigraph even if no parallel edge was drawn, without the warning a constructor gives. The functions that end in `_randomize` follow the given graph when `multi_edges` is `None`.<br>*Reason:* Otherwise the kind of the result of `g["edge_x", u, v]`, a value or a tensor, depends on chance. | Let the drawn edges decide. |
| 341 | 3.4 | The device promise | The documentation promises it for the CPU and for CUDA. The code and the tests are written in 0.3.3; the tests on CUDA are run later, on a computer with an NVIDIA GPU.<br>*Reason:* The interface has to be final now, and the run does not change it. | Promise nothing until the tests have run on a GPU. |
| 342 | 3.4 | Signature of `layout()`: the algorithm | `layout` is a required argument: `layout(graph, "spring", *, edge_attr=None, seed=None, **kwargs)`. `layout(graph)` raises a `TypeError`.<br>*Reason:* Today `layout()` uses random positions and `plot()` uses the spring layout. Without a default nothing changes silently, and `layout(g, "spring")` stays valid. | Keyword-only with today's default `"random"`, or keyword-only with the default of the configuration (spring). |
| 343 | 3.4 | `weight` in `layout()` | It becomes `edge_attr` and takes only the name of an edge attribute. A list or tensor of values is no longer accepted; the caller stores it as an edge attribute first. The old keyword `weight` raises a `TypeError` that names `edge_attr`.<br>*Reason:* Choice 13 fixes `edge_attr` as the name of an attribute everywhere else. Without its own error, `weight` would travel through `**kwargs` to networkx. | Keep accepting a list or tensor as well. |
| 344 | 3.4 | Result of `layout()` | A dictionary from node ID to a numpy array of length 2, as today, without `return_tensor`.<br>*Reason:* Decision 4 speaks of algorithms and statistics. Tuples would silently change arithmetic such as `pos[v] * 2`. `return_tensor` can be added later without a break. | Add `return_tensor=True` for a tensor of shape `(n, 2)`, as for other per-node results, or return plain tuples `(x, y)`. |


### 2.5 Block 4: data in and out

**Choices that change a result or the meaning of a call**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 402 | 4.1 | Dates as time stamps | Seconds since 1970 (dates without a time zone count as UTC), with a `time_unit` option. A missing date, or a fraction that is lost in the chosen unit, raises an error. Text is refused with a hint to `pd.to_datetime`; `timestamp_format` and `time_rescale` go. Numbers stay unchanged. Today the result is seconds since the first time stamp; this change cannot be detected at the call.<br>*Reason:* The time stamps then do not depend on the first event of a file, so two files fit together. | Keep seconds since the first time stamp. |
| 525 | 4.1 | Start of the time axis in temporal and unfolded plots | The axis begins at the first event instead of at time 0.<br>*Reason:* Dates become seconds since 1970 in the same pull request. The animation and the unfolded grid would then have about 1.7 billion steps and could not be drawn. | In pull request 5.3, together with the other changes of the plots; graphs with dates then cannot be drawn in the pre-release `v0.3.3a4`. Or keep 0 and ask users to shift their time stamps. |
| 413 | 4.3 | What `time_col="auto"` does in `read_netzschleuder` | A record with the tag Timestamps or Temporal and an edge column named exactly `time` gives a `TemporalGraph` without a message; without either tag the result is a `TemporalGraph` and a warning. With the tag Timestamps but no `time` column, a static graph and a warning that lists the columns and names `time_col=`. A record that has only the tag Temporal and no `time` column is read as static without a warning, because most of these are series of snapshots.<br>*Reason:* The tag does not say which column holds the time. In today's catalogue about 119 records have a column `time`; 5 have a column `timestamp` (among them copenhagen and `twitter_higgs`), and others use `year`, `date` or `start` and `end`. | Also accept a column named `timestamp`, or raise an error instead of reading a static graph. |
| 414 | 4.3 | Time stamps given as text in netzschleuder data | `read_netzschleuder` converts them itself to seconds since 1970 and raises an error if a value cannot be read as a date.<br>*Reason:* `from_dataframe()` refuses text (choice 402), but here the user never holds the data frame. Three records have a column `time` with text (`bitcoin_trust`, `chicago_police_complaints`, `globi_interactions`), others have text in `date` or `timestamp`. | Refuse them, as `from_dataframe` does; the user then has to download the file by hand. |
| 420 | 4.4 | `to_hetero_data` | `MultiOrderModel.to_hetero_data(orders=None, *, projection="last")`, where `None` means order 1 and the highest order. Node types `"order_1"`, `"order_2"`; edge types `("order_2", "de_bruijn", "order_2")` and `("order_2", "projects_to", "order_1")`. For order 1 alone the builder adds `("order_1", "projects_to", "order_1")` as the identity. Weights are `edge_weight`, taken from `edge_num_paths` if present. No node features by default; the model holds a learnable table when `x` is missing.<br>*Reason:* Every order is found under its own name, so a later model over all orders can use the same object. | A cascade of projections k to k-1 to ... to 1; identity matrices as default features, as today. |

**Other details**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 401 | 4.1 | Round trip through data frames | `directed` is not stored in the tables: the caller passes `directed=False` again. Parallel edges are found in the data. `PathData` uses a table with one row per visited node and the columns `path_id`, `position`, `node` and `weight`, beside its node table (choice 403).<br>*Reason:* Metadata of a data frame is lost in a CSV file or a database. | Store both attributes as metadata of the data frame. |
| 403 | 4.1 | Data frames of `PathData` | `to_dataframe()` returns the pair `(paths, nodes)`: the table with one row per visited node and a node table with all IDs. The column names can be chosen. In `from_dataframe(paths, *, nodes=None, ...)` a missing weight column raises a `KeyError` that names `weight_col=None`. The first argument is called `paths` although it is a table, to match `edges` and `nodes`.<br>*Reason:* Nodes that no path visits count in the degrees of freedom, so a round trip without the node table changes model selection. With `weight_col=None` as the default, a round trip would lose the weights silently. | Only the table of the paths; or `weight_col=None` as the default; or `path_table` as the name of the first argument. |
| 404 | 4.1 | Rules of `from_dataframe` | `nodes=` is keyword-only. The node table fixes order and isolated nodes, so `mapping=` and `num_nodes=` do not exist. A node missing from the table, or two columns with the same final name, raise an error. `device=` exists wherever the input is not a tensor. `time_unit` is one of s, ms, us, ns. A pair of tables as first argument raises a `TypeError` that shows the right call.<br>*Reason:* The team fixed only the two tables and the column options. | `nodes` by position as an exception from the keyword-only rule, so that `Graph.from_dataframe(*g.to_dataframe())` works; no `device=`, use `.to(device)`. |
| 405 | 4.1 | Column names written by `to_dataframe` | Attributes keep their full names, such as `edge_weight`.<br>*Reason:* Reading the tables back gives the same names. | Strip the prefix. |
| 406 | 4.1 | Tables of `EventGraph` and `HigherOrderGraph` | The IDs are read from one column per part (`source_0`, `source_1`) or from one column of tuples named `source`; finding both raises an error. `to_dataframe()` always writes one column per part. `EventGraph.from_dataframe` requires `delta`. Both take `first_order_mapping=` for first-order nodes that do not occur. Repeated rows of a `HigherOrderGraph` raise an error. Order 0 is neither written nor read and raises an error. `HigherOrderGraph` names the column with the path counts with `weight_col="edge_weight"`; a missing column raises a `KeyError` that names `weight_col=None`.<br>*Reason:* Without `first_order_mapping` the number of first-order nodes, and with it the degrees of freedom, is lost. The ID () has no components, so there is no column for it. | Add up repeated rows; a tuple column just for order 0; `weight_col=None` as the default, so that no table column is read as a weight unasked. |
| 407 | 4.1 | Columns whose names the library reserves | `ValueError` that asks to rename or drop the column: `edge_index`, `node_sequence`, and a second `edge_time`.<br>*Reason:* A column `index`, which `df.reset_index()` creates, becomes `edge_index` and would overwrite the edges. | Ignore the column with a warning. |
| 408 | 4.2 | `read_sql` and `write_sql` | Removed, with a documented example (`pd.read_sql` and `from_dataframe`).<br>*Reason:* Decision 8 leaves databases to pandas, which also reads others than SQLite. | Keep them as an exception to decision 8, because they were merged deliberately. |
| 409 | 4.2 | Files with one path per line (n-gram files) | One reader stays, although decision 8 leaves file formats to pandas. Choice 410 gives its name.<br>*Reason:* pandas cannot read lines of different length. | Remove it and document a few lines of Python. |
| 410 | 4.2 | Name and arguments of the reader for n-gram files | `pp.io.read_path_data(path_or_buf, *, has_weights=True, sep=",", device=None)`, defined in `pathpyG/io/path_data.py`.<br>*Reason:* It returns a `PathData`; `read_paths` could be read as file paths. Everywhere else `weight` is the name of an attribute, here it would be `True` or `False`. The default `True` treats the last column as a weight: in a file without weights and with integer node IDs the last node is then taken as the weight without an error, as today. Making `has_weights` required would remove that risk. | Keep `read_csv_path_data` and the argument `weight`; or call it `read_paths` or `read_ngrams`. |
| 411 | 4.2 | Address of the example data | `example_data` points to the fork's release tag; `EXAMPLE_DATA_URL` becomes private in pull request 5.2.<br>*Reason:* Choice 11 changes the headers of the files. Without the new address an installed 0.3.3 would download upstream's files with the old header. | Leave the address on upstream's main branch. |
| 412 | 4.3 | netzschleuder: metadata against data | A `time` column without the tag gives a `TemporalGraph` and a warning, as decided. Explicit arguments are never overridden, except `multi_edges=False` on data with parallel edges. A record without directedness in its metadata raises an error that asks for `directed=`. The prefix `analyses_` and the keyword `base_url` stay.<br>*Reason:* What the caller states is more reliable than the metadata of a record. | Let the data override explicit arguments as well. |
| 415 | 4.3 | Names of the graph attributes with the metadata of a record | The statistics of the network keep the prefix `analyses_` (`analyses_is_bipartite`). The fields of the record get the prefix `record_`: `record_title`, `record_description`, `record_citation`, `record_bibtex`, `record_url`, `record_tags`. Whether a network is signed is found in `record_tags`.<br>*Reason:* Decision 8 attaches citation and description but gives no names. Without a prefix a field can collide with names of `torch_geometric` or with the prefixes `node_` and `edge_`. | No prefix for the record fields (`g.data.citation`), or one dictionary under a single name. |
| 416 | 4.3 | `node_id_col` in `read_netzschleuder` | The column becomes the node IDs and is not stored as an attribute as well; the original index is kept as the node attribute `node_index`. Repeated or missing values raise an error.<br>*Reason:* Decision 8 gives only the example `"name"` instead of the index. Names in the catalogue are not always unique. | Drop the original index, or fall back to the index with a warning when values repeat. |
| 417 | 4.3 | Arguments and return type of `list_netzschleuder_records` | `(*, tags=None, base_url=...)` and always a list of names. Anything else is a `TypeError`.<br>*Reason:* The server knows exactly `full`, `fields`, `tags` and `exclude`. `full` changes the return type and answers with about 147 MB. Lost would be the metadata of many records in one call. | Keep `**parameters`, which are passed on to the server, and the return type list or dict. |
| 418 | 4.3 | Names of the other two netzschleuder functions | `list_netzschleuder_records` and `read_netzschleuder_record` stay.<br>*Reason:* The team left it open. Both names are correct, so a rename would break code for little. | Rename `read_netzschleuder_record` to `read_netzschleuder_metadata`, because it returns a dictionary and differs from `read_netzschleuder` by one word. |
| 419 | 4.3 | Errors of the netzschleuder functions | Unknown record or network: `ValueError` that names it (for a network, with the available ones). Restricted record: `PermissionError`. Server not reachable: `ConnectionError`. The network name of a record with one network is accepted.<br>*Reason:* Today every failure is a bare Exception and an unreachable server is not handled at all. Code that catches Exception keeps working. | Keep the bare Exception. |
| 421 | 4.4 | `num_features` of `DBGNN` | A dictionary from node type to number of input features, for example `{"order_1": 34, "order_2": 117}`. For a node type without `x` the number is its number of nodes.<br>*Reason:* The model must know which order to read when the object holds several, and the planned model over all orders then needs no other argument. The old list raises a `TypeError`. | Keep the pair (first order, higher order) and accept only objects with exactly two node types. |
| 422 | 4.4 | Checks in `to_hetero_data` and `DBGNN` | `orders` must contain 1; an order below 1, a repeated order or a missing layer raises a `ValueError`. `DBGNN` raises an error if `x` was set on the object instead of on a node type.<br>*Reason:* Every projection ends at order 1. `data.x = features` runs without an error on a `HeteroData` object, but the features would never be used. | Add order 1 silently; ignore a misplaced `x`. |
| 423 | 4.4 | Node embeddings of `DBGNN` | New method `DBGNN.embed(data, node_type)`, the output of the last graph convolution of that order.<br>*Reason:* The tutorial computes the embedding of the second-order nodes by hand from `x_h`, which no longer exists. Against it: if the tutorial sets `data["order_2"].x`, it can call the layers as today, and the new method includes the activation, so the numbers of the tutorial change. | Promise the layer attributes and the learnable tables as public. The method can also be added later. |


### 2.6 Block 5: stability, plotting, release

**Choices that change a result or the meaning of a call**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 516 | 5.3 | `edge_weight=` as an argument of `plot()` | No longer accepted. It gives the warning for unknown arguments, with a fixed hint to `edge_size`.<br>*Reason:* It only repeats `edge_size` and suggests a special meaning of `edge_weight` that K7 removes. The hint must be fixed, because automatic matching suggests `edge_opacity`. | Keep it as a second name for `edge_size`. |
| 521 | 5.3 | Keys of dictionaries for nodes, edges and layout | Keys are node IDs, so tuples for higher-order nodes and events. A key that is not in the graph gives a warning. A layout dictionary that lacks a node raises a `ValueError` that names it. For an undirected edge one direction is enough as the key. In temporal plots a key `(node, time)` sets the value from that time on, as today; a tuple that is itself a node ID is read as the node.<br>*Reason:* Today tuple keys on a `HigherOrderGraph` are ignored without a message and only the text works, which contradicts decision 3. A warning instead of an error lets one style dictionary serve a graph and its subgraphs. | `KeyError` for an unknown key, as for lookups, or keep accepting the display text `"a->b"`. Ask for both directions of an undirected edge. |
| 527 | 5.3 | Undirected temporal graphs in plots | Each contact is drawn once and without arrowheads.<br>*Reason:* Choice 4 stores a contact in both directions. Static plots already draw an undirected edge once. | Keep arrows in both directions, as today. |
| 529 | 5.3 | Automatic edge width of higher-order graphs | No automatic width for any class; `edge_size="edge_weight"` gives the old picture.<br>*Reason:* K7 calls the meaning inside `HigherOrderGraph` intended, but its sentence about plots names no exception. | Keep the automatic width for `HigherOrderGraph` only, where `edge_weight` is the path count. |

**Other details**

| # | Pull request | Point | Proposal and reason | Alternative |
|---|---|---|---|---|
| 501 | 5.1 | PyTorch as a dependency | `torch` with a lower bound in `dependencies`; the extras `cpu` and `cu129` stay as pinned sets.<br>*Reason:* `pip install pathpyG` installs no PyTorch today, so the import fails afterwards. | Keep PyTorch out of the dependencies and check for it on import with a clear message. |
| 502 | 5.1 | Form of `pp.config` and rules of `pp.config.load` | A dictionary with one extra method, `load(path)`, which merges nested tables. The settings hold from the next call on. An unknown name in the file gives a warning with the closest known name and is ignored. The class itself is private.<br>*Reason:* A typing error in the file is then noticed, and one unknown name does not stop the program. | An error for unknown names; or an object with attributes (`pp.config.visualisation.width`), which breaks every existing use. |
| 503 | 5.1 | Keys of the configuration that no code reads | Remove `[attributes]`, `[object]`, `[path]` and `progress.leave`; declare `d3js_local`, which is used but missing in the file.<br>*Reason:* The keys of `pp.config` are part of the interface, and removing them after 1.0 would be a breaking change. | Leave the file as it is. |
| 504 | 5.1 | How the library speaks to the user | Messages the user has to see use `warnings.warn` (`UserWarning`). `pp.logger` is named `"pathpyG"`, is the parent of all module loggers and has only a `NullHandler`.<br>*Reason:* Without the logging setup at import, a logged warning would be invisible unless the user sets up logging. The warnings that decisions 2 and 8 require would then be lost. | Log warnings as today, or define an own warning class. |
| 505 | 5.1 | `pp.tqdm` and its three variants | `pp.tqdm` becomes one function that reads the configuration when it is called. From pull request 5.2 on it is private, and so are `tqdm_console`, `tqdm_notebook` and `tqdm_disabled`. `pp.config` and `pp.logger` stay public.<br>*Reason:* The variant is chosen during the import today, so `pp.config.load` could not switch the bar off. Users can import tqdm itself. | Keep all four public. |
| 506 | 5.2 | The remaining helpers of utils | `to_numpy` and `unique_rows` stay public and are listed in `pathpyG.utils`. `to_numpy` raises a `TypeError` for unsupported input instead of returning `None`. The class `Index` is removed in pull request 5.1, when `torch_geometric>=2.6` becomes the lower bound of the dependency.<br>*Reason:* The team wants most helpers to stay public. `Index` is only the class of `torch_geometric`, imported again; older versions need a placeholder for it. | Make `to_numpy` private; keep support for `torch_geometric` 2.5 and rename the placeholder to `_Index`. |
| 507 | 5.2 | What the subpackages list in `__all__` | Every public object is listed directly in its subpackage (`pp.algorithms.betweenness_centrality`). Module paths such as `pp.algorithms.centrality.betweenness_centrality` keep working but are not promised.<br>*Reason:* "Public" means listed in the `__all__` of the subpackage, which leads to flat lists. The tutorials use the module paths today, so this decides what they show. Today `betweenness_centrality` and all random graph models are missing in these lists, although the docstrings use `pp.algorithms.betweenness_centrality`. | List the modules as namespaces, each with its own `__all__`, or list both. |
| 508 | 5.2 | What the top level exports in addition | `BaseGraph` (it is the return type of `read_netzschleuder()` and useful for `isinstance`), `utils` and `visualisations` (for the registration functions).<br>*Reason:* The team has not listed the names of the top level. | Leave `BaseGraph` in `pathpyG.core` only, and export the registration functions as `pp.register_...`. |
| 509 | 5.2 | Signature of `plot()` | `plot(graph, *, kind=None, backend=None, filename=None, show_labels=None, **kwargs)`. `backend` and `filename` stand in the signature. A registered kind is never chosen from the type of the object; the caller names it.<br>*Reason:* Both arguments apply to every plot and belong neither to a kind nor to a backend. Naming the kind keeps the result independent of what else is registered. | Leave `backend` and `filename` inside `**kwargs` as today, or let `register_plot_kind` take a graph type for which the kind is the default. |
| 510 | 5.2 | What becomes private: `visualisations.utils` and `Layout` | Private: `Layout` with its methods, `cm_to_inch`, `inch_to_cm`, `inch_to_px`, `px_to_inch`, `image_to_base64`, `in_jupyter_notebook`, `in_marimo_notebook` and `prepare_tempfile`. Public: `unit_str_to_float`, `rgb_to_hex` and `hex_to_rgb`.<br>*Reason:* Authors of own backends need the three that stay, and the plot tutorial already uses two of them. | Keep all of them public, or make all of them private. |
| 511 | 5.2 | What becomes private: helpers of `lift_order`, `nn.dbgnn` and `PathData` | `BipartiteGraphOperator` and the functions `aggregate_edge_index`, `aggregate_node_attributes`, `lift_node_sequence`, `lift_order_edge_index_weighted` and `lift_order_step` of `lift_order` become private. `lift_order_edge_index` stays public, because a tutorial explains and calls it. `PathData.map_node_seq` is removed, because it only repeats `mapping.to_ids(...).tolist()`.<br>*Reason:* They are internal steps of the core classes. Once they are public, their division into functions is fixed. Two tutorials use them (`lift_order_step`, `aggregate_edge_index`) and have to be changed. | All stay public. The class is then listed in `pp.nn.__all__` and the module in `pp.algorithms.__all__`. |
| 512 | 5.2 | What becomes private: `closed_triads` | It becomes private.<br>*Reason:* It is a helper that the clustering coefficient no longer needs, and it returns edges, not triads. | Keep it public with the signature `(graph, node)`. |
| 513 | 5.2 | What becomes private: low-level members of the graph classes | These become private: `Graph.get_successors`, `get_predecessors`, `row_ptr`, `col`, `col_ptr` and `row`; `infer_mapping`; `EventGraph.build_edge_index`, `lift_attrs` and `edge_delta_map`; `HigherOrderGraph.node_id`. `HigherOrderGraph.aggregate` and `TemporalGraph.get_batch` stay public.<br>*Reason:* Each repeats a public form or is an inner step of a constructor. A private name can be made public later, but not the other way round without breaking code. Tutorials that use `EventGraph.build_edge_index`, `HigherOrderGraph.node_id`, `get_successors` or `get_predecessors` have to be changed. | Keep them public. From 1.0 on they can then change only after a deprecation. |
| 539 | 5.2 | Removing a public name from 1.0 on | Only after a `DeprecationWarning` for at least one minor version. Until then the fork breaks directly, and no helper code for deprecations is written. The team left the rule open (decision 10).<br>*Reason:* The interface changes too much before 1.0 for a warning to help. | Give warnings from 0.3.3 on; or leave the rule to the team. |
| 540 | 5.2 | Names of arguments and functions | `graph`, `directed`, `self_loops`, `multi_edges` and `edge_attr` as names of arguments; `mean_` instead of `avg_`; function names in lower case, such as `weisfeiler_leman_test`.<br>*Reason:* The same thing then has the same name everywhere. | Keep the names of 0.3.2 where they are clear. |
| 514 | 5.3 | Known and unknown plot arguments | Each plot class and backend lists its argument names in a class attribute. An unknown argument gives `warnings.warn` with the closest known name and is ignored. An unknown file extension raises an error that lists the registered formats.<br>*Reason:* Typing errors such as `nod_color` are noticed, and own plot kinds and backends can declare their arguments in the same way. | Pass an unknown argument on to the configuration after the warning. |
| 515 | 5.3 | `layout()` and a `TemporalGraph` | A `TypeError` that names `to_time_aggregated_graph()`, from pull request 5.3 on. Temporal plots aggregate their time windows themselves.<br>*Reason:* Decision 1 refuses temporal graphs in static functions. | Keep accepting it, because positions do not depend on time. |
| 517 | 5.3 | `edge_size` with the name of an edge attribute | Only `edge_size` accepts an attribute name. An unknown name raises a `KeyError` that lists the edge attributes. The values are used as widths, without scaling.<br>*Reason:* For colours a text already means a colour name. Accepting names for the other arguments later breaks nothing. | Accept attribute names for `node_size` and the opacities as well. |
| 518 | 5.3 | Graph attributes named like a visual property, such as `node_color` or `edge_size` | They are still used automatically when the call does not set the property, as documented today.<br>*Reason:* A user who stores `node_color` on a graph means the colour in the plot. The risk is a column called `color` or `size` in netzschleuder data, which becomes `node_color` or `node_size` and changes the plot. The team decided this only for `edge_weight` (K7). | Ignore them. The caller then passes the values, for example `node_color=g["node_color"].tolist()`. |
| 519 | 5.3 | The arguments `node={...}` and `edge={...}` | They stay as declared arguments: default values for this plot, weaker than graph attributes and than `node_color` and the like. Unknown keys give the same warning.<br>*Reason:* They have their own rank in the order of sources, and the team's text treats them as existing arguments. | Remove them and add `node_image_padding` for the one value only they can set. |
| 520 | 5.3 | Arguments that exist but have no effect in this plot | Known means declared by the chosen kind or the chosen backend. An argument of another kind or backend, such as `orientation` in a static plot, gives a warning that says where it belongs. `node_label` gives the warning too; three calls in the tutorials use it today without any effect and are corrected.<br>*Reason:* The user learns that the setting did nothing. Labels can be added later without a break. | Warn only about names that no kind and no backend knows, or implement `node_label` as a new feature. |
| 522 | 5.3 | Fixed format of `self.data` | Nodes: index named `node`; columns `color`, `size`, `opacity`, `image`, `x`, `y`, plus `start` and `end` for temporal kinds. Edges: index levels `source` and `target`; columns `color`, `size`, `opacity`, plus `start` and `end`. Undirected and parallel edges appear once, with the values of the first stored edge.<br>*Reason:* Choice 11 uses `node`, `source` and `target` as column names of data frames. Decision 9 freezes this format, but the team has not said which columns it has. | Freeze today's names (index `uid` or without a name, an empty column `image` for edges), or use ordinary columns instead of an index. |
| 523 | 5.3 | Types of the errors | `ValueError` for an unknown kind, backend, extension or layout and for wrong values such as a list of the wrong length; `TypeError` for the wrong graph class; `KeyError` for the name of an attribute that does not exist, as everywhere else.<br>*Reason:* `KeyError` then always means that a node ID or an attribute was not found in the graph. Today some of these errors carry no text at all. | Keep `KeyError` for kind and backend, `AttributeError` for wrong values and `NotImplementedError` for an unknown object; `ValueError` for an unknown attribute, as `layout()` raises today. |
| 524 | 5.3 | `width` and `height` | Only text with a unit, such as `"12cm"`, `"400px"` or `"5in"`. A number raises a `TypeError` that shows the accepted form.<br>*Reason:* One form for each argument. Today `width=800` gives an unclear error. | Read a number as pixels. |
| 526 | 5.3 | Decimal time stamps in plots | Raise a `ValueError` that asks for whole-number time stamps, because every plot counts in whole steps.<br>*Reason:* Today events at 1.7 and 1.2 are drawn at the same step without a message. | Round down as today, or draw at the exact times. |
| 528 | 5.3 | Members of `NetworkPlot` | `network` becomes `graph`; `node_args`, `edge_args` and `attributes` become private.<br>*Reason:* They are intermediate values. The name `attributes` would sit next to the new `arguments` and be confused with it. | Keep and freeze them for subclasses. |
| 530 | 5.4 | Registration functions | `register_plot_kind(name, cls, *, overwrite=False)` and `register_backend(name, cls, *, formats=(), overwrite=False)`. A name collision raises an error. The built-in backends register the same way and are loaded on first use.<br>*Reason:* A name that is registered twice is usually a mistake. | Overwrite with a warning. |
| 531 | 5.4 | Who draws a new plot kind | A backend declares the kinds it draws. `register_renderer(kind, backend, function)` adds a kind to an existing backend from user code.<br>*Reason:* A new kind can then be drawn, for example, by the matplotlib backend without copying or changing it. | For a new kind, register a subclass of an existing backend that declares it. `register_renderer` can then be added later. |
| 532 | 5.4 | Names of the attributes that declare kinds and arguments | `PathPyPlot`: `kind`, `arguments`. `PlotBackend`: `kinds`, `arguments`, `default_arguments`, and per instance `kind` and `renderer`. `arguments` is the complete set of names of a class. `register_plot_kind` checks that `cls.kind` equals the registered name.<br>*Reason:* With the complete set of names, `TemporalNetworkPlot` can leave out `curvature`, which has no effect there. `default_arguments` replaces the special case for d3js inside `plot()`. | Let the registry write the kind into the class, or collect `arguments` from all parent classes. |
| 533 | 5.4 | What a renderer function gets and returns | It gets the backend instance and returns what the backend works with: (figure, axes) for matplotlib, TikZ code for tikz, JavaScript code for d3js, a Scene for manim.<br>*Reason:* Without a documented form nobody can write such a function. | Support renderers only for matplotlib in 0.3.3. |
| 534 | 5.4 | Collisions in the registry | `register_renderer` also gets `overwrite=False`. A file extension that already belongs to another backend raises an error, and `overwrite=True` takes it over.<br>*Reason:* All three functions then treat a collision in the same way. | The first backend keeps the extension, or a separate argument for extensions. |
| 535 | 5.4 | Functions that list what is registered | `list_plot_kinds(*, backend=None)`, `list_backends(*, kind=None)` and `list_formats()`. They do not import the backends. Like the register functions they are available as `pp.visualisations.list_plot_kinds` and so on, not directly under `pp`.<br>*Reason:* `Backends.is_backend` and `FORMATS` disappear and need a replacement. | Only error messages show the names; the functions can be added later. |
| 536 | 5.4 | Loading of built-in backends | `register_backend` accepts only a class. The built-in backends are entered in the same registry through a private entry that loads the module on first use and holds their kinds, arguments and file extensions as text; a test compares the texts with the class.<br>*Reason:* The class of the manim backend cannot be read without importing manim, but listing the kinds must work without it. A public text form can be added later. | Also accept a text such as `"package.module:Class"` for everyone. |
| 537 | 5.4 | A backend named together with a file extension of another one | The named backend decides. matplotlib may write `.svg` and `.pdf`, as today. If the backend cannot write the extension, `save()` raises a `ValueError` with its formats. Without a named backend, an unknown or missing extension raises a `ValueError` that lists the registered formats (choice 514).<br>*Reason:* matplotlib really writes `.svg` and `.pdf`, and users may want that. Today d3js writes HTML into a `.png` file. | Refuse every combination that is not registered. |
| 538 | 5.4 | Compatibility promise for backend helper methods | Only `save()` and `show()` and the documented attributes are promised. `to_html`, `to_tikz`, `compile_pdf` and others stay reachable and are documented as not promised.<br>*Reason:* The team left this open. The helpers follow the internals of each backend and will change with them. | Also promise the exporting methods `to_html`, `to_tex`, `to_tikz` and `to_fig`. |
| 541 | 5.4 | How a backend recognises what to draw | By the name in `plot.kind`, not by the class.<br>*Reason:* `TemporalNetworkPlot` is a subclass of `NetworkPlot`, so with `isinstance` a backend that draws only static plots would accept it and draw it wrongly. | `isinstance`, as the team noted in the open details of decision 9. |


### 2.7 Open details of the team without a choice

These details do not change a signature and are settled in the pull request in brackets:

- The API reference no longer shows private modules, and it gets a table of the CPU-only functions (5.2).
- The new `DBGNN` reproduces the stored outputs of the old one (4.4).
- `from_dataframe()` never changes the data frame it is given (4.1).
- `read_netzschleuder()` is tested offline with small stored files (4.3).
- How IDs are looked up quickly is decided in the code (2.1 and 2.2).

These details are left for later:

- **All networks of a netzschleuder record at once.** 0.3.3 has no function for this. `read_netzschleuder(name)` on a record with several networks raises a `ValueError` that lists their names, and a loop over them reads them all. A helper can be added later without breaking code.
- **A DBGNN over all orders.** Whether it becomes a class of its own or an option of `DBGNN` is not decided, because the model is not part of 0.3.3. `to_hetero_data(orders=...)` and the dictionary `num_features` are built so that both stay possible.

## 3. Progress

Each block ends with a signed pre-release tag.
A pull request has one topic.

| Pull request | Content | Status |
|---|---|---|
| Specification | These pages | draft |
| 1.1 | Class tree: `BaseGraph`; static functions refuse a `TemporalGraph` | not started |
| 1.2 | Time: `edge_time`, `num_events`, `to_time_aggregated_graph()` | not started |
| 1.3 | Graph attributes: `directed=`, `multi_edges=`, constructors as class methods | not started |
| 1.4 | Storage rule: `to_undirected()`, `to_simple_graph()`, what `m` counts | not started |
| 1.5 | Lookup `g["attr", u, v]`; private lookup tables; overview of the representations | not started |
| | Tag `v0.3.3a1` | |
| 2.1 | `IndexMap`: always present, one ID type, errors that name the ID | not started |
| 2.2 | Tuple IDs for higher-order nodes and events | not started |
| 2.3 | Path names; `PathData` as a container | not started |
| 2.4 | Model constructors and the weight rule | not started |
| 2.5 | Model selection as functions | not started |
| | Tag `v0.3.3a2` | |
| 3.1 | `to_networkx()`, `from_networkx()`, a native closeness; the forwarding goes | not started |
| 3.2 | Result format of algorithms and statistics | not started |
| 3.3 | Directed and undirected, simple and multigraph in every algorithm | not started |
| 3.4 | `seed` and device | not started |
| | Tag `v0.3.3a3` | |
| 4.1 | `from_dataframe()` and `to_dataframe()`; the time axis of temporal plots | not started |
| 4.2 | The readers and writers of `io` go; the n-gram reader stays | not started |
| 4.3 | `read_netzschleuder()` | not started |
| 4.4 | `to_hetero_data()`; `DBGNN` reads `HeteroData` | not started |
| | Tag `v0.3.3a4` | |
| 5.1 | Import without side effects; PyTorch as a dependency | not started |
| 5.2 | Keyword-only options everywhere; what is public | not started |
| 5.3 | Plots: copy of the configuration, declared arguments, edge width | not started |
| 5.4 | Registry for plot kinds, backends and renderers | not started |
| | Tag `v0.3.3rc1`, then `v0.3.3` | |

The old names are removed from the code block by block.
So far none has been removed.

## 4. What 0.3.3 does not contain

- Tests on a GPU. 0.3.3 is written so that results stay on the device of the graph, but this is tested only on the CPU, and the documentation says so. The tests in `tests/gpu` are updated in each block, marked as not run, and run later.
- Support for the Apple GPU, and a newer version of PyTorch.
- Features that the team has left open and that this fork leaves out of 0.3.3: a DBGNN over all orders, an experimental namespace, entry points for plot plug-ins, native PageRank and eigenvector centrality.
- A deprecation mechanism. 0.3.3 breaks directly; [the design principles](design_principles.md) state the rule that holds from 1.0 on.
