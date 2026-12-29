# The interface of 0.3.3

This page lists every public name of pathpyG with its signature in 0.3.2 and in 0.3.3.
It belongs to the [design decisions](design_decisions.md), which explain the choices and list the pull requests.
"Today" on this page means release 0.3.2 as planned; it is not released yet.

> **Draft.** Nothing on this page is implemented yet.
> The choices named at the end of a note are proposals until their status on the page of the [design decisions](design_decisions.md) says "confirmed".
> A note is marked "proposed" if its own text describes such a proposal, in most cases together with the alternative.

It covers 378 names: 98 unchanged, 128 changed, 21 renamed, 4 moved, 14 made private, 45 removed and 68 new.

## How to read it

Each module has a listing of its interface **after** 0.3.3, written as Python signatures without `self` and `cls`.
A comment behind a line, or above a signature that takes several lines, says what happens to the name and in which pull request:

| Comment | Meaning |
|---|---|
| none | The name and its signature stay as they are; at most type annotations are added. A pull request is named if the behaviour changes in a detail. |
| `changed` | The name stays; its arguments, their order, its return type, or the values it accepts or returns change. The note says which. |
| `renamed`, `moved` | The same function under a new name or in another module. |
| `private` | The name gets an underscore and leaves the public interface. |
| `new` | The name does not exist in 0.3.2. |
| `# removed: ...` | The name disappears; the line shows its signature in 0.3.2. |
| `# moved: ...`, `# renamed: ...`, `# private: ...`, each with an arrow | The name is now in another module; the line says where and under which name. |

The notes below a listing give the signature in 0.3.2, what the name does in 0.3.3, any result that changes without an error, and the decisions and choices behind it.
A name that is proposed for private or for removal is still listed under its public name.
Its note says "Proposed: private" or "Proposed: removed", with the pull request in which the name leaves the public interface if the choice is confirmed.

Two rules hold for all functions and are not repeated in the notes:

- A function whose first argument is a `Graph` raises a `TypeError` for a `TemporalGraph` and names `to_time_aggregated_graph()` (pull request 1.1).
- A function accepts a graph on any device and returns tensors on that device, unless its note says "CPU only".

Old code is not kept working: a removed or renamed name raises an `AttributeError`, an `ImportError` or a `TypeError`.

## Modules

- Graph classes: [`pathpyG.core.base_graph`](#pathpygcorebase_graph), [`pathpyG.core.graph`](#pathpygcoregraph), [`pathpyG.core.temporal_graph`](#pathpygcoretemporal_graph), [`pathpyG.core.event_graph`](#pathpygcoreevent_graph), [`pathpyG.core.higher_order_graph`](#pathpygcorehigher_order_graph)
- Node IDs, paths and models: [`pathpyG.core.index_map`](#pathpygcoreindex_map), [`pathpyG.core.path_data`](#pathpygcorepath_data), [`pathpyG.core.multi_order_model`](#pathpygcoremulti_order_model), [`pathpyG.algorithms.model_selection`](#pathpygalgorithmsmodel_selection), [`pathpyG.algorithms.temporal`](#pathpygalgorithmstemporal), [`pathpyG.algorithms.lift_order`](#pathpygalgorithmslift_order), [`pathpyG.nn.dbgnn`](#pathpygnndbgnn)
- Algorithms and statistics: [`pathpyG.algorithms.centrality`](#pathpygalgorithmscentrality), [`pathpyG.algorithms.components`](#pathpygalgorithmscomponents), [`pathpyG.algorithms.shortest_paths`](#pathpygalgorithmsshortest_paths), [`pathpyG.algorithms.generative_models`](#pathpygalgorithmsgenerative_models), [`pathpyG.algorithms.temporal_generative_models`](#pathpygalgorithmstemporal_generative_models), [`pathpyG.algorithms.rolling_time_window`](#pathpygalgorithmsrolling_time_window), [`pathpyG.algorithms.weisfeiler_leman`](#pathpygalgorithmsweisfeiler_leman), [`pathpyG.statistics.degrees`](#pathpygstatisticsdegrees), [`pathpyG.statistics.clustering`](#pathpygstatisticsclustering), [`pathpyG.statistics.node_similarities`](#pathpygstatisticsnode_similarities)
- Reading data, configuration and helpers: [`pathpyG`](#pathpyg), [`pathpyG.config`](#pathpygconfig), [`pathpyG.io.pandas`](#pathpygiopandas), [`pathpyG.io.sql`](#pathpygiosql), [`pathpyG.io.path_data`](#pathpygiopath_data), [`pathpyG.io.netzschleuder`](#pathpygionetzschleuder), [`pathpyG.io.datasets`](#pathpygiodatasets), [`pathpyG.utils.convert`](#pathpygutilsconvert), [`pathpyG.utils.tensor`](#pathpygutilstensor), [`pathpyG.utils.progress`](#pathpygutilsprogress)
- Plots: [`pathpyG.visualisations.plot_function`](#pathpygvisualisationsplot_function), [`pathpyG.visualisations.registry`](#pathpygvisualisationsregistry), [`pathpyG.visualisations.pathpy_plot`](#pathpygvisualisationspathpy_plot), [`pathpyG.visualisations.plot_backend`](#pathpygvisualisationsplot_backend), [`pathpyG.visualisations.network_plot`](#pathpygvisualisationsnetwork_plot), [`pathpyG.visualisations.temporal_network_plot`](#pathpygvisualisationstemporal_network_plot), [`pathpyG.visualisations.unfolded_network_plot`](#pathpygvisualisationsunfolded_network_plot), [`pathpyG.visualisations.layout`](#pathpygvisualisationslayout), [`pathpyG.visualisations.utils`](#pathpygvisualisationsutils)

## `pathpyG`

```python
__version__: str
config: dict[str, Any]  # changed, pull request 5.1
logger: logging.Logger  # changed, pull request 5.1
def tqdm(iterable: Iterable[T], **kwargs: Any) -> Iterable[T]: ...  # changed, pull request 5.1
```

- **`config`** (changed, pull request 5.1, proposed)
    - In 0.3.2: `config -> dict`.
    - A dictionary with nested tables, as before, with the new method `load()`. Nothing is read from the current directory any more. The tables that no code reads are removed: `[attributes]`, `[object]`, `[path]` and `progress.leave`. The new key `visualisation.time_separator` with the value `"@"` separates the time in the label `a->b@1` of an event. The alternatives are to leave the unused tables in place and to call the key `event_separator`.
    - *Changes without an error:* A `pathpyG.toml` in the current directory is ignored without a message, so plots and progress bars use the default settings. The import cannot report this, because it does not look into the current directory any more.
    - *See:* decisions 9, 10; choices 209, 213, 502, 503; established practice: importing has no side effects.
- **`logger`** (changed, pull request 5.1, proposed)
    - The logger is called `"pathpyG"` and is the parent of the loggers of all modules, so `pp.logger.setLevel()` acts on the whole library. It has only a `NullHandler`, writes no file, and `logging.toml` is not read. Messages that the user has to see are given with `warnings.warn`; the alternative is to log them, and then they are not visible unless the user sets up logging.
    - *Changes without an error:* Results do not change, but messages no longer appear on the standard output or in `pathpyG.log`, and settings made with `logging.getLogger("pathpyg")` have no effect.
    - *See:* decision 10; choice 504; established practice: importing has no side effects.
- **`tqdm`** (changed, pull request 5.1, proposed)
    - In 0.3.2: `tqdm(*args, **kwargs)`.
    - One function that reads `pp.config` when it is called, so the progress bar can be switched off at any time. Input without a length, such as a generator, works. Options of tqdm are given by name. Proposed: private from pull request 5.2, together with its three variants, because users can import tqdm itself. The alternative is to keep it public.
    - *See:* decision 10; choice 505; design principles; established practice: importing has no side effects.

## `pathpyG.config`

```python
def load(path: str | os.PathLike[str]) -> None: ...  # new, pull request 5.1
```

- **`config.load`** (new, pull request 5.1, proposed). Reads a TOML file into `pp.config`. Values that the file does not name keep their setting, also inside nested tables such as `[visualisation.node]`; the old way of reading replaced whole tables. A missing file raises a `FileNotFoundError`. An unknown name in the file gives a warning with the closest known name and is ignored; the alternative is an error. The settings hold from the next call on. *See:* choice 502; established practice: importing has no side effects.

## `pathpyG.core.base_graph`

```python
class BaseGraph:  # new, pull request 1.1
    # new, pull request 1.1
    def __init__(
        data: Data,
        *,
        mapping: IndexMap | None = None,
        directed: bool = True,
        multi_edges: bool | None = None,
    ) -> None: ...
    data: Data  # new, pull request 1.1
    mapping: IndexMap  # new, pull request 1.1
    n: int  # property, new, pull request 1.1
    nodes: list[Hashable]  # property, new, pull request 1.1
    device: torch.device  # property, new, pull request 1.1
    def to(device: torch.device | str) -> Self: ...  # new, pull request 1.1
    def node_attrs() -> list[str]: ...  # new, pull request 1.1
    def edge_attrs() -> list[str]: ...  # new, pull request 1.1
    def __getitem__(key: str | tuple) -> Any: ...  # new, pull request 1.1
    def __setitem__(key: str | tuple, val: Any) -> None: ...  # new, pull request 1.1
    def is_directed() -> bool: ...  # new, pull request 1.3
    def is_undirected() -> bool: ...  # new, pull request 1.3
    def is_multigraph() -> bool: ...  # new, pull request 1.3
    def has_self_loops() -> bool: ...  # new, pull request 1.1
```

- **`BaseGraph`** (new, pull request 1.1, proposed). Abstract base class of `Graph` and `TemporalGraph`; it cannot be instantiated. Use it in annotations and in `isinstance` checks that accept both. It declares `to_undirected()` and `to_dataframe()`, which each subclass defines; they are listed at the subclasses. It has no `edges`, `m`, `num_events` or `degrees()`, because these differ between static and temporal graphs. It is available as `pp.BaseGraph`; the alternative is to export it only from `pathpyG.core`. *See:* decision 1; choices 101, 508.
- **`BaseGraph.__init__`** (new, pull request 1.1, proposed). Shared initialisation for `Graph` and `TemporalGraph`: mapping, number of nodes, directedness, the check of declared against actual parallel edges. It is only called by the subclasses. The arguments `directed` and `multi_edges` are added in pull request 1.3. An attribute with one value per edge whose name lacks the prefix `edge_` raises a `ValueError`. *See:* decisions 1, 2, 3; choices 1, 5, 129.
- **`BaseGraph.data`** (new, pull request 1.1). The PyG Data object with `edge_index`, `num_nodes` and all attributes. Values written into it directly are not checked; `g["edge_x"] = ...` is. *See:* decision 1.
- **`BaseGraph.mapping`** (new, pull request 1.1, proposed). Always present; without given IDs the IDs are 0 to n-1. On `Graph` and `TemporalGraph` it can be assigned, and a mapping with another number of IDs than nodes raises a `ValueError`. On `EventGraph` and `HigherOrderGraph` it is derived from the tensors and read-only. The alternative is to make it read-only everywhere; three tutorials assign it. *See:* decisions 1, 3; choices 6, 212.
- **`BaseGraph.n`** (new, pull request 1.1). Number of nodes, including isolated ones. *See:* decision 1.
- **`BaseGraph.nodes`** (new, pull request 1.1). All node IDs in index order, as native Python values; tuples for `EventGraph` and `HigherOrderGraph`. *See:* decisions 1, 3.
- **`BaseGraph.device`** (new, pull request 1.1). The device of the stored edges. *See:* decision 1.
- **`BaseGraph.to`** (new, pull request 1.1). Moves all tensors in place and returns the same object, as today. The one implementation also moves graph-level tensors and the cached index structures; `EventGraph` extends it for its temporal graph. *See:* decision 1.
- **`BaseGraph.node_attrs`** (new, pull request 1.1). Names of the attributes that start with `node_`, without those a class manages itself (`node_sequence`). *See:* decision 1.
- **`BaseGraph.edge_attrs`** (new, pull request 1.1). Names of the attributes that start with `edge_`, without `edge_index`. On a `TemporalGraph` the list contains `edge_time`. *See:* decision 1.
- **`BaseGraph.__getitem__`** (new, pull request 1.1). Common part of the lookup: `g["attr"]` for a whole attribute, `g["node_x", u]` for one node. The lookup of single edges is defined by `Graph` and by `TemporalGraph`, because its key differs. *See:* decision 1; K1.
- **`BaseGraph.__setitem__`** (new, pull request 1.1). Common part of the assignment, with the length checks: a node attribute has n entries, an edge attribute one entry per stored edge (`g.data.num_edges`). *See:* decision 1; choice 3.
- **`BaseGraph.is_directed`** (new, pull request 1.3). Returns the declared directedness, which is stored on the graph and never inferred from the edges. *See:* decision 2; choice 1.
- **`BaseGraph.is_undirected`** (new, pull request 1.3). The opposite of `is_directed()`. *See:* decision 2; choice 1.
- **`BaseGraph.is_multigraph`** (new, pull request 1.3, proposed). Whether the graph is a multigraph. In a static graph, parallel edges are edges with the same `(u, v)`; in a `TemporalGraph` they are events with the same `(u, v, t)`. An `EventGraph` is never a multigraph, and a `HigherOrderGraph` only for order 0 with more than one first-order node. After `shuffle_time()` or new values for `edge_time` the answer is determined again without a warning; the alternative is to keep the declared value, which can then be wrong. *See:* decision 2; K4; choices 5, 114.
- **`BaseGraph.has_self_loops`** (new, pull request 1.1, proposed). Whether an edge or event starts and ends at the same node. It works on static and temporal graphs, as today. The alternative is to have it only on `Graph`. *See:* decision 1; choice 104.

## `pathpyG.core.graph`

```python
class Graph:  # pull request 1.1
    # changed, pull request 1.3
    def __init__(
        data: Data,
        *,
        mapping: IndexMap | None = None,
        directed: bool = True,
        multi_edges: bool | None = None,
    ) -> None: ...
    # changed, pull request 1.3
    @classmethod
    def from_edge_index(
        edge_index: torch.Tensor,
        *,
        mapping: IndexMap | None = None,
        num_nodes: int | None = None,
        directed: bool = True,
        multi_edges: bool | None = None,
    ) -> Self: ...
    # changed, pull request 1.3
    @classmethod
    def from_edge_list(
        edge_list: Iterable[tuple[Hashable, Hashable]],
        *,
        directed: bool = True,
        multi_edges: bool | None = None,
        mapping: IndexMap | None = None,
        device: torch.device | str | None = None,
    ) -> Self: ...
    # new, pull request 3.1
    @classmethod
    def from_networkx(
        graph: networkx.Graph,
        *,
        device: torch.device | str | None = None,
    ) -> Self: ...
    def to_networkx() -> networkx.Graph: ...  # new, pull request 3.1
    # new, pull request 4.1
    @classmethod
    def from_dataframe(
        edges: pd.DataFrame,
        *,
        nodes: pd.DataFrame | None = None,
        source_col: str = "source",
        target_col: str = "target",
        node_col: str = "node",
        directed: bool = True,
        multi_edges: bool | None = None,
        device: torch.device | str | None = None,
    ) -> Self: ...
    # new, pull request 4.1
    def to_dataframe(
        *,
        source_col: str = "source",
        target_col: str = "target",
        node_col: str = "node",
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...
    def to_simple_graph(*, edge_reduce: dict[str, str] | None = None) -> Graph: ...  # new, pull request 1.4
    # removed: Graph.to_weighted_graph()  (pull request 1.4)
    def to_undirected(*, edge_reduce: dict[str, str] | None = None) -> Graph: ...  # changed, pull request 1.4
    # changed, pull request 1.3
    def __add__(
        other: Graph,
        *,
        reduce: Literal["sum", "mean", "min", "max", "mul"] = "sum",
    ) -> Graph: ...
    def __getitem__(key: str | tuple) -> Any: ...  # changed, pull request 1.5
    def __setitem__(key: str | tuple, val: Any) -> None: ...  # changed, pull request 1.5
    # changed, pull request 3.2
    def degrees(
        *,
        mode: Literal["in", "out", "total"] = "in",
        edge_attr: str | None = None,
        return_tensor: bool = False,
    ) -> dict[Hashable, float] | torch.Tensor: ...
    def sparse_adj_matrix(*, edge_attr: str | None = None) -> scipy.sparse.coo_matrix: ...  # changed, pull request 5.2
    # changed, pull request 5.2
    def laplacian(
        *,
        normalization: Literal["sym", "rw"] | None = None,
        edge_attr: str | None = None,
    ) -> scipy.sparse.coo_matrix: ...
    def transition_probabilities(*, edge_attr: str | None = None) -> torch.Tensor: ...  # changed, pull request 5.2
    def successors(node: Hashable) -> list[Hashable]: ...  # changed, pull request 3.3
    def predecessors(node: Hashable) -> list[Hashable]: ...  # changed, pull request 3.3
    def get_successors(row_idx: int) -> torch.Tensor: ...  # pull request 1.5
    def get_predecessors(col_idx: int) -> torch.Tensor: ...  # pull request 1.5
    def is_edge(v: Hashable, w: Hashable) -> bool: ...  # pull request 2.1
    def has_self_loops() -> bool: ...
    def is_directed() -> bool: ...  # pull request 1.3
    def is_undirected() -> bool: ...  # pull request 1.3
    def node_attrs() -> list[str]: ...
    def edge_attrs() -> list[str]: ...
    def to(device: torch.device | str) -> Self: ...  # pull request 1.1
    n: int  # property
    nodes: list[Hashable]  # property, pull request 2.1
    device: torch.device  # property
    data: Data
    mapping: IndexMap  # pull request 2.1
    m: int  # property
    edges: list[tuple[Hashable, Hashable]]  # property
    in_degrees: dict[Hashable, int]  # property
    out_degrees: dict[Hashable, int]  # property
    _edge_to_index: Any  # property, private, pull request 1.5
    row_ptr: torch.Tensor
    col: torch.Tensor
    col_ptr: torch.Tensor
    row: torch.Tensor

def infer_mapping(edge_array: np.ndarray) -> IndexMap: ...
```

- **`Graph`** (pull request 1.1). A static graph. It derives from `BaseGraph`; `EventGraph` and `HigherOrderGraph` are its subclasses, `TemporalGraph` is not. The members that `BaseGraph` does not have, such as `m`, `edges`, `degrees()` and the matrices, exist on `Graph` and its subclasses only. *See:* decisions 1, 2.
- **`Graph.__init__`** (changed, pull request 1.3, proposed)
    - In 0.3.2: `Graph.__init__(data, mapping=None)`.
    - The edge index is taken as stored. With `directed=False` it must contain both directions of every edge, otherwise a `ValueError` names `to_undirected()`. `multi_edges=False` with parallel edges gives a warning and a multigraph; `multi_edges=True` without parallel edges gives only a warning. A mapping with another number of IDs than nodes raises a `ValueError`. A PyG `EdgeIndex` that is marked as undirected raises a `ValueError` unless `directed=False` is given; the alternative is to ignore the mark. An attribute with one value per edge whose name lacks the prefix `edge_` raises a `ValueError` that names both forms; the alternative is a warning, as today.
    - *See:* decision 2; K4; choices 1, 2, 5, 111, 129; design principles.
- **`Graph.from_edge_index`** (changed, pull request 1.3, proposed)
    - In 0.3.2: `Graph.from_edge_index(edge_index, mapping=None, num_nodes=None) -> Graph`.
    - The tensor is taken as stored, with the same checks as in `Graph(...)`. `EventGraph` and `HigherOrderGraph` raise a `TypeError` here. An `EdgeIndex` marked as undirected needs `directed=False`; the alternative is to ignore the mark.
    - *See:* decision 2; choices 1, 2, 5, 111; design principles.
- **`Graph.from_edge_list`** (changed, pull request 1.3)
    - In 0.3.2: `Graph.from_edge_list(edge_list, is_undirected=False, mapping=None, device=None) -> Graph`.
    - With `directed=False` each row is one edge and is stored in both directions. A list in which every edge, self-loops aside, also appears reversed equally often raises a `ValueError` unless `multi_edges=True` is given; an empty list raises none. If only some edges appear reversed, these pairs become parallel edges (choice 2).
    - An edge attribute that is set afterwards needs one value per stored edge; to give one value per edge, use `Graph.from_dataframe(..., directed=False)`. `EventGraph` and `HigherOrderGraph` raise a `TypeError` here.
    - *Changes without an error:* An empty edge list with a mapping now gives a graph with the nodes of the mapping; today the mapping is dropped and the graph has no nodes.
    - *See:* decision 2; choices 1, 2, 5; design principles.
- **`Graph.from_networkx`** (new, pull request 3.1, proposed). Keeps the node IDs and their order. The class of the networkx graph says whether the result is directed and a multigraph. Attribute names get the prefix `node_` or `edge_` unless they have it, so `weight` becomes `edge_weight`. A list of numbers becomes one row of a two-dimensional attribute. The names `edge_index` and `node_sequence` raise a `ValueError`; `EventGraph` and `HigherOrderGraph` raise a `TypeError`. An attribute that only some nodes or edges have raises a `ValueError`; the alternative is to fill the gaps with NaN. *See:* decision 5; choices 305, 306, 404, 407.
- **`Graph.to_networkx`** (new, pull request 3.1, proposed). Returns a `Graph`, `DiGraph`, `MultiGraph` or `MultiDiGraph` of networkx with the same node IDs, node order and attribute names, for example for `nx.pagerank(g.to_networkx(), weight="edge_weight")`. An undirected edge appears once. Attributes with several columns are written as a list per node or edge. Attributes without the prefix `node_` or `edge_` are stored in `.graph` of the result. It also works on `EventGraph` and `HigherOrderGraph`, with tuples as nodes. CPU only. If the two directions of an undirected edge have different values, a `ValueError` names the attribute; the alternative is to write one of the values with a warning. *See:* decision 5; choices 301, 304, 306.
- **`Graph.from_dataframe`** (new, pull request 4.1, proposed)
    - Each row of `edges` is one edge. Every other column becomes an attribute with the prefix `edge_` or `node_`; no column is used as a weight, and a column of lists becomes a two-dimensional attribute.
    - An ID that is a tuple takes one column per part: `source_0`, `source_1`, `target_0` and so on, and `node_0`, `node_1` in the node table. Such columns are read as tuples; tuples of different lengths raise a `ValueError` that says so.
    - The optional node table fixes the nodes, their order and isolated nodes; an ID that is missing in it raises a `ValueError`. The alternative is to allow `nodes` by position, so that `from_dataframe(*g.to_dataframe())` works.
    - With `directed=False`, a table that lists every edge in both directions raises an error, as in `from_edge_list()`. Two columns with the same final name, and the names `edge_index` and `node_sequence`, raise a `ValueError`.
    - To read back the tables of `to_dataframe()`: `edges, nodes = g.to_dataframe(); g = pp.Graph.from_dataframe(edges, nodes=nodes)`.
    - *See:* decision 8; K4, K7; choices 1, 2, 11, 306, 401, 404, 407; design principles.
- **`Graph.to_dataframe`** (new, pull request 4.1, proposed). Returns `(edges, nodes)`. An undirected edge gives one row, so `from_dataframe(..., directed=False)` reads the tables back; if its two directions have different values, a `ValueError` names the attribute. Attributes with several columns are written as a list per row, and attributes without the prefix `node_` or `edge_`, such as `x`, cannot be written: a warning names them. The alternative is to leave them out without a message. An ID that is a tuple takes one column per part: `source_0`, `source_1`, `target_0` and so on, and `node_0`, `node_1` in the node table. Tuples of different lengths raise a `ValueError` that says so, and `from_dataframe()` reads the columns back as tuples. Columns keep the full attribute names, such as `edge_weight`; the alternative is to remove the prefix. *See:* decision 8; choices 2, 11, 304, 306, 401, 405.
- **`Graph.to_simple_graph`** (new, pull request 1.4, proposed). Merges parallel edges and stores in `edge_count` how many were merged. If edges merge, the other edge attributes are dropped with a warning, unless `edge_reduce` gives a rule for them: `sum`, `mean`, `min`, `max` or `mul`. Self-loops and node attributes are kept. An existing `edge_count` raises an error. `EventGraph` and `HigherOrderGraph` raise a `TypeError`. The alternative name for the argument is `edge_attrs`, which is already the name of a method. *See:* decision 2; choices 116, 117, 118, 124.
- **`Graph.to_weighted_graph`** (removed, pull request 1.4)
    - In 0.3.2: `Graph.to_weighted_graph() -> Graph`.
    - Replaced by `to_simple_graph()`. The count is stored in `edge_count` instead of `edge_weight` and is an integer. Node attributes are now kept. `data.edge_weight` is `None` in the new graph.
    - *See:* decision 2; choice 116.
- **`Graph.to_undirected`** (changed, pull request 1.4, proposed)
    - In 0.3.2: `Graph.to_undirected() -> Graph`.
    - An edge and its reverse edge form one undirected edge. An edge without a reverse edge is stored in both directions with its attributes. With parallel edges they are paired one to one: two edges from a to b and one from b to a give two parallel undirected edges. Attributes of merged edges are dropped with a warning unless `edge_reduce` gives a rule. `EventGraph` and `HigherOrderGraph` raise a `TypeError`. The alternative is to keep all three edges, as networkx does.
    - *Changes without an error:* Parallel edges are kept, so m and the degrees of an undirected version of a multigraph are higher than today, where all parallel edges collapse into one. If reciprocal edges merge, their attributes disappear with a warning; today the value of one direction is kept.
    - *See:* decision 2; choices 110, 116, 120, 124.
- **`Graph.__add__`** (changed, pull request 1.3, proposed)
    - In 0.3.2: `Graph.__add__(other, reduce='sum') -> Graph`.
    - The result is directed or undirected like the two graphs. Edges that are in both become parallel edges. A `TemporalGraph`, an `EventGraph`, or IDs of another type raise a `TypeError`. A directed and an undirected graph raise a `ValueError`; 0.3.2 returns a directed graph and gives a warning. The message names both ways out: `to_undirected()` for an undirected result, and building the undirected graph again as a directed one for a directed result. An attribute that only one graph has raises a `ValueError`; the alternative is to drop it with a warning.
    - *See:* decision 2; choices 112, 115; design principles.
- **`Graph.__getitem__`** (changed, pull request 1.5)
    - In 0.3.2: `Graph.__getitem__(key) -> Any`.
    - On a simple graph `g["edge_x", u, v]` returns the value of the edge. On a multigraph it returns a tensor with the values of all edges of the pair, also if there is only one. An edge that does not exist raises a `KeyError` with its two IDs. Whole attributes and node attributes work as today.
    - *Changes without an error:* On a graph with parallel edges the lookup returns a tensor with all values instead of the value of the last one; arithmetic with the result still runs.
    - *See:* K1; choices 6, 125.
- **`Graph.__setitem__`** (changed, pull request 1.5, proposed)
    - In 0.3.2: `Graph.__setitem__(key, val) -> None`.
    - `g["edge_x"] = values` needs one value per stored edge. `g["edge_x", u, v] = value` sets all parallel edges of the pair, or one value each if as many values are given, and both directions of an undirected edge. The error for a wrong number of values names `m` and the number of stored edges. The alternative is to refuse the assignment to one pair on a multigraph.
    - *Changes without an error:* On a multigraph all parallel edges of the pair change; today only the last stored one does.
    - *See:* K1; choices 3, 126.
- **`Graph.degrees`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `Graph.degrees(mode='in', edge_attr=None, return_tensor=False) -> Union[Dict[str, float], torch.Tensor]`.
    - Counts parallel edges one by one, and a self-loop once per direction. `mode` is `"in"`, `"out"` or `"total"` (incoming plus outgoing); it has no effect on an undirected graph. Another text raises a `ValueError`, an unknown `edge_attr` a `KeyError`. Degrees without a weight are integers. The default is `"in"`, as today, whereas `degree_sequence()` and the other degree statistics use `"total"`. The alternative is to have no default for `mode` here.
    - *Changes without an error:* `degrees(mode="total")` on a directed graph returns in-degree plus out-degree; today it silently returns the out-degree.
    - *See:* decision 4; choices 3, 5, 10, 13, 318; design principles.
- **`Graph.sparse_adj_matrix`** (changed, pull request 5.2)
    - In 0.3.2: `Graph.sparse_adj_matrix(edge_attr=None) -> Any`.
    - CPU only, and documented so. Parallel edges are separate entries, which scipy adds up. An unknown `edge_attr` raises a `KeyError` that names it.
    - *See:* choices 5, 10, 13; design principles.
- **`Graph.laplacian`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `Graph.laplacian(normalization=None, edge_attr=None) -> Any`.
    - CPU only, and documented so. An unknown `edge_attr` raises a `KeyError` that names it. For `"sym"` and `"rw"` a node without outgoing edges has 1 on the diagonal. Self-loops are kept (pull request 3.3), so `laplacian(normalization="rw")` is the identity minus the matrix of the transition probabilities (`transition_probabilities()` gives its entries, one per stored edge); the alternative is to remove them before normalising, as today.
    - *Changes without an error:* With `normalization="sym"` or `"rw"`, the values of a graph with self-loops change, because the self-loops are no longer removed (pull request 3.3).
    - *See:* choices 5, 10, 13, 348; design principles.
- **`Graph.transition_probabilities`** (changed, pull request 5.2)
    - In 0.3.2: `Graph.transition_probabilities(edge_attr=None) -> torch.Tensor`.
    - One probability per stored edge, on the device of the graph. An unknown `edge_attr` raises a `KeyError` that names it.
    - *See:* choice 13; design principles.
- **`Graph.successors`** (changed, pull request 3.3)
    - In 0.3.2: `Graph.successors(node) -> list`.
    - Each successor is listed once, also when there are parallel edges, because neighbour sets ignore them. An unknown node raises a `KeyError`.
    - *Changes without an error:* On a multigraph every successor appears once; today it appears once per parallel edge, so `len(g.successors(u))` becomes smaller.
    - *See:* choices 5, 6.
- **`Graph.predecessors`** (changed, pull request 3.3)
    - In 0.3.2: `Graph.predecessors(node) -> list`.
    - As `successors()`, for incoming edges.
    - *Changes without an error:* On a multigraph every predecessor appears once; today it appears once per parallel edge.
    - *See:* choices 5, 6.
- **`Graph.get_successors`** (pull request 1.5, proposed). The indices of the successors of a node index, one entry per stored edge. An index outside 0 to n-1 raises an `IndexError`; the alternative is an empty tensor. Proposed: private from pull request 5.2, because `successors()` is the public form. The alternative is to keep it public. *See:* decision 10; choices 128, 513.
- **`Graph.get_predecessors`** (pull request 1.5, proposed). As `get_successors()`, for incoming edges, with the same proposal and alternatives. *See:* decision 10; choices 128, 513.
- **`Graph.is_edge`** (pull request 2.1). An unknown node now always raises a `KeyError`; today a graph without given IDs returns `False` for an unknown w. *See:* decision 3; choice 6.
- **`Graph.has_self_loops`**. Defined on `BaseGraph`. *See:* decision 1.
- **`Graph.is_directed`** (pull request 1.3). Defined on `BaseGraph`. It returns the declared attribute instead of the mark on the edge tensor, so it is no longer lost by operations on the graph. *See:* decision 2; choice 1.
- **`Graph.is_undirected`** (pull request 1.3). Defined on `BaseGraph`. The opposite of `is_directed()`, so it returns the declared attribute too. *See:* decision 2; choice 1.
- **`Graph.node_attrs`**. Defined on `BaseGraph`. *See:* decision 1.
- **`Graph.edge_attrs`**. Defined on `BaseGraph`. *See:* decision 1.
- **`Graph.to`** (pull request 1.1). Defined on `BaseGraph`. It still moves the graph in place and returns it. *See:* decision 1.
- **`Graph.n`**. Defined on `BaseGraph`. *See:* decision 1.
- **`Graph.nodes`** (pull request 2.1). Defined on `BaseGraph`. The values are native Python objects. *See:* decisions 1, 3.
- **`Graph.device`**. Defined on `BaseGraph`. *See:* decision 1.
- **`Graph.data`**. Defined on `BaseGraph`. *See:* decision 1.
- **`Graph.mapping`** (pull request 2.1). Defined on `BaseGraph`. It is always present, with IDs 0..n-1 by default. *See:* decision 3; choices 6, 212.
- **`Graph.m`**. Number of edges. An undirected edge counts once, parallel edges one by one, a self-loop once. On an undirected graph `m` is smaller than `g.data.num_edges`, the number of stored edges and the length of every edge attribute. *See:* choices 3, 5, 119.
- **`Graph.edges`** (proposed). The stored edges in the order of the edge attributes. An undirected edge appears in both directions, so `len(g.edges)` equals `g.data.num_edges` and not `m`. The alternative is to list an undirected edge once, which no longer matches the attributes. *See:* decision 2; choices 3, 119.
- **`Graph.in_degrees`**. Short form of `degrees(mode="in")`. *See:* decision 4.
- **`Graph.out_degrees`**. Short form of `degrees(mode="out")`. *See:* decision 4.
- **`Graph._edge_to_index`** (private, pull request 1.5)
    - In 0.3.2: `Graph.edge_to_index -> dict[tuple, int]`.
    - It can hold only one position per node pair. The lookup `g["edge_x", u, v]` replaces it.
    - *See:* K1.
- **`Graph.row_ptr`** (proposed). Row pointer of the adjacency matrix in CSR form. Proposed: private from pull request 5.2, because `g.data.edge_index.get_csr()` returns it. The alternative is to keep it public. *See:* decision 10; choice 513.
- **`Graph.col`** (proposed). Column indices of the adjacency matrix in CSR form. Proposed: private, as `row_ptr`. The alternative is to keep it public. *See:* decision 10; choice 513.
- **`Graph.col_ptr`** (proposed). Column pointer of the adjacency matrix in CSC form. Proposed: private from pull request 5.2, because `g.data.edge_index.get_csc()` returns it. The alternative is to keep it public. *See:* decision 10; choice 513.
- **`Graph.row`** (proposed). Row indices of the adjacency matrix in CSC form. Proposed: private, as `col_ptr`. The alternative is to keep it public. *See:* decision 10; choice 513.
- **`infer_mapping`** (proposed). Builds the mapping for an array of edges. Proposed: private from pull request 5.2, because only the constructors call it. The alternative is to keep it public. *See:* decision 10; choice 513.

## `pathpyG.core.temporal_graph`

```python
class TemporalGraph:  # changed, pull request 1.1
    # changed, pull request 1.2
    def __init__(
        data: Data,
        *,
        mapping: IndexMap | None = None,
        directed: bool = True,
        multi_edges: bool | None = None,
    ) -> None: ...
    # changed, pull request 1.3
    @classmethod
    def from_edge_list(
        edge_list: Iterable[tuple[Hashable, Hashable, int | float]],
        *,
        directed: bool = True,
        multi_edges: bool | None = None,
        mapping: IndexMap | None = None,
        device: torch.device | str | None = None,
    ) -> Self: ...
    # new, pull request 4.1
    @classmethod
    def from_dataframe(
        edges: pd.DataFrame,
        *,
        nodes: pd.DataFrame | None = None,
        source_col: str = "source",
        target_col: str = "target",
        time_col: str = "time",
        time_unit: Literal["s", "ms", "us", "ns"] = "s",
        node_col: str = "node",
        directed: bool = True,
        multi_edges: bool | None = None,
        device: torch.device | str | None = None,
    ) -> Self: ...
    # new, pull request 4.1
    def to_dataframe(
        *,
        source_col: str = "source",
        target_col: str = "target",
        time_col: str = "time",
        node_col: str = "node",
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...
    num_events: int  # property, new, pull request 1.2
    temporal_edges: list[tuple[Hashable, Hashable, int | float]]  # property, changed, pull request 1.4
    def to_time_aggregated_graph(*, edge_reduce: dict[str, str] | None = None) -> Graph: ...  # new, pull request 1.2
    # removed: TemporalGraph.to_static_graph(weighted=False, time_window=None)  (pull request 1.2)
    def to_undirected(*, edge_reduce: dict[str, str] | None = None) -> TemporalGraph: ...  # changed, pull request 1.4
    def to_simple_graph(*, edge_reduce: dict[str, str] | None = None) -> TemporalGraph: ...  # new, pull request 1.4
    def shuffle_time(*, seed: int | torch.Generator | None = None) -> None: ...  # changed, pull request 3.4
    def get_batch(start_idx: int, end_idx: int) -> TemporalGraph: ...  # pull request 1.4
    def get_window(start_time: int | float, end_time: int | float) -> TemporalGraph: ...
    def __getitem__(key: str | tuple) -> Any: ...  # changed, pull request 1.5
    def __setitem__(key: str | tuple, val: Any) -> None: ...  # changed, pull request 1.2
    def edge_attrs() -> list[str]: ...  # changed, pull request 1.2
    data: Data  # changed, pull request 1.2
    mapping: IndexMap  # pull request 2.1
    def to(device: torch.device | str) -> Self: ...  # pull request 1.1
    start_time: int | float  # property
    end_time: int | float  # property
    _tedge_to_index: Any  # property, private, pull request 1.5
    _edge_to_index: Any  # property, private, pull request 1.5
    # changed, pull request 1.1
    def __add__(
        other: TemporalGraph,
        *,
        reduce: Literal["sum", "mean", "min", "max", "mul"] = "sum",
    ) -> TemporalGraph: ...
    # removed: TemporalGraph.m  (pull request 1.1)
    # removed: TemporalGraph.edges  (pull request 1.1)
    # removed: TemporalGraph.degrees(mode='in', edge_attr=None, return_tensor=False)  (pull request 1.1)
    # removed: TemporalGraph.in_degrees  (pull request 1.1)
    # removed: TemporalGraph.out_degrees  (pull request 1.1)
    # removed: TemporalGraph.sparse_adj_matrix(edge_attr=None)  (pull request 1.1)
    # removed: TemporalGraph.laplacian(normalization=None, edge_attr=None)  (pull request 1.1)
    # removed: TemporalGraph.transition_probabilities(edge_attr=None)  (pull request 1.1)
    # removed: TemporalGraph.to_weighted_graph()  (pull request 1.1)
    # removed: TemporalGraph.from_edge_index(edge_index, mapping=None, num_nodes=None)  (pull request 1.1)
    # removed: TemporalGraph.successors(node)  (pull request 1.1)
    # removed: TemporalGraph.predecessors(node)  (pull request 1.1)
    # removed: TemporalGraph.is_edge(v, w)  (pull request 1.1)
```

- **`TemporalGraph`** (changed, pull request 1.1)
    - Now derives from `BaseGraph` and not from `Graph`. It has n, nodes, IDs, attributes, device and directedness from `BaseGraph`, and its own members for events. n is the number of nodes; m, edges, degrees and all matrix methods are gone, `num_events` and `temporal_edges` count and list the stored events. Static functions raise a `TypeError` that names `to_time_aggregated_graph()`.
    - *Changes without an error:* `isinstance(t, pp.Graph)` is now `False` for a temporal graph, so code that branches on it takes the other branch without an error.
    - *See:* decision 1; choices 4, 103.
- **`TemporalGraph.__init__`** (changed, pull request 1.2, proposed)
    - In 0.3.2: `TemporalGraph.__init__(data, mapping=None) -> None`.
    - `data` must hold the time stamps in `edge_time`; data with `time` instead raises a `ValueError` that names the new attribute. The events are taken as stored and sorted by time. With `directed=False` every event needs its reverse event at the same time. Pull request 1.3 adds `directed` and `multi_edges`. An `EdgeIndex` marked as undirected needs `directed=False`; the alternative is to ignore the mark. An attribute with one value per edge whose name lacks the prefix `edge_` raises a `ValueError` that names both forms; the alternative is a warning, as today.
    - *See:* decision 2; K3; choices 1, 5, 111, 129; design principles.
- **`TemporalGraph.from_edge_list`** (changed, pull request 1.3)
    - In 0.3.2: `TemporalGraph.from_edge_list(edge_list, is_undirected=False, mapping=None, device=None) -> TemporalGraph`.
    - With `directed=False` each row is one contact and is stored as two events with the same time. A list in which every contact, self-loops aside, also appears reversed at the same time equally often raises a `ValueError` unless `multi_edges=True` is given; an empty list raises none. If only some contacts appear reversed, these become parallel edges (choice 2). Only events with the same `(u, v, t)` are parallel edges; with `multi_edges=False` they give a warning and a multigraph.
    - *Changes without an error:* Integer node IDs stay integers when the time stamps are decimal numbers. Today they become 1.0, 2.0 and so on, so the labels and `str(node)` change; a lookup of 1.0 raises a `KeyError`.
    - *See:* decision 2; choices 1, 2, 4, 5; design principles.
- **`TemporalGraph.from_dataframe`** (new, pull request 4.1, proposed). As `Graph.from_dataframe()`, with a time column that becomes `edge_time`. Numbers stay unchanged. Dates become whole numbers since 1970 in `time_unit`, one of `s`, `ms`, `us` and `ns`; a date without a time zone counts as UTC. A missing time, or a date that is not a whole number in this unit, raises an error. Text raises an error that names `pd.to_datetime`. With `directed=False` each row is one contact. IDs that are tuples are read from one column per part, as in `Graph.from_dataframe()`. The alternative for dates is to count from the first time stamp, as today. *See:* decision 8; K3; choices 1, 2, 11, 306, 401, 402, 404, 407; design principles.
- **`TemporalGraph.to_dataframe`** (new, pull request 4.1, proposed). Returns `(edges, nodes)` with one row per event in time order; a contact of an undirected graph gives one row. IDs that are tuples take one column per part, tuples of different lengths raise a `ValueError`, and attributes without a prefix give a warning, as in `Graph.to_dataframe()`. Times are written as the stored numbers, not as dates. Columns keep the full attribute names, such as `edge_weight`; the alternative is to remove the prefix. *See:* decision 8; choices 2, 11, 304, 306, 401, 405.
- **`TemporalGraph.num_events`** (new, pull request 1.2). Number of stored events, equal to `len(t.temporal_edges)` and to the length of every edge attribute. An undirected contact counts as two events, whereas `edge_count` of the aggregated graph counts it once. *See:* decision 1; choices 4, 118.
- **`TemporalGraph.temporal_edges`** (changed, pull request 1.4, proposed)
    - In 0.3.2: `TemporalGraph.temporal_edges -> list`.
    - The stored events `(u, v, t)` in time order. A contact of an undirected graph appears in both directions, one directly after the other. Other events with the same time keep the order of the input. The alternative is the order of today, in which all reversed events of a time stamp follow the others.
    - *Changes without an error:* On an undirected graph with several contacts at the same time, the events of one time stamp stand in another order, and with them the columns of `edge_index` and the values of every edge attribute.
    - *See:* choices 4, 122.
- **`TemporalGraph.to_time_aggregated_graph`** (new, pull request 1.2, proposed). Returns a simple graph with the same nodes, node attributes and directedness. `edge_count` is the number of events of each pair; the two events of an undirected contact count once. An existing `edge_count` raises an error. For a time window call `get_window()` first. `edge_time` is not carried over. Other event attributes are dropped with a warning unless `edge_reduce` gives a rule, as in `to_simple_graph()`; the alternative is a method without arguments that always drops them. *See:* decision 2; choices 3, 107, 117, 118, 124.
- **`TemporalGraph.to_static_graph`** (removed, pull request 1.2)
    - In 0.3.2: `TemporalGraph.to_static_graph(weighted=False, time_window=None) -> Graph`.
    - Replaced by `to_time_aggregated_graph()`, which always returns a simple graph. `degrees()` of the new graph counts neighbours; `degrees(edge_attr="edge_count")` counts events, as the old default did.
    - *Changes without an error:* The old name fails, but after replacing the default call, m, `degrees()`, `transition_probabilities()` and everything computed from them count pairs of nodes instead of events. Pass `edge_attr="edge_count"` where a function has that option. `data.edge_weight` is `None` in the new graph and raises no error.
    - *See:* decision 2; choices 117, 118.
- **`TemporalGraph.to_undirected`** (changed, pull request 1.4, proposed)
    - In 0.3.2: `TemporalGraph.to_undirected() -> TemporalGraph`.
    - The rule of `Graph.to_undirected()` applied to events with the same time stamp: `(a, b, t)` and `(b, a, t)` are one contact, every other event is copied to the reverse direction with its attributes. The alternative is to double every event, as today.
    - *Changes without an error:* If the graph already holds both directions of a contact at the same time, the result has fewer events than today, which changes counts and models built from it.
    - *See:* decision 2; choices 4, 121, 124.
- **`TemporalGraph.to_simple_graph`** (new, pull request 1.4, proposed). Merges events with the same `(u, v, t)` into one, so that an `EventGraph` can be built. Events of the same pair at different times stay. Other event attributes are treated as in `Graph.to_simple_graph()`. No `edge_count` is written. The alternative is to have no such method and to name `df.drop_duplicates()` in the error of `EventGraph.from_temporal_graph()`. *See:* decision 2; choices 7, 123, 124.
- **`TemporalGraph.shuffle_time`** (changed, pull request 3.4)
    - In 0.3.2: `TemporalGraph.shuffle_time() -> None`.
    - Works in place, as today, and takes a seed. The two events of an undirected contact get the same new time. If the result has events with the same `(u, v, t)`, the graph becomes a multigraph without a warning, and `EventGraph.from_temporal_graph()` then raises an error.
    - *See:* choices 12, 114.
- **`TemporalGraph.get_batch`** (pull request 1.4, proposed). Returns the stored events from position `start_idx` up to, but not including, `end_idx`. On an undirected graph a cut between the two directions of a contact raises a `ValueError`. Even positions are always allowed if the graph has no self-loops. It stays public. The alternative is that positions count contacts on an undirected graph. *See:* decision 10; choices 122, 513.
- **`TemporalGraph.get_window`**. Start inclusive, end exclusive. It replaces every `time_window` argument. An empty window gives a graph without events. *See:* decision 2.
- **`TemporalGraph.__getitem__`** (changed, pull request 1.5, proposed)
    - In 0.3.2: `TemporalGraph.__getitem__(key) -> Any`.
    - `t["edge_x", u, v]` returns a tensor with the values of all events of the pair in time order, also if there is only one. `t["edge_x", u, v, t0]` returns the value of one event, or a tensor if the graph is a multigraph. `t["time"]` raises a `KeyError` that names `edge_time`. The alternative is a single value if the pair has only one event.
    - *Changes without an error:* `t["edge_x", u, v]` returns a tensor with the values of all events between u and v instead of the value of the last one.
    - *See:* K1, K3; choices 108, 127.
- **`TemporalGraph.__setitem__`** (changed, pull request 1.2, proposed)
    - In 0.3.2: `TemporalGraph.__setitem__(key, val) -> None`.
    - `t["edge_x"] = values` needs one value per stored event. `t["edge_x", u, v] = value` sets all events of the pair. `t["edge_time"] = values` takes the values in the order of `temporal_edges` and then sorts the events and their attributes again. `t["time"] = values` raises a `KeyError` that names `edge_time`. The alternatives for `edge_time` are to keep the stored order, as today, or to refuse the assignment.
    - *Changes without an error:*
        - `t["edge_time"] = values` reorders the events at once, so values assigned afterwards must follow the new order of `temporal_edges`; in 0.3.2 the events stay where they are after an assignment to time.
        - `t["edge_x", u, v] = value` sets all events of the pair instead of one of them and, as in 0.3.2, both directions on an undirected graph (pull request 1.5).
    - *See:* K1, K3; choices 4, 108, 114, 126.
- **`TemporalGraph.edge_attrs`** (changed, pull request 1.2, proposed)
    - In 0.3.2: `TemporalGraph.edge_attrs() -> List[str]`.
    - Defined on `BaseGraph`. The time stamps now have the prefix `edge_`, so the list contains `edge_time`. The alternative is to hide it like `node_sequence`.
    - *Changes without an error:* The list contains `edge_time`, so a loop over all edge attributes also processes the time stamps.
    - *See:* decision 1; K3; choice 108.
- **`TemporalGraph.data`** (changed, pull request 1.2)
    - Defined on `BaseGraph`. The time stamps are in `data.edge_time`. Reading `data.time` gives `None` and no error, because PyG's Data class defines the property time; only `t["time"]` raises a `KeyError`.
    - *Changes without an error:* Reading `t.data.time` returns `None` instead of the time stamps, so the code fails later or not at all. Assigning `t.data.time = values` still runs but creates an unused attribute; the time stamps do not change. The manim tutorial does this. An assignment to PyG's Data object cannot be checked.
    - *See:* K3.
- **`TemporalGraph.mapping`** (pull request 2.1). Defined on `BaseGraph`. It is always present, with IDs 0..n-1 by default. *See:* decision 3; choice 212.
- **`TemporalGraph.to`** (pull request 1.1). Defined on `BaseGraph`. It works in place, although the docstring of 0.3.2 promises a new graph. *See:* decision 1.
- **`TemporalGraph.start_time`**. Time stamp of the first event. *See:* decision 1.
- **`TemporalGraph.end_time`**. Time stamp of the last event. *See:* decision 1.
- **`TemporalGraph._tedge_to_index`** (private, pull request 1.5)
    - In 0.3.2: `TemporalGraph.tedge_to_index -> dict[tuple, int]`.
    - Replaced by the lookup `t["edge_x", u, v, t0]`.
    - *See:* K1.
- **`TemporalGraph._edge_to_index`** (private, pull request 1.5)
    - In 0.3.2: `TemporalGraph.edge_to_index -> dict[tuple, int]`.
    - Inherited from `Graph` today. Replaced by the lookup `t["edge_x", u, v]`.
    - *See:* K1.
- **`TemporalGraph.__add__`** (changed, pull request 1.1, proposed)
    - In 0.3.2: `TemporalGraph.__add__(other, reduce='sum') -> Graph`.
    - Returns a `TemporalGraph` with the events of both graphs in time order; today the result is a static `Graph`. A directed and an undirected graph raise a `ValueError`, as in `Graph.__add__()`; a static graph raises a `TypeError`. An attribute that only one graph has raises a `ValueError` that names it; the alternative is to drop it with a warning.
    - *Changes without an error:* `t1 + t2` is a `TemporalGraph` instead of a `Graph`. Calls to static methods of the result raise an error, but type checks do not.
    - *See:* decision 1; choices 102, 112, 115; design principles.
- **`TemporalGraph.m`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.m -> int`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. m counted a contact of an undirected graph once, `num_events` counts its two stored events.
    - *Changes without an error:* The old name fails, but on an undirected graph `num_events` is twice the old `m`, because it counts both stored events of a contact.
    - *See:* decision 1; choices 4, 118.
- **`TemporalGraph.edges`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.edges -> list`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It listed the node pairs of all events, with repetitions.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.degrees`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.degrees(mode='in', edge_attr=None, return_tensor=False) -> Union[Dict[str, float], torch.Tensor]`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. `t.to_time_aggregated_graph().degrees(edge_attr="edge_count")` gives the same numbers.
    - *See:* decision 1; choices 4, 118.
- **`TemporalGraph.in_degrees`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.in_degrees -> Dict[str, float]`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It counted events.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.out_degrees`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.out_degrees -> Dict[str, float]`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It counted events.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.sparse_adj_matrix`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.sparse_adj_matrix(edge_attr=None) -> Any`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It counted events.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.laplacian`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.laplacian(normalization=None, edge_attr=None) -> Any`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It counted events.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.transition_probabilities`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.transition_probabilities(edge_attr=None) -> torch.Tensor`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. The old result had one value per event, the replacement has one per node pair.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.to_weighted_graph`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.to_weighted_graph() -> Graph`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. The count is now in `edge_count`.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.from_edge_index`** (removed, pull request 1.1, proposed)
    - In 0.3.2: `TemporalGraph.from_edge_index(edge_index, mapping=None, num_nodes=None) -> Graph`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It returned a static `Graph`. No temporal version is added, because the constructor takes the tensors. The alternative is a temporal version: `TemporalGraph.from_edge_index(edge_index, edge_time, *, mapping=None, num_nodes=None, directed=True, multi_edges=None)`.
    - *See:* decision 1; choices 4, 105.
- **`TemporalGraph.successors`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.successors(node) -> list`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It already crashes with an `AttributeError` today.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.predecessors`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.predecessors(node) -> list`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It already crashes with an `AttributeError` today.
    - *See:* decision 1; choice 4.
- **`TemporalGraph.is_edge`** (removed, pull request 1.1)
    - In 0.3.2: `TemporalGraph.is_edge(v, w) -> bool`.
    - Inherited from `Graph` today; accessing it raises an `AttributeError`. It already crashes with an `AttributeError` today.
    - *See:* decision 1; choice 4.

## `pathpyG.core.event_graph`

```python
class EventGraph:  # pull request 2.2
    # changed, pull request 2.2
    def __init__(
        data: Data,
        delta: int | float,
        *,
        first_order_mapping: IndexMap | None = None,
        n_first_order: int | None = None,
    ) -> None: ...
    @classmethod
    def from_temporal_graph(graph: TemporalGraph, *, delta: int | float = 1) -> Self: ...  # changed, pull request 2.2
    # new, pull request 4.1
    @classmethod
    def from_dataframe(
        edges: pd.DataFrame,
        delta: int | float,
        *,
        nodes: pd.DataFrame | None = None,
        source_col: str = "source",
        target_col: str = "target",
        node_col: str = "node",
        first_order_mapping: IndexMap | None = None,
        device: torch.device | str | None = None,
    ) -> Self: ...
    # new, pull request 4.1
    def to_dataframe(
        *,
        source_col: str = "source",
        target_col: str = "target",
        node_col: str = "node",
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...
    @staticmethod
    def build_edge_index(graph: TemporalGraph, *, delta: int | float = 1) -> torch.Tensor: ...  # changed, pull request 2.4
    @staticmethod
    def lift_attrs(graph: TemporalGraph) -> dict[str, Any]: ...  # changed, pull request 1.2
    def edge_delta_map() -> dict[tuple[int, int], int | float]: ...
    def event_time(idx: int) -> int | float: ...  # changed, pull request 5.2
    def reduce_delta(*, decrement: int | float = 1) -> EventGraph: ...  # changed, pull request 5.2
    def shortest_paths() -> tuple[torch.Tensor, torch.Tensor]: ...  # changed, pull request 3.2
    def to(device: torch.device | str) -> Self: ...
    def to_temporal_graph() -> TemporalGraph: ...  # pull request 1.2
    def __len__() -> int: ...
    num_events: int  # property
    n_first_order: int  # property
    first_order_mapping: IndexMap  # pull request 2.1
    delta: int | float
    start_time: int | float  # property
    end_time: int | float  # property
    mapping: IndexMap  # changed, pull request 2.2
    # removed: EventGraph.from_edge_list(edge_list, is_undirected=False, mapping=None, device=None)  (pull request 1.3)
    # removed: EventGraph.from_edge_index(edge_index, mapping=None, num_nodes=None)  (pull request 1.3)
    # removed: EventGraph.to_undirected()  (pull request 1.3)
    # removed: EventGraph.to_weighted_graph()  (pull request 1.4)
```

- **`EventGraph`** (pull request 2.2). Still a subclass of `Graph`, always directed, never a multigraph; there is no `directed=` or `multi_edges=`. `n` is the number of events (as `num_events` and `len()`), `m` the number of pairs of events in which the second can continue the first, `edges` are these pairs, and degrees count possible continuations. Node IDs are tuples `(u, v, t)` of first-order IDs and time. *See:* decisions 1, 3; choice 109.
- **`EventGraph.__init__`** (changed, pull request 2.2, proposed)
    - In 0.3.2: `EventGraph.__init__(data, delta, first_order_mapping=None, n_first_order=None, mapping=None) -> None`.
    - `mapping=` is removed: the IDs `(u, v, t)` are derived from `node_sequence`, `node_time` and `first_order_mapping`. Passing it raises a `TypeError`. Two nodes with the same `(u, v, t)` raise a `ValueError`. An attribute with one value per edge needs the prefix `edge_`, as in `Graph(...)`.
    - *Changes without an error:* Without `mapping=` the nodes were numbered 0..n-1; they are now tuples `(u, v, t)`.
    - *See:* decision 3; choices 7, 129, 210; design principles.
- **`EventGraph.from_temporal_graph`** (changed, pull request 2.2)
    - In 0.3.2: `EventGraph.from_temporal_graph(temporal_graph, delta=1) -> 'EventGraph'`.
    - Exact duplicate events raise an error that counts them. The event graph of an undirected temporal graph has one node per stored direction. The keyword-only `delta` comes with pull request 2.4. The error names `TemporalGraph.to_simple_graph()` as the way out.
    - *Changes without an error:* The node IDs are tuples `('a', 'b', 1)` instead of texts `'a->b@1'`. Looking up an old text raises a `KeyError`, but comparisons such as `'a->b@1'` in `eg.nodes` are just `False`.
    - *See:* decision 3; choices 7, 123; design principles.
- **`EventGraph.from_dataframe`** (new, pull request 4.1, proposed)
    - The IDs are read from one column per part (`source_u`, `source_v`, `source_t` and so on) or from one column of tuples named `source`; finding both raises an error. `source_col`, `target_col` and `node_col` are the common beginning of these names. Times must be numbers.
    - `delta` is required, as in the constructor, because the tables do not contain it. `edge_delta` is always computed again.
    - `first_order_mapping` adds first-order nodes without events; the alternative is to leave it out and lose them.
    - A column whose final name is reserved raises a `ValueError` that names it and asks to rename or drop it: `edge_index` (from a column `index`, as `df.reset_index()` creates), `node_sequence` and `node_time`.
    - `nodes` is keyword-only, and a pair of tables as first argument raises a `TypeError`, as in `Graph.from_dataframe()`.
    - *See:* decisions 3, 8; choices 11, 404, 406, 407.
- **`EventGraph.to_dataframe`** (new, pull request 4.1, proposed). Returns `(edges, nodes)` with one column per part of an ID. `node_time` and `node_sequence` are left out because the columns `node_u`, `node_v` and `node_t` hold them. `delta` is not stored in the tables. The alternative is one column of tuples, which does not survive a CSV file. Attributes without a prefix give a warning, as in `Graph.to_dataframe()`. *See:* decision 8; choices 11, 306, 405, 406.
- **`EventGraph.build_edge_index`** (changed, pull request 2.4, proposed)
    - In 0.3.2: `EventGraph.build_edge_index(temporal_graph, delta=1)`.
    - Computes the edges of an event graph. Proposed: private from pull request 5.2, because `EventGraph.from_temporal_graph(t, delta=2).data.edge_index` gives the same tensor. The tutorials that call it change. The alternative is to keep it public.
    - *See:* decision 10; choice 513; design principles.
- **`EventGraph.lift_attrs`** (changed, pull request 1.2, proposed)
    - In 0.3.2: `EventGraph.lift_attrs(temporal_graph) -> dict[str, Any]`.
    - Copies the attributes of a temporal graph to its event graph, without `edge_time`. Proposed: private from pull request 5.2, because it is one step of `from_temporal_graph()`. The alternative is to keep it public.
    - *See:* decision 10; K3; choice 513; design principles.
- **`EventGraph.edge_delta_map`** (proposed). A dictionary from pairs of node indices to time differences. Proposed: private from pull request 5.2, because `eg["edge_delta", u, v]` gives the same values. The alternative is to keep it public. *See:* decision 10; choice 513.
- **`EventGraph.event_time`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `EventGraph.event_time(i) -> int`.
    - Takes the index of an event. The time is also the third part of its ID. `i` becomes `idx`, the word that `IndexMap.to_id()` and `HigherOrderGraph.node_id()` use for an index; the alternative is to keep `i`.
    - *See:* choice 222; design principles.
- **`EventGraph.reduce_delta`** (changed, pull request 5.2)
    - In 0.3.2: `EventGraph.reduce_delta(decrement=1) -> 'EventGraph'`.
    - Returns a new event graph with the window `delta - decrement`.
    - *See:* design principles.
- **`EventGraph.shortest_paths`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `EventGraph.shortest_paths() -> Tuple[np.ndarray, np.ndarray]`.
    - Distances between first-order nodes with inf, predecessors with -1 where none exists and on the diagonal, now as tensors on the device of the graph. Computed on the CPU. The same matrices as `temporal_shortest_paths()`; the alternative for the diagonal is the node itself, as today.
    - *Changes without an error:* The diagonal of the predecessor matrix is -1 instead of the node itself. All other values are equal, but the containers are tensors, so for example `dist[0, 1]` is a tensor and not a number.
    - *See:* choices 10, 319.
- **`EventGraph.to`**. Extends `BaseGraph.to()` by the underlying temporal graph. *See:* decision 1.
- **`EventGraph.to_temporal_graph`** (pull request 1.2). The time stamps are in `edge_time`. An event graph made by `from_temporal_graph` returns its temporal graph with its directedness. If the graph was built from tensors or tables, the temporal graph is rebuilt and is directed. *See:* decision 1; K3.
- **`EventGraph.__len__`**. Number of events, equal to n and `num_events`.
- **`EventGraph.num_events`**. Number of events, equal to n. The same word as on `TemporalGraph`. *See:* choices 4, 109.
- **`EventGraph.n_first_order`**. Number of first-order nodes.
- **`EventGraph.first_order_mapping`** (pull request 2.1). Always present. Without given IDs it holds 0..n-1. *See:* decision 3.
- **`EventGraph.delta`**. The time window the graph was built with.
- **`EventGraph.start_time`**. Time stamp of the first event.
- **`EventGraph.end_time`**. Time stamp of the last event.
- **`EventGraph.mapping`** (changed, pull request 2.2, proposed). Inherited from `Graph`; now derived from the tensors, with tuples as IDs, and read-only. Assigning to it raises an `AttributeError`. The alternative is to allow an assignment, which would contradict the tensors. *See:* decision 3; choice 212.
- **`EventGraph.from_edge_list`** (removed, pull request 1.3, proposed)
    - In 0.3.2: `EventGraph.from_edge_list(edge_list, is_undirected=False, mapping=None, device=None) -> Graph`.
    - Inherited from `Graph` today, where it returns a plain static graph. It now raises a `TypeError` that names the right constructor. The alternative is a `NotImplementedError`.
    - *See:* decisions 1, 2; choice 113.
- **`EventGraph.from_edge_index`** (removed, pull request 1.3, proposed)
    - In 0.3.2: `EventGraph.from_edge_index(edge_index, mapping=None, num_nodes=None) -> Graph`.
    - Inherited from `Graph` today, where it returns a plain static graph. It now raises a `TypeError` that names the right constructor. The alternative is a `NotImplementedError`.
    - *See:* decisions 1, 2; choice 113.
- **`EventGraph.to_undirected`** (removed, pull request 1.3, proposed)
    - In 0.3.2: `EventGraph.to_undirected() -> Graph`.
    - Inherited from `Graph` today. An event graph is always directed, so this raises a `TypeError`. The alternative is to keep returning a plain undirected `Graph`.
    - *See:* decisions 1, 2; choice 113.
- **`EventGraph.to_weighted_graph`** (removed, pull request 1.4, proposed)
    - In 0.3.2: `EventGraph.to_weighted_graph() -> Graph`.
    - Inherited from `Graph` today. Its replacement `to_simple_graph()` raises a `TypeError` here, because an event graph has no parallel edges. The alternative is to return a plain `Graph`.
    - *See:* decisions 1, 2; choice 113.

## `pathpyG.core.higher_order_graph`

```python
class HigherOrderGraph:  # pull request 2.2
    # changed, pull request 2.2
    def __init__(
        data: Data,
        *,
        order: int | None = None,
        first_order_mapping: IndexMap | None = None,
        n_first_order: int | None = None,
    ) -> None: ...
    @classmethod
    def from_graph(graph: Graph, *, weight: str | None = None) -> Self: ...  # changed, pull request 2.4
    # changed, pull request 2.4
    @classmethod
    def from_temporal_graph(
        graph: TemporalGraph,
        *,
        delta: int | float = 1,
        order: int = 1,
        weight: str | None = None,
    ) -> Self: ...
    # changed, pull request 2.4
    @classmethod
    def from_event_graph(
        graph: EventGraph,
        *,
        order: int = 2,
        weight: str | None = None,
    ) -> Self: ...
    @classmethod
    def from_path_data(paths: PathData, *, order: int = 1) -> Self: ...  # changed, pull request 2.4
    # changed, pull request 2.4
    @classmethod
    def from_node_weights(
        node_weight: torch.Tensor,
        *,
        first_order_mapping: IndexMap | None = None,
    ) -> Self: ...
    # changed, pull request 2.4
    @classmethod
    def aggregate(
        edge_index: torch.Tensor,
        node_sequence: torch.Tensor,
        *,
        first_order_mapping: IndexMap | None = None,
        edge_weight: torch.Tensor | None = None,
        edge_attrs: dict[str, torch.Tensor] | None = None,
        n_first_order: int | None = None,
        reduce: Literal["sum", "mean", "min", "max", "mul"] = "sum",
    ) -> Self: ...
    # new, pull request 4.1
    @classmethod
    def from_dataframe(
        edges: pd.DataFrame,
        *,
        nodes: pd.DataFrame | None = None,
        source_col: str = "source",
        target_col: str = "target",
        node_col: str = "node",
        weight_col: str | None = "edge_weight",
        first_order_mapping: IndexMap | None = None,
        device: torch.device | str | None = None,
    ) -> Self: ...
    # new, pull request 4.1
    def to_dataframe(
        *,
        source_col: str = "source",
        target_col: str = "target",
        node_col: str = "node",
        weight_col: str = "edge_weight",
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...
    def to_first_order(*, projection: Literal["last", "first"] = "last") -> Graph: ...  # changed, pull request 2.4
    # removed: HigherOrderGraph.bipartite_edge_index(first_order_graph=None, mapping='last', device=None)  (pull request 4.4)
    def node_id(idx: int) -> tuple: ...  # changed, pull request 2.2
    # changed, pull request 1.3
    def __add__(
        other: HigherOrderGraph,
        *,
        reduce: Literal["sum", "mean", "min", "max", "mul"] = "sum",
    ) -> HigherOrderGraph: ...
    def to(device: torch.device | str) -> Self: ...
    order: int  # property
    n_first_order: int  # property
    first_order_mapping: IndexMap  # pull request 2.1
    mapping: IndexMap  # changed, pull request 2.2
    # removed: HigherOrderGraph.from_edge_list(edge_list, is_undirected=False, mapping=None, device=None)  (pull request 1.3)
    # removed: HigherOrderGraph.from_edge_index(edge_index, mapping=None, num_nodes=None)  (pull request 1.3)
    # removed: HigherOrderGraph.to_undirected()  (pull request 1.3)
    # removed: HigherOrderGraph.to_weighted_graph()  (pull request 1.4)
```

- **`HigherOrderGraph`** (pull request 2.2). Still a subclass of `Graph`, always directed; there is no `directed=` or `multi_edges=`. `n` is the number of distinct paths of k nodes, `m` the number of distinct transitions between them (for order 0 the number of first-order nodes), `edges` are pairs of tuples, and degrees count distinct transitions unless `edge_attr="edge_weight"` is given. `edge_weight` keeps its meaning here: how often a path was observed. Every node is a tuple, also for order 1: `("a",)`. *See:* decisions 1, 3; choices 109, 236.
- **`HigherOrderGraph.__init__`** (changed, pull request 2.2, proposed)
    - In 0.3.2: `HigherOrderGraph.__init__(data, order=None, first_order_mapping=None, n_first_order=None, mapping=None) -> None`.
    - `mapping=` is removed: the IDs are derived from `node_sequence` and `first_order_mapping`. Passing it raises a `TypeError`. For order 1 the plain IDs go to `first_order_mapping`. Two nodes with the same node sequence raise a `ValueError`. An attribute with one value per edge needs the prefix `edge_`, as in `Graph(...)`.
    - *Changes without an error:* Without `mapping=` the nodes of orders above 1 were numbered 0..n-1; they are now tuples of first-order IDs.
    - *See:* decision 3; choices 129, 210; design principles.
- **`HigherOrderGraph.from_graph`** (changed, pull request 2.4)
    - In 0.3.2: `HigherOrderGraph.from_graph(g, weight='edge_weight') -> HigherOrderGraph`.
    - Parallel edges are merged and counted. `weight` is the number of observations of each edge and becomes `edge_weight`; in the models of a temporal graph it does not (choice 8). An unknown name raises a `KeyError`; today it counts every edge once. For an aggregated temporal graph pass `weight="edge_count"`. The node IDs are `("a",)` (pull request 2.2). An undirected graph contributes both directions.
    - *Changes without an error:* If the graph has an `edge_weight`, it is no longer used unless asked for: every edge counts once, and transition probabilities and likelihoods change. The node IDs are tuples (pull request 2.2).
    - *See:* K7; choice 8; design principles.
- **`HigherOrderGraph.from_temporal_graph`** (changed, pull request 2.4)
    - In 0.3.2: `HigherOrderGraph.from_temporal_graph(g, order=1, delta=1, weight='edge_weight') -> HigherOrderGraph`.
    - `weight` reaches only `edge_num_paths`, which is then the sum over the paths of the product of their event weights; `edge_weight` always counts unweighted paths. An unknown weight name raises a `KeyError`. With `order` and `delta` given by name, the different order of arguments in the two model classes no longer matters.
    - *Changes without an error:*
        - If the temporal graph has an attribute `edge_weight`, `edge_num_paths` (today `edge_num_walks`) no longer contains it unless asked for.
        - With an explicit `weight="edge_weight"` and order 2 or more, `edge_num_paths` is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events. A single path of events with weights 5 and 2 gives 5 today and 10 in 0.3.3.
        - The nodes of order 1 are tuples (pull request 2.2).
    - *See:* K7; choices 8, 224; design principles.
- **`HigherOrderGraph.from_event_graph`** (changed, pull request 2.4, proposed)
    - In 0.3.2: `HigherOrderGraph.from_event_graph(eg, order=2) -> HigherOrderGraph`.
    - `weight` names an attribute of the events under its name in the temporal graph, for example `edge_weight`, so that the call reads like `from_temporal_graph`. The alternative is its name in the event graph, `node_weight`. It reaches only `edge_num_paths`, which is then the sum over the paths of the product of their event weights. The default `order=2` stays, although `from_temporal_graph` and `from_path_data` have 1; the alternative is 1 everywhere, which would change calls without order silently. `MultiOrderModel.from_event_graph` has the same question with `max_order`.
    - *Changes without an error:* If the temporal graph behind the event graph has an `edge_weight`, `edge_num_paths` no longer contains it unless asked for. With an explicit `weight="edge_weight"`, `edge_num_paths` is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events.
    - *See:* K7; choices 8, 227, 229; design principles.
- **`HigherOrderGraph.from_path_data`** (changed, pull request 2.4)
    - In 0.3.2: `HigherOrderGraph.from_path_data(path_data, order=1) -> HigherOrderGraph`.
    - The weights of the paths are always used: they are the observation counts. The nodes of order 1 are tuples. The weights are float64.
    - *Changes without an error:* For order 1 the node IDs are `("a",)` instead of `"a"` (pull request 2.2). The edge weights are float64 instead of float32, so weights above 2^24 are exact, and code that mixes them with float32 tensors gets float64.
    - *See:* design principles.
- **`HigherOrderGraph.from_node_weights`** (changed, pull request 2.4)
    - In 0.3.2: `HigherOrderGraph.from_node_weights(node_weight, first_order_mapping=None) -> HigherOrderGraph`.
    - Builds the graph of order 0.
    - *See:* design principles.
- **`HigherOrderGraph.aggregate`** (changed, pull request 2.4, proposed)
    - In 0.3.2: `HigherOrderGraph.aggregate(edge_index, node_sequence, first_order_mapping=None, edge_weight=None, edge_attrs=None, n_first_order=None, aggr='sum') -> HigherOrderGraph`.
    - Builds a graph from tensors with repeated paths. It stays public, because two tutorials use it. `edge_attrs` holds tensors here, not rules. `aggr` becomes `reduce`, the word of `Graph.__add__`; the alternative is to keep `aggr`. The names in `edge_attrs` need the prefix `edge_`, as in `Graph(...)`.
    - *Changes without an error:* For order 1 the node IDs are `("a",)` instead of `"a"` (pull request 2.2).
    - *See:* decision 10; choices 129, 230, 513; design principles.
- **`HigherOrderGraph.from_dataframe`** (new, pull request 4.1, proposed)
    - The IDs are read from one column per part (`source_0`, `source_1`) or from one column of tuples named `source`; the order follows from the number of parts. Order 0 is not read from tables.
    - `weight_col` names the column with the path counts. If it is missing, a `KeyError` says that `weight_col=None` counts every row once; this is the rule of `PathData.from_dataframe()`. The default is `edge_weight`, because `to_dataframe()` writes that name, and because `edge_weight` is the path count in this class (K7). It is the one graph class where a column is read as a weight; the alternative is `None` as the default.
    - Repeated rows raise a `ValueError`, because a De Bruijn graph has each transition once; the alternative is to add up their weights.
    - `first_order_mapping` adds first-order nodes that no path visits.
    - A column whose final name is reserved raises a `ValueError` that names it and asks to rename or drop it: `edge_index` (from a column `index`, as `df.reset_index()` creates), `node_sequence`, and a column `weight` or `edge_weight` that is not the chosen `weight_col`.
    - `nodes` is keyword-only, and a pair of tables as first argument raises a `TypeError`, as in `Graph.from_dataframe()`.
    - *See:* decisions 3, 8; K7; choices 11, 404, 406, 407.
- **`HigherOrderGraph.to_dataframe`** (new, pull request 4.1, proposed). Returns `(edges, nodes)` with one column per part of an ID. Order 0 raises a `ValueError`, because its only node `()` has no parts; the alternative is a tuple column just for that order. `weight_col` is the name of the column with the path counts. Attributes without a prefix give a warning, as in `Graph.to_dataframe()`. *See:* decision 8; choices 11, 306, 405, 406.
- **`HigherOrderGraph.to_first_order`** (changed, pull request 2.4, proposed)
    - In 0.3.2: `HigherOrderGraph.to_first_order(mode='last') -> Graph`.
    - `mode` is renamed to `projection`, the word of `to_hetero_data(projection="last")`, because `mode` means `"in"`, `"out"` or `"total"` for degrees; the alternative is to keep `mode`. The weights are still written to `edge_weight`. The value `"both"` of `to_hetero_data()` has no meaning here and raises a `ValueError`.
    - *See:* choices 225, 228; design principles.
- **`HigherOrderGraph.bipartite_edge_index`** (removed, pull request 4.4)
    - In 0.3.2: `HigherOrderGraph.bipartite_edge_index(first_order_graph=None, mapping='last', device=None) -> torch.Tensor`.
    - The projection is an edge type of `MultiOrderModel.to_hetero_data()`.
    - *See:* decisions 7, 10.
- **`HigherOrderGraph.node_id`** (changed, pull request 2.2, proposed)
    - In 0.3.2: `HigherOrderGraph.node_id(idx) -> Union[str, int, tuple]`.
    - Returns the ID of a node index. Proposed: private from pull request 5.2, because `h.mapping.to_id(idx)` does the same. The alternative is to keep it public.
    - *Changes without an error:* For order 1 it returns the tuple `("a",)` instead of the plain ID `"a"`.
    - *See:* decisions 3, 10; choice 513.
- **`HigherOrderGraph.__add__`** (changed, pull request 1.3)
    - In 0.3.2: `HigherOrderGraph.__add__(other, reduce='sum') -> HigherOrderGraph`.
    - The weights of shared edges are always added; `reduce` applies to the other attributes.
    - *See:* design principles.
- **`HigherOrderGraph.to`**. Works as on every graph class. *See:* decision 1.
- **`HigherOrderGraph.order`**. Number of first-order nodes in each path. Exists on `HigherOrderGraph` only.
- **`HigherOrderGraph.n_first_order`**. Number of first-order nodes, including those no path visits.
- **`HigherOrderGraph.first_order_mapping`** (pull request 2.1). Always present, also without given IDs. The plain IDs of an order-1 graph are found here. *See:* decision 3.
- **`HigherOrderGraph.mapping`** (changed, pull request 2.2, proposed)
    - Inherited from `Graph`; now derived from `node_sequence`, with tuples as IDs for every order, and read-only. Assigning to it raises an `AttributeError`. The alternative is to allow an assignment, which would contradict the tensors.
    - *Changes without an error:* For order 1, IDs taken from `h1.mapping` or `h1.nodes` and the keys of `h1.degrees()` are `("a",)` instead of `"a"`, so comparing them with the first-order graph finds no match.
    - *See:* decision 3; K6; choice 212.
- **`HigherOrderGraph.from_edge_list`** (removed, pull request 1.3, proposed)
    - In 0.3.2: `HigherOrderGraph.from_edge_list(edge_list, is_undirected=False, mapping=None, device=None) -> Graph`.
    - Inherited from `Graph` today, where it returns a plain static graph. It now raises a `TypeError` that names the right constructor. The alternative is a `NotImplementedError`.
    - *See:* decisions 1, 2; choice 113.
- **`HigherOrderGraph.from_edge_index`** (removed, pull request 1.3, proposed)
    - In 0.3.2: `HigherOrderGraph.from_edge_index(edge_index, mapping=None, num_nodes=None) -> Graph`.
    - Inherited from `Graph` today, where it returns a plain static graph. It now raises a `TypeError` that names the right constructor. The alternative is a `NotImplementedError`.
    - *See:* decisions 1, 2; choice 113.
- **`HigherOrderGraph.to_undirected`** (removed, pull request 1.3, proposed)
    - In 0.3.2: `HigherOrderGraph.to_undirected() -> Graph`.
    - Inherited from `Graph` today. A higher-order graph is always directed, so this raises a `TypeError`. The alternative is to keep returning a plain undirected `Graph`.
    - *See:* decisions 1, 2; choice 113.
- **`HigherOrderGraph.to_weighted_graph`** (removed, pull request 1.4, proposed)
    - In 0.3.2: `HigherOrderGraph.to_weighted_graph() -> Graph`.
    - Inherited from `Graph` today. Its replacement `to_simple_graph()` raises a `TypeError` here, because repeated paths are already merged into `edge_weight`. The alternative is to return a plain `Graph`.
    - *See:* decisions 1, 2; choice 113.

## `pathpyG.core.index_map`

```python
class IndexMap:  # pull request 2.1
    def __init__(node_ids: Iterable[Hashable] | None = None) -> None: ...  # changed, pull request 2.1
    def add_id(node_id: Hashable) -> None: ...  # changed, pull request 2.1
    def add_ids(node_ids: Iterable[Hashable]) -> None: ...  # changed, pull request 2.1
    num_ids: int  # property, changed, pull request 2.1
    def to_id(idx: int) -> Hashable: ...  # changed, pull request 2.1
    def to_ids(idxs: Sequence[int] | np.ndarray | torch.Tensor) -> np.ndarray: ...  # changed, pull request 2.1
    def to_idx(node: Hashable) -> int: ...  # changed, pull request 2.1
    # changed, pull request 2.1
    def to_idxs(
        nodes: Sequence | np.ndarray | torch.Tensor,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor: ...
    has_ids: bool  # property, changed, pull request 2.2
    has_tuple_ids: bool  # property, changed, pull request 2.2
    _node_ids: Any  # private, pull request 2.1
    _id_to_idx: Any  # private, pull request 2.1
    _id_shape: Any  # private, pull request 2.1
    def __len__() -> int: ...  # new, pull request 2.1
    def __contains__(node: object) -> bool: ...  # new, pull request 2.1
    def __eq__(other: object) -> bool: ...  # new, pull request 2.1
    def __iter__() -> Iterator[Hashable]: ...  # new, pull request 2.1
```

- **`IndexMap`** (pull request 2.1). The name stays, the contract changes: a map always has IDs. The identity mode, in which an unknown ID passed through as if it were an index, is gone. The IDs 0..n-1 of a graph without given IDs are held without a dictionary. All IDs of a map have one type. The notes on the methods say what this means for each call. *See:* decision 3; choices 6, 222.
- **`IndexMap.__init__`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `IndexMap.__init__(node_ids=None) -> None`.
    - `node_ids` stays positional although it has a default, because the list of IDs is the main input. A range such as `range(5)` is stored without a dictionary; this is how the default IDs 0..n-1 are written, and no further argument is needed for them. `IndexMap()` is an empty map to which `add_ids` can add. Mixed types and `None` raise a `TypeError`, NaN and duplicates a `ValueError`; numpy scalars are converted to Python values first. An empty list is allowed. The alternative is to make `node_ids` keyword-only like every other argument with a default.
    - *See:* decision 3; choices 6, 206, 208.
- **`IndexMap.add_id`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `IndexMap.add_id(node_id) -> None`.
    - An ID of another type than the existing ones raises a `TypeError`; a duplicate raises a `ValueError` as today. A list is no longer accepted in place of a tuple, because a list is not hashable. On the derived map of an `EventGraph` or a `HigherOrderGraph` the call raises a `TypeError`, because the IDs come from the tensors. On a map that a `Graph` or `TemporalGraph` uses it raises a `TypeError` too, because the map would then have more IDs than the graph has nodes: a graph locks its map. The alternative is a warning in the documentation. A `PathData` does not lock the map it is given, but a map that already belongs to a graph stays locked there, too.
    - *See:* decision 3; choices 6, 207.
- **`IndexMap.add_ids`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `IndexMap.add_ids(node_ids) -> None`.
    - The same type check as in the constructor. Several tuple IDs are given as a list of tuples; a two-dimensional array, which today stands for tuple IDs, raises a `TypeError`. On the derived map of an `EventGraph` or a `HigherOrderGraph` the call raises a `TypeError`, because the IDs come from the tensors. On a map that a `Graph` or `TemporalGraph` uses it raises a `TypeError` too, because the map would then have more IDs than the graph has nodes: a graph locks its map. The alternative is a warning in the documentation. A `PathData` does not lock the map it is given, but a map that already belongs to a graph stays locked there, too.
    - *See:* decision 3; choices 6, 207.
- **`IndexMap.num_ids`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `IndexMap.num_ids() -> int`.
    - The method becomes a property, so that it reads like `num_paths` and `num_events`; `len(mapping)` gives the same number. A call with parentheses raises a `TypeError`. For a graph without given IDs the value is the number of nodes, where it is 0 today. The alternatives are: keep it a method, or remove it because `len()` is enough.
    - *See:* decision 3; choice 204; design principles.
- **`IndexMap.to_id`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `IndexMap.to_id(idx) -> Union[int, str, tuple]`.
    - Returns a native Python value, for example int instead of `numpy.int64`; a composite node comes back as a tuple. An index outside 0..n-1 raises an `IndexError`, also a negative one. Today a map without IDs returns any index unchanged, and -1 gives the last ID, which turns the "no predecessor" mark of a predecessor matrix into a real node. The alternative is to allow negative indices as Python lists do.
    - *Changes without an error:* On integer and float IDs the value is a Python number instead of a numpy scalar. It compares equal, but numpy methods such as `.item()` are missing.
    - *See:* decision 3; choices 6, 201, 203.
- **`IndexMap.to_ids`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `IndexMap.to_ids(idxs) -> np.ndarray`.
    - Returns an array of dtype object with the shape of `idxs`. Its entries are native Python values, and a tuple ID is one entry. An index outside 0 to n-1 raises an `IndexError`, also a negative one. The alternative is typed arrays for text and numbers, whose entries are numpy scalars.
    - *Changes without an error:* With tuple IDs the result loses its last axis: `ids[0, 1]` used to be a component and now raises an `IndexError`, but `ids[0]`, `len(ids.shape)` and `.tolist()` return something else without an error (tuples instead of lists). With a map without IDs the input object itself came back, so a list compared as a list and a tensor stayed a tensor; both are arrays now.
    - *See:* decision 3; choices 201, 202, 203.
- **`IndexMap.to_idx`** (changed, pull request 2.1)
    - In 0.3.2: `IndexMap.to_idx(node) -> int | tuple[int]`.
    - An unknown ID raises a `KeyError` that names it, also on a graph without given IDs, where the argument was returned unchanged until now. The types must match: 1.0 and `True` are not found in a map of integers. A composite node is looked up by its tuple; a list in its place raises a `TypeError`. In this class node is the ID of an existing node, as in `Graph.successors(node)`, and `node_id` or `node_ids` are IDs that are added to a map.
    - *See:* decision 3; choice 6.
- **`IndexMap.to_idxs`** (changed, pull request 2.1)
    - In 0.3.2: `IndexMap.to_idxs(nodes, device=None) -> torch.Tensor`.
    - Always returns an int64 tensor, also for an empty input. An unknown ID raises a `KeyError` that names it. In a map of tuple IDs a tuple is one ID, and lists and arrays only give the shape; in every other map tuples and lists both give the shape, as today. A two-dimensional array or a list of lists in place of tuple IDs therefore raises a `KeyError`.
    - *See:* decision 3; choice 6; design principles.
- **`IndexMap.has_ids`** (changed, pull request 2.2, proposed)
    - It stays because plots label nodes by default only with IDs the user gave. It now means: `False` for the generated IDs 0..n-1, `True` for IDs that were given. For derived tuple IDs it follows the first-order IDs. The alternative is to make it private, because every map now has IDs and the old name can mislead.
    - *Changes without an error:* For a higher-order graph over nodes without given IDs, `mapping.has_ids` was `True`, because the tuples counted as IDs, and is `False` now. The same holds for an event graph over such nodes.
    - *See:* decision 3; choice 211.
- **`IndexMap.has_tuple_ids`** (changed, pull request 2.2)
    - It says only that the IDs are tuples. It does not say that the graph is of higher order, because tuples are allowed as first-order IDs; the class of the graph decides that.
    - *Changes without an error:* `True` for layer 1 of a model and for every other `HigherOrderGraph` of order 1, and for event graphs; both are `False` today.
    - *See:* decision 3.
- **`IndexMap._node_ids`** (private, pull request 2.1)
    - In 0.3.2: `IndexMap.node_ids -> np.ndarray | None`.
    - Reading the old name raises an `AttributeError`. The new class may store the IDs in another form, so the private name can still change.
    - *Changes without an error:* Reading fails, but an assignment to the old name can create an unused attribute without an error.
    - *See:* decision 3; K1; choice 205.
- **`IndexMap._id_to_idx`** (private, pull request 2.1)
    - In 0.3.2: `IndexMap.id_to_idx -> dict`.
    - Reading the old name raises an `AttributeError`. The new class may store the IDs in another form, so the private name can still change.
    - *Changes without an error:* Reading fails, but an assignment to the old name can create an unused attribute without an error.
    - *See:* decision 3; K1.
- **`IndexMap._id_shape`** (private, pull request 2.1)
    - In 0.3.2: `IndexMap.id_shape -> tuple`.
    - Reading the old name raises an `AttributeError`. The new class may store the IDs in another form, so the private name can still change.
    - *Changes without an error:* Reading fails, but an assignment to the old name can create an unused attribute without an error.
    - *See:* decision 3; K1.
- **`IndexMap.__len__`** (new, pull request 2.1)
    - Number of IDs.
    - *Changes without an error:* An empty map is now false in a condition: `if mapping:` was always true for an `IndexMap` object. Write `if mapping is not None:`.
    - *See:* decision 3.
- **`IndexMap.__contains__`** (new, pull request 2.1). Written as `"a" in mapping`. Uses the same strict types as `to_idx`: 1.0 is not in a map of integers. *See:* decision 3.
- **`IndexMap.__eq__`** (new, pull request 2.1)
    - `True` if both maps have the same IDs in the same order. A map given as [0, 1, 2] equals the generated map for three nodes. Because a map can change, it is no longer hashable and cannot be a dictionary key.
    - *Changes without an error:* `mapping_1 == mapping_2` compared object identity until now and was `False` for two maps with equal IDs; it is `True` now.
    - *See:* decision 3.
- **`IndexMap.__iter__`** (new, pull request 2.1, proposed). Yields the IDs in index order, so `list(mapping)` gives all IDs. The alternative is `mapping.to_ids(range(len(mapping)))`. *See:* decision 3; K1; choice 205.

## `pathpyG.core.path_data`

```python
class PathData:  # pull request 2.3
    # changed, pull request 2.3
    def __init__(
        *,
        mapping: IndexMap | None = None,
        device: torch.device | str | None = None,
    ) -> None: ...
    def append_path(node_seq: Sequence[Hashable], *, weight: float = 1.0) -> None: ...  # renamed, pull request 2.3
    # renamed, pull request 2.3
    def append_paths(
        node_seqs: Iterable[Sequence[Hashable]],
        *,
        weights: Sequence[float] | torch.Tensor | None = None,
    ) -> None: ...
    # renamed, pull request 2.3
    @classmethod
    def from_paths(
        node_sequence: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
        num_nodes_per_path: torch.Tensor | None = None,
        mapping: IndexMap | None = None,
    ) -> Self: ...
    def get_path(idx: int) -> tuple: ...  # renamed, pull request 2.3
    def map_node_seq(node_seq: Sequence[int]) -> list: ...
    def to(device: torch.device | str) -> Self: ...  # pull request 2.3
    num_paths: int  # property
    mapping: IndexMap  # pull request 2.1
    data: torch_geometric.data.Data  # pull request 2.3
    data.path_weight: torch.Tensor  # renamed, pull request 2.3
    data.path_num_edges: torch.Tensor  # renamed, pull request 2.3
    data.path_num_nodes: torch.Tensor  # renamed, pull request 2.3
    def __len__() -> int: ...  # new, pull request 2.3
    def __getitem__(idx: int) -> tuple: ...  # new, pull request 2.3
    def __iter__() -> Iterator[tuple]: ...  # new, pull request 2.3
    device: torch.device  # property, new, pull request 2.3
    n: int  # property, new, pull request 2.3
    nodes: list[Hashable]  # property, new, pull request 2.3
    # new, pull request 4.1
    @classmethod
    def from_dataframe(
        paths: pd.DataFrame,
        *,
        nodes: pd.DataFrame | None = None,
        path_id_col: str = "path_id",
        position_col: str = "position",
        node_col: str = "node",
        weight_col: str | None = "weight",
        device: torch.device | str | None = None,
    ) -> Self: ...
    # new, pull request 4.1
    def to_dataframe(
        *,
        path_id_col: str = "path_id",
        position_col: str = "position",
        node_col: str = "node",
        weight_col: str = "weight",
    ) -> tuple[pd.DataFrame, pd.DataFrame]: ...
```

- **`PathData`** (pull request 2.3). Becomes a container with `len()`, indexing, iteration, device and data frames. It does not derive from `BaseGraph`. The documentation defines a path as a sequence of nodes in which nodes and edges may repeat. *See:* decision 6; choices 9, 214.
- **`PathData.__init__`** (changed, pull request 2.3, proposed)
    - In 0.3.2: `PathData.__init__(mapping=None, device=None) -> None`.
    - Without a mapping the nodes are the integers 0 to n-1, where n is one more than the largest integer in the paths, as today. Text IDs without a mapping raise an error that names `mapping=` and `from_dataframe()`. To use the nodes of a model, pass `model.layers[1].first_order_mapping`; `model.layers[1].mapping` holds tuples such as `("a",)`. The alternative is to collect unknown IDs in the order in which they appear; the integer path (5, 3) then has two nodes instead of six.
    - *See:* decisions 3, 6; choice 215; design principles.
- **`PathData.append_path`** (renamed, pull request 2.3)
    - In 0.3.2: `PathData.append_walk(node_seq, weight=1.0) -> None`.
    - `node_seq` holds node IDs. An unknown ID raises a `KeyError` that names it. A tuple is always read as the path, never as one tuple ID.
    - *See:* decision 6; choice 9; design principles.
- **`PathData.append_paths`** (renamed, pull request 2.3, proposed)
    - In 0.3.2: `PathData.append_walks(node_seqs, weights) -> None`.
    - Without `weights` every path gets the weight 1. A different number of paths and weights raises a `ValueError`. The alternative is to keep `weights` as a required second argument.
    - *See:* decision 6; choices 9, 219; design principles.
- **`PathData.from_paths`** (renamed, pull request 2.3)
    - In 0.3.2: `PathData.from_walks(node_sequence, weights=None, num_nodes_per_walk=None, mapping=None) -> PathData`.
    - Takes node indices, not IDs, as today; `append_paths` takes IDs.
    - *See:* decision 6; choice 9; design principles.
- **`PathData.get_path`** (renamed, pull request 2.3, proposed)
    - In 0.3.2: `PathData.get_walk(i) -> tuple`.
    - Returns the path with the index `idx` as a tuple of node IDs, like `paths[idx]`. Negative numbers count from the end, as today: `get_path(-1)` is the last path. Any other index outside the range raises an `IndexError`. The argument `i` becomes `idx`, as for every index; the alternative is to keep `i`.
    - *See:* decision 6; choices 9, 222.
- **`PathData.map_node_seq`** (proposed). Turns a sequence of node indices into a list of IDs. Proposed: removed in pull request 5.2, because `paths.mapping.to_ids(node_seq).tolist()` does the same. The alternative is to keep it public. *See:* decision 10; choice 511.
- **`PathData.to`** (pull request 2.3). Still moves the object itself and returns it. It also accepts text such as `"cuda"`, like the graph classes.
- **`PathData.num_paths`**. `len(paths)` gives the same number.
- **`PathData.mapping`** (pull request 2.1). Always present, also without given IDs.
- **`PathData.data`** (pull request 2.3). The PyG object with the tensors. Three of its fields are renamed: `path_weight`, `path_num_edges` and `path_num_nodes`. `edge_index`, `node_sequence` and `num_nodes` keep their names. *See:* choice 9.
- **`PathData.data.path_weight`** (renamed, pull request 2.3)
    - In 0.3.2: `PathData.data.dag_weight -> torch.Tensor`.
    - Weight of each path. From pull request 2.4 on it is stored as float64 instead of float32, because float32 rounds weights above 2^24.
    - *Changes without an error:* Reading the old field raises an `AttributeError`. Assigning to it (`paths.data.dag_weight = ...`) stores an extra field that nothing reads, without an error; `"dag_weight" in paths.data` is `False`. Sums of very large weights change, because they are no longer rounded to float32 (pull request 2.4).
    - *See:* choice 9.
- **`PathData.data.path_num_edges`** (renamed, pull request 2.3, proposed)
    - In 0.3.2: `PathData.data.dag_num_edges -> torch.Tensor`.
    - Number of edges of each path. The name matches `path_num_nodes`; the alternative is `path_length`.
    - *Changes without an error:* Reading the old field raises an `AttributeError`. Assigning to it (`paths.data.dag_num_edges = ...`) stores an extra field that nothing reads, without an error; `"dag_num_edges" in paths.data` is `False`.
    - *See:* decision 6; choices 9, 218.
- **`PathData.data.path_num_nodes`** (renamed, pull request 2.3)
    - In 0.3.2: `PathData.data.dag_num_nodes -> torch.Tensor`.
    - Number of nodes of each path.
    - *Changes without an error:* Reading the old field raises an `AttributeError`. Assigning to it (`paths.data.dag_num_nodes = ...`) stores an extra field that nothing reads, without an error; `"dag_num_nodes" in paths.data` is `False`.
    - *See:* decision 6; choices 9, 218.
- **`PathData.__len__`** (new, pull request 2.3)
    - Number of paths.
    - *Changes without an error:* An object without paths is now false in a condition: `if paths:` was always true.
    - *See:* decision 6.
- **`PathData.__getitem__`** (new, pull request 2.3, proposed). `paths[idx]` returns the same as `get_path(idx)`: negative numbers count from the end, so `paths[-1]` is the last path, and any other index outside the range raises an `IndexError`. A slice raises a `TypeError`; the alternative is that a slice returns a `PathData`, which can also be added later. *See:* decision 6; choices 220, 222.
- **`PathData.__iter__`** (new, pull request 2.3, proposed). Yields the paths as tuples of node IDs in the order in which they were added. The weights are in `paths.data.path_weight` in the same order. The alternative is to yield pairs of path and weight. *See:* decision 6; choice 220.
- **`PathData.device`** (new, pull request 2.3). Read-only; `to(device)` changes it. *See:* decision 6.
- **`PathData.n`** (new, pull request 2.3, proposed). Number of nodes, including nodes that no path visits. The alternative is to use `len(paths.mapping)`. *See:* decision 6; choice 223.
- **`PathData.nodes`** (new, pull request 2.3, proposed). All node IDs in index order, as on the graph classes. The alternative is to use `list(paths.mapping)`. *See:* decision 6; choice 223.
- **`PathData.from_dataframe`** (new, pull request 4.1, proposed). The table has one row per visited node. Rows are ordered by `position` within a path, and the paths by the first appearance of their `path_id`. The weight must be the same in all rows of a path. `nodes` lists all node IDs in index order, also those that no path visits; without it the IDs are taken from the table. IDs that `to_dataframe()` has written with one column per part, `node_0`, `node_1` and so on, are read back as tuples. If the weight column is missing, a `KeyError` says that `weight_col=None` gives every path the weight 1. The alternative is `weight_col=None` as the default, which loses the weights when the tables of `to_dataframe()` are read back. *See:* decision 8; choices 11, 401, 403.
- **`PathData.to_dataframe`** (new, pull request 4.1, proposed). Returns `(paths, nodes)`. `paths` has one row per visited node with the columns `path_id`, `position`, `node` and `weight`; `path_id` and `position` count from 0. `nodes` holds all IDs in index order, because nodes that no path visits also count in the degrees of freedom. An ID that is a tuple takes one column per part, `node_0`, `node_1` and so on, in both tables; tuples of different lengths raise a `ValueError` that says so. The alternative is to return only `paths`. *See:* decision 8; choices 11, 401, 403.

## `pathpyG.core.multi_order_model`

```python
class MultiOrderModel:  # pull request 2.5
    def __init__() -> None: ...
    layers: dict[int, HigherOrderGraph]  # changed, pull request 2.2
    layers[k].data.edge_num_paths: torch.Tensor  # renamed, pull request 2.3
    path_length: int | None  # renamed, pull request 2.3
    num_observations: float
    def to(device: torch.device | str) -> Self: ...  # pull request 2.4
    device: torch.device  # property, new, pull request 2.4
    @classmethod
    def from_path_data(paths: PathData, *, max_order: int = 1, cached: bool = True) -> Self: ...  # changed, pull request 2.4
    # changed, pull request 2.3
    @classmethod
    def from_temporal_graph(
        graph: TemporalGraph,
        *,
        delta: int | float = 1,
        max_order: int = 1,
        path_length: int | None = None,
        weight: str | None = None,
        cached: bool = True,
    ) -> Self: ...
    # changed, pull request 2.3
    @classmethod
    def from_event_graph(
        graph: EventGraph,
        *,
        max_order: int = 2,
        path_length: int | None = None,
        weight: str | None = None,
        cached: bool = True,
    ) -> Self: ...
    def log_likelihood(max_order: int, *, other: MultiOrderModel | None = None) -> float: ...  # changed, pull request 2.5
    # changed, pull request 2.5
    def degrees_of_freedom(
        max_order: int,
        *,
        normalization_constraints: Literal["per_history", "per_first_order_node"] = "per_history",
        constraint_graph: Graph | None = None,
    ) -> int: ...
    # removed: MultiOrderModel.to_dbgnn_data(max_order=2, mapping='last')  (pull request 4.4)
    # new, pull request 4.4
    def to_hetero_data(
        orders: Sequence[int] | None = None,
        *,
        projection: Literal["last", "first", "both"] = "last",
    ) -> torch_geometric.data.HeteroData: ...

_NORMALIZATION_CONSTRAINTS: tuple[str, ...]  # private, pull request 2.5

# moved: MultiOrderModel.likelihood_ratio_test -> pathpyG.algorithms.model_selection.likelihood_ratio_test  (pull request 2.5)
# moved: MultiOrderModel.log_evidence -> pathpyG.algorithms.model_selection.log_evidence  (pull request 2.5)
# moved: MultiOrderModel.bayes_factor -> pathpyG.algorithms.model_selection.log_bayes_factor  (pull request 2.5)
# moved: MultiOrderModel.estimate_order -> pathpyG.algorithms.model_selection.estimate_order  (pull request 2.5)
# private: ORDER_SELECTION_RULES -> pathpyG.algorithms.model_selection._ORDER_SELECTION_RULES  (pull request 2.5)
# private: SELECTION_METHODS -> pathpyG.algorithms.model_selection._SELECTION_METHODS  (pull request 2.5)
# private: DEFAULT_ORDER_SELECTION -> pathpyG.algorithms.model_selection._DEFAULT_ORDER_SELECTION  (pull request 2.5)
```

- **`MultiOrderModel`** (pull request 2.5). Holds the layers and the quantities that describe the model itself. The tests and the choice of the order become functions in `pathpyG.algorithms.model_selection`. *See:* decision 6.
- **`MultiOrderModel.layers`** (changed, pull request 2.2)
    - The graph of each order. The node IDs of layer 1 are tuples such as `("a",)`, whereas the first-order graph has `"a"`, so results of the two have different keys.
    - *Changes without an error:* Lookups with the old ID raise a `KeyError`, but comparisons do not: `"a" in model.layers[1].nodes` is `False`, `.get("a")` on a result dictionary returns `None`, and combining results of layer 1 with those of the graph by node ID finds no common keys.
    - *See:* decision 3; K6.
- **`MultiOrderModel.layers[k].data.edge_num_paths`** (renamed, pull request 2.3)
    - In 0.3.2: `MultiOrderModel.layers[k].data.edge_num_walks -> torch.Tensor`.
    - The number of time-respecting paths behind each edge, in the layers from order 1 on of a model of a temporal graph. From pull request 2.4 on, a given `weight=` changes only this attribute.
    - *Changes without an error:* `"edge_num_walks" in layer.data` is `False` without an error, so code that falls back to `edge_weight` in that case uses other weights. The values change where the temporal graph has an attribute `edge_weight`, see `from_temporal_graph()` (pull request 2.4).
    - *See:* K7; choices 8, 9.
- **`MultiOrderModel.path_length`** (renamed, pull request 2.3)
    - In 0.3.2: `MultiOrderModel.walk_length -> int | None`.
    - Number of events of each observed path; `None` for a model of a `PathData` object.
    - *Changes without an error:* Reading fails; assigning to the old name creates an unused attribute.
    - *See:* choice 9.
- **`MultiOrderModel.num_observations`**. Total weight of the observed paths. For a temporal graph it stays a count, also when `weight=` is given.
- **`MultiOrderModel.to`** (pull request 2.4). Still moves the layers in place and returns the model. It also accepts text such as `"cuda"`, like the graph classes.
- **`MultiOrderModel.device`** (new, pull request 2.4, proposed). The device of the layers. The alternative is to use `model.layers[1].device`. *See:* decision 6; choice 223.
- **`MultiOrderModel.from_path_data`** (changed, pull request 2.4)
    - In 0.3.2: `MultiOrderModel.from_path_data(path_data, max_order=1, cached=True) -> MultiOrderModel`.
    - A class method instead of a static method, like the other constructors.
    - *Changes without an error:* The nodes of layer 1 are `("a",)` instead of `"a"` (pull request 2.2). The weights of all layers are float64 instead of float32, so weights above 2^24 are exact, and code that mixes them with float32 tensors gets float64.
    - *See:* design principles.
- **`MultiOrderModel.from_temporal_graph`** (changed, pull request 2.3, proposed)
    - In 0.3.2: `MultiOrderModel.from_temporal_graph(graph, delta=1, max_order=1, walk_length=None, weight='edge_weight', cached=True, event_graph=None) -> MultiOrderModel`.
    - `weight` names an edge attribute of the temporal graph and changes only `edge_num_paths`, which is then the sum over the paths of the product of their event weights. Likelihoods and the order selection always count unweighted paths. An unknown name raises a `KeyError`. Pull request 2.3 renames `walk_length` to `path_length`; pull request 2.4 makes the other changes. The argument `event_graph` is removed, because `from_event_graph()` covers it; the alternative is to keep it as `event_edge_index`.
    - *Changes without an error:*
        - If the graph has an attribute `edge_weight` and `weight` is not given, `edge_num_paths` counts paths; today `edge_num_walks` is weighted (pull request 2.4). This changes the input of a `DBGNN`.
        - With `weight="edge_weight"`, `edge_num_paths` from order 2 on is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events (pull request 2.4). A single path of events with weights 5 and 2 gives 5 today and 10 in 0.3.3.
        - `edge_weight`, likelihoods and the selected order do not change in either case.
    - *See:* K7; choices 8, 9, 224, 226; design principles.
- **`MultiOrderModel.from_event_graph`** (changed, pull request 2.3, proposed)
    - In 0.3.2: `MultiOrderModel.from_event_graph(event_graph, max_order=2, walk_length=None, cached=True) -> MultiOrderModel`.
    - `weight` is new and means the same as in `from_temporal_graph()`: an edge attribute of the temporal graph behind the event graph. An unknown name raises a `KeyError`, also if the event graph was built without a temporal graph. The default stays `max_order=2`, although `from_temporal_graph()` has 1; the alternative is 1 in both.
    - *Changes without an error:* If the underlying temporal graph has an attribute `edge_weight`, it is used automatically today, with no way to switch it off; now `edge_num_paths` counts paths unless `weight="edge_weight"` is given (pull request 2.4). With that argument, `edge_num_paths` from order 2 on is the sum over the paths of the product of their event weights; today it is the sum of the weights of their first events (pull request 2.4).
    - *See:* K7; choices 8, 9, 227, 229; design principles.
- **`MultiOrderModel.log_likelihood`** (changed, pull request 2.5, proposed)
    - In 0.3.2: `MultiOrderModel.log_likelihood(max_order=1, data=None) -> float`.
    - `max_order` has no default any more, because the default was 1 here and the highest order in `degrees_of_freedom()`. `other` is a second model whose observed paths are scored; it was called `data`. The alternatives are to keep `max_order=1` and the name `data`.
    - *Changes without an error:* Only for calls with a second model. If one of the two models has no given IDs, their nodes are matched by index today. In 0.3.3 they are always matched by ID. With integer IDs in another order the result changes; IDs of different types raise a `TypeError`.
    - *See:* decision 6; choices 231, 232, 237; design principles.
- **`MultiOrderModel.degrees_of_freedom`** (changed, pull request 2.5, proposed)
    - In 0.3.2: `MultiOrderModel.degrees_of_freedom(max_order=None, normalization_constraints='per_history', constraint_graph=None) -> int`.
    - `max_order` has no default any more, as in `log_likelihood()`. A `TemporalGraph` as `constraint_graph` raises a `TypeError` that names `to_time_aggregated_graph()`. The alternative is to keep `max_order=None` for the highest order.
    - *Changes without an error:* Only for calls with `constraint_graph`. If the model or that graph has no given IDs, their nodes are matched by index today. In 0.3.3 they are always matched by ID. With integer IDs in another order the result changes; IDs of different types raise a `TypeError`.
    - *See:* decision 6; choices 231, 237; design principles.
- **`MultiOrderModel.to_dbgnn_data`** (removed, pull request 4.4)
    - In 0.3.2: `MultiOrderModel.to_dbgnn_data(max_order=2, mapping='last') -> Data`.
    - Replaced by `to_hetero_data`, which returns another type of object. The old fields `x`, `x_h`, `edge_index`, `edge_index_higher_order`, `edge_weights`, `edge_weights_higher_order`, `bipartite_edge_index`, `num_ho_nodes` and `y` disappear with it. `to_dbgnn_data()` always took order 2; `to_hetero_data()` takes the highest order, so name the orders in a model with three or more layers.
    - *See:* decision 7.
- **`MultiOrderModel.to_hetero_data`** (new, pull request 4.4, proposed)
    - `orders=None` means order 1 and the highest order. The result has the node types `"order_1"`, `"order_2"` and so on, with the nodes in the order of the layers. Each order has the edge type `("order_k", "de_bruijn", "order_k")` with `edge_index` and `edge_weight`, taken from `edge_num_paths` if the layer has it. Each higher order has the edge type `("order_k", "projects_to", "order_1")`; `projection` says whether the target is the last node of a path, the first, or both. If only order 1 is asked for, it is projected to itself. Node features and labels are not written; set `data["order_1"].x` and `data["order_1"].y`. `orders` must contain 1, and an order below 1, a repeated order or a missing layer raises a `ValueError`. The alternative is to add order 1 without a message.
    - *Changes without an error:* The name is new, but two results differ from `to_dbgnn_data` with equal arguments: `edge_weight` is unweighted if the temporal graph has an `edge_weight` that was not asked for, and node features that a user stored as `model.layers[1].data.x` are no longer copied.
    - *See:* decision 7; choices 206, 420, 422.
- **`_NORMALIZATION_CONSTRAINTS`** (private, pull request 2.5, proposed)
    - In 0.3.2: `NORMALIZATION_CONSTRAINTS -> tuple`.
    - The allowed values of `normalization_constraints`. The annotations and the error messages show them. The alternative is to keep the constant public.
    - *See:* decisions 6, 10; choice 235.

## `pathpyG.algorithms.model_selection`

```python
# moved, pull request 2.5
def likelihood_ratio_test(
    model: MultiOrderModel,
    *,
    null_max_order: int,
    max_order: int,
    significance_threshold: float = 0.01,
    normalization_constraints: Literal["per_history", "per_first_order_node"] = "per_history",
    constraint_graph: Graph | None = None,
) -> tuple[bool, float]: ...
# moved, pull request 2.5
def log_evidence(
    model: MultiOrderModel,
    max_order: int,
    *,
    dirichlet_prior: float = 1.0,
    constraint_graph: Graph | None = None,
) -> float: ...
# moved, pull request 2.5
def log_bayes_factor(
    model: MultiOrderModel,
    *,
    null_max_order: int,
    max_order: int,
    dirichlet_prior: float = 1.0,
    constraint_graph: Graph | None = None,
) -> float: ...
# moved, pull request 2.5
def estimate_order(
    model: MultiOrderModel,
    *,
    max_order: int | None = None,
    method: Literal["likelihood_ratio", "bayesian"] = "likelihood_ratio",
    order_selection: Literal["largest_significant", "dominates_all_lower_orders", "stop_at_first_insignificant"] | None = None,
    significance_threshold: float | None = None,
    normalization_constraints: Literal["per_history", "per_first_order_node"] | None = None,
    dirichlet_prior: float | None = None,
    log_bayes_factor_threshold: float | None = None,
    constraint_graph: Graph | None = None,
) -> int: ...
_ORDER_SELECTION_RULES: tuple[str, ...]  # private, pull request 2.5
_SELECTION_METHODS: tuple[str, ...]  # private, pull request 2.5
_DEFAULT_ORDER_SELECTION: dict[str, str]  # private, pull request 2.5
```

- **`likelihood_ratio_test`** (moved, pull request 2.5, proposed)
    - In 0.3.2: `MultiOrderModel.likelihood_ratio_test(null_max_order=0, max_order=1, significance_threshold=0.01, normalization_constraints='per_history', constraint_graph=None) -> tuple[bool, float]`.
    - Both orders have to be given, by name; the alternative is to keep the defaults 0 and 1. If the higher order has no additional parameters, the p-value is 1.0 and the lower order is kept; the alternative is a p-value of 0 if the likelihoods differ and 1 if not. A `constraint_graph` is matched to the model by node ID.
    - *Changes without an error:* Without additional parameters the p-value is 1.0; today it is NaN. The decision (`False`) stays the same. Matching of a `constraint_graph` by ID instead of by index: see `degrees_of_freedom`.
    - *See:* decision 6; K2; choices 231, 234, 237; design principles.
- **`log_evidence`** (moved, pull request 2.5, proposed)
    - In 0.3.2: `MultiOrderModel.log_evidence(max_order=1, dirichlet_prior=1.0, constraint_graph=None) -> float`.
    - `max_order` has no default, as in `log_likelihood()`. The alternative is to keep `max_order=1` as a keyword-only default.
    - *See:* decision 6; K2; choices 231, 237; design principles.
- **`log_bayes_factor`** (moved, pull request 2.5, proposed)
    - In 0.3.2: `MultiOrderModel.bayes_factor(null_max_order=0, max_order=1, dirichlet_prior=1.0, constraint_graph=None) -> float`.
    - Returns the natural logarithm of the Bayes factor, as `bayes_factor()` does today; only the name changes. Both orders have to be given, by name. The alternatives are to keep the name `bayes_factor` and the defaults 0 and 1.
    - *See:* decision 6; K2; choices 231, 233, 237; design principles.
- **`estimate_order`** (moved, pull request 2.5, proposed)
    - In 0.3.2: `MultiOrderModel.estimate_order(max_order=None, method='likelihood_ratio', order_selection=None, significance_threshold=None, normalization_constraints=None, dirichlet_prior=None, log_bayes_factor_threshold=None, constraint_graph=None) -> int`.
    - `max_order` is the highest order to consider; `None` means the highest order of the model. An option that belongs to the other method raises a `ValueError`, as today. An order without additional parameters is never preferred. With `method="bayesian"`, two log evidences that differ by at most 1e-9 of their size count as equal, and the lower order is chosen; the alternative is an exact comparison, in which rounding can decide.
    - *Changes without an error:* With `method="bayesian"` the selected order can be lower than today if two orders have equal evidence, because rounding no longer decides. Matching of a `constraint_graph` by ID instead of by index: see `degrees_of_freedom`.
    - *See:* decision 6; K2; choices 234, 237; design principles.
- **`_ORDER_SELECTION_RULES`** (private, pull request 2.5, proposed)
    - In 0.3.2: `ORDER_SELECTION_RULES -> tuple`.
    - The allowed values of `order_selection`. The annotations and the error messages show them. The alternative is to keep the constant public.
    - *See:* decisions 6, 10; choice 235.
- **`_SELECTION_METHODS`** (private, pull request 2.5, proposed)
    - In 0.3.2: `SELECTION_METHODS -> tuple`.
    - The allowed values of `method`. The annotations and the error messages show them. The alternative is to keep the constant public.
    - *See:* decisions 6, 10; choice 235.
- **`_DEFAULT_ORDER_SELECTION`** (private, pull request 2.5, proposed)
    - In 0.3.2: `DEFAULT_ORDER_SELECTION -> dict`.
    - The default rule of each method. The docstring of `estimate_order()` names it. The alternative is to keep the constant public.
    - *See:* decisions 6, 10; choice 235.

## `pathpyG.algorithms.temporal`

```python
# changed, pull request 3.2
def temporal_shortest_paths(
    graph: TemporalGraph,
    *,
    delta: int | float,
) -> tuple[torch.Tensor, torch.Tensor]: ...
# renamed, pull request 2.3
def path_counts(
    edge_index: torch.Tensor,
    num_events: int,
    max_length: int,
    *,
    reverse: bool = False,
) -> torch.Tensor: ...
# renamed, pull request 2.3
def extract_time_respecting_paths(
    graph: TemporalGraph,
    *,
    delta: int | float = 1,
    path_length: int = 1,
) -> PathData: ...
# renamed, pull request 2.3
def extract_maximal_paths(
    graph: TemporalGraph,
    *,
    delta: int | float = 1,
    max_path_length: int | None = None,
) -> PathData: ...
```

- **`temporal_shortest_paths`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `temporal_shortest_paths(temporal_graph, delta, event_graph=None) -> Tuple[np.ndarray, np.ndarray]`.
    - Returns two tensors on the device of the graph: distances (float64, inf where no path exists, 0 on the diagonal) and predecessors (int64, -1 where none exists and on the diagonal). The computation runs on the CPU.
    - The diagonal is -1 as in `shortest_paths_dijkstra()`, because a node has no predecessor on the path to itself. The alternative is the node itself, as today.
    - `delta` stays required and is given by name only. It is in the unit of `edge_time`. The alternative is the default 1: for contacts one hour apart, stored in seconds, it finds no continuation, and a forgotten `delta` is not noticed.
    - The argument `event_graph` is removed, because `EventGraph.shortest_paths()` does the same. The alternative is to keep it as a keyword-only argument.
    - *Changes without an error:* The diagonal of the predecessor matrix is -1 instead of the node itself; code that follows predecessors until it meets the source must stop at the source or at -1, and -1 as an index selects the last node. The results are torch tensors instead of numpy arrays. Most code either works or fails loudly, but `dist.std()` and `dist.var()` divide by n-1 in torch and by n in numpy, and `dist.max(axis=0)` returns values together with positions.
    - *See:* choices 10, 308, 319, 320; design principles.
- **`path_counts`** (renamed, pull request 2.3, proposed)
    - In 0.3.2: `walk_counts(event_graph, num_events, max_length, reverse=False) -> torch.Tensor`.
    - `edge_index` is the edge index of the event graph, for example `EventGraph(...).data.edge_index`. The old argument name `event_graph` suggests an `EventGraph` object, which the function does not accept. `max_length` keeps its name on purpose: it is the number of further events after the first one, so it is one less than a path length. The alternative is to keep the argument name `event_graph`.
    - *See:* decision 6; choices 9, 216, 217; design principles.
- **`extract_time_respecting_paths`** (renamed, pull request 2.3, proposed)
    - In 0.3.2: `extract_time_respecting_walks(graph, delta=1, length=1) -> PathData`.
    - All time-respecting paths of exactly `path_length` events. The argument `length` becomes `path_length`, because it is the same quantity as `path_length` in `MultiOrderModel.from_temporal_graph`. The alternative is to keep the name `length`.
    - *See:* decision 6; choices 9, 216, 221; design principles.
- **`extract_maximal_paths`** (renamed, pull request 2.3, proposed)
    - In 0.3.2: `extract_causal_paths(graph, delta=1, max_length=None) -> PathData`.
    - The time-respecting paths that cannot be extended in either direction. `max_length` becomes `max_path_length`, the upper limit of the same quantity as `path_length`. The alternative is to keep the name `max_length`.
    - *See:* decision 6; choices 9, 216, 221; design principles.

## `pathpyG.algorithms.lift_order`

```python
# changed, pull request 5.2
def aggregate_edge_index(
    edge_index: torch.Tensor,
    node_sequence: torch.Tensor,
    *,
    edge_weight: torch.Tensor | None = None,
    edge_attrs: dict[str, torch.Tensor] | None = None,
    min_num_nodes: int | None = None,
    reduce: Literal["sum", "mean", "min", "max", "mul"] = "sum",
) -> Data: ...
# changed, pull request 5.2
def aggregate_node_attributes(
    edge_index: torch.Tensor,
    node_attribute: torch.Tensor,
    *,
    aggr: Literal["src", "dst", "max", "mul", "add"] = "src",
) -> torch.Tensor: ...
def lift_node_sequence(edge_index: torch.Tensor, node_sequence: torch.Tensor) -> torch.Tensor: ...
# changed, pull request 5.2
def lift_order_edge_index(
    edge_index: torch.Tensor,
    *,
    num_nodes: int | None = None,
) -> torch.Tensor: ...
# changed, pull request 5.2
def lift_order_edge_index_weighted(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    *,
    num_nodes: int | None = None,
    aggr: Literal["src", "dst", "max", "mul", "add"] = "src",
) -> tuple[torch.Tensor, torch.Tensor]: ...
# changed, pull request 5.2
def lift_order_step(
    edge_index: torch.Tensor,
    node_sequence: torch.Tensor,
    *,
    edge_weight: torch.Tensor | None = None,
    aggr: Literal["src", "dst", "max", "mul", "add"] = "src",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]: ...
```

- **`aggregate_edge_index`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `aggregate_edge_index(edge_index, node_sequence, edge_weight=None, edge_attrs=None, min_num_nodes=None, aggr='sum') -> Data`.
    - An internal step of the graph and model classes. Proposed: private from pull request 5.2. The alternative is to keep it public with keyword-only options.
    - *See:* decision 10; choices 230, 511; design principles.
- **`aggregate_node_attributes`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `aggregate_node_attributes(edge_index, node_attribute, aggr='src') -> torch.Tensor`.
    - An internal step of the graph and model classes. Proposed: private from pull request 5.2. The alternative is to keep it public with keyword-only options.
    - *See:* decision 10; choice 511; design principles.
- **`lift_node_sequence`** (proposed). An internal step of the graph and model classes. Proposed: private from pull request 5.2. The alternative is to keep it public with keyword-only options. *See:* decision 10; choice 511.
- **`lift_order_edge_index`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `lift_order_edge_index(edge_index, num_nodes=None) -> torch.Tensor`.
    - Stays public, because the tutorial `implementation_concepts` explains and calls it. The alternative is to make it private with the rest of the module.
    - *See:* decision 10; choice 511; design principles.
- **`lift_order_edge_index_weighted`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `lift_order_edge_index_weighted(edge_index, edge_weight, num_nodes=None, aggr='src') -> tuple[torch.Tensor, torch.Tensor]`.
    - An internal step of the graph and model classes. Proposed: private from pull request 5.2. The alternative is to keep it public with keyword-only options.
    - *See:* decision 10; choice 511; design principles.
- **`lift_order_step`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `lift_order_step(edge_index, node_sequence, edge_weight=None, aggr='src') -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]`.
    - An internal step of the graph and model classes. Proposed: private from pull request 5.2. The alternative is to keep it public with keyword-only options.
    - *See:* decision 10; choice 511; design principles.

## `pathpyG.algorithms.centrality`

```python
# changed, pull request 3.2
def betweenness_centrality(
    graph: Graph,
    *,
    sources: Iterable[Hashable] | None = None,
    return_tensor: bool = False,
) -> dict[Hashable, float] | torch.Tensor: ...
# new, pull request 3.1
def closeness_centrality(
    graph: Graph,
    *,
    return_tensor: bool = False,
) -> dict[Hashable, float] | torch.Tensor: ...
# changed, pull request 3.2
def path_node_traversals(
    paths: PathData,
    *,
    return_tensor: bool = False,
) -> dict[Hashable, float] | torch.Tensor: ...
# changed, pull request 3.2
def path_visitation_probabilities(
    paths: PathData,
    *,
    return_tensor: bool = False,
) -> dict[Hashable, float] | torch.Tensor: ...
# removed: map_to_nodes(graph, centralities)  (pull request 3.1)
# changed, pull request 3.2
def temporal_betweenness_centrality(
    graph: TemporalGraph,
    *,
    delta: int | float = 1,
    return_tensor: bool = False,
) -> dict[Hashable, float] | torch.Tensor: ...
# changed, pull request 3.2
def temporal_closeness_centrality(
    graph: TemporalGraph,
    *,
    delta: int | float,
    return_tensor: bool = False,
) -> dict[Hashable, float] | torch.Tensor: ...
# removed: __getattr__(name)  (pull request 3.1)
```

- **`betweenness_centrality`** (changed, pull request 3.2)
    - In 0.3.2: `betweenness_centrality(graph, sources=None) -> dict[str, float]`.
    - Counts shortest paths without weights. The values are not normalised, and the end points of a path do not count. Parallel edges count as one, and self-loops have no effect. On an undirected graph the values are halved, also if `sources` is given: every path from a source then counts as half, so all nodes as sources give the default result (as in 0.3.2).
    - *Changes without an error:* An ID that is not in the graph gives a `KeyError`; today it gives 0.0.
    - *See:* decision 4; choices 5, 10, 309; design principles.
- **`closeness_centrality`** (new, pull request 3.1, proposed). Replaces the call that 0.3.2 forwards to networkx and gives the same numbers. For a node v it is (r / D) * (r / (n - 1)), where r is the number of other nodes that reach v and D the sum of their distances to v; it is 0 if no node reaches v. Parallel edges and self-loops have no effect, and there are no weights. For the networkx options `u`, `distance` and `wf_improved` use `networkx.closeness_centrality(g.to_networkx(), ...)`. The alternative is the harmonic definition of `temporal_closeness_centrality()`, which changes every value. *See:* decision 5; choices 5, 10, 13, 302, 303, 311.
- **`path_node_traversals`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `path_node_traversals(paths) -> dict`.
    - Counts how often the paths visit each node; repeated visits count. Nodes without a visit have the value 0. A path of weight w counts w times, because the weight of a path is the number of times it was observed; the values are therefore decimal numbers. 0.3.2 counts every path once. The alternative is to ignore the weights unless an option `weighted=True` asks for them.
    - *Changes without an error:*
        - Nodes that no path visits are now in the dictionary with 0. The length of the result and its minimum or mean therefore change if there are such nodes.
        - If paths have weights other than 1, the values change, because the weights now count.
    - *See:* decision 4; choices 10, 13, 310.
- **`path_visitation_probabilities`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `path_visitation_probabilities(paths) -> dict`.
    - The share of the paths that visit a node at least once. The values do not add up to 1. A `PathData` without paths raises a `ValueError`. A path of weight w counts as w paths, because the weight of a path is the number of times it was observed; 0.3.2 counts every path once. Pull request 3.3 changes the definition. The alternatives are to ignore the weights unless an option `weighted=True` asks for them, and the share of all node visits, as today.
    - *Changes without an error:*
        - Every value changes: today it is the share of all node visits, in 0.3.3 the share of all paths (pull request 3.3). For the single path a-b-a, node a has 0.67 today and 1.0 in 0.3.3. Nodes that no path visits are added with 0.
        - If paths have weights other than 1, the values change also because the weights now count.
    - *See:* decision 4; choices 10, 13, 310, 322.
- **`map_to_nodes`** (removed, pull request 3.1)
    - In 0.3.2: `map_to_nodes(graph, centralities) -> Dict`.
    - Every function now returns its result keyed by node ID, so the helper has no use left.
    - *See:* decisions 4, 10.
- **`temporal_betweenness_centrality`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `temporal_betweenness_centrality(graph, delta=1) -> dict[str, float]`.
    - Counts shortest time-respecting paths. The values are not normalised. A path that visits a node several times counts once for that node; 0.3.2 counts it once per visit, which is the alternative. Events with the same `(u, v, t)` count as separate paths, as today. A static graph raises a `TypeError`.
    - *Changes without an error:*
        - Where a shortest time-respecting path visits a node more than once, the value is smaller than in 0.3.2 (pull request 3.3).
        - Looking up an ID that is not in the graph used to give 0.0 (the result was a `defaultdict`) and is now a `KeyError`.
    - *See:* decision 4; choices 5, 10, 347; design principles.
- **`temporal_closeness_centrality`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `temporal_closeness_centrality(graph, delta) -> dict[str, float]`.
    - The sum of 1/d over all other nodes from which the node can be reached, where d is the temporal distance, divided by n - 1 (harmonic closeness). The values lie between 0 and 1; the alternative is to keep the values of today. A graph with one node gives 0. A static graph raises a `TypeError`. `delta` stays required and is given by name only. It is in the unit of `edge_time`. The alternative is the default 1, but with time stamps in seconds a forgotten `delta` then finds almost no paths.
    - *Changes without an error:* With `delta=` given by name the call still runs, and every value is smaller by the factor (n - 1) squared (pull request 3.3). The order of the nodes stays the same.
    - *See:* decision 4; choices 10, 320, 321; design principles.
- **`__getattr__`** (removed, pull request 3.1)
    - In 0.3.2: `__getattr__(name) -> Any`.
    - Forwarded unknown names of this module to networkx. An unknown name now raises an `AttributeError`. Use `closeness_centrality()`, or convert the graph with `to_networkx()`; the result has the node IDs as keys, as before.
    - A graph with parallel edges becomes a networkx multigraph. networkx refuses a multigraph in `katz_centrality`, `katz_centrality_numpy`, `eigenvector_centrality`, `subgraph_centrality`, `subgraph_centrality_exp`, `communicability_betweenness_centrality` and `estrada_index`, and in `laplacian_centrality` if the graph is directed. Call `to_simple_graph()` first; this also gives the numbers of 0.3.2, which merged parallel edges and gave a warning.
    - `in_degree_centrality`, `out_degree_centrality`, `group_in_degree_centrality` and `group_out_degree_centrality` of networkx refuse an undirected graph; 0.3.2 passed its directed form.
    - In `degree_centrality` of networkx an undirected self-loop counts twice, as in 0.3.2, while `Graph.degrees()` counts it once.
    - *Changes without an error:*
        - The old call is always an error, but the replacement can give other numbers for a graph with parallel edges, because the forwarding merged them and `to_networkx()` keeps them.
        - On an undirected graph with parallel edges this holds for `degree_centrality`, `laplacian_centrality`, `information_centrality`, `current_flow_closeness_centrality`, the current-flow betweenness functions and `eigenvector_centrality_numpy`. On a directed one it holds for the degree centralities and `eigenvector_centrality_numpy`.
    - *See:* decision 5; choices 301, 302.

## `pathpyG.algorithms.components`

```python
# changed, pull request 3.2
def connected_components(
    graph: Graph,
    *,
    connection: Literal["weak", "strong"] = "weak",
    return_tensor: bool = False,
) -> tuple[int, dict[Hashable, int] | torch.Tensor]: ...
# changed, pull request 3.2
def largest_connected_component(
    graph: Graph,
    *,
    connection: Literal["weak", "strong"] = "weak",
) -> Graph: ...
```

- **`connected_components`** (changed, pull request 3.2)
    - In 0.3.2: `connected_components(graph, connection='weak') -> Tuple[int, _np.ndarray]`.
    - Returns the number of components and the component number of every node. In an undirected graph `"weak"` and `"strong"` mean the same. Parallel edges and self-loops have no effect. An unknown value of `connection` raises a `ValueError`.
    - *Changes without an error:* `labels` was a numpy array in index order and is now a dictionary. `labels == 0` is then simply `False`, so `numpy.where(labels == 0)` finds nothing. Iterating over `labels` gives node IDs instead of component numbers. `labels[i]` with integer IDs looks up the node with ID `i`, not index `i`; with text IDs it raises a `KeyError`.
    - *See:* decision 4; choice 10; design principles.
- **`largest_connected_component`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `largest_connected_component(graph, connection='weak') -> Graph`.
    - Release 0.3.2 already keeps attributes and isolated nodes. If several components have the largest size, the one that contains the first node in index order is returned; the alternative is to leave the choice open. Directedness, parallel edges and self-loops of the component are kept.
    - *See:* choices 5, 317; design principles.

## `pathpyG.algorithms.shortest_paths`

```python
def shortest_paths_dijkstra(graph: Graph) -> tuple[torch.Tensor, torch.Tensor]: ...  # changed, pull request 3.2
def diameter(graph: Graph) -> float: ...  # pull request 3.2
def mean_path_length(graph: Graph) -> float: ...  # renamed, pull request 3.2
```

- **`shortest_paths_dijkstra`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `shortest_paths_dijkstra(graph) -> tuple[_np.ndarray, _np.ndarray]`.
    - Returns the matrix of distances (float, inf without a path) and the matrix of predecessors (integer, -1 without a path and on the diagonal), rows are sources, in index order. Distances count edges. `temporal_shortest_paths()` returns the same form, with -1 on the diagonal too. Parallel edges and self-loops have no effect. The name stays, because `pathpyG.algorithms.shortest_paths` is already the module. It computes on the CPU, and the tensors are returned on the device of the graph. There is no `edge_attr`; the alternative is to add it now.
    - *Changes without an error:* A missing predecessor is -1 instead of -9999. A comparison with -9999 is never true any more, and using the value as an index silently selects the last node, where -9999 usually raised an `IndexError`. The matrices are tensors: `dist.max(axis=1)` returns values and indices instead of an array.
    - *See:* choices 5, 10, 13, 311, 319.
- **`diameter`** (pull request 3.2, proposed). The arguments stay; the result is a plain Python float instead of a numpy number. It is inf if some node cannot be reached from another, as today. Directed graphs use directed distances. Parallel edges and self-loops have no effect. There is no `edge_attr`; the alternative is to add it now. *See:* choices 5, 10, 13, 311.
- **`mean_path_length`** (renamed, pull request 3.2, proposed)
    - In 0.3.2: `avg_path_length(graph) -> float`.
    - The mean distance over all ordered pairs of different nodes that are joined by a path (pull request 3.3). It is nan if there is no such pair. The alternatives for a graph that is not connected are inf, as today, or a `ValueError` as in networkx; `diameter()` is inf in that case and can be used as the check. Directed graphs use directed distances. Parallel edges and self-loops have no effect. There is no `edge_attr`; the alternative is to add it now.
    - *Changes without an error:* After the renaming, a graph in which some pair has no path gives a finite number instead of inf (pull request 3.3). This includes most directed graphs.
    - *See:* choices 5, 10, 13, 311, 331, 332, 540; design principles.

## `pathpyG.algorithms.generative_models`

```python
# changed, pull request 3.3
def max_edges(
    n: int,
    *,
    directed: bool = False,
    self_loops: bool = False,
    multi_edges: bool = False,
) -> int | float: ...
# changed, pull request 2.1
def erdos_renyi_gnm(
    n: int,
    m: int,
    *,
    directed: bool = False,
    self_loops: bool = False,
    multi_edges: bool = False,
    mapping: IndexMap | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
# changed, pull request 3.3
def erdos_renyi_gnm_randomize(
    graph: Graph,
    *,
    self_loops: bool | None = None,
    multi_edges: bool | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
# changed, pull request 2.1
def erdos_renyi_gnp(
    n: int,
    p: float,
    *,
    directed: bool = False,
    self_loops: bool = False,
    mapping: IndexMap | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
# changed, pull request 3.3
def erdos_renyi_gnp_randomize(
    graph: Graph,
    *,
    self_loops: bool | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
def erdos_renyi_gnp_likelihood(graph: Graph, p: float) -> float: ...  # changed, pull request 3.3
def erdos_renyi_gnp_log_likelihood(graph: Graph, p: float) -> float: ...  # changed, pull request 3.3
def erdos_renyi_gnp_mle(graph: Graph) -> float: ...  # changed, pull request 3.3
# changed, pull request 3.3
def watts_strogatz(
    n: int,
    s: int,
    p: float,
    *,
    directed: bool = False,
    self_loops: bool = False,
    multi_edges: bool = False,
    mapping: IndexMap | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
def is_graphic_erdos_gallai(degree_sequence: Sequence[int] | np.ndarray | torch.Tensor) -> bool: ...  # changed, pull request 3.3
# changed, pull request 3.4
def generate_degree_sequence(
    n: int,
    distribution: Mapping[int, float] | rv_frozen | rv_discrete | rv_continuous,
    *,
    seed: int | torch.Generator | None = None,
) -> np.ndarray: ...
# changed, pull request 2.1
def stochastic_block_model(
    M: np.ndarray | torch.Tensor,
    z: np.ndarray | torch.Tensor,
    *,
    mapping: IndexMap | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
# changed, pull request 3.3
def molloy_reed(
    degree_sequence: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    multi_edges: bool = False,
    mapping: IndexMap | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
# changed, pull request 3.3
def molloy_reed_randomize(
    graph: Graph,
    *,
    multi_edges: bool | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
# changed, pull request 3.3
def k_regular_random(
    k: int,
    n: int,
    *,
    mapping: IndexMap | None = None,
    seed: int | torch.Generator | None = None,
) -> Graph: ...
```

- **`max_edges`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `max_edges(n, directed=False, multi_edges=False, self_loops=False) -> int | float`.
    - `directed` stays `False` by default, as in all random graph models; the alternative is `True` everywhere, as in the graph constructors. With `multi_edges=True` the result is inf.
    - *See:* choices 1, 323; design principles.
- **`erdos_renyi_gnm`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `erdos_renyi_gnm(n, m, mapping=None, self_loops=False, multi_edges=False, directed=False) -> Graph`.
    - Without a mapping the node IDs are the integers 0 to n-1 instead of the texts `'0'`, `'1'`, ... (pull request 2.1). A mapping whose number of IDs differs from `n` raises a `ValueError`; today the graph silently gets as many nodes as the mapping has IDs.
    - `multi_edges=True` now really keeps parallel edges (fixed in 0.3.2). With `multi_edges=True` the result is always a multigraph, also if no parallel edge happened to be drawn; the alternative is to let the drawn edges decide. More edges than possible raise a `ValueError`.
    - `directed` stays `False` by default; the alternative is `True`, as in the graph constructors, which would silently turn every random graph into a directed one.
    - The signature changes in pull requests 3.3 and 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). Without a mapping, `'3'` in `g.nodes` is `False`, because the ID is the integer 3; a lookup of `'3'` raises a `KeyError`.
    - *See:* choices 1, 5, 12, 323, 339; design principles.
- **`erdos_renyi_gnm_randomize`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `erdos_renyi_gnm_randomize(graph, self_loops=False, multi_edges=False) -> Graph`.
    - Keeps the number of nodes, the number of edges `m`, the directedness and the node IDs. `None` means as in the given graph: self-loops or parallel edges can occur only if the given graph has some. The alternative is `False` for both, as today, which places the edges of a multigraph as single edges. If the edges do not fit, a `ValueError` is raised. `seed` comes with pull request 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible. With `multi_edges=None` the result is a multigraph exactly if the given graph is one, with `multi_edges=True` always, without a warning; see `erdos_renyi_gnm`.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). For a given graph with self-loops or parallel edges, the default result can now contain them; today it never does.
    - *See:* choices 5, 12, 325, 339; design principles.
- **`erdos_renyi_gnp`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `erdos_renyi_gnp(n, p, mapping=None, self_loops=False, directed=False) -> Graph`.
    - Without a mapping the node IDs are the integers 0 to n-1 instead of the texts `'0'`, `'1'`, ... (pull request 2.1). There is no `multi_edges`, because the model draws every pair once. `directed` stays `False` by default; the alternative is `True`, see `erdos_renyi_gnm`. The signature changes in pull requests 3.3 and 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible. A mapping whose number of IDs differs from `n` raises a `ValueError`; today the graph silently gets as many nodes as the mapping has IDs.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). Without a mapping, `'3'` in `g.nodes` is `False`, because the ID is the integer 3.
    - *See:* choices 1, 12, 323; design principles.
- **`erdos_renyi_gnp_randomize`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `erdos_renyi_gnp_randomize(graph, self_loops=False) -> Graph`.
    - Keeps the number of nodes, the directedness and the node IDs; `p` is the number of linked pairs over the number of possible pairs. Parallel edges count as one. `self_loops=None` means that self-loops are possible only if the given graph has some; with `self_loops=False` its self-loops are left out of `p`. The alternative default is `False`, as today. A graph without possible pairs is returned without edges. `seed` comes with pull request 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). For a given graph with parallel edges `p` is smaller than today. For a given graph with self-loops the default result can contain self-loops, and `p` changes.
    - *See:* choices 5, 12, 325, 328; design principles.
- **`erdos_renyi_gnp_likelihood`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `erdos_renyi_gnp_likelihood(p, graph) -> float`.
    - The graph comes first, as in every other function. Directed graphs, which raise a `NotImplementedError` today, are supported with `n(n-1)` possible pairs. The model knows neither parallel edges nor self-loops: parallel edges count as one and self-loops are left out. The alternatives are the likelihood 0 for graphs with self-loops or parallel edges, and the old order of the arguments. The old order raises a `TypeError`, because the first argument is then a number.
    - *Changes without an error:* After the migration, and for old calls that name both arguments: the value changes for an undirected graph with parallel edges or self-loops, which are counted in m today.
    - *See:* decision 2; choices 5, 10, 328; design principles.
- **`erdos_renyi_gnp_log_likelihood`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `erdos_renyi_gnp_log_likelihood(p, graph) -> float`.
    - The graph comes first, as in every other function. Directed graphs, which raise a `NotImplementedError` today, are supported with `n(n-1)` possible pairs. The model knows neither parallel edges nor self-loops: parallel edges count as one and self-loops are left out. The alternatives are the likelihood 0, whose logarithm is minus infinity, for graphs with self-loops or parallel edges, and the old order of the arguments. The logarithm is the natural one since 0.3.2. The old order raises a `TypeError`, because the first argument is then a number.
    - *Changes without an error:* After the migration, and for old calls that name both arguments: the value changes for an undirected graph with parallel edges or self-loops, which are counted in m today.
    - *See:* decision 2; choices 5, 10, 328; design principles.
- **`erdos_renyi_gnp_mle`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `erdos_renyi_gnp_mle(graph) -> float`.
    - The arguments stay. Directed graphs are supported with `n(n-1)` possible pairs instead of raising a `NotImplementedError`. Parallel edges count as one and self-loops are left out, as in the likelihood. A graph with fewer than two nodes gives nan.
    - *Changes without an error:* The estimate changes for an undirected graph with parallel edges or self-loops, which are counted in m today.
    - *See:* decision 2; choices 5, 328, 332.
- **`watts_strogatz`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `watts_strogatz(n, s, p=0.0, undirected=True, allow_duplicate_edges=True, allow_self_loops=True, mapping=None) -> Graph`.
    - Every node is linked to its `s` next neighbours on the ring, so an undirected graph starts with degree 2s (networkx counts `k` = 2s). More edges than possible raise a `ValueError`.
    - `p` is required, because without rewiring the model is only a ring; the alternative is `p` as an option with the default 0.0.
    - `directed` replaces `undirected` with the opposite meaning. The default of `self_loops` and `multi_edges` changes from allowed to not allowed, as in the other models; the result then has exactly n * s edges. The alternative is to keep both allowed.
    - With `multi_edges=True` the result is always a multigraph, also if no parallel edge happened to be drawn; the alternative is to let the drawn edges decide.
    - `seed` comes with pull request 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible.
    - A mapping whose number of IDs differs from `n` raises a `ValueError`; today the graph silently gets as many nodes as the mapping has IDs.
    - *Changes without an error:* `watts_strogatz(n, s, p)` still runs, but the graph no longer contains self-loops and always has n * s edges; today parallel edges of an undirected graph are merged and edges are missing. With `multi_edges=True` parallel edges are kept. The graph for a given `torch.manual_seed()` can differ (pull requests 3.3 and 3.4).
    - *See:* choices 1, 5, 12, 323, 324, 339; design principles.
- **`is_graphic_erdos_gallai`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `is_graphic_erdos_gallai(degrees) -> bool`.
    - Only the name of the argument changes, so that it is the same as in `molloy_reed`; the alternative is `degrees` in both. The test is for simple undirected graphs without self-loops. A dictionary, which is now the default result of `statistics.degree_sequence`, raises a `TypeError`.
    - *See:* choice 338; design principles.
- **`generate_degree_sequence`** (changed, pull request 3.4, proposed)
    - In 0.3.2: `generate_degree_sequence(n, distribution, **distribution_args) -> _np.ndarray`.
    - The free keyword arguments go, because scipy distributions can hold their own parameters; the alternative is to keep them and to refuse `random_state`. The result is always an integer array; draws from a continuous distribution are rounded. It stays a numpy array, because it belongs to no graph; the alternative is a tensor. A distribution that gives no graphic sequence after a fixed number of attempts raises a `ValueError` instead of running for ever (pull request 3.3). With `seed=None`, `torch.manual_seed()` makes the result reproducible. A whole number as seed goes to scipy unchanged, as in `layout()`; for a `torch.Generator` or `None` an integer is drawn from the generator.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible. For a continuous distribution the array holds integers instead of rounded floats.
    - *See:* choices 12, 345, 346; design principles.
- **`stochastic_block_model`** (changed, pull request 2.1, proposed)
    - In 0.3.2: `stochastic_block_model(M, z, mapping=None) -> Graph`.
    - Without a mapping the node IDs are the integers 0 to n-1 instead of the texts `'0'`, `'1'`, ... (pull request 2.1). `M` holds the probabilities between blocks and `z` the block of every node. The graph is undirected, without self-loops and parallel edges. An `M` that is not symmetric raises a `ValueError`; today only half of it is used without a message. The alternative is a new option `directed`, which can be added later without breaking code. The signature changes in pull requests 3.3 and 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible. A mapping whose number of IDs differs from the length of `z` raises a `ValueError`; today the graph silently gets as many nodes as the mapping has IDs.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). Without a mapping, `'3'` in `g.nodes` is `False`, because the ID is the integer 3.
    - *See:* choices 12, 329; design principles.
- **`molloy_reed`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `molloy_reed(degree_sequence, multiedge=False, relax=False, node_ids=None) -> Graph`.
    - The graph is undirected and has no self-loops. A sequence that no such graph can have raises a `ValueError`; with `multi_edges=True`, sequences that need parallel edges are accepted. A dictionary, which is now the default result of `statistics.degree_sequence`, raises a `TypeError`.
    - `multiedge` becomes `multi_edges`, and `node_ids` becomes `mapping` as in the other models; the alternative is `node_ids` in all of them. A mapping whose number of IDs differs from the length of the degree sequence raises a `ValueError`.
    - `relax` is removed, because it gives the graph of `multi_edges=True` with parallel edges merged.
    - With `multi_edges=True` the result is always a multigraph, also if no parallel edge happened to be drawn; the alternative is to let the drawn edges decide.
    - `seed` comes with pull request 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4).
    - *See:* choices 5, 12, 326, 327, 338, 339; design principles.
- **`molloy_reed_randomize`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `molloy_reed_randomize(graph) -> Optional[Graph]`.
    - Keeps the degree and the ID of every node.
    - The option `multi_edges` is new. `None` means that parallel edges can occur only if the given graph has some, which is needed because the degrees of a multigraph may fit no simple graph; the result is then a multigraph exactly if the given graph is one. With `multi_edges=True` it always is one, without a warning (see `erdos_renyi_gnm`).
    - A directed graph still raises a `NotImplementedError`; a directed version would be a new feature. A graph with self-loops raises a `ValueError`, because the model creates none and could not keep the degrees. The alternative for both is support in this release.
    - `seed` comes with pull request 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4). For a given graph with parallel edges the result can now contain parallel edges.
    - *See:* choices 5, 12, 325, 330, 339; design principles.
- **`k_regular_random`** (changed, pull request 3.3, proposed)
    - In 0.3.2: `k_regular_random(k, n=None, node_ids=None) -> Optional[Graph]`.
    - `n` is required; until now it could be left out if `node_ids` was given. `node_ids` becomes `mapping` as in the other models, and a mapping with another number of IDs raises a `ValueError`. The alternative is to keep `n` optional. The graph is undirected and simple; if no such graph exists (`n*k` odd or k >= n), a `ValueError` is raised. `seed` comes with pull request 3.4. With `seed=None`, `torch.manual_seed()` makes the result reproducible.
    - *Changes without an error:* A script that calls `np.random.seed()` still runs but is no longer reproducible (pull request 3.4).
    - *See:* choices 12, 326; design principles.

## `pathpyG.algorithms.temporal_generative_models`

```python
# changed, pull request 2.3
def temporal_clusters(
    *,
    num_nodes: int = 30,
    num_edges: int = 560,
    num_clusters: int = 3,
    num_paths: int = 30000,
    order: int = 2,
    cluster_strength: float = 1.0,
    seed: int | torch.Generator | None = None,
) -> TemporalGraph: ...
# renamed, pull request 2.3
def higher_order_block_paths(
    num_nodes: int,
    num_clusters: int,
    num_paths: int,
    *,
    order: int = 2,
    path_length: int | None = None,
    intra_cluster_probability: float = 0.8,
    path_separation: int = 1,
    seed: int | torch.Generator | None = None,
) -> TemporalGraph: ...
```

- **`temporal_clusters`** (changed, pull request 2.3, proposed)
    - In 0.3.2: `temporal_clusters(num_nodes=30, num_edges=560, num_clusters=3, num_walks=30000, order=2, cluster_strength=1.0, seed=None) -> TemporalGraph`.
    - `num_walks` becomes `num_paths`, and all arguments are keyword-only. The result is a directed `TemporalGraph` with integer node IDs and the node attribute `node_cluster`; self-loops and repeated edges can occur. `graph.num_events` replaces `graph.m`.
    - Pull request 2.3 changes the names. Pull request 3.3 corrects how the ends of the paths are matched, so the clusters become as strong as the docstring says; the alternative is a pull request of its own in block 2. Pull request 3.4 adds `torch.Generator` as `seed` and the meaning of `seed=None`: every call gives a different graph, where today it is always the same one.
    - *Changes without an error:*
        - A call without `seed` gives a new graph every time instead of always the same one (pull request 3.4).
        - The same `seed` gives another graph than in 0.3.2, because the ends of the paths are matched differently (pull request 3.3).
    - *See:* choices 9, 12, 340; design principles.
- **`higher_order_block_paths`** (renamed, pull request 2.3)
    - In 0.3.2: `higher_order_block_walks(num_nodes, num_clusters, num_walks, order=2, walk_length=None, intra_cluster_probability=0.8, walk_separation=1, seed=None) -> TemporalGraph`.
    - `num_walks`, `walk_length` and `walk_separation` become `num_paths`, `path_length` and `path_separation`. `path_length` counts edges; `None` means the value of order. A `TemporalGraph` with integer node IDs and the node attribute `node_cluster`; `graph.num_events` replaces `graph.m`. It is directed; self-loops and repeated edges can occur. With `seed=None` every call gives a different graph; today it always gives the same one, because an unseeded `torch.Generator()` has a fixed start value. Pull request 2.3 changes the names; a `torch.Generator` as seed and the meaning of `seed=None` come with pull request 3.4.
    - *Changes without an error:* After the renaming, a call without seed gives a new graph every time instead of always the same one (pull request 3.4). With a seed the graph stays the same.
    - *See:* decision 6; choices 9, 12; design principles.

## `pathpyG.algorithms.rolling_time_window`

```python
class RollingTimeWindow:  # changed, pull request 1.2
    # changed, pull request 1.2
    def __init__(
        graph: TemporalGraph,
        window_size: int | float,
        *,
        step_size: int | float = 1,
        return_window: bool = False,
    ) -> None: ...
    def __iter__() -> Iterator[Graph | tuple[Graph, tuple[int | float, int | float]]]: ...  # changed, pull request 1.2
    # removed: RollingTimeWindow.__next__()  (pull request 1.2)
    graph: TemporalGraph  # renamed, pull request 1.2
    # removed: RollingTimeWindow.weighted  (pull request 1.2)
    # removed: RollingTimeWindow.current_time  (pull request 1.2)
```

- **`RollingTimeWindow`** (changed, pull request 1.2, proposed)
    - Every window is `get_window()` followed by `to_time_aggregated_graph()`: a simple graph with all nodes of the temporal graph, whose attribute `edge_count` is the number of events of each pair (an undirected contact counts once). The first window starts at the first event, and the last one starts no later than the last event, as today; the alternative is to stop as soon as a window contains the last event. The attributes `window_size`, `step_size` and `return_window` stay. An undirected temporal graph gives undirected windows. A static `Graph` raises a `TypeError`.
    - *Changes without an error:* The default call still runs. The number of events of each pair is in `edge_count`, not in `edge_weight`; `window["edge_weight"]` raises a `KeyError`, but `window.data.edge_weight` is `None` without an error, because PyG defines this property, and a plot no longer uses it for the width of the edges.
    - *See:* decision 2; choice 106; design principles.
- **`RollingTimeWindow.__init__`** (changed, pull request 1.2)
    - In 0.3.2: `RollingTimeWindow.__init__(temporal_graph, window_size, step_size=1, return_window=False, weighted=True)`.
    - `weighted` is removed, because the aggregated graph always has `edge_count`. The graph with one edge per event (`weighted=False`) has no replacement; use `t.get_window(start, end)` and work with its events. `window_size` and `step_size` must be positive, otherwise a `ValueError` is raised.
    - *See:* decision 2; design principles.
- **`RollingTimeWindow.__iter__`** (changed, pull request 1.2, proposed)
    - In 0.3.2: `RollingTimeWindow.__iter__()`.
    - Returns a new iterator that starts at the first window, so the object can be used in several loops, also nested ones. The method `__next__` of the object is removed. The method had no return annotation before. Since 0.3.2 every loop starts at the first window; only `next(windows)` on the object itself goes away. The alternative is to keep `__next__`.
    - *See:* decision 2; choice 106.
- **`RollingTimeWindow.__next__`** (removed, pull request 1.2, proposed)
    - In 0.3.2: `RollingTimeWindow.__next__()`.
    - The object is no longer its own iterator; `iter(windows)` gives one. `next(windows)` raises a `TypeError`. The alternative is to keep it, which makes two loops over the same object disturb each other.
    - *See:* decision 2; choice 106.
- **`RollingTimeWindow.graph`** (renamed, pull request 1.2)
    - In 0.3.2: `RollingTimeWindow.g -> TemporalGraph`.
    - The name follows the argument.
    - *See:* choice 106; design principles.
- **`RollingTimeWindow.weighted`** (removed, pull request 1.2)
    - In 0.3.2: `RollingTimeWindow.weighted -> bool`.
    - It goes with the argument of the same name; the aggregated graph always has `edge_count`.
    - *See:* decision 2; choice 106.
- **`RollingTimeWindow.current_time`** (removed, pull request 1.2, proposed)
    - In 0.3.2: `RollingTimeWindow.current_time -> int | float`.
    - The start of the next window moves into the iterator, because every loop has its own. The alternative is to keep it on the object, which goes together with `__next__`.
    - *See:* decision 2; choice 106.

## `pathpyG.algorithms.weisfeiler_leman`

```python
# renamed, pull request 3.2
def weisfeiler_leman_test(
    graph1: Graph,
    graph2: Graph,
    *,
    features1: Mapping[Hashable, Any] | None = None,
    features2: Mapping[Hashable, Any] | None = None,
    return_tensor: bool = False,
) -> tuple[bool, dict[Hashable, int], dict[Hashable, int]] | tuple[bool, torch.Tensor, torch.Tensor]: ...
```

- **`weisfeiler_leman_test`** (renamed, pull request 3.2, proposed)
    - In 0.3.2: `WeisfeilerLeman_test(g1, g2, features_g1=None, features_g2=None) -> Tuple[bool, List[str], List[str]]`.
    - The colours of the nodes are per-node results and therefore dictionaries by default; the alternative is to keep two lists. The two graphs may use the same node IDs; this restriction has to go, because graphs without given IDs now all have the IDs 0 to n-1. Features for only one graph, or not for all nodes, raise a `ValueError` (pull request 3.3), as does a directed graph together with an undirected one. In a directed graph the neighbours are the successors, as today. Every parallel edge counts, which distinguishes more graphs; the alternative is to merge them. A self-loop makes a node its own neighbour.
    - *Changes without an error:* After the renaming, iterating over or sorting the second and third result gives node IDs instead of colours, so `sorted(c1) == sorted(c2)` compares IDs. Use `c1.values()`.
    - *See:* decision 4; choices 10, 316, 540; design principles.

## `pathpyG.statistics.degrees`

```python
# changed, pull request 3.2
def degree_sequence(
    graph: Graph,
    *,
    mode: Literal["in", "out", "total"] = "total",
    return_tensor: bool = False,
) -> dict[Hashable, int] | torch.Tensor: ...
# changed, pull request 3.2
def degree_distribution(
    graph: Graph,
    *,
    mode: Literal["in", "out", "total"] = "total",
) -> torch.Tensor: ...
# changed, pull request 3.2
def degree_raw_moment(
    graph: Graph,
    k: int,
    *,
    mode: Literal["in", "out", "total"] = "total",
) -> float: ...
# changed, pull request 3.2
def degree_central_moment(
    graph: Graph,
    k: int,
    *,
    mode: Literal["in", "out", "total"] = "total",
) -> float: ...
def mean_degree(graph: Graph, *, mode: Literal["in", "out", "total"] = "total") -> float: ...  # changed, pull request 3.2
# changed, pull request 3.2
def degree_generating_function(
    graph: Graph,
    x: float | Sequence[float] | np.ndarray | torch.Tensor,
    *,
    mode: Literal["in", "out", "total"] = "total",
) -> float | torch.Tensor: ...
# changed, pull request 3.2
def degree_assortativity(
    graph: Graph,
    *,
    mode: Literal["in", "out", "total"] = "total",
) -> float: ...
# changed, pull request 3.2
def mean_neighbor_degree(
    graph: Graph,
    *,
    mode: Literal["in", "out", "total"] = "total",
    exclude_backlink: bool = False,
) -> float: ...
```

- **`degree_sequence`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `degree_sequence(graph, mode='total') -> torch.Tensor`.
    - A dictionary over all nodes by default, like every result with one value per node.
    - In a directed graph `mode` chooses incoming, outgoing or all edges; with `"total"` a self-loop counts twice. In an undirected graph `mode` is ignored and a self-loop counts once. Every parallel edge counts. These rules hold for all functions of this module.
    - The default of `mode` differs: `Graph.degrees()` counts incoming edges, the functions of this module count all edges. The alternative is to give `Graph.degrees()` no default.
    - There is no `edge_attr`; the alternative is to add it now. It can be added later without breaking code.
    - *Changes without an error:* The default result is a dictionary instead of a tensor. Iterating over it, `sum()`, `max()`, `min()`, `sorted()` and `list()` use the node IDs instead of the degrees, which runs without an error for integer IDs. `degrees[i]` looks up the node with ID i instead of index i. Tensor methods such as `.float()` raise an `AttributeError`.
    - *See:* decision 4; choices 5, 10, 13, 311, 318; design principles.
- **`degree_distribution`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `degree_distribution(graph, mode='total') -> torch.Tensor`.
    - The result stays a tensor of length `d_max` + 1, because it is indexed by the degree and not by a node; the alternative is a dictionary {degree: share}. The rules for `mode`, self-loops and parallel edges are those of `degree_sequence()`.
    - *See:* choices 5, 315; design principles.
- **`degree_raw_moment`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `degree_raw_moment(graph, k=1, mode='total') -> float`.
    - `k` is required, because the order of the moment is the actual argument; the alternative is `k` as an option with the default 1. The rules for `mode`, self-loops and parallel edges are those of `degree_sequence()`.
    - *See:* choices 5, 314; design principles.
- **`degree_central_moment`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `degree_central_moment(graph, k=1, mode='total') -> float`.
    - `k` is required, because the order of the moment is the actual argument; the alternative is `k` as an option with the default 1. With the old default 1 the result was always 0. The rules for `mode`, self-loops and parallel edges are those of `degree_sequence()`.
    - *See:* choices 5, 314; design principles.
- **`mean_degree`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `mean_degree(graph, mode='total') -> float`.
    - The mean of `degree_sequence()`, with the same rules for `mode`, self-loops and parallel edges. There is no `edge_attr`; the alternative is to add it now.
    - *Changes without an error:* The value is computed in double precision, so the last digits differ.
    - *See:* choices 5, 13, 311; design principles.
- **`degree_generating_function`** (changed, pull request 3.2)
    - In 0.3.2: `degree_generating_function(graph, x, mode='total') -> float | torch.Tensor`.
    - One number gives a plain Python number, several numbers give a tensor of the same length. An integer `x` is accepted too; today it raises a `TypeError` (pull request 3.3). The rules for `mode`, self-loops and parallel edges are those of `degree_sequence()`.
    - *See:* choices 5, 10; design principles.
- **`degree_assortativity`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `degree_assortativity(graph, mode='total') -> float`.
    - The correlation between the degrees at the two ends of an edge. In a directed graph it runs along the edges, from source to target, with the same mode at both ends, also for `"total"`, as in 0.3.2. If all degrees are equal or there is no edge, the result is `nan`, also as in 0.3.2; the alternative is a `ValueError`. The rules for `mode`, self-loops and parallel edges are those of `degree_sequence()`.
    - *See:* choices 5, 332, 335; design principles.
- **`mean_neighbor_degree`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `mean_neighbor_degree(graph, mode='total', exclude_backlink=False) -> float`.
    - The mean degree of the node one arrives at when following an edge. In a directed graph the neighbours are the successors. The mean runs over all edge ends, so a neighbour behind two parallel edges counts twice and an undirected self-loop once; the alternative is the simple graph. A graph without edges gives `nan` instead of a `ZeroDivisionError`. The rules for `mode`, self-loops and parallel edges are those of `degree_sequence()`. The definitions come with pull request 3.3.
    - `exclude_backlink=True` leaves out the edge just followed and one edge back, if there is one; further parallel edges still count. For a directed edge from i to j this is 1 less in mode `"in"`, 1 less in mode `"out"` if an edge from j to i exists, and both in mode `"total"`. The alternative is to leave out only the edge just followed.
    - *Changes without an error:*
        - On an undirected graph with self-loops the value is slightly larger, because the sum is divided by the number of edge ends and not by 2m (pull request 3.3).
        - With `exclude_backlink=True` and `mode="total"` on a directed graph, the value is smaller if an edge has a reverse edge or is a self-loop (pull request 3.3); the modes `"in"` and `"out"` keep the values of 0.3.2.
    - *See:* choices 5, 332, 336; design principles.

## `pathpyG.statistics.clustering`

```python
# changed, pull request 3.2
def local_clustering_coefficient(
    graph: Graph,
    *,
    return_tensor: bool = False,
) -> dict[Hashable, float] | torch.Tensor: ...
def mean_clustering_coefficient(graph: Graph) -> float: ...  # renamed, pull request 3.2
def closed_triads(graph: Graph, node: Hashable) -> set[tuple[Hashable, Hashable]]: ...  # changed, pull request 3.2
```

- **`local_clustering_coefficient`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `local_clustering_coefficient(g, u) -> float`.
    - Returns the values of all nodes instead of one; the alternative is to keep the node as a second argument. A node with fewer than two neighbours has 0. In a directed graph, all triangles through the node count in any orientation, over all possible ones (Fagiolo 2007, as in networkx); the alternative is today's definition, which looks only at successors. Parallel edges and self-loops are ignored. The new definition comes with pull request 3.3.
    - *Changes without an error:* The old call with a node is a `TypeError`. After the migration: for directed graphs the values change, because the definition changes from successors only to all orientations (pull request 3.3). For graphs with parallel edges the values change too, because 0.3.2 counts parallel edges in the degree (pull request 3.3). Undirected graphs without parallel edges keep the values of 0.3.2.
    - *See:* decision 4; choices 5, 10, 313, 334; design principles.
- **`mean_clustering_coefficient`** (renamed, pull request 3.2, proposed)
    - In 0.3.2: `avg_clustering_coefficient(g) -> float`.
    - The mean of the local coefficients over all nodes, nodes with fewer than two neighbours count as 0. In a directed graph, all triangles through the node count in any orientation, over all possible ones (Fagiolo 2007, as in networkx); the alternative is today's definition, which looks only at successors. Parallel edges and self-loops are ignored.
    - *Changes without an error:* After the renaming: for directed graphs the values change, because the definition changes from successors only to all orientations (pull request 3.3). For graphs with parallel edges the values change too, because 0.3.2 counts parallel edges in the degree (pull request 3.3). Undirected graphs without parallel edges keep the values of 0.3.2.
    - *See:* choices 5, 10, 334, 540; design principles.
- **`closed_triads`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `closed_triads(g, v) -> Set`.
    - The edges between two neighbours of a node; in an undirected graph each edge is listed in both directions. In a directed graph predecessors and successors are neighbours. Parallel edges and self-loops are ignored. Proposed: private from pull request 5.2, because it is a helper that the clustering coefficient no longer needs. The alternative is to keep it public.
    - *Changes without an error:* For directed graphs the set can contain more edges, because predecessors count as neighbours too (pull request 3.3).
    - *See:* decision 10; choices 5, 334, 512; design principles.

## `pathpyG.statistics.node_similarities`

```python
def inverse_path_length(graph: Graph, v: Hashable, w: Hashable) -> float: ...  # pull request 3.2
# new, pull request 3.2
def pairwise_inverse_path_length(
    graph: Graph,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
def common_neighbors(graph: Graph, v: Hashable, w: Hashable) -> int: ...  # changed, pull request 3.2
# new, pull request 3.2
def pairwise_common_neighbors(
    graph: Graph,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
def overlap_coefficient(graph: Graph, v: Hashable, w: Hashable) -> float: ...  # pull request 3.2
# new, pull request 3.2
def pairwise_overlap_coefficient(
    graph: Graph,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
def jaccard_similarity(graph: Graph, v: Hashable, w: Hashable) -> float: ...  # pull request 3.2
# new, pull request 3.2
def pairwise_jaccard_similarity(
    graph: Graph,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
def adamic_adar_index(graph: Graph, v: Hashable, w: Hashable) -> float: ...  # changed, pull request 3.2
# new, pull request 3.2
def pairwise_adamic_adar_index(
    graph: Graph,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
def cosine_similarity(graph: Graph, v: Hashable, w: Hashable) -> float: ...  # changed, pull request 3.2
# new, pull request 3.2
def pairwise_cosine_similarity(
    graph: Graph,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
def katz_index(graph: Graph, v: Hashable, w: Hashable, beta: float) -> float: ...  # changed, pull request 3.2
# new, pull request 3.2
def pairwise_katz_index(
    graph: Graph,
    beta: float,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
def leicht_holme_newman_index(graph: Graph, v: Hashable, w: Hashable, alpha: float) -> float: ...  # renamed, pull request 3.2
# new, pull request 3.2
def pairwise_leicht_holme_newman_index(
    graph: Graph,
    alpha: float,
    *,
    pairs: Sequence[tuple[Hashable, Hashable]] | None = None,
) -> torch.Tensor: ...
```

- **`inverse_path_length`** (pull request 3.2). For many pairs, call `pairwise_inverse_path_length()` once. 1 over the number of edges on a shortest path from v to w: 0 without a path, inf for v = w. In a directed graph the order of v and w matters. Parallel edges and self-loops have no effect. *See:* choices 5, 10, 307.
- **`pairwise_inverse_path_length`** (new, pull request 3.2, proposed). The values of `inverse_path_length` for many pairs in one call. With pairs, a tensor with one number per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. 1 over the number of edges on a shortest path from v to w: 0 without a path, inf for v = w. In a directed graph the order of v and w matters. Parallel edges and self-loops have no effect. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312.
- **`common_neighbors`** (changed, pull request 3.2)
    - In 0.3.2: `common_neighbors(graph, v, w) -> float`.
    - For many pairs, call `pairwise_common_neighbors()` once. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count.
    - *See:* choices 5, 10, 307.
- **`pairwise_common_neighbors`** (new, pull request 3.2, proposed). The values of `common_neighbors` for many pairs in one call. With pairs, a tensor with one integer per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312.
- **`overlap_coefficient`** (pull request 3.2, proposed). For many pairs, call `pairwise_overlap_coefficient()` once. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. If one of the nodes has no neighbour, the value is 0 instead of a `ZeroDivisionError`; the alternative is nan. *See:* choices 5, 10, 307, 333.
- **`pairwise_overlap_coefficient`** (new, pull request 3.2, proposed). The values of `overlap_coefficient` for many pairs in one call. With pairs, a tensor with one number per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. If one of the nodes has no neighbour, the value is 0 instead of a `ZeroDivisionError`; the alternative is nan. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312, 333.
- **`jaccard_similarity`** (pull request 3.2, proposed). For many pairs, call `pairwise_jaccard_similarity()` once. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. Two nodes without any neighbour have the value 1, as today; the alternative is 0, as in networkx. *See:* choices 5, 10, 307, 333.
- **`pairwise_jaccard_similarity`** (new, pull request 3.2, proposed). The values of `jaccard_similarity` for many pairs in one call. With pairs, a tensor with one number per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. Two nodes without any neighbour have the value 1, as today; the alternative is 0, as in networkx. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312, 333.
- **`adamic_adar_index`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `adamic_adar_index(graph, v, w) -> float`.
    - For many pairs, call `pairwise_adamic_adar_index()` once. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. A common neighbour that has only one neighbour itself adds 0 instead of making the value infinite; the alternative is a `ValueError`.
    - *Changes without an error:* Pairs with a common neighbour that has only one neighbour get a finite value instead of inf (pull request 3.3). In an undirected graph without self-loops this happens only for v = w. The value also changes if a common neighbour has parallel edges, because they are counted in its degree today and count as one in 0.3.3 (pull request 3.3).
    - *See:* choices 5, 10, 307, 333.
- **`pairwise_adamic_adar_index`** (new, pull request 3.2, proposed). The values of `adamic_adar_index` for many pairs in one call. With pairs, a tensor with one number per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. A common neighbour that has only one neighbour itself adds 0 instead of making the value infinite; the alternative is a `ValueError`. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312, 333.
- **`cosine_similarity`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `cosine_similarity(graph, v, w) -> float`.
    - For many pairs, call `pairwise_cosine_similarity()` once. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. If one of the nodes has no neighbour, the value is 0, as in 0.3.2. The alternative is to count parallel edges, as the adjacency matrix does.
    - *Changes without an error:* The value changes for a graph with parallel edges, which are counted in the adjacency matrix today and count as one in 0.3.3 (pull request 3.3).
    - *See:* choices 5, 10, 307, 333.
- **`pairwise_cosine_similarity`** (new, pull request 3.2, proposed). The values of `cosine_similarity` for many pairs in one call. With pairs, a tensor with one number per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. Neighbours are sets: parallel edges give one neighbour, a self-loop makes a node its own neighbour, and in a directed graph only the successors count. If one of the nodes has no neighbour, the value is 0, as in 0.3.2. The alternative is to count parallel edges, as the adjacency matrix does. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312, 333.
- **`katz_index`** (changed, pull request 3.2, proposed)
    - In 0.3.2: `katz_index(graph, v, w, beta) -> float`.
    - For many pairs, call `pairwise_katz_index()` once. In a directed graph the paths follow the edges. Parallel edges count as one, a self-loop counts as an edge of length 1. A `beta` of 1 over the largest eigenvalue or more raises a `ValueError`, as in 0.3.2. The alternative is to count parallel edges, as the adjacency matrix does.
    - *Changes without an error:* The value changes for a graph with parallel edges, which are counted in the adjacency matrix today and count as one in 0.3.3 (pull request 3.3).
    - *See:* choices 5, 10, 307.
- **`pairwise_katz_index`** (new, pull request 3.2, proposed). The values of `katz_index` for many pairs in one call. With pairs, a tensor with one number per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. In a directed graph the paths follow the edges. Parallel edges count as one, a self-loop counts as an edge of length 1. A `beta` of 1 over the largest eigenvalue or more raises a `ValueError`, as in 0.3.2. The alternative is to count parallel edges, as the adjacency matrix does. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312.
- **`leicht_holme_newman_index`** (renamed, pull request 3.2, proposed)
    - In 0.3.2: `LeichtHolmeNewman_index(graph, v, w, alpha) -> float`.
    - For many pairs, call `pairwise_leicht_holme_newman_index()` once. In a directed graph the paths follow the edges. Parallel edges count as one, a self-loop counts as an edge of length 1. An `alpha` of 1 or more raises a `ValueError`, as in 0.3.2. A node without edges has the value 0 with every node instead of a `RuntimeError` for the whole graph. In a directed graph the degree is in-degree plus out-degree, as today; the alternative is the out-degree of v and the in-degree of w. A graph without cycles raises a `ValueError`, as in 0.3.2; this error comes before the rule that a node without edges has the value 0.
    - *Changes without an error:* After the renaming: the value changes for a graph with parallel edges, which are counted in the adjacency matrix today and count as one in 0.3.3 (pull request 3.3).
    - *See:* choices 5, 10, 307, 333, 337; design principles.
- **`pairwise_leicht_holme_newman_index`** (new, pull request 3.2, proposed). The values of `leicht_holme_newman_index` for many pairs in one call. With pairs, a tensor with one number per pair in the given order; without pairs, a dense n x n tensor in index order, which needs memory for `n*n` numbers. An unknown ID raises a `KeyError`. In a directed graph the paths follow the edges. Parallel edges count as one, a self-loop counts as an edge of length 1. An `alpha` of 1 or more raises a `ValueError`, as in 0.3.2. A node without edges has the value 0 with every node instead of a `RuntimeError` for the whole graph. In a directed graph the degree is in-degree plus out-degree, as today; the alternative is the out-degree of v and the in-degree of w. A graph without cycles raises a `ValueError`, as in 0.3.2; this error comes before the rule that a node without edges has the value 0. The alternative is one function for all measures, with an argument for the measure. *See:* choices 5, 307, 312, 333, 337.

## `pathpyG.nn.dbgnn`

```python
class BipartiteGraphOperator:
    def __init__(in_ch: int, out_ch: int) -> None: ...
    def forward(
        x: tuple[torch.Tensor, torch.Tensor],
        bipartite_index: torch.Tensor,
        n_ho: int,
        n_fo: int,
    ) -> torch.Tensor: ...
    def message(x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor: ...

class DBGNN:  # pull request 4.4
    # changed, pull request 4.4
    def __init__(
        num_classes: int,
        num_features: dict[str, int],
        hidden_dims: list[int],
        *,
        p_dropout: float = 0.0,
    ) -> None: ...
    def forward(data: HeteroData) -> torch.Tensor: ...  # changed, pull request 4.4
    def embed(data: HeteroData, node_type: str) -> torch.Tensor: ...  # new, pull request 4.4
```

- **`BipartiteGraphOperator`** (proposed). A layer that only `DBGNN` uses. Proposed: private from pull request 5.2. The alternative is to keep it public and to list it in `pp.nn.__all__`. *See:* decision 10; choice 511.
- **`BipartiteGraphOperator.__init__`** (proposed). Proposed: private together with the class. The alternative is to keep both public. *See:* decision 10; choice 511.
- **`BipartiteGraphOperator.forward`** (proposed). `DBGNN` fills `bipartite_index` from the edge type `("order_k", "projects_to", "order_1")`. Proposed: private together with the class. The alternative is to keep both public. *See:* decision 10; choice 511.
- **`BipartiteGraphOperator.message`** (proposed). Proposed: private together with the class. The alternative is to keep both public. *See:* decision 10; choice 511.
- **`DBGNN`** (pull request 4.4). Still combines order 1 with one higher order. The generalised model over all orders is not part of 0.3.3; it needs only further node types in the same `HeteroData` object. The attributes `first_order_layers`, `higher_order_layers`, `bipartite_layer` and lin stay reachable but are documented as internal; `embed()` replaces the one use of them in the tutorial. *See:* decision 7; choice 423.
- **`DBGNN.__init__`** (changed, pull request 4.4, proposed)
    - In 0.3.2: `DBGNN.__init__(num_classes, num_features, hidden_dims, p_dropout=0.0)`.
    - `num_features` maps the node types to their number of input features, for example `{"order_1": 34, "order_2": 117}`. It must hold `"order_1"` and at most one further order; with `"order_1"` alone both parts of the model read order 1. The keys tell the model which order to read from an object that holds several. For a node type without `x` the number is its number of nodes: the model then holds a learnable table with one row per node, which computes the same as the old one-hot matrix without storing it. A list or tuple raises a `TypeError` that shows the new form. The alternative is to keep the pair (first order, higher order) and accept only objects with exactly these two node types.
    - *Changes without an error:* Nothing changes with `model.eval()` and the same weights. During training without `x`, dropout must drop whole rows of the table, as it did with the one-hot matrix; the random numbers are drawn differently, so a training run with the same torch seed gives other weights.
    - *See:* decision 7; choice 421; design principles.
- **`DBGNN.forward`** (changed, pull request 4.4, proposed)
    - In 0.3.2: `DBGNN.forward(data) -> torch.Tensor`.
    - Returns one row per node of `"order_1"` and one column per class, as today. It reads `x` if present, and `edge_weight` of the node and edge types described at `MultiOrderModel.to_hetero_data()`.
    - An old `Data` object raises a `TypeError` that names `to_hetero_data()`. A missing node or edge type raises a `KeyError`. An `x` with another number of columns than `num_features` raises a `ValueError`. An `x` set on the object itself instead of on a node type raises a `ValueError`; the alternative is to ignore it.
    - *Changes without an error:* The output changes for a temporal graph with an attribute `edge_weight` that is no longer used automatically (see `from_temporal_graph`). Outside this method: `data.y = labels` still runs on a `HeteroData` object but does not attach the labels to a node type, so `RandomNodeSplit` creates no masks for them; write `data["order_1"].y`.
    - *See:* decision 7; choices 421, 422.
- **`DBGNN.embed`** (new, pull request 4.4, proposed). The embedding of the nodes of one type: the output of the last graph convolution of that order with its activation, one row per node, before the projection to order 1. An unknown node type raises a `KeyError`. The tutorial needs it: it computes the embedding of the second-order nodes by hand from the layers, which become internal, and from `x_h`, which no longer exists; the new form is `model.eval()`, then `model.embed(data, "order_2").detach()`. The tutorial left out the activation, so its numbers change. The alternative is to promise the layer attributes and the learnable tables as public. *See:* decision 7; choice 423.

## `pathpyG.io.pandas`

```python
# removed: df_to_graph(df, is_undirected=False, multiedges=False, num_nodes=None)  (pull request 4.2)
# removed: df_to_temporal_graph(df, multiedges=False, timestamp_format='%Y-%m-%d %H:%M:%S', time_rescale=1, num_nodes=None)  (pull request 4.2)
# removed: graph_to_df(graph, node_indices=False)  (pull request 4.2)
# removed: temporal_graph_to_df(graph, node_indices=False)  (pull request 4.2)
# removed: add_node_attributes(df, g)  (pull request 4.2)
# removed: add_edge_attributes(df, g, time_attr=None)  (pull request 4.2)
# removed: read_csv_graph(filename, sep=',', header=True, is_undirected=False, multiedges=False, **kwargs)  (pull request 4.2)
# removed: read_csv_temporal_graph(filename, sep=',', header=True, timestamp_format='%Y-%m-%d %H:%M:%S', time_rescale=1, **kwargs)  (pull request 4.2)
# removed: write_csv(graph, node_indices=False, path_or_buf=None, **pdargs)  (pull request 4.2)

# renamed: read_csv_path_data -> pathpyG.io.path_data.read_path_data  (pull request 4.2)
```

- **`df_to_graph`** (removed, pull request 4.2)
    - In 0.3.2: `df_to_graph(df, is_undirected=False, multiedges=False, num_nodes=None) -> Graph`.
    - Replaced by the constructor `Graph.from_dataframe`. Data frames without column names are no longer interpreted by position; name the columns first. `num_nodes` goes: isolated nodes come from the node table.
    - *Changes without an error:* The old name fails, but the replacement can give another graph for the same data. Repeated edges are kept and make the graph a multigraph; the old function dropped all but the first unless `multiedges=True` was given. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
    - *See:* decision 8; choices 2, 5, 11.
- **`df_to_temporal_graph`** (removed, pull request 4.2)
    - In 0.3.2: `df_to_temporal_graph(df, multiedges=False, timestamp_format='%Y-%m-%d %H:%M:%S', time_rescale=1, num_nodes=None) -> TemporalGraph`.
    - Replaced by the constructor `TemporalGraph.from_dataframe`. `timestamp_format` goes: convert text with `pd.to_datetime` first, otherwise an error says so. `time_rescale` goes: divide the column before the call, or use `time_unit` for dates. The time stamps are stored as `edge_time`.
    - *Changes without an error:* The old name fails, but the replacement can give another graph for the same data. Dates become seconds since 1970 instead of seconds since the first time stamp, so every time stamp differs by a constant. Exact duplicates of an event (same nodes, same time) are kept; the old function dropped them unless `multiedges=True` was given. Decimal time stamps are kept as they are; up to 0.3.1 they were rounded down. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
    - *See:* decision 8; K3; choices 11, 402.
- **`graph_to_df`** (removed, pull request 4.2)
    - In 0.3.2: `graph_to_df(graph, node_indices=False) -> pd.DataFrame`.
    - Replaced by the method `Graph.to_dataframe`, which always returns the pair (edges, nodes), so isolated nodes and node attributes are no longer lost. The columns are source and target instead of v and w. `node_indices` goes; the indices are in `g.data.edge_index`, or map the column with `g.mapping.to_idxs`.
    - *Changes without an error:* The old name fails, but for an undirected graph the edge table of the replacement has one row per edge, where the old table had one row for each direction. This follows from choice 2, which reads one row as one undirected edge.
    - *See:* decision 8; choice 11.
- **`temporal_graph_to_df`** (removed, pull request 4.2)
    - In 0.3.2: `temporal_graph_to_df(graph, node_indices=False) -> pd.DataFrame`.
    - Replaced by the method `TemporalGraph.to_dataframe`, which always returns the pair (edges, nodes). The columns are source, target and time instead of v, w and t. `node_indices` goes, as for `graph_to_df`.
    - *Changes without an error:* The old name fails, but for an undirected temporal graph the edge table of the replacement has one row per contact, where the old table had one row for each direction.
    - *See:* decision 8; choice 11.
- **`add_node_attributes`** (removed, pull request 4.2)
    - In 0.3.2: `add_node_attributes(df, g)`.
    - For a new graph, pass a node table to `Graph.from_dataframe()`. For an existing graph, assign a tensor in node order with `g["node_x"] = values`; the [migration guide](migration.md) shows the line that reads the values from a table.
    - *See:* decisions 8, 10.
- **`add_edge_attributes`** (removed, pull request 4.2)
    - In 0.3.2: `add_edge_attributes(df, g, time_attr=None) -> None`.
    - For a new graph, edge attributes are columns of the edge table. For an existing graph, assign a tensor in the order of `g.edges` with `g["edge_x"] = values`, or in the order of `t.temporal_edges` for a `TemporalGraph`; the [migration guide](migration.md) shows the line that reads the values from a table. On an undirected graph `g.edges` lists both directions, so the table needs both.
    - *Changes without an error:* The old name fails, but a replacement that merges the tables with pandas' default (`how="inner"`) loses every edge that finds no partner, without an error; on an undirected graph this includes edges that the table names in the other direction.
    - *See:* decisions 8, 10.
- **`read_csv_graph`** (removed, pull request 4.2)
    - In 0.3.2: `read_csv_graph(filename, sep=',', header=True, is_undirected=False, multiedges=False, **kwargs) -> Graph`.
    - pandas reads the file, and `Graph.from_dataframe()` builds the graph. For a file without a header use `header=None` and rename the columns afterwards.
    - *Changes without an error:* The old name fails, but the replacement can give another graph for the same file. Repeated edges are kept and make the graph a multigraph; the old function dropped all but the first unless `multiedges=True` was given. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
    - *See:* decision 8; choice 11.
- **`read_csv_temporal_graph`** (removed, pull request 4.2)
    - In 0.3.2: `read_csv_temporal_graph(filename, sep=',', header=True, timestamp_format='%Y-%m-%d %H:%M:%S', time_rescale=1, **kwargs) -> TemporalGraph`.
    - pandas reads the file, the constructor builds the graph. For a file without a header see the note on `read_csv_graph`.
    - *Changes without an error:* The old name fails, but the replacement can give another graph for the same file. Dates become seconds since 1970 instead of seconds since the first time stamp, so every time stamp differs by a constant. Exact duplicates of an event are kept instead of dropped. Decimal time stamps are kept as they are; up to 0.3.1 they were rounded down. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
    - *See:* decision 8; K3; choice 11.
- **`write_csv`** (removed, pull request 4.2)
    - In 0.3.2: `write_csv(graph, node_indices=False, path_or_buf=None, **pdargs) -> None`.
    - The method gives the tables, pandas writes them. The header is source, target (and time) instead of v, w (and t). Write the node table too if isolated nodes or node attributes matter.
    - *Changes without an error:* The old name fails, but for an undirected graph the new file has one row per edge instead of one row for each direction. Read it back with `directed=False`.
    - *See:* decision 8; choice 11.

## `pathpyG.io.sql`

```python
# removed: read_sql(db_path, edge_table='edges', node_table=None, source_name='source', target_name='target', time_name=None, node_name='node_id', timestamp_format='%Y-%m-%d %H:%M:%S', time_rescale=1)  (pull request 4.2)
# removed: write_sql(g, db_path, edge_table='edges', node_table='nodes')  (pull request 4.2)
```

- **`read_sql`** (removed, pull request 4.2)
    - In 0.3.2: `read_sql(db_path, edge_table='edges', node_table=None, source_name='source', target_name='target', time_name=None, node_name='node_id', timestamp_format='%Y-%m-%d %H:%M:%S', time_rescale=1) -> Graph`.
    - pandas reads the tables, the constructor builds the graph; this also works with databases other than SQLite. A file written by `write_sql` has the columns `v`, `w` and `t`, and `v` in the node table.
    - *Changes without an error:* The old name fails, but the replacement can give another graph for the same database. Repeated edges are kept and make the graph a multigraph; the old function always dropped all but the first. For a temporal graph, dates become seconds since 1970 instead of seconds since the first time stamp, so every time stamp differs by a constant. Node IDs that are numbers stored as text are ordered by number instead of as text, so node indices and tensors in node order differ; pass `nodes=` to fix the order.
    - *See:* decision 8; choice 408.
- **`write_sql`** (removed, pull request 4.2)
    - In 0.3.2: `write_sql(g, db_path, edge_table='edges', node_table='nodes') -> None`.
    - The method gives the two tables, pandas writes them.
    - *Changes without an error:* The old name fails, but for an undirected graph the edge table has one row per edge instead of one row for each direction.
    - *See:* decision 8; choice 408.

## `pathpyG.io.path_data`

```python
# renamed, pull request 4.2
def read_path_data(
    path_or_buf: str | os.PathLike[str] | TextIO,
    *,
    has_weights: bool = True,
    sep: str = ",",
    device: torch.device | str | None = None,
) -> PathData: ...
```

- **`read_path_data`** (renamed, pull request 4.2, proposed)
    - In 0.3.2: `read_csv_path_data(path_or_buf=None, weight=True, sep=',', device=None) -> PathData`.
    - Reads a text file in which each line is one path of any length, by default with its weight at the end. The file has to be given. Blank lines are skipped, compressed files work, and node IDs stay text. `weight` becomes `has_weights`, because elsewhere `weight` is the name of an attribute. The alternative is to keep the name `read_csv_path_data` and the argument `weight`.
    - *See:* choices 9, 409, 410; design principles.

## `pathpyG.io.netzschleuder`

```python
# changed, pull request 4.3
def list_netzschleuder_records(
    *,
    tags: str | Sequence[str] | None = None,
    base_url: str = "https://networks.skewed.de",
) -> list[str]: ...
# changed, pull request 4.3
def read_netzschleuder_record(
    name: str,
    *,
    base_url: str = "https://networks.skewed.de",
) -> dict[str, Any]: ...
# renamed, pull request 4.3
def read_netzschleuder(
    name: str,
    network: str | None = None,
    *,
    time_col: str | None = "auto",
    node_id_col: str | None = None,
    directed: bool | None = None,
    multi_edges: bool | None = None,
    base_url: str = "https://networks.skewed.de",
) -> BaseGraph: ...
```

- **`list_netzschleuder_records`** (changed, pull request 4.3, proposed)
    - In 0.3.2: `list_netzschleuder_records(base_url='https://networks.skewed.de', **kwargs) -> Union[list, dict]`.
    - Always returns the list of record names. `tags` selects the records with at least one of the given tags. Any other argument raises a `TypeError`; today it is sent to the server. The alternative is to keep passing arguments on and to return a list or a dictionary.
    - *See:* decision 8; choices 417, 418, 419; design principles.
- **`read_netzschleuder_record`** (changed, pull request 4.3, proposed)
    - In 0.3.2: `read_netzschleuder_record(name, base_url='https://networks.skewed.de') -> dict`.
    - Returns the metadata of a record as a dictionary; `read_netzschleuder()` reads the graph. The alternative name is `read_netzschleuder_metadata`.
    - *See:* decision 8; choices 418, 419; design principles.
- **`read_netzschleuder`** (renamed, pull request 4.3, proposed)
    - In 0.3.2: `read_netzschleuder_graph(name, network=None, multiedges=False, time_attr=None, base_url='https://networks.skewed.de') -> Union[Graph, TemporalGraph]`.
    - Returns a `Graph` or a `TemporalGraph`.
    - `directed` and `multi_edges`: `None` takes the value from the metadata of the record. If the metadata does not say whether the network is directed, `directed` has to be given. Parallel edges in a network that is declared simple, by its metadata or by `multi_edges=False`, give a warning and a multigraph.
    - `time_col`: with `"auto"`, an edge column named `time` gives a `TemporalGraph`; if the metadata has no tag for temporal data, there is also a warning. If the record has the tag `Timestamps` but no such column, the graph is static, and a warning lists the columns; the alternative is to accept a column named `timestamp` as well. `None` always reads a static graph. Time stamps given as text become seconds since 1970; the alternative is an error.
    - Attributes: columns become `edge_<name>` and `node_<name>`, and none is used as a weight. `node_id_col` names the column with the node IDs, whose values must be complete and distinct. Statistics are stored with the prefix `analyses_`, the fields of the record with the prefix `record_`; the alternatives are no prefix, or one dictionary for the fields.
    - A record with several networks needs `network`; without it a `ValueError` lists their names.
    - *Changes without an error:* The old name fails, but a call in which only the name is replaced can give another graph. Networks with a time column become a `TemporalGraph` unless `time_col=None` is given; without `time_attr` they were static. Parallel edges are kept; they were dropped unless `multiedges=True` was given, which changes the edge count, the degrees and everything computed from them. Undirected contact data becomes an undirected `TemporalGraph`; it was read as directed, which changes time-respecting paths and models. Time stamps given as text become seconds since 1970 instead of seconds since the first one.
    - *See:* decision 8; K3, K4, K7, K8; choices 1, 206, 412, 413, 414, 415, 416, 419.

## `pathpyG.io.datasets`

```python
def example_data(name: str) -> str: ...  # pull request 4.2
_EXAMPLE_DATA_URL: str  # private, pull request 5.2
```

- **`example_data`** (pull request 4.2, proposed). Returns the path or address of an example file. The three files with a header use `source`, `target` and `time` from pull request 4.2 on (choice 11). If there is no local copy, the address points to the release tag of the fork, so the files match the installed version. The alternative is to leave the address on the main branch of upstream, whose files have the old headers. *See:* decision 8; choices 11, 411.
- **`_EXAMPLE_DATA_URL`** (private, pull request 5.2, proposed)
    - In 0.3.2: `EXAMPLE_DATA_URL -> str`.
    - The address of the example files. Use `example_data(name)` instead. The alternative is to keep the constant public.
    - *See:* decision 10; choice 411.

## `pathpyG.utils.convert`

```python
class Index:
    def __init__() -> None: ...

def to_numpy(input_iterable: torch.Tensor | np.ndarray | list | tuple) -> np.ndarray: ...  # pull request 5.2
```

- **`Index`** (proposed). The class `torch_geometric.Index`, imported again. Proposed: removed in pull request 5.1, when `torch_geometric>=2.6` becomes the lower bound of the dependency; older versions need a placeholder for the class. The alternative is to support 2.5 further and to rename the placeholder to `_Index`. *See:* decision 10; choice 506.
- **`Index.__init__`** (proposed). Goes with the class. *See:* decision 10; choice 506.
- **`to_numpy`** (pull request 5.2, proposed). Stays public, because `pathpyG.utils` exports it today and it handles the tensor subclasses of `torch_geometric`. Unsupported input (a number, a text, a dictionary) raises a `TypeError` that names the type; today the function returns `None`. The alternative is to make it private; `tensor.cpu().numpy()` replaces it. *See:* decision 10; choice 506.

## `pathpyG.utils.tensor`

```python
# changed, pull request 5.2
def unique_rows(
    x: torch.Tensor,
    *,
    dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...
```

- **`unique_rows`** (changed, pull request 5.2)
    - In 0.3.2: `unique_rows(x, dim=0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]`.
    - Only `dim` has to be named now.
    - *See:* design principles.

## `pathpyG.utils.progress`

```python
def tqdm_console(*args, **kwargs): ...
def tqdm_disabled(it, *args, **kwargs): ...
def tqdm_notebook(*args, **kwargs): ...
```

- **`tqdm_console`** (proposed). One of the three forms between which `pp.tqdm` chooses. Proposed: private from pull request 5.2. The alternative is to keep it public. *See:* decision 10; choice 505.
- **`tqdm_disabled`** (proposed). One of the three forms between which `pp.tqdm` chooses. Proposed: private from pull request 5.2. The alternative is to keep it public. *See:* decision 10; choice 505.
- **`tqdm_notebook`** (proposed). One of the three forms between which `pp.tqdm` chooses. Proposed: private from pull request 5.2. The alternative is to keep it public. *See:* decision 10; choice 505.

## `pathpyG.visualisations.plot_function`

```python
# changed, pull request 5.2
def plot(
    graph: BaseGraph,
    *,
    kind: str | None = None,
    backend: str | None = None,
    filename: str | os.PathLike[str] | None = None,
    show_labels: bool | None = None,
    **kwargs: Any,
) -> PlotBackend: ...
# removed: FORMATS  (pull request 5.4)
# removed: PLOT_CLASSES  (pull request 5.4)

# removed: class Backends  (pull request 5.4)
```

- **`plot`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `plot(graph, kind=None, show_labels=None, **kwargs) -> PlotBackend`.
    - `kind=None` means `"temporal"` for a `TemporalGraph` and `"static"` for a `Graph`; other kinds have to be named. `backend` and `filename` now stand in the signature; the alternative is to leave them in `**kwargs`.
    - `**kwargs` takes the arguments of the chosen kind and backend. Any other name gives a `UserWarning` with the closest known argument and is ignored. An unknown kind, backend or file extension raises a `ValueError` that lists the registered ones. `kind="static"` with a `TemporalGraph` raises a `TypeError`.
    - The edge width comes from an attribute only if the call names it, for example `edge_size="edge_weight"`; the alternative is an exception for `HigherOrderGraph`, where `edge_weight` is the path count. Graph attributes named `node_color`, `node_size`, `edge_color` or `edge_size` are still used if the call does not set them; the alternative is to use them only if the call names them.
    - A dictionary for edges has the keys `(u, v)`; for an undirected edge one direction is enough, and the alternative is to ask for both. A list needs one value per stored edge. Without `show_labels`, labels are drawn only if the user gave the IDs.
    - The function is available as `pp.plot`. Pull request 5.3 changes the arguments and the edge width, pull request 5.4 the registry and the file extensions.
    - *Changes without an error:*
        - A graph with an attribute `edge_weight`, including every `HigherOrderGraph`, is drawn with the configured edge width; the old picture needs `edge_size="edge_weight"` (pull request 5.3).
        - `node={...}`, `edge={...}` and `layout_window_size` no longer carry over to later plots, so a later plot that relied on this looks different (pull request 5.3).
        - Dictionaries for a `HigherOrderGraph` or `EventGraph` are looked up by tuple ID: `node_color={("a", "b"): "red"}` was ignored and now applies (pull request 5.3).
        - `np.random.seed()` no longer fixes the positions of a spring or random layout; use `seed=` (pull request 3.4).
        - Temporal and unfolded plots begin at the first event instead of at time 0 (pull request 4.1), and an undirected temporal graph is drawn without arrowheads (pull request 5.3).
        - `filename=Path("net.png")` or `"NET.PNG"` wrote HTML into the file and now writes an image (pull request 5.4).
        - Without `show_labels=`, a graph whose IDs were not given by the user is drawn without labels (pull request 2.2). This now includes the random graph models and higher-order and event graphs over such nodes. Pass `show_labels=True` for the old picture.
        - Two changes give a warning and a different picture: `edge_weight=[...]` is no longer a second name for `edge_size`, and text keys such as `"a->b"` are no longer found (pull request 5.3).
    - *See:* decision 9; K7; choices 213, 345, 509, 514, 516, 517, 518, 519, 520, 521, 523, 524, 525, 527, 529, 537; design principles.
- **`FORMATS`** (removed, pull request 5.4)
    - In 0.3.2: `FORMATS -> dict`.
    - Replaced by `pp.visualisations.list_formats()`.
    - *See:* decision 9; choice 535.
- **`PLOT_CLASSES`** (removed, pull request 5.4)
    - In 0.3.2: `PLOT_CLASSES -> dict`.
    - Replaced by `pp.visualisations.register_plot_kind()` and `list_plot_kinds()`. The dictionaries `SUPPORTED_KINDS` of the private backend modules are removed as well.
    - *See:* decision 9.
- **`Backends`** (removed, pull request 5.4). Replaced by the registry. A backend is named by its text name, as before. *See:* decision 9.
- **`Backends.is_backend`** (removed, pull request 5.4)
    - In 0.3.2: `Backends.is_backend(backend) -> bool`.
    - The list of registered backends takes its place.
    - *See:* decision 9; choice 535.

## `pathpyG.visualisations.registry`

```python
def register_plot_kind(name: str, cls: type[PathPyPlot], *, overwrite: bool = False) -> None: ...  # new, pull request 5.4
# new, pull request 5.4
def register_backend(
    name: str,
    cls: type[PlotBackend],
    *,
    formats: Iterable[str] = (),
    overwrite: bool = False,
) -> None: ...
# new, pull request 5.4
def register_renderer(
    kind: str,
    backend: str,
    function: Callable[[PlotBackend], Any],
    *,
    overwrite: bool = False,
) -> None: ...
def list_plot_kinds(*, backend: str | None = None) -> list[str]: ...  # new, pull request 5.4
def list_backends(*, kind: str | None = None) -> list[str]: ...  # new, pull request 5.4
def list_formats() -> dict[str, str]: ...  # new, pull request 5.4
```

- **`register_plot_kind`** (new, pull request 5.4, proposed). After the call, `pp.plot(graph, kind=name)` uses the class `cls`. A name that is already registered raises a `ValueError` unless `overwrite=True`. `cls.kind` must equal `name`, otherwise a `ValueError` is raised; the alternative is that the registry writes the name into the class. *See:* decision 9; choices 530, 532.
- **`register_backend`** (new, pull request 5.4, proposed). `formats` are the file extensions for which `pp.plot` chooses this backend if the call names none. A name or an extension that is already registered raises a `ValueError` unless `overwrite=True`; the alternative is that an extension stays with the first backend. The built-in backends are registered in the same way and are imported only when they are used. *See:* decision 9; choices 530, 534, 536.
- **`register_renderer`** (new, pull request 5.4, proposed). Adds a plot kind to an existing backend. `function` gets the backend object and returns what this backend writes: `(figure, axes)` for matplotlib, TikZ code for tikz, JavaScript code for d3js, a `Scene` for manim. Kind and backend must be registered before, otherwise a `ValueError` is raised. A renderer that exists raises an error unless `overwrite=True`; the alternative is an error in every case. *See:* decision 9; choices 530, 531, 533, 534.
- **`list_plot_kinds`** (new, pull request 5.4, proposed). Names of the registered plot kinds; with `backend`, only those that it can draw. No backend is imported. The alternative is to show the names only in error messages. *See:* decision 9; choices 535, 536.
- **`list_backends`** (new, pull request 5.4, proposed). Names of the registered backends; with `kind`, only those that can draw it. A backend is listed also if its optional package is missing. The alternative is to show the names only in error messages. *See:* decision 9; choices 535, 536.
- **`list_formats`** (new, pull request 5.4, proposed). Maps each registered file extension to its backend, for example `".png"` to `"matplotlib"`. Changing the dictionary does not change the registry. The alternative is to show the formats only in error messages. *See:* decision 9; choice 535.

## `pathpyG.visualisations.pathpy_plot`

```python
class PathPyPlot:  # pull request 5.4
    def __init__() -> None: ...  # changed, pull request 5.3
    def generate() -> None: ...
    data: dict[str, Any]
    config: dict[str, Any]  # pull request 5.3
    kind: ClassVar[str]  # new, pull request 5.4
    arguments: ClassVar[frozenset[str]]  # new, pull request 5.3
```

- **`PathPyPlot`** (pull request 5.4). Available as `pp.visualisations.PathPyPlot`. Base class for own plot kinds; its documented members are `kind`, `arguments`, `data`, `config`, `__init__` and `generate`. A subclass sets `kind` and `arguments`, takes the graph as its first argument, calls `super().__init__()` and fills `self.data`. *See:* decision 9; choice 532.
- **`PathPyPlot.__init__`** (changed, pull request 5.3)
    - The signature stays. `self.config` is now a deep copy of `pp.config["visualisation"]` instead of a shallow one.
    - *Changes without an error:* Code in a subclass that changes `self.config["node"]` or `self.config["edge"]` no longer changes `pp.config`, so later plots keep their defaults.
    - *See:* decision 9.
- **`PathPyPlot.generate`**. A subclass fills `self.data` here. *See:* decision 9.
- **`PathPyPlot.data`**. For the built-in kinds it holds the data frames `"nodes"` and `"edges"`, whose columns are described at `NetworkPlot`, `TemporalNetworkPlot` and `TimeUnfoldedNetworkPlot`. For an own kind, the author of the kind decides what it holds. *See:* decision 9; choice 522.
- **`PathPyPlot.config`** (pull request 5.3). A plain dictionary: the visualisation section of the configuration plus the declared arguments of the call. Frozen keys: every declared argument of the kind and of the backend, and directed, curved and simulation for the network kinds. Other keys are internal. It is a deep copy now. *See:* decision 9.
- **`PathPyPlot.kind`** (new, pull request 5.4, proposed). Replaces the private `_kind`. The built-in values are `"static"` (until now `"network"` inside the class), `"temporal"` and `"unfolded"`. Backends compare this name, not the class. The alternative is to keep it private and to let the registry set it. *See:* decision 9; choices 532, 541.
- **`PathPyPlot.arguments`** (new, pull request 5.3, proposed). The names of all arguments this kind accepts; the base class lists width and height. A subclass writes the complete set, for example `arguments = PathPyPlot.arguments | {"key", "bins"}`. The alternative is to collect the names automatically from all parent classes; then a subclass could not drop an argument that has no effect for it. *See:* decision 9; choices 514, 520, 532.

## `pathpyG.visualisations.plot_backend`

```python
class PlotBackend:  # pull request 5.4
    def __init__(plot: PathPyPlot, show_labels: bool) -> None: ...  # pull request 5.4
    def save(filename: str | os.PathLike[str]) -> None: ...  # changed, pull request 5.3
    def show() -> None: ...
    data: dict[str, Any]
    config: dict[str, Any]  # pull request 5.3
    show_labels: bool
    kinds: ClassVar[frozenset[str]]  # new, pull request 5.4
    arguments: ClassVar[frozenset[str]]  # new, pull request 5.3
    default_arguments: ClassVar[dict[str, Any]]  # new, pull request 5.3
    kind: str  # new, pull request 5.4
    renderer: Callable[[PlotBackend], Any] | None  # new, pull request 5.4
```

- **`PlotBackend`** (pull request 5.4, proposed). Available as `pp.visualisations.PlotBackend`. Base class for own backends and the return type of `pp.plot`. Documented members: the class attributes `kinds`, `arguments` and `default_arguments`, the instance attributes `data`, `config`, `show_labels`, `kind` and `renderer`, and the methods `save` and `show`. Proposed: the helper methods of the built-in backends (`to_html`, `to_tikz`, `compile_pdf`, `get_bezier_curve` and others) stay reachable but are documented as not covered by the compatibility promise. The alternative is to promise the exporting ones, `to_html`, `to_tex`, `to_tikz` and `to_fig`. *See:* decision 9; choices 532, 538.
- **`PlotBackend.__init__`** (pull request 5.4). The signature stays: neither argument has a default, so both may be given by position. The base class now checks the plot kind and raises a `ValueError` that names the backends that can draw it. An existing own backend that does not declare kinds therefore stops with this error. *See:* decision 9.
- **`PlotBackend.save`** (changed, pull request 5.3, proposed)
    - In 0.3.2: `PlotBackend.save(filename) -> None`.
    - Path objects are accepted, and the extension is read without regard to upper or lower case. A backend that cannot write the extension raises a `ValueError` that lists the formats it can write. Today d3js writes HTML into any file, and tikz raises a bare `NotImplementedError`. All existing calls with a supported extension keep working. The alternative is to leave the behaviour for a wrong extension to each backend, as today.
    - *See:* decision 9; choices 523, 537.
- **`PlotBackend.show`**. `pp.plot` calls it when no filename is given and `pp.config["environment"]["interactive"]` is true, as today. *See:* decision 9.
- **`PlotBackend.data`**. The data of the plot. A backend reads it and does not change it, so that `save()` can be called twice. *See:* decision 9.
- **`PlotBackend.config`** (pull request 5.3). The configuration of the plot plus the arguments of the backend. It never refers to `pp.config`. *See:* decision 9.
- **`PlotBackend.show_labels`**. Part of the documented interface for own plot kinds and backends. *See:* decision 9.
- **`PlotBackend.kinds`** (new, pull request 5.4, proposed). The names of the plot kinds that the backend draws itself: d3js draws static, temporal and unfolded; matplotlib and tikz draw static and unfolded; manim draws temporal. The alternative is an argument `kinds=` of `register_backend`. *See:* decision 9; choices 532, 541.
- **`PlotBackend.arguments`** (new, pull request 5.3, proposed). The names of the arguments only this backend understands: `d3js_local` for d3js, `latex_class_options` for tikz, none for matplotlib and manim. Same name and meaning as `PathPyPlot.arguments`. The values arrive in `self.config`. The alternative is another attribute name. *See:* decision 9; choices 520, 532.
- **`PlotBackend.default_arguments`** (new, pull request 5.3, proposed). Values that `pp.plot` uses for arguments the caller did not give, if the plot kind knows them. d3js sets `{"layout": None}`, which starts the force simulation in the browser; today this is a special case written into `pp.plot`. The order is: the caller, then the backend, then `pp.config`. The alternative is to keep the special case, so that no other backend can do the same. *See:* decision 9; choice 532.
- **`PlotBackend.kind`** (new, pull request 5.4, proposed). The kind of the plot being drawn, taken from `plot.kind`. Replaces the private `_kind` that each backend sets itself. The alternative is to keep it private, so that a backend author has to store it. *See:* decision 9; choice 532.
- **`PlotBackend.renderer`** (new, pull request 5.4, proposed). The function added with `register_renderer` for this kind and backend, or `None` if the backend draws the kind itself. A backend that wants to be extended by others calls it in `save()` and `show()`. The alternative is that only the four built-in backends can be extended. *See:* decision 9; choices 532, 533.

## `pathpyG.visualisations.network_plot`

```python
class NetworkPlot:  # changed, pull request 5.3
    def __init__(graph: Graph, **kwargs: Any) -> None: ...  # changed, pull request 5.3
    def generate() -> None: ...
    graph: Graph  # renamed, pull request 5.3
    _node_args: dict[str, Any]  # private, pull request 5.3
    _edge_args: dict[str, Any]  # private, pull request 5.3
    _attributes: list[str]  # private, pull request 5.3
```

- **`NetworkPlot`** (changed, pull request 5.3, proposed)
    - The kind `"static"`. Its arguments: `width`, `height`, `node_color`, `node_size`, `node_opacity`, `node_image`, `edge_color`, `edge_size`, `edge_opacity`, `node`, `edge`, `layout`, `seed`, `cmap`, `margin`, `curvature`, `separator`, `time_separator`.
    - Fixed data: `data["nodes"]` has one row per node, the index `node`, and the columns `color` (`"#rrggbb"`), `size`, `opacity`, `image`, and `x` and `y` between 0 and 1 if a layout was computed. `data["edges"]` has the index levels `source` and `target` and the columns `color`, `size` and `opacity`; an undirected edge and parallel edges appear once. The index holds the node ID, or the displayed text for a tuple ID. The alternative is to fix today's index without a name and the empty image column of the edges.
    - Graph attributes named `node_color`, `node_size`, `edge_color` or `edge_size` are still used if the call does not set them; the alternative is to use them only if the call names them.
    - The class is available as `pp.visualisations.NetworkPlot`.
    - *Changes without an error:* An attribute `edge_weight` no longer sets `data["edges"]["size"]`.
    - *See:* decision 9; K7; choices 11, 213, 345, 518, 519, 521, 522, 529.
- **`NetworkPlot.__init__`** (changed, pull request 5.3, proposed)
    - In 0.3.2: `NetworkPlot.__init__(network, **kwargs) -> None`.
    - A `TemporalGraph` raises a `TypeError` that names `to_time_aggregated_graph()`. A name in `**kwargs` that is not declared gives the same warning as in `pp.plot`. `edge_size` accepts a number, one value per stored edge, a dictionary, or the name of an edge attribute; an unknown attribute name raises a `KeyError` that lists the existing ones, as in `Graph.degrees()`; the alternative is a `ValueError`. A key of an edge dictionary may name either direction of an undirected edge. The attribute `network` becomes `graph`; `node_args`, `edge_args` and `attributes` become private.
    - *Changes without an error:* A graph with the attribute `edge_weight` gets the configured edge width; write `edge_size="edge_weight"` for the old picture.
    - *See:* decisions 1, 9; K7; choices 516, 517, 523; design principles.
- **`NetworkPlot.generate`**. Runs in the constructor; there is no need to call it. *See:* decision 9.
- **`NetworkPlot.graph`** (renamed, pull request 5.3)
    - In 0.3.2: `NetworkPlot.network -> Graph`.
    - Holds the graph, copied to the CPU if it was on another device. `TemporalNetworkPlot` and `TimeUnfoldedNetworkPlot` inherit it as a `TemporalGraph`.
    - *See:* choice 528; design principles.
- **`NetworkPlot._node_args`** (private, pull request 5.3, proposed)
    - In 0.3.2: `NetworkPlot.node_args -> dict`.
    - An intermediate value of the preparation, not needed by a backend or an own plot kind. The alternative is to keep it public and freeze it.
    - *See:* decision 9; choice 528.
- **`NetworkPlot._edge_args`** (private, pull request 5.3, proposed)
    - In 0.3.2: `NetworkPlot.edge_args -> dict`.
    - An intermediate value of the preparation, not needed by a backend or an own plot kind. The alternative is to keep it public and freeze it.
    - *See:* decision 9; choice 528.
- **`NetworkPlot._attributes`** (private, pull request 5.3, proposed)
    - In 0.3.2: `NetworkPlot.attributes -> list`.
    - An intermediate value of the preparation, not needed by a backend or an own plot kind. The name would also be easy to confuse with the new class attribute `arguments`. The alternative is to keep it public and freeze it.
    - *See:* decision 9; choice 528.

## `pathpyG.visualisations.temporal_network_plot`

```python
class TemporalNetworkPlot:  # changed, pull request 5.3
    def __init__(graph: TemporalGraph, **kwargs: Any) -> None: ...  # changed, pull request 5.3
```

- **`TemporalNetworkPlot`** (changed, pull request 5.3, proposed)
    - Available as `pp.visualisations.TemporalNetworkPlot`, the kind `"temporal"`. Declared arguments: those of `NetworkPlot` without `curvature` and `time_separator`, which have no effect here, plus `delta` (milliseconds per time step) and `layout_window_size`. Fixed data: as `NetworkPlot`, but `data["nodes"]` has one row per node and period, and both tables have the columns `start` and `end`; an element is visible from `start` up to, but not including, `end`. Proposed: from pull request 4.1 on the time axis begins at the first event instead of at 0, because dates become seconds since 1970 in pull request 4.1 and the plot would otherwise count from 1970. The alternative is to keep 0 and let the user shift the time stamps. Decimal time stamps raise a `ValueError` that asks for whole numbers, because the plot counts in whole steps; today 1.7 and 1.2 are drawn at the same step. The alternative is to round down as today.
    - *Changes without an error:* Temporal plots start at the first event instead of at time 0 (pull request 4.1), so the empty lead-in disappears and `data["nodes"]["start"]` begins at the first time stamp. An attribute `edge_weight` no longer sets the edge width.
    - *See:* decision 9; K7; choices 11, 345, 515, 518, 521, 522, 525, 526, 527.
- **`TemporalNetworkPlot.__init__`** (changed, pull request 5.3, proposed)
    - In 0.3.2: `TemporalNetworkPlot.__init__(network, **kwargs) -> None`.
    - A static graph raises a `TypeError`; today it fails later with an `AttributeError`. Keys of node dictionaries are node IDs or `(node, time)`, keys of edge dictionaries are `(source, target, time)`. If a tuple is itself a node ID, it means the node. Proposed: the events of an undirected temporal graph are drawn once and without arrowheads; the alternative is today's drawing with arrows in both directions.
    - *Changes without an error:* A temporal graph with the attribute `edge_weight` gets the configured edge width; write `edge_size="edge_weight"` for the old picture. A given `layout_window_size` no longer changes `pp.config` for later plots. An undirected temporal graph is drawn without arrowheads.
    - *See:* decisions 1, 9; K7; choices 517, 521, 527; design principles.

## `pathpyG.visualisations.unfolded_network_plot`

```python
class TimeUnfoldedNetworkPlot:  # changed, pull request 5.3
    ...
```

- **`TimeUnfoldedNetworkPlot`** (changed, pull request 5.3, proposed)
    - Available as `pp.visualisations.TimeUnfoldedNetworkPlot`, the kind `"unfolded"`. The constructor is inherited: `(graph: TemporalGraph, **kwargs: Any)`. Declared arguments: those of `NetworkPlot` without `layout`, `seed`, `curvature` and `time_separator`, which have no effect on the grid, plus `orientation`. Fixed data: as `TemporalNetworkPlot`, but the index of `data["nodes"]` and both index levels of `data["edges"]` hold pairs `(node, time)`. Proposed: from pull request 4.1 on the grid begins at the first event instead of at time 0; the alternative is to keep 0, which makes a grid from 1970 for dates. Decimal time stamps raise a `ValueError` that asks for whole numbers, because the plot counts in whole steps; today 1.7 and 1.2 are drawn at the same step. The alternative is to round down as today.
    - *Changes without an error:* The grid starts at the first event (pull request 4.1), so the empty rows before it disappear. An attribute `edge_weight` no longer sets the edge width. An undirected temporal graph is drawn without arrowheads.
    - *See:* decision 9; K7; choices 11, 518, 521, 522, 525, 526, 527.

## `pathpyG.visualisations.layout`

```python
# changed, pull request 3.4
def layout(
    graph: Graph,
    layout: str,
    *,
    edge_attr: str | None = None,
    seed: int | torch.Generator | None = None,
    **kwargs: Any,
) -> dict[Hashable, np.ndarray]: ...

class Layout:
    # changed, pull request 3.4
    def __init__(
        nodes: list,
        *,
        edge_index: torch.Tensor | None = None,
        layout_type: str = "random",
        weight: torch.Tensor | None = None,
        seed: int | torch.Generator | None = None,
        **kwargs: Any,
    ) -> None: ...
    def generate_layout() -> dict[Hashable, np.ndarray]: ...
    def generate_nx_layout() -> dict[Hashable, np.ndarray]: ...
    def grid() -> dict[Hashable, np.ndarray]: ...
```

- **`layout`** (changed, pull request 3.4, proposed)
    - In 0.3.2: `layout(network, layout='random', weight=None, **kwargs)`.
    - `layout` becomes a required argument: `pp.layout(graph, "spring")` stays valid, and `pp.layout(graph)` raises a `TypeError`. Today it returns random positions, while `pp.plot` uses the spring layout. The alternative is to make it keyword-only with the default `"random"`.
    - `weight` becomes `edge_attr` and takes only the name of an edge attribute. An unknown name raises a `KeyError` that lists the existing ones; today it is a `ValueError`.
    - A whole number as `seed` is handed to networkx unchanged, so existing calls with `seed=1` keep their positions. For a `torch.Generator` or `None` an integer is drawn from the generator. The alternative is to use `torch.Generator().manual_seed(seed)` also for a whole number, which changes every position.
    - `**kwargs` goes to the networkx function; the grid layout refuses options it does not know. A `TemporalGraph` raises a `TypeError` from pull request 5.3 on. The result is computed on the CPU and has no form as a tensor; the alternative is `return_tensor=True`. The function is available as `pp.layout`.
    - *Changes without an error:* Without `seed=`, the random start comes from the global generator of torch: `np.random.seed()` no longer fixes the positions. Calls whose `seed` is a whole number keep their positions.
    - *See:* decision 1; choices 12, 13, 342, 343, 344, 345, 515, 523; design principles.
- **`Layout`** (proposed). Computes node positions for the plots. Proposed: private from pull request 5.2, because only the plot classes and `pp.layout()` use it. The alternative is to keep it public. *See:* decision 10; choice 510.
- **`Layout.__init__`** (changed, pull request 3.4, proposed)
    - In 0.3.2: `Layout.__init__(nodes, edge_index=None, layout_type='random', weight=None, **kwargs)`.
    - If the class stays public, this is its signature. `weight` keeps its name because it takes the values themselves and not the name of an attribute. Proposed: private together with the class.
    - *Changes without an error:* `np.random.seed()` no longer fixes random positions.
    - *See:* decision 10; choices 12, 510; design principles.
- **`Layout.generate_layout`** (proposed). Only the return annotation is added. Proposed: private together with the class. The alternative is to keep both public. *See:* decision 10; choice 510.
- **`Layout.generate_nx_layout`** (proposed). Only the return annotation is added. Proposed: private together with the class. The alternative is to keep both public. *See:* decision 10; choice 510.
- **`Layout.grid`** (proposed). Only the return annotation is added. Proposed: private together with the class. The alternative is to keep both public. *See:* decision 10; choice 510.

## `pathpyG.visualisations.utils`

```python
def cm_to_inch(value: float) -> float: ...
def inch_to_cm(value: float) -> float: ...
def image_to_base64(image_path: str | os.PathLike[str]) -> str: ...
def in_jupyter_notebook() -> bool: ...
def in_marimo_notebook() -> bool: ...
def prepare_tempfile() -> tuple[str, str]: ...
def inch_to_px(value: float, *, dpi: int = 96) -> float: ...  # changed, pull request 5.2
def px_to_inch(value: float, *, dpi: int = 96) -> float: ...  # changed, pull request 5.2
def hex_to_rgb(value: str) -> tuple[int, int, int]: ...  # changed, pull request 5.3
def rgb_to_hex(rgb: tuple) -> str: ...
def unit_str_to_float(value: str, unit: Literal["px", "cm", "in"]) -> float: ...
```

- **`cm_to_inch`** (proposed). Proposed: private from pull request 5.2, because `unit_str_to_float()` covers it. The alternative is to keep it public. *See:* decision 10; choice 510.
- **`inch_to_cm`** (proposed). Proposed: private from pull request 5.2, because `unit_str_to_float()` covers it. The alternative is to keep it public. *See:* decision 10; choice 510.
- **`image_to_base64`** (proposed). Proposed: private from pull request 5.2, because `NetworkPlot` calls it before a backend sees the data. The alternative is to keep it public. *See:* decision 10; choice 510.
- **`in_jupyter_notebook`** (proposed). Proposed: private from pull request 5.2, because no code of the library uses it. The alternative is to keep it public. *See:* decision 10; choice 510.
- **`in_marimo_notebook`** (proposed). Proposed: private from pull request 5.2, because only `show()` of the d3js backend uses it. The alternative is to keep it public. *See:* decision 10; choice 510.
- **`prepare_tempfile`** (proposed). Proposed: private from pull request 5.2, because it changes the working directory of the user's process and leaves it changed when rendering fails. The alternative is to keep it public. *See:* decision 10; choice 510.
- **`inch_to_px`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `inch_to_px(value, dpi=96) -> float`.
    - Proposed: private from pull request 5.2, because `unit_str_to_float()` covers it for the standard resolution. The alternative is to keep it public.
    - *See:* decision 10; choice 510; design principles.
- **`px_to_inch`** (changed, pull request 5.2, proposed)
    - In 0.3.2: `px_to_inch(value, dpi=96) -> float`.
    - Proposed: private from pull request 5.2, because `unit_str_to_float()` covers it for the standard resolution. The alternative is to keep it public.
    - *See:* decision 10; choice 510; design principles.
- **`hex_to_rgb`** (changed, pull request 5.3, proposed)
    - In 0.3.2: `hex_to_rgb(value) -> tuple`.
    - Stays public, because authors of own backends need it: `self.data` holds colours as `"#rrggbb"`. The alternative is to make it private. Short forms are corrected: `hex_to_rgb("#888")` gives (136, 136, 136) instead of (80, 80, 80).
    - *Changes without an error:* Three-digit colours other than those built from 0 and f give different, now correct, values.
    - *See:* decision 10; choice 510.
- **`rgb_to_hex`** (proposed). Stays public, because authors of own backends need it: the configuration holds colours as three numbers. The alternative is to make it private. If all values lie between 0 and 1, they are read as shares, so (1, 1, 1) is white, as today. *See:* decision 10; choice 510.
- **`unit_str_to_float`** (proposed). Stays public, because authors of own backends need it: width and height are texts such as `"12cm"`. The alternative is to make it private. *See:* decision 10; choices 510, 524.
