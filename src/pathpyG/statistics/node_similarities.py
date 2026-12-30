"""Module for node similarity measures in graphs."""

import numpy as _np
import scipy as _sp

from pathpyG.algorithms.shortest_paths import shortest_paths_dijkstra
from pathpyG.core.graph import Graph, _refuse_temporal_graph
from pathpyG.statistics.degrees import degree_sequence


def inverse_path_length(graph: Graph, v: str | int, w: str | int) -> float:
    r"""Compute the inverse path length similarity between two nodes.

    Given a [graph][pathpyG.core.graph.Graph] $G=(V, E)$ and two nodes $v, w \in V$,
    the inverse path length similarity is defined as

    $$
    S_{IPL}(v, w) = \begin{cases} \frac{1}{d(v, w)} & \text{if } d(v, w) > 0 \\ \infty & \text{if } d(v, w) = 0 \end{cases}
    $$

    with the shortest path length $d(v, w)$ between nodes $v$ and $w$.

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).

    Returns:
        The inverse path length similarity between nodes `v` and `w`.
    """
    _refuse_temporal_graph(graph, "inverse_path_length")
    dist, _ = shortest_paths_dijkstra(graph)
    d = dist[graph.mapping.to_idx(v), graph.mapping.to_idx(w)]
    if d == 0:
        return _np.inf
    else:
        return 1 / d  # type: ignore[return-value]


def common_neighbors(graph: Graph, v: str | int, w: str | int) -> float:
    r"""Compute the number of common neighbors between two nodes.

    $$
    S_{CN}(v, w) = |\mathcal{N}(v) \cap \mathcal{N}(w)|
    $$

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).

    Returns:
        The number of common neighbors between nodes `v` and `w`.
    """
    _refuse_temporal_graph(graph, "common_neighbors")
    N_v = set([x for x in graph.successors(v)])
    N_w = set([x for x in graph.successors(w)])
    return len(N_v.intersection(N_w))


def overlap_coefficient(graph: Graph, v: str | int, w: str | int) -> float:
    r"""Compute the overlap coefficient between two nodes.

    The overlap coefficient between two nodes $v, w \in V$ is defined as

    $$
    S_{OC}(v, w) = \frac{|\mathcal{N}(v) \cap \mathcal{N}(w)|}{\min(|\mathcal{N}(v)|, |\mathcal{N}(w)|)}
    $$

    where $\mathcal{N}(v)$ and $\mathcal{N}(w)$ are the sets of neighbors of nodes $v$ and $w$, respectively.

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).

    Returns:
        The overlap coefficient between nodes `v` and `w`.
    """
    _refuse_temporal_graph(graph, "overlap_coefficient")
    N_v = set([x for x in graph.successors(v)])
    N_w = set([x for x in graph.successors(w)])
    return len(N_v.intersection(N_w)) / min(len(N_v), len(N_w))


def jaccard_similarity(graph: Graph, v: str | int, w: str | int) -> float:
    r"""Compute the Jaccard similarity between two nodes.

    The Jaccard similarity between two nodes $v, w \in V$ is defined as

    $$
    S_{J}(v, w) = \frac{|\mathcal{N}(v) \cap \mathcal{N}(w)|}{|\mathcal{N}(v) \cup \mathcal{N}(w)|}
    $$

    where $\mathcal{N}(v)$ and $\mathcal{N}(w)$ are the sets of neighbors of nodes $v$ and $w$, respectively.

    ??? reference
        For more details, see Equation (7.38) in *Networks*[^1] by Mark Newman.

    [^1]: *Newman, M. E. J. Networks. (Oxford University Press, 2018). doi:10.1093/oso/9780198805090.001.0001.*

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).

    Returns:
        The Jaccard similarity between nodes `v` and `w`.
    """
    _refuse_temporal_graph(graph, "jaccard_similarity")
    N_v = set([x for x in graph.successors(v)])
    N_w = set([x for x in graph.successors(w)])
    intersection = N_v.intersection(N_w)
    if len(N_v) == 0 and len(N_w) == 0:
        return 1
    else:
        return len(intersection) / (len(N_v) + len(N_w) - len(intersection))


def adamic_adar_index(graph: Graph, v: str | int, w: str | int) -> float:
    r"""Compute the Adamic-Adar index between two nodes.

    The Adamic-Adar index between two nodes $v, w \in V$ is defined as

    $$
    S_{AA}(v, w) = \sum_{u \in \mathcal{N}(v) \cap \mathcal{N}(w)} \frac{1}{\log(|\mathcal{N}(u)|)}
    $$

    where $\mathcal{N}(v)$ and $\mathcal{N}(w)$ are the sets of neighbors of nodes $v$ and $w$, respectively.
    Parallel edges lead to the same neighbor and count once.

    Warning:
        The index is infinite if a common neighbor has only one neighbor itself, because $\log(1) = 0$.

    ??? reference
        Proposed by Adamic and Adar in "Friends and neighbors on the web"[^1].

    [^1]: *Adamic, L. A. & Adar, E. Friends and neighbors on the Web. Social Networks 25, 211-230 (2003).*

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).

    Returns:
        The Adamic-Adar index between nodes `v` and `w`.
    """
    _refuse_temporal_graph(graph, "adamic_adar_index")
    A = 0
    N_v = set([x for x in graph.successors(v)])
    N_w = set([x for x in graph.successors(w)])
    for u in N_v.intersection(N_w):
        A += 1 / _np.log(len(set(graph.successors(u))))
    return A


def cosine_similarity(graph: Graph, v: str | int, w: str | int) -> float:
    r"""Compute the cosine similarity between two nodes.

    The cosine similarity between two nodes $v, w \in V$ is defined as

    $$
    S_{COS}(v, w) = \frac{\mathbf{A}_v \cdot \mathbf{A}_w}{\|\mathbf{A}_v\|_2 \|\mathbf{A}_w\|_2}
    $$

    where $\mathbf{A}_v$ and $\mathbf{A}_w$ are row vectors of the adjacency matrix corresponding to nodes $v$ and $w$, respectively, $\|\cdot\|_2$ denotes the Euclidean norm, and $\cdot$ denotes the dot product.
    If $v$ or $w$ has no outgoing edge, its row contains only zeros and the similarity is 0 by convention.

    ??? reference
        For more details, see Equation (7.35) in *Networks*[^1] by Mark Newman.

    [^1]: *Newman, M. E. J. Networks. (Oxford University Press, 2018). doi:10.1093/oso/9780198805090.001.0001.*

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).

    Returns:
        The cosine similarity between nodes `v` and `w`.
    """
    _refuse_temporal_graph(graph, "cosine_similarity")
    out_degrees = graph.out_degrees
    if out_degrees[v] == 0 or out_degrees[w] == 0:  # type: ignore[index]
        return 0
    else:
        A = graph.sparse_adj_matrix().todense()
        v_v = A[graph.mapping.to_idx(v)].A1
        v_w = A[graph.mapping.to_idx(w)].A1
        return _np.dot(v_v, v_w) / (_np.linalg.norm(v_v) * _np.linalg.norm(v_w))


def katz_index(graph: Graph, v: str | int, w: str | int, beta: float) -> float:
    r"""Compute the Katz index between two nodes.

    The Katz index for all pairs of nodes $V^2$ is defined as

    $$
    S_{Katz} = \sum_{l=1}^{\infty} \beta^l A^l = (I - \beta A)^{-1} - I
    $$

    where $A$ is the adjacency matrix of the graph, $I$ is the identity matrix, and $\beta$ is a parameter controlling the weight of longer paths.
    To get $S_{Katz}(v, w)$, the entry corresponding to nodes $v$ and $w$ is selected from the matrix $S_{Katz}$.
    For $\beta > 0$, the series converges for all pairs only if $\beta < 1 / \lambda_1$, where $\lambda_1$ is the largest eigenvalue of $A$.
    In a graph without a closed walk, such as a directed acyclic graph, $\lambda_1$ is 0 and every $\beta$ is allowed.

    ??? reference
        While the Katz index was originally proposed by Leo Katz in 1953[^1] as a measure of social influence of a node (centrality),
        it can also be used as a node similarity measure between two nodes.

    [^1]: *Katz, L. A new status index derived from sociometric analysis. Psychometrika 18, 39-43 (1953).*

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).
        beta: Parameter controlling the weight of longer paths. Must be smaller than $1 / \lambda_1$.

    Returns:
        The Katz index between nodes `v` and `w`.

    Raises:
        ValueError: If `beta` is $1 / \lambda_1$ or more, also for pairs whose own series converges. A `beta`
            that is smaller by a relative difference of at most $10^{-9}$ counts as equal to the limit.
    """
    _refuse_temporal_graph(graph, "katz_index")
    A = graph.sparse_adj_matrix().tocsr().astype(_np.float64)
    # The tolerance covers the rounding of the eigenvalue and of a beta such as 1 / 3.
    # The largest eigenvalue is at most the largest row sum and the largest column sum. Computing it takes long for
    # a large graph and is only needed for a beta that is not small enough for these limits.
    if beta > 0 and beta * min(A.sum(axis=0).max(), A.sum(axis=1).max()) >= 1 - 1e-9:
        lambda_1 = _largest_eigenvalue(A)
        if beta * lambda_1 >= 1 - 1e-9:
            raise ValueError(
                f"beta must be smaller than 1 / (largest eigenvalue of the adjacency matrix) = {1 / lambda_1:.6g}, "
                f"got {beta}: the series of the Katz index diverges otherwise."
            )
    I = _sp.sparse.identity(graph.n)  # noqa: E741
    S = _sp.sparse.linalg.inv(I - beta * A) - I
    return S[graph.mapping.to_idx(v), graph.mapping.to_idx(w)]


def _cyclic_components(A: _sp.sparse.csr_matrix) -> list[_np.ndarray]:
    """Return the node indices of every strongly connected component that contains a closed walk.

    These are the components with more than one node and the single nodes with a self-loop.
    """
    n_components, labels = _sp.sparse.csgraph.connected_components(A, directed=True, connection="strong")
    sizes = _np.bincount(labels, minlength=n_components)
    components = _np.split(_np.argsort(labels, kind="stable"), _np.cumsum(sizes)[:-1])
    self_loops = A.diagonal() != 0
    return [nodes for nodes in components if len(nodes) > 1 or self_loops[nodes].any()]


def _largest_eigenvalue(A: _sp.sparse.csr_matrix) -> float:
    """Return the largest eigenvalue of a non-negative matrix, which is exactly 0 without closed walks.

    The eigenvalues of the matrix are those of its strongly connected components. All eigenvalues of a
    component are computed with a dense method, because the iterative methods for sparse matrices start
    from a random vector and fail on some small graphs.
    A component with a symmetric matrix, as in an undirected graph, is solved with the faster method for
    symmetric matrices.
    """
    radii = []
    for nodes in _cyclic_components(A):
        block = A[nodes][:, nodes].toarray()
        eigenvalues = _np.linalg.eigvalsh if _np.array_equal(block, block.T) else _np.linalg.eigvals
        radii.append(_np.abs(eigenvalues(block)).max())
    return float(max(radii, default=0.0))


def LeichtHolmeNewman_index(graph: Graph, v: str | int, w: str | int, alpha: float) -> float:
    r"""Compute the Leicht-Holme-Newman index between two nodes.
    
    The Leicht-Holme-Newman index for all pairs of nodes $V^2$ is defined as

    $$
    S_{LHN} = 2m \lambda_1 D^{-1} \left(\sum_{l=0}^{\infty} \left(\frac{\alpha}{\lambda_1}\right)^l A^l\right) D^{-1}
    = 2m \lambda_1 D^{-1} \left(I - \frac{\alpha}{\lambda_1} A\right)^{-1} D^{-1}
    $$

    where [$m$][pathpyG.core.graph.Graph.m] is the number of edges in the graph, $\lambda_1$ is the largest eigenvalue of the adjacency matrix $A$, $D$ is the diagonal degree matrix, and $I$ is the identity matrix.
    To obtain $S_{LHN}(v, w)$, the entry corresponding to nodes $v$ and $w$ is selected from the matrix $S_{LHN}$.
    The series converges only for $\alpha < 1$; the paper uses $0 < \alpha < 1$.
    The index is not defined for a graph without a closed walk, such as a directed acyclic graph, because $\lambda_1$ is 0.

    ??? reference
        Proposed by Leicht, Holme, and Newman in "Vertex similarity in networks"[^1].

    [^1]: *Leicht, E. A., Holme, P. & Newman, M. E. J. Vertex similarity in networks. Phys. Rev. E 73, 026120 (2006).*

    Args:
        graph: The input graph.
        v: The first node given the node label (or index if no label is provided).
        w: The second node given the node label (or index if no label is provided).
        alpha: Parameter controlling the weight of longer paths. Must be smaller than 1.

    Returns:
        The Leicht-Holme-Newman index between nodes `v` and `w`.

    Raises:
        ValueError: If `alpha` is 1 or more, or if the graph has no closed walk.
    """
    _refuse_temporal_graph(graph, "LeichtHolmeNewman_index")
    if alpha >= 1:
        raise ValueError(
            f"alpha must be smaller than 1, got {alpha}: the series of the Leicht-Holme-Newman index diverges otherwise."
        )
    A = graph.sparse_adj_matrix().tocsr().astype(_np.float64)
    if not _cyclic_components(A):
        raise ValueError(
            "The Leicht-Holme-Newman index is not defined for a graph without a closed walk (no cycle and no "
            "self-loop), because the largest eigenvalue of its adjacency matrix is 0."
        )
    m = graph.m
    lambda_1 = _largest_eigenvalue(A)
    D = _sp.sparse.diags(degree_sequence(graph).numpy()).tocsc()
    I = _sp.sparse.identity(graph.n).tocsc()  # noqa: E741
    S = (
        2
        * m
        * lambda_1
        * _sp.sparse.linalg.inv(D)
        * _sp.sparse.linalg.inv(I - alpha * A / lambda_1)
        * _sp.sparse.linalg.inv(D)
    )
    # For a graph with a single node, scipy returns the inverse as an array and not as a matrix.
    return _sp.sparse.csc_matrix(S)[graph.mapping.to_idx(v), graph.mapping.to_idx(w)]
