"""Utility functions for tensors."""

from __future__ import annotations

import torch
from torch_geometric import EdgeIndex


def unique_rows(x: torch.Tensor, dim: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the sorted unique rows (or columns) of a matrix.

    This returns the same as [`torch.unique`][torch.unique] with the argument `dim`, but is several times
    faster for integers. `torch.unique` compares rows element by element, while this function first encodes
    each row as a single integer whose order is the lexicographic order of the rows.

    Args:
        x: Tensor of shape `(num_rows, num_columns)`.
        dim: `0` for the unique rows, `1` for the unique columns, for example the edges of an edge index.

    Returns:
        A tuple of the unique rows, the position of each row of `x` among them, and the number of
        occurrences of each unique row.

    Examples:
        >>> import torch
        >>> from pathpyG.utils import unique_rows
        >>> rows, inverse, counts = unique_rows(torch.tensor([[1, 2], [0, 5], [1, 2]]))
        >>> print(rows.tolist(), inverse.tolist(), counts.tolist())
        [[0, 5], [1, 2]] [1, 0, 1] [1, 2]
    """
    if isinstance(x, EdgeIndex):
        x = x.as_tensor()
    key = _encode_rows(x if dim == 0 else x.t())
    if key is None:
        return torch.unique(x, dim=dim, return_inverse=True, return_counts=True)

    unique_key, inverse, counts = torch.unique(key, return_inverse=True, return_counts=True)
    # Any occurrence of a row represents it, since all of them are equal.
    representative = torch.empty_like(unique_key)
    representative[inverse] = torch.arange(key.numel(), device=key.device)
    return x.index_select(dim, representative), inverse, counts


def _encode_rows(x: torch.Tensor) -> torch.Tensor | None:
    """Encode each row of a matrix as one integer, such that the integers are ordered like the rows.

    Returns:
        Tensor with one integer per row, or `None` if the rows are not integers or do not fit into one.
    """
    if x.numel() == 0 or x.is_floating_point() or x.is_complex():
        return None
    x = x.long()
    key = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    # All values of `key` are smaller than `size`.
    size, max_size = 1, torch.iinfo(torch.long).max
    smallest, largest = x.min(dim=0).values, x.max(dim=0).values
    for column, low, high in zip(x.unbind(1), smallest.tolist(), largest.tolist()):
        num_values = high - low + 1
        if size * num_values > max_size:
            # Continue with the rank of the key instead of the key, which is at most the number of rows.
            key = torch.unique(key, return_inverse=True)[1]
            size = int(key.max()) + 1
            if size * num_values > max_size:
                return None
        key = key * num_values + (column - low)
        size *= num_values
    return key
