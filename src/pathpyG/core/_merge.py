"""Private functions that merge edges, or events, and their attributes by rules.

Edges are merged in groups. The caller decides which edges belong together and passes, for every stored edge, the
number of its group as a tensor `group`, together with the number of groups. The groups are numbered from 0 in the
order that the result shall have, and every group has at least one edge. A caller proceeds as follows:

1. `check_edge_reduce()` checks the rules of the user before anything is computed, also if there are no edges.
2. `must_count_edges()` tells whether the result gets a new `edge_count`.
3. The caller finds the groups, for example with `unique_rows()`, which sorts them by source and target.
4. `count_edges()`, `first_edges()` and `merge_values()` return one entry per group.

What happens to an attribute without a rule differs between the callers, so it is not decided here.

Tensors of type uint16, uint32 and uint64 are refused under every rule, because PyTorch can neither select from them
nor find their minimum or maximum on the CPU.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch
from torch_geometric.utils import scatter

from pathpyG.core.base_graph import _take
from pathpyG.utils import to_numpy

EDGE_REDUCE_RULES = ("sum", "mean", "min", "max", "mul", "first")

_UNSUPPORTED_TYPES = (torch.uint16, torch.uint32, torch.uint64)

_UFUNCS = {"sum": np.add, "min": np.minimum, "max": np.maximum, "mul": np.multiply}


def check_edge_reduce(edge_reduce: dict[str, str] | None, attributes: Mapping[str, Any]) -> dict[str, str]:
    """Check the rules that a user passes as `edge_reduce`.

    Args:
        edge_reduce: dictionary from the name of an edge attribute to a rule, or None for no rules
        attributes: names and values of all attributes that a rule can be given for, which are those with one
            value per edge

    Returns:
        A new dictionary with the rules.

    Raises:
        TypeError: If `edge_reduce` is not a dictionary.
        KeyError: If there is no attribute of this name with one value per edge.
        ValueError: If a rule is unknown or cannot be applied to the values of the attribute. No rule can be applied
            to a tensor of type uint16, uint32 or uint64.
    """
    if edge_reduce is None:
        return {}
    if not isinstance(edge_reduce, dict):
        raise TypeError(
            "edge_reduce must be a dictionary from the name of an edge attribute to a rule, "
            f"for example {{'edge_weight': 'sum'}}, got {type(edge_reduce).__name__}"
        )
    for name, rule in edge_reduce.items():
        if name not in attributes:
            missing = (
                f"edge_reduce has a rule for {name!r}, but there is no edge attribute of this name "
                "with one value per edge"
            )
            if name == "edge_count":
                raise KeyError(f"{missing} yet. Leave out the rule for it.")
            known = ", ".join(repr(attribute) for attribute in attributes) or "none"
            raise KeyError(f"{missing}. There are: {known}.")
        if rule not in EDGE_REDUCE_RULES:
            rules = ", ".join(repr(known_rule) for known_rule in EDGE_REDUCE_RULES)
            raise ValueError(f"Unknown rule {rule!r} for {name!r} in edge_reduce. The rules are {rules}.")
        values = attributes[name]
        if isinstance(values, torch.Tensor) and values.dtype in _UNSUPPORTED_TYPES:
            raise ValueError(
                f"The rule {rule!r} cannot be applied to {name!r}, because PyTorch has only limited support for "
                f"tensors of type {values.dtype}. Convert the attribute first, for example to int64 with .long()."
            )
        if rule != "first" and not _is_numeric(values):
            raise ValueError(
                f"The rule {rule!r} cannot be applied to {name!r}: the values must be a tensor or a numeric array, "
                f"or the rule must be 'first', as in edge_reduce={{{name!r}: 'first'}}."
            )
        if rule in ("min", "max") and _is_complex(values):
            raise ValueError(
                f"The rule {rule!r} cannot be applied to {name!r}, because complex numbers have no order. "
                "Use 'sum', 'mean', 'mul' or 'first' instead."
            )
    return dict(edge_reduce)


def must_count_edges(attributes: Iterable[str], edge_reduce: Mapping[str, str], merges: bool) -> bool:
    """Return whether the result gets a new `edge_count` with the number of merged edges.

    An existing `edge_count` is never replaced by a new count: a rule for it is applied to the existing counts.

    Args:
        attributes: names of the edge attributes
        edge_reduce: the rules, as returned by `check_edge_reduce()`
        merges: whether an existing `edge_count` needs a rule. This is always so for a time-aggregated graph, in
            which `edge_count` is defined as the number of events. For a simple graph it is so if any edges merge.

    Returns:
        True if the caller has to write the result of `count_edges()` as `edge_count`. False if there is an
        `edge_count`, which has a rule or stays as it is.

    Raises:
        ValueError: If `merges` is true and there is an `edge_count` without a rule.
    """
    if "edge_count" not in attributes:
        return True
    if merges and "edge_count" not in edge_reduce:
        raise ValueError(
            "There is an attribute 'edge_count' already, which would hold the number of merged edges. "
            "Say how to combine the existing counts, for example with edge_reduce={'edge_count': 'sum'}."
        )
    return False


def count_edges(group: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Return the number of edges in each group as whole numbers (int64)."""
    return torch.bincount(group, minlength=num_groups)


def first_edges(group: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Return the position of the first stored edge of each group, which is the smallest position in the group."""
    num_edges = group.numel()
    positions = torch.arange(num_edges, device=group.device)
    first = torch.full((num_groups,), num_edges, device=group.device)
    return first.scatter_reduce_(0, group, positions, reduce="amin")


def merge_values(values: Any, group: torch.Tensor, num_groups: int, rule: str, dim: int = 0) -> Any:
    """Merge the values of one edge attribute, so that there is one entry per group.

    The rule is applied to every group, also if all its values are equal: the sum of 1 and 1 is 2.

    "sum" and "mul" of whole numbers and booleans give int64, except for an array of type uint64, which keeps its type.
    "mean" of them gives float64, so that the mean of large numbers, such as times in seconds since 1970, is not
    rounded. All other results have the type of the values; only the byte order of an array can change.
    "sum" and "mean" of a tensor are computed in float64 (complex128 for complex numbers), so that they stay accurate
    in large groups. Apple's GPU has no float64, so there they are computed in the type of the values. The mean of
    whole numbers is computed and returned in the default float type of torch there.
    An array is computed in its own type, as numpy does; only the mean of float16 values and of whole numbers is
    computed in float64.
    A missing value (NaN) is passed on: with "sum", "mean", "min", "max" and "mul", the result of a group is NaN if
    one of its values is NaN. "first" returns the first value, whether it is NaN or not.

    Args:
        values: values of the attribute, for which `check_edge_reduce()` accepts the rule
        group: number of the group of each stored edge
        num_groups: number of groups
        rule: one of `EDGE_REDUCE_RULES`; "first" is the value of the first stored edge
        dim: dimension of a tensor or an array that has one entry per edge, as `BaseGraph._edge_dim()` returns it

    Returns:
        The merged values in the container of `values`: a tensor on the same device, an array, a list or a tuple.
        `values` is not changed.

    Examples:
        >>> import torch
        >>> from pathpyG.core._merge import merge_values
        >>> group = torch.tensor([0, 1, 0])
        >>> merge_values(torch.tensor([1, 5, 1]), group, 2, "sum")
        tensor([2, 5])
        >>> merge_values(["x", "y", "z"], group, 2, "first")
        ['x', 'y']
    """
    if rule == "first":
        return _take(values, first_edges(group, num_groups), dim)
    if isinstance(values, np.ndarray):
        return _merge_array(values, to_numpy(group), num_groups, rule, dim)

    is_whole = not (values.is_floating_point() or values.is_complex())
    if rule == "mean" or (rule == "sum" and not is_whole):
        merged = scatter(values.to(_type_for_sums(values)), group, dim, num_groups, reduce="sum")
        if rule == "mean":
            merged = merged / count_edges(group, num_groups).view(_shape_along(values.ndim, dim))
        return merged if is_whole else merged.to(values.dtype)
    if is_whole and rule in ("sum", "mul"):
        values = values.long()
    return scatter(values, group, dim, num_groups, reduce=rule)


def _type_for_sums(values: torch.Tensor) -> torch.dtype:
    """Return the type in which the values are added.

    The values of a group are added one after the other. In float32, the rounding errors of a large group become
    visible, and float16 overflows above 65504.
    """
    if values.device.type != "mps":
        return torch.promote_types(values.dtype, torch.float64)
    # Apple's GPU has no float64
    return values.dtype if values.is_floating_point() or values.is_complex() else torch.get_default_dtype()


def _merge_array(values: np.ndarray, group: np.ndarray, num_groups: int, rule: str, dim: int) -> np.ndarray:
    """Merge the values of a numeric array by a rule other than "first"."""
    is_whole = values.dtype.kind in "biu"
    mean_type = np.float64 if is_whole else values.dtype
    if rule == "mean" and (is_whole or values.dtype.type is np.float16):
        # the sum of a group can exceed 65504, the largest number in float16
        values = values.astype(np.float64)
    elif is_whole and rule in ("sum", "mul") and np.can_cast(values.dtype, np.int64):
        # all but uint64, whose large numbers int64 cannot hold
        values = values.astype(np.int64)
    counts = np.bincount(group, minlength=num_groups)
    # the edges of a group are next to each other after the sort, and `starts` has the first position of each group
    in_groups = np.take(values, np.argsort(group, kind="stable"), axis=dim)
    starts = np.cumsum(counts) - counts
    merged = _UFUNCS["sum" if rule == "mean" else rule].reduceat(in_groups, starts, axis=dim)
    if rule == "mean":
        return (merged / counts.reshape(_shape_along(values.ndim, dim))).astype(mean_type)
    return merged


def _shape_along(ndim: int, dim: int) -> list[int]:
    """Return the shape that aligns a vector with one dimension of an array with `ndim` dimensions."""
    shape = [1] * ndim
    shape[dim] = -1
    return shape


def _is_numeric(values: Any) -> bool:
    """Return whether the values are a dense tensor or an array of numbers or booleans."""
    if isinstance(values, torch.Tensor):
        return values.layout == torch.strided
    return isinstance(values, np.ndarray) and values.dtype.kind in "biufc"


def _is_complex(values: torch.Tensor | np.ndarray) -> bool:
    """Return whether the values are complex numbers."""
    return values.is_complex() if isinstance(values, torch.Tensor) else values.dtype.kind == "c"
