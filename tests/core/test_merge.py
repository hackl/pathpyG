from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch_geometric import EdgeIndex

import pathpyG as pp
from pathpyG.core._merge import (
    EDGE_REDUCE_RULES,
    check_edge_reduce,
    count_edges,
    first_edges,
    merge_values,
    must_count_edges,
)
from pathpyG.utils import unique_rows

NAN = float("nan")

# What each rule means for the values of one group in stored order.
REFERENCE = {
    "sum": sum,
    "mean": lambda values: sum(values) / len(values),
    "min": min,
    "max": max,
    "mul": math.prod,
    "first": lambda values: values[0],
}


def _random_groups(num_edges: int, num_groups: int, seed: int) -> torch.Tensor:
    """Return a random group for each edge, such that no group is empty."""
    generator = torch.Generator().manual_seed(seed)
    group = torch.cat(
        [torch.arange(num_groups), torch.randint(num_groups, (num_edges - num_groups,), generator=generator)]
    )
    return group[torch.randperm(num_edges, generator=generator)]


GROUPS = {
    "random": (_random_groups(60, 17, seed=1), 17),
    "one_edge_each": (torch.randperm(12, generator=torch.Generator().manual_seed(2)), 12),
    "one_group": (torch.zeros(9, dtype=torch.long), 1),
    "no_edges": (torch.empty(0, dtype=torch.long), 0),
}


def _expected(values: list, group: torch.Tensor, num_groups: int, rule: str) -> list:
    members: list[list] = [[] for _ in range(num_groups)]
    for value, g in zip(values, group.tolist()):
        members[g].append(value)
    return [REFERENCE[rule](entries) for entries in members]


@pytest.fixture(params=list(GROUPS))
def groups(request) -> tuple[torch.Tensor, int]:
    return GROUPS[request.param]


@pytest.mark.parametrize("container", ["tensor", "array"])
@pytest.mark.parametrize("dtype", ["float64", "int64"])
@pytest.mark.parametrize("rule", EDGE_REDUCE_RULES)
def test_rules_against_plain_python(groups, rule, dtype, container):
    group, num_groups = groups
    numbers = np.random.default_rng(3).integers(-4, 5, size=group.numel())
    values = (numbers / 2 if dtype == "float64" else numbers).astype(dtype)
    expected = _expected(values.tolist(), group, num_groups, rule)

    merged = merge_values(torch.from_numpy(values) if container == "tensor" else values, group, num_groups, rule)

    assert isinstance(merged, torch.Tensor if container == "tensor" else np.ndarray)
    assert len(merged) == num_groups
    assert merged.tolist() == pytest.approx(expected)


@pytest.mark.parametrize("container", ["tensor", "array"])
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("rule", EDGE_REDUCE_RULES)
def test_attributes_with_more_dimensions(groups, rule, dim, container):
    """The entries along the dimension of the edges are merged, separately at every other position."""
    group, num_groups = groups
    num_edges = group.numel()
    shape = (num_edges, 2, 3) if dim == 0 else (2, num_edges, 3) if dim == 1 else (2, 3, num_edges)
    values = np.random.default_rng(4).integers(-4, 5, size=shape) / 2

    merged = merge_values(torch.from_numpy(values) if container == "tensor" else values, group, num_groups, rule, dim)

    merged = np.moveaxis(np.asarray(merged), dim, 0)
    values = np.moveaxis(values, dim, 0)
    assert merged.shape == (num_groups, 2, 3)
    for i, j in np.ndindex(2, 3):
        assert merged[:, i, j].tolist() == pytest.approx(_expected(values[:, i, j].tolist(), group, num_groups, rule))


@pytest.mark.parametrize("num_edges", [0, 3])
@pytest.mark.parametrize("rule", EDGE_REDUCE_RULES)
@pytest.mark.parametrize("dtype", ["bool", "uint8", "int8", "int32", "int64", "float16", "float32", "float64"])
def test_types_of_the_results(dtype, rule, num_edges):
    group, num_groups = torch.tensor([0, 1, 0])[:num_edges], min(num_edges, 2)
    whole_types = {"sum": "int64", "mul": "int64", "mean": "float64"}
    expected = dtype if "float" in dtype else whole_types.get(rule, dtype)
    array = np.ones(num_edges, dtype=dtype)
    assert merge_values(torch.from_numpy(array), group, num_groups, rule).dtype == getattr(torch, expected)
    assert merge_values(array, group, num_groups, rule).dtype == expected


@pytest.mark.parametrize("default", [torch.float16, torch.float64])
def test_type_of_the_mean_of_whole_numbers_does_not_depend_on_the_default_type(default):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default)
        merged = merge_values(torch.tensor([70001, 70002]), torch.tensor([0, 0]), 1, "mean")
    finally:
        torch.set_default_dtype(previous)
    assert merged.dtype == torch.float64 and merged.tolist() == [70001.5]


@pytest.mark.parametrize("convert", [torch.tensor, np.array])
@pytest.mark.parametrize(
    "values",
    # in float32, the ones are lost one after the other, and the mean of the times is before the first one
    [[2**24] + [1] * 8, [2**24 + 1, 2**24 + 1], [1_700_000_001, 1_700_000_003], [1_700_000_001, 1_700_000_002]],
)
def test_mean_of_large_whole_numbers_is_not_rounded(values, convert):
    group = torch.zeros(len(values), dtype=torch.long)
    assert merge_values(convert(values), group, 1, "mean").tolist() == [sum(values) / len(values)]


@pytest.mark.parametrize("convert", [torch.tensor, lambda values, dtype: np.array(values, dtype=str(dtype)[6:])])
def test_small_types_do_not_overflow(convert):
    group = torch.tensor([0, 0])
    assert merge_values(convert([100, 100], dtype=torch.int8), group, 1, "sum").tolist() == [200]
    assert merge_values(convert([100, 100], dtype=torch.int8), group, 1, "mul").tolist() == [10000]
    assert merge_values(convert([100, 100], dtype=torch.int8), group, 1, "mean").tolist() == [100]
    assert merge_values(convert([2**31 - 1, 1], dtype=torch.int32), group, 1, "sum").tolist() == [2**31]
    assert merge_values(convert([True, True], dtype=torch.bool), group, 1, "sum").tolist() == [2]
    assert merge_values(convert([True, False], dtype=torch.bool), group, 1, "min").tolist() == [False]
    assert merge_values(convert([True, False], dtype=torch.bool), group, 1, "max").tolist() == [True]


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_large_groups_are_accurate(dtype):
    """Added one after the other in float32, the values of the first group would have the mean 0.10096."""
    values = torch.full((1_000_001,), 0.1, dtype=dtype)
    group = torch.zeros(1_000_001, dtype=torch.long)
    group[-1] = 1
    for rule, expected in {"sum": [100_000, 0.1], "mean": [0.1, 0.1]}.items():
        merged = merge_values(values, group, 2, rule)
        assert merged.dtype == dtype
        assert merged.tolist() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mean_of_small_floats_does_not_overflow(dtype):
    # both sums exceed the largest number of the type, the means do not
    large = 40000 if dtype == torch.float16 else 2.0**127
    merged = merge_values(torch.tensor([large, large], dtype=dtype), torch.tensor([0, 0]), 1, "mean")
    assert merged.dtype == dtype
    assert merged.tolist() == [large]


@pytest.mark.parametrize("dtype", ["<f2", ">f2"])
def test_mean_of_small_floats_in_an_array_does_not_overflow(dtype):
    merged = merge_values(np.array([40000, 40000], dtype=dtype), torch.tensor([0, 0]), 1, "mean")
    assert merged.dtype.type == np.float16
    assert merged.tolist() == [40000]


@pytest.mark.parametrize("dtype", [">f8", ">i4"])
@pytest.mark.parametrize("rule", EDGE_REDUCE_RULES)
def test_arrays_in_both_byte_orders(rule, dtype):
    values, group = np.array([3, -2, 5, 4], dtype=dtype), torch.tensor([0, 1, 0, 1])
    assert check_edge_reduce({"edge_x": rule}, {"edge_x": values}) == {"edge_x": rule}
    merged = merge_values(values, group, 2, rule)
    assert merged.tolist() == _expected([3, -2, 5, 4], group, 2, rule)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs the GPU of a Mac")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int64, torch.bool])
@pytest.mark.parametrize("rule", ["sum", "mean"])
def test_sums_on_mps(rule, dtype):
    """This device has no float64, so the mean of whole numbers is float32. All else is the same as on the CPU."""
    values, group = torch.tensor([3, 0, 5, 4, 1]).to(dtype), torch.tensor([0, 1, 0, 1, 2])
    expected = merge_values(values, group, 3, rule)
    merged = merge_values(values.to("mps"), group.to("mps"), 3, rule)
    assert merged.device.type == "mps"
    assert merged.dtype == (torch.float32 if expected.dtype == torch.float64 else expected.dtype)
    assert merged.tolist() == pytest.approx(expected.tolist())


def test_large_unsigned_numbers_in_an_array():
    merged = merge_values(np.array([2**63, 1], dtype=np.uint64), torch.tensor([0, 0]), 1, "sum")
    assert merged.dtype == np.uint64
    assert merged.tolist() == [2**63 + 1]


def test_complex_numbers():
    values, group = torch.tensor([1j, 2, 3]), torch.tensor([0, 1, 0])
    for merged, expected in {"sum": [3 + 1j, 2], "mean": [1.5 + 0.5j, 2], "mul": [3j, 2], "first": [1j, 2]}.items():
        assert merge_values(values, group, 2, merged).tolist() == expected
        assert merge_values(values.numpy(), group, 2, merged).tolist() == expected


@pytest.mark.parametrize("convert", [torch.tensor, np.array])
@pytest.mark.parametrize("rule", ["sum", "mean", "min", "max", "mul"])
def test_missing_values_are_passed_on(rule, convert):
    """One missing value makes the result of its group missing, wherever it is stored, and no other result."""
    group = torch.tensor([0, 1, 0, 2, 2, 1])
    merged = merge_values(convert([NAN, 1.0, 2.0, 3.0, NAN, 1.0]), group, 3, rule)
    assert np.isnan(np.asarray(merged)).tolist() == [True, False, True]


@pytest.mark.parametrize("convert", [torch.tensor, np.array])
def test_first_does_not_look_at_missing_values(convert):
    merged = merge_values(convert([NAN, 3.0, 2.0, NAN]), torch.tensor([0, 1, 0, 1]), 2, "first")
    assert np.isnan(merged[0].item())
    assert merged[1] == 3.0


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_first_of_text(groups, container):
    group, num_groups = groups
    values = [f"edge {i}" for i in range(group.numel())]
    merged = merge_values(container(values), group, num_groups, "first")
    assert isinstance(merged, np.ndarray if container is np.array else container)
    assert list(merged) == _expected(values, group, num_groups, "first")


def test_first_is_the_smallest_position_in_large_groups():
    """An unstable sort keeps the order of a few equal keys by chance, so the groups are large."""
    group = _random_groups(20000, 7, seed=5)
    first = first_edges(group, 7)
    assert first.tolist() == [group.tolist().index(g) for g in range(7)]
    assert merge_values(torch.arange(20000), group, 7, "first").equal(first)


def test_number_of_edges_in_each_group(groups):
    group, num_groups = groups
    counts = count_edges(group, num_groups)
    assert counts.dtype == torch.int64
    assert counts.tolist() == [group.tolist().count(g) for g in range(num_groups)]


@pytest.mark.parametrize("dtype", ["bool", "int8", "int64", "float16", "float32", "float64"])
@pytest.mark.parametrize("rule", ["sum", "mean", "min", "max", "mul", "first"])
def test_values_are_not_changed(rule, dtype):
    array, group = np.array([3, 1, 0], dtype=dtype), torch.tensor([0, 1, 0])
    values, before = torch.from_numpy(array.copy()), array.copy()

    merged = merge_values(values, group, 2, rule)
    assert merged.device == values.device
    merged_array = merge_values(array, group, 2, rule)
    # the results do not share memory with the values either
    merged.zero_()
    merged_array[:] = 0

    assert np.array_equal(values.numpy(), before)
    assert np.array_equal(array, before)
    assert group.tolist() == [0, 1, 0]


def test_merge_the_edges_of_each_pair_of_nodes():
    edge_index = EdgeIndex([[1, 0, 1, 0, 1], [0, 1, 0, 0, 0]], sparse_size=(2, 2))
    merged_index, group, counts = unique_rows(edge_index, dim=1)
    num_groups = merged_index.size(1)
    assert merged_index.tolist() == [[0, 0, 1], [0, 1, 0]]
    assert count_edges(group, num_groups).equal(counts)
    assert edge_index.as_tensor()[:, first_edges(group, num_groups)].equal(merged_index)
    assert merge_values(torch.tensor([5, 2, 1, 4, 1]), group, num_groups, "sum").tolist() == [4, 2, 7]
    assert merge_values(list("abcde"), group, num_groups, "first") == ["d", "b", "a"]


def test_dimension_of_an_attribute_in_columns():
    """The dimension comes from the rule of the graph for attributes in columns."""
    g = pp.Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a")])
    g.data.edge_pair_index = torch.tensor([[1, 2, 3], [4, 5, 6]])
    dim = g._edge_dim("edge_pair_index")
    merged = merge_values(g.data.edge_pair_index, torch.tensor([0, 1, 0]), 2, "sum", dim)
    assert merged.tolist() == [[4, 2], [10, 5]]


def test_accepted_rules():
    attributes = {"edge_weight": torch.ones(2), "edge_name": ["x", "y"], "edge_x": np.ones(2)}
    assert check_edge_reduce(None, attributes) == {}
    rules = {"edge_weight": "sum", "edge_name": "first", "edge_x": "max"}
    checked = check_edge_reduce(rules, attributes)
    assert checked == rules
    assert checked is not rules


WHOLE_NUMBERS = ["bool", "uint8", "int8", "int16", "int32", "int64"]
FLOATS = ["float16", "float32", "float64"]


@pytest.mark.parametrize("rule", EDGE_REDUCE_RULES)
def test_every_rule_is_accepted_for_every_type_of_number(rule):
    tensors = [torch.ones(2, dtype=getattr(torch, dtype)) for dtype in WHOLE_NUMBERS + FLOATS + ["bfloat16"]]
    arrays = [np.ones(2, dtype=dtype) for dtype in WHOLE_NUMBERS + FLOATS + ["uint16", "uint32", "uint64"]]
    for values in tensors + arrays:
        assert check_edge_reduce({"edge_x": rule}, {"edge_x": values}) == {"edge_x": rule}
        assert merge_values(values, torch.tensor([0, 0]), 1, rule).tolist() == [2 if rule == "sum" else 1]


@pytest.mark.parametrize("edge_reduce", ["sum", ["edge_weight"], [("edge_weight", "sum")], [], (), ""])
def test_rules_that_are_no_dictionary(edge_reduce):
    with pytest.raises(TypeError, match="edge_reduce must be a dictionary .*'edge_weight': 'sum'"):
        check_edge_reduce(edge_reduce, {"edge_weight": torch.ones(2)})


# the errors do not depend on whether there are edges
@pytest.mark.parametrize("num_edges", [0, 2])
class TestErrorsOfRules:
    @pytest.mark.parametrize("rule", ["add", "SUM", None, ["sum"]])
    def test_unknown_rule(self, num_edges, rule):
        rules = "'sum', 'mean', 'min', 'max', 'mul', 'first'"
        with pytest.raises(ValueError, match=f"Unknown rule .*'edge_weight'.*{rules}"):
            check_edge_reduce({"edge_weight": rule}, {"edge_weight": torch.ones(num_edges)})

    def test_unknown_attribute(self, num_edges):
        attributes = {"edge_weight": torch.ones(num_edges), "edge_x": torch.ones(num_edges)}
        with pytest.raises(
            KeyError, match="'edge_wight', but .* one value per edge. There are: 'edge_weight', 'edge_x'"
        ):
            check_edge_reduce({"edge_wight": "sum"}, attributes)
        with pytest.raises(KeyError, match="There are: none"):
            check_edge_reduce({"edge_x": "sum"}, {})
        with pytest.raises(KeyError, match="'edge_count', but .* one value per edge yet. Leave out the rule"):
            check_edge_reduce({"edge_count": "sum"}, attributes)

    @pytest.mark.parametrize("rule", ["sum", "mean", "min", "max", "mul"])
    def test_numeric_rule_for_other_values(self, num_edges, rule):
        numbers = [1.0, 2.0][:num_edges]
        text = ["x", "y"][:num_edges]
        for values in [
            numbers,
            tuple(numbers),
            text,
            np.array(text, dtype=str),
            np.array(text, dtype=object),
            np.zeros(num_edges, dtype="datetime64[s]"),
            np.zeros(num_edges, dtype="timedelta64[s]"),
            torch.ones(num_edges).to_sparse(),
        ]:
            with pytest.raises(ValueError, match=f"'{rule}' .*'edge_x': .*tensor or a numeric array.*'first'"):
                check_edge_reduce({"edge_x": rule}, {"edge_x": values})
            assert check_edge_reduce({"edge_x": "first"}, {"edge_x": values}) == {"edge_x": "first"}

    @pytest.mark.parametrize("dtype", ["uint16", "uint32", "uint64"])
    @pytest.mark.parametrize("rule", EDGE_REDUCE_RULES)
    def test_unsigned_tensors(self, num_edges, rule, dtype):
        values = torch.ones(num_edges, dtype=getattr(torch, dtype))
        with pytest.raises(ValueError, match=rf"'{rule}' .*'edge_x'.*torch\.{dtype}\. Convert .*int64 with \.long\(\)"):
            check_edge_reduce({"edge_x": rule}, {"edge_x": values})
        assert check_edge_reduce({"edge_x": rule}, {"edge_x": values.long()}) == {"edge_x": rule}

    @pytest.mark.parametrize("rule", ["min", "max"])
    def test_order_of_complex_numbers(self, num_edges, rule):
        values = torch.ones(num_edges, dtype=torch.complex64)
        for container in (values, values.numpy()):
            with pytest.raises(ValueError, match="complex numbers have no order"):
                check_edge_reduce({"edge_x": rule}, {"edge_x": container})


def test_existing_counts():
    # without an existing count, the edges are counted
    assert must_count_edges(["edge_x"], {}, merges=True)
    assert must_count_edges(["edge_x"], {"edge_x": "sum"}, merges=False)
    # a rule is applied to the existing counts, and counts stay as they are if nothing merges
    assert not must_count_edges(["edge_count"], {"edge_count": "sum"}, merges=True)
    assert not must_count_edges(["edge_count"], {}, merges=False)
    with pytest.raises(ValueError, match=r"'edge_count'.*edge_reduce=\{'edge_count': 'sum'\}"):
        must_count_edges(["edge_x", "edge_count"], {"edge_x": "sum"}, merges=True)
