import pytest
import torch
from torch_geometric import EdgeIndex

from pathpyG.utils import unique_rows


def _assert_same_as_torch(x, dim):
    expected = torch.unique(x, dim=dim, return_inverse=True, return_counts=True)
    for result, reference in zip(unique_rows(x, dim=dim), expected, strict=True):
        assert result.dtype == reference.dtype
        assert torch.equal(result, reference)


@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("num_columns", [1, 2, 3, 6])
@pytest.mark.parametrize("low, high", [(0, 3), (-5, 5), (0, 1000), (0, 2**31), (-(2**61), 2**61), (-(2**63), 2**63 - 1)])
def test_unique_rows_matches_torch(low, high, num_columns, dim):
    generator = torch.Generator().manual_seed(num_columns)
    for num_rows in (1, 2, 50, 2000):
        x = torch.randint(low, high, (num_rows, num_columns), generator=generator)
        # Repeat rows, so that there are duplicates for large values as well.
        x = x[torch.randint(num_rows, (2 * num_rows,), generator=generator)]
        _assert_same_as_torch(x if dim == 0 else x.t(), dim)


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int32, torch.float32, torch.float64])
def test_unique_rows_keeps_the_type(dtype):
    x = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 0]]).to(dtype)
    _assert_same_as_torch(x, 0)


def test_unique_rows_of_decimal_numbers():
    _assert_same_as_torch(torch.tensor([[0.5, 1.25], [0.5, 1.0], [0.5, 1.25]]), 0)


def test_unique_rows_without_rows():
    _assert_same_as_torch(torch.empty((0, 3), dtype=torch.long), 0)
    _assert_same_as_torch(torch.empty((2, 0), dtype=torch.long), 1)


def test_unique_rows_of_edge_index():
    edge_index = EdgeIndex([[1, 0, 1], [2, 1, 2]], sparse_size=(3, 3))
    edges, inverse, counts = unique_rows(edge_index, dim=1)
    assert type(edges) is torch.Tensor
    assert edges.tolist() == [[0, 1], [1, 2]]
    assert inverse.tolist() == [1, 0, 1]
    assert counts.tolist() == [1, 2]
