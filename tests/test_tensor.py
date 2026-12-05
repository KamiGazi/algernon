import itertools

import numpy as np
import pytest

from algernon.tensor import Tensor, _unflatten

# Inputs every test below runs on. Add new cases here.
CASES = [
    5,  # scalar
    [],  # empty
    [[]],  # empty 2-D
    [1, 2, 3],  # 1-D
    [[1, 2], [3, 4]],  # 2-D
    [[1], [2], [3], [4]],  # shape (4, 1): a dimension of length 1
    [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]],  # 3-D
    [[1.5, -2.0], [0.25, 3.0]],  # floats
]


@pytest.mark.parametrize("data", CASES)
def test_tolist_matches_numpy(data):
    assert Tensor(data).tolist() == np.array(data).tolist()


@pytest.mark.parametrize("data", CASES)
def test_shape_matches_numpy(data):
    assert Tensor(data).shape == np.array(data).shape


@pytest.mark.parametrize("data", CASES)
def test_strides_match_numpy(data):
    arr = np.array(data)
    # NumPy measures strides in bytes, so divide by the size of one element.
    expected = tuple(s // arr.itemsize for s in arr.strides)
    t = Tensor(data)
    if arr.size == 0:
        # Tensors with no elements: strides are never used, and NumPy's
        # choice differs from ours, so only check there is one per dimension.
        assert len(t.strides) == len(t.shape)
    else:
        assert t.strides == expected


def test_unflatten_follows_strides():
    # The transpose of [[1, 2], [3, 4]]: same storage, swapped strides.
    assert _unflatten([1, 2, 3, 4], (2, 2), (1, 2), 0) == [[1, 3], [2, 4]]


def test_ragged_input_raises():
    with pytest.raises(ValueError):
        Tensor([[1, 2], [3]])


@pytest.mark.parametrize("bad", ["ab", None, [1, "a"], [1, None]])
def test_non_numeric_input_raises(bad):
    with pytest.raises(TypeError):
        Tensor(bad)


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

# Tensors the indexing tests run on (no empty ones: there's nothing to index).
INDEX_CASES = [
    [10, 20, 30],  # 1-D
    [[1, 2], [3, 4]],  # 2-D
    [[1, 2, 3]],  # shape (1, 3)
    [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]],  # 3-D
]


def all_indices(shape):
    """Every valid index tuple for `shape`, using 1 up to all of its dimensions,
    with both positive and negative values. For shape (2,) that's
    (-2,), (-1,), (0,), (1,)."""
    result = []
    for k in range(1, len(shape) + 1):
        ranges = [range(-size, size) for size in shape[:k]]
        result.extend(itertools.product(*ranges))
    return result


@pytest.mark.parametrize("data", INDEX_CASES)
def test_indexing_matches_numpy(data):
    t, arr = Tensor(data), np.array(data)
    for index in all_indices(arr.shape):
        assert t[index].shape == arr[index].shape, index
        assert t[index].tolist() == arr[index].tolist(), index


@pytest.mark.parametrize("data", INDEX_CASES)
def test_chained_indexing_matches_numpy(data):
    # t[i][j] indexes a tensor that is itself the result of indexing.
    t, arr = Tensor(data), np.array(data)
    for index in all_indices(arr.shape):
        result, expected = t, arr
        for i in index:
            result, expected = result[i], expected[i]
        assert result.tolist() == expected.tolist(), index


def test_int_index_same_as_one_element_tuple():
    t = Tensor([[1, 2], [3, 4]])
    assert t[1].tolist() == t[(1,)].tolist() == [3, 4]


def test_full_index_returns_scalar_tensor():
    t = Tensor([[1, 2], [3, 4]])
    result = t[1, 0]
    assert isinstance(result, Tensor)
    assert result.shape == ()
    assert result.tolist() == 3


def test_indexing_shares_storage():
    t = Tensor([[1, 2], [3, 4]])
    s = t[0]
    d = s[1]
    assert s.storage is t.storage
    assert d.storage is t.storage


def test_scalar_tensor_empty_index():
    assert Tensor(5)[()].tolist() == 5


@pytest.mark.parametrize("index", [(0, 2), (2, 0), (-3, 0), (0, -3), 2, -3])
def test_out_of_bounds_index_raises(index):
    t = Tensor([[1, 2], [3, 4]])
    with pytest.raises(IndexError):
        t[index]


@pytest.mark.parametrize(
    "data, index", [([[1, 2], [3, 4]], (1, 0, 0)), ([10, 20], (0, 0)), (5, 0)]
)
def test_too_many_indices_raises(data, index):
    with pytest.raises(IndexError):
        Tensor(data)[index]


# match= checks it is *our* TypeError: a bare pytest.raises(TypeError) would
# also pass on Python's own accidental "object of type 'NoneType' has no len()".
@pytest.mark.parametrize(
    "index",
    [
        True,  # bool is a subclass of int, but rejected on purpose
        (0, True),
        None,  # NumPy: newaxis, rejected for now
        (0, None),
        slice(0, 1),  # slicing not supported yet
        (0, slice(0, 1)),
        1.5,
        (0, 1.5),
        "a",
        [1, 0],  # NumPy: fancy indexing (a copy), rejected
    ],
)
def test_non_int_index_raises(index):
    t = Tensor([[1, 2], [3, 4]])
    with pytest.raises(TypeError, match="must be int"):
        t[index]
