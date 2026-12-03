import numpy as np
import pytest

from algernon.tensor import Tensor, _unflatten

# Inputs every test below runs on. Add new cases here.
CASES = [
    5,                                                    # scalar
    [],                                                   # empty
    [[]],                                                 # empty 2-D
    [1, 2, 3],                                            # 1-D
    [[1, 2], [3, 4]],                                     # 2-D
    [[1], [2], [3], [4]],                                 # shape (4, 1): a dimension of length 1
    [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]],  # 3-D
    [[1.5, -2.0], [0.25, 3.0]],                           # floats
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
