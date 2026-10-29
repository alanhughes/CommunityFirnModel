'''
Tests for the compiled TDMAsolver in fcts_snowpackflow_fast.py.

The compiled solver must give the same results as TDMAsolver in
fcts_snowpackflow.py bit for bit: the same values, dtype and shape, the same
-1 on a zero pivot, and no change to the inputs. The systems are:

- random systems with diagonal dominance, sizes 1 to 300;
- systems with the structure of the Richards equation matrix in
  re_snowpack.py: a = -alpha[1:], b = alpha + beta + phi, c = -beta[:-1], with
  coefficients over many orders of magnitude;
- a zero pivot (the first one, and one that appears during the elimination),
  and inputs with inf, nan and -0.

The tests are skipped if numba does not import.
'''

import numpy as np
import pytest

import fcts_snowpackflow
import fcts_snowpackflow_fast

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not fcts_snowpackflow_fast.NUMBA_AVAILABLE, reason='numba does not import'),
]


def _assert_same(a, b, c, d):
    inputs = [x.copy() for x in (a, b, c, d)]
    expected = fcts_snowpackflow.TDMAsolver(a, b, c, d)
    result = fcts_snowpackflow_fast.TDMAsolver(a, b, c, d)
    for before, after in zip(inputs, (a, b, c, d)):
        assert np.array_equal(before, after, equal_nan=True)  # the inputs are not changed
    if isinstance(expected, int):
        assert isinstance(result, int) and result == expected
        return
    assert result.dtype == expected.dtype and result.shape == expected.shape
    # Bit for bit, so that -0 and 0 differ and two nans compare equal
    as_int = np.dtype(f'i{expected.itemsize}')
    assert np.array_equal(result.view(as_int), expected.view(as_int))


def _richards_like(rng, n):
    alpha = 10.0 ** rng.uniform(-12, 4, n)
    beta = 10.0 ** rng.uniform(-12, 4, n)
    phi = 10.0 ** rng.uniform(-8, 6, n)
    d = rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-15, 0, n)
    return -alpha[1:], alpha + beta + phi, -beta[:-1], d


@pytest.mark.parametrize('n', list(range(1, 21)) + [50, 100, 150, 200, 250, 300])
def test_random_systems(n):
    rng = np.random.default_rng(n)
    for _ in range(20):
        a = rng.normal(size=n - 1)
        c = rng.normal(size=n - 1)
        b = 4.0 + rng.random(n)
        d = rng.normal(size=n)
        _assert_same(a, b, c, d)


@pytest.mark.parametrize('n', [1, 2, 3, 8, 50, 100, 250])
def test_richards_like_systems(n):
    rng = np.random.default_rng(1000 + n)
    for _ in range(50):
        _assert_same(*_richards_like(rng, n))


def test_zero_first_pivot():
    a, b, c, d = np.ones(4), np.array([0.0, 2.0, 3.0, 4.0, 5.0]), np.ones(4), np.arange(5.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        assert fcts_snowpackflow.TDMAsolver(a, b, c, d) == -1
        _assert_same(a, b, c, d)


def test_zero_pivot_from_elimination():
    # b[1] - (a[0]/b[0])*c[0] = 1 - 1*1 = 0
    a, b, c, d = np.array([1.0, 1.0]), np.array([1.0, 1.0, 2.0]), np.array([1.0, 1.0]), np.ones(3)
    with np.errstate(divide='ignore', invalid='ignore'):
        assert fcts_snowpackflow.TDMAsolver(a, b, c, d) == -1
        _assert_same(a, b, c, d)


def test_zero_last_pivot_and_single_node():
    with np.errstate(divide='ignore', invalid='ignore'):
        _assert_same(np.empty(0), np.array([0.0]), np.empty(0), np.array([1.0]))
        _assert_same(np.empty(0), np.array([2.0]), np.empty(0), np.array([-0.0]))


def test_non_finite_inputs():
    rng = np.random.default_rng(7)
    a, b, c, d = _richards_like(rng, 10)
    with np.errstate(all='ignore'):
        for k in range(4):
            for value in (np.inf, -np.inf, np.nan, -0.0, 1e308):
                changed = [x.copy() for x in (a, b, c, d)]
                changed[k][len(changed[k]) // 2] = value
                _assert_same(*changed)


def test_empty_system_raises_index_error():
    with pytest.raises(IndexError):
        fcts_snowpackflow.TDMAsolver(np.empty(0), np.empty(0), np.empty(0), np.empty(0))
    with pytest.raises(IndexError):
        fcts_snowpackflow_fast.TDMAsolver(np.empty(0), np.empty(0), np.empty(0), np.empty(0))


def test_other_dtypes_follow_the_original():
    a, b, c, d = np.ones(2, np.float32), np.full(3, 4.0, np.float32), np.ones(2, np.float32), np.arange(3, dtype=np.float32)
    _assert_same(a, b, c, d)
