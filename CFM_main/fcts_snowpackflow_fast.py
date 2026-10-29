'''
Fast copies of functions from fcts_snowpackflow.py, for re_snowpack_fast.py.

Each function here must give the same results as its original in
fcts_snowpackflow.py bit for bit. fcts_snowpackflow.py stays unchanged, as the
reference for that check.

numba is optional for the CFM. This module imports without it. A function that
needs numba raises an error at its first call if numba is missing.
'''
import numpy as np

import fcts_snowpackflow

### TDMAsolver ###

try:
    import numba
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


def _TDMA_kernel_python(ac, bc, cc, dc):
    '''
    Same steps as TDMAsolver in fcts_snowpackflow.py, on copies of the inputs.
    Returns (xc, flag). flag is 1 if a pivot is 0. xc is bc, as in the original.
    '''
    n = len(dc)
    flag = 0
    if bc[n-1] == 0.: # division by 0
        flag = 1
    for it in range(1,n):
        if bc[it-1] == 0.: # division by 0
            flag = 1

        mc = ac[it-1]/bc[it-1]
        bc[it] = bc[it] - mc*cc[it-1]
        dc[it] = dc[it] - mc*dc[it-1]

    xc = bc
    xc[-1] = dc[-1]/bc[-1]

    for il in range(n-2,-1,-1):
        xc[il] = (dc[il]-cc[il]*xc[il+1])/bc[il]

    return xc, flag


if NUMBA_AVAILABLE:
    # error_model 'numpy': a division by 0 gives inf or nan, as in NumPy, not ZeroDivisionError.
    # No fastmath, so the compiler keeps the order of the operations.
    _TDMA_kernel = numba.njit(error_model='numpy')(_TDMA_kernel_python)
else:
    _TDMA_kernel = None


def _is_float64_vector(x):
    return isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1


def TDMAsolver(a,b,c,d):
    '''
    Compiled TDMAsolver. Same inputs, outputs and results as TDMAsolver in
    fcts_snowpackflow.py:
    - the inputs are not changed (the solver works on copies);
    - the return value is the solution array, or -1 if a pivot is 0;
    - an empty d raises IndexError.
    Inputs that are not 1-D float64 arrays, or that are too short, go to the
    original Python function, so that the dtype rules and the errors stay the
    same.
    '''
    if _TDMA_kernel is None:
        raise RuntimeError("liquid_fast_path needs numba, but numba does not import. Install numba, or set liquid_fast_path to false.")
    if not (_is_float64_vector(a) and _is_float64_vector(b) and _is_float64_vector(c) and _is_float64_vector(d)):
        return fcts_snowpackflow.TDMAsolver(a,b,c,d)
    if len(b) < len(d) or len(a) < len(d)-1 or len(c) < len(d)-1: # the original raises IndexError; the kernel has no bounds checks
        return fcts_snowpackflow.TDMAsolver(a,b,c,d)
    if len(d) == 0:
        raise IndexError('index -1 is out of bounds for axis 0 with size 0')
    xc, flag = _TDMA_kernel(a.copy(), b.copy(), c.copy(), d.copy())
    if flag == 0:
        return xc
    else:
        return -1
