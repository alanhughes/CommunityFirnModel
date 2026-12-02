'''Tests for the surface melt block of the resingledomain and prefsnowpack
schemes. Each test builds a model, sets the melt of the first step, and calls
the scheme directly.'''

import numpy as np
import pytest

from constants import S_PER_YEAR, RHO_I_MGM
from prefflow_snowpack import prefflow
from re_snowpack import resingledomain

SCHEMES = [('resingledomain', resingledomain), ('prefsnowpack', prefflow)]


def _melt_model(short_config, liquid, k, dz_left):
    '''Build a model and set the melt of step 0 so that nodes 0 to k melt away
    and dz_left [m] remains of node k+1. A dz_left of None leaves half of node k+1.'''
    model = short_config(years=1, liquid=liquid).build()
    if dz_left is None:
        dz_left = 0.5 * model.dz[k + 1]
    model.mass_sum = model.mass.cumsum()
    melt_mass = model.mass_sum[k] + model.rho[k + 1] * (model.dz[k + 1] - dz_left)
    model.snowmeltSec[0] = melt_mass / 1000. / RHO_I_MGM / S_PER_YEAR
    return model


@pytest.mark.scheme
@pytest.mark.parametrize('liquid, scheme', SCHEMES, ids=[s[0] for s in SCHEMES])
def test_melt_shifts_gridtrack(short_config, liquid, scheme):
    # Two nodes melt away and the next node loses half of its thickness. The
    # scheme adds three nodes at the bottom, so the labels shift by three.
    model = _melt_model(short_config, liquid, 1, None)
    assert model.doublegrid
    old = model.gridtrack.copy()
    out = scheme(model, 0)
    assert len(out) == 14, 'the scheme does not return gridtrack'
    gridtrack = out[-1]
    expected = np.concatenate((old[2:-1], old[-1] * np.ones(3)))
    assert len(gridtrack) == len(model.dz)
    np.testing.assert_array_equal(gridtrack, expected)


@pytest.mark.scheme
@pytest.mark.parametrize('liquid, scheme', SCHEMES, ids=[s[0] for s in SCHEMES])
def test_melt_merges_thin_surface_node(short_config, liquid, scheme):
    # The first node melts away and 5e-5 m of the second node remains. With
    # merging true, the scheme merges this thin node with the next one.
    model = _melt_model(short_config, liquid, 0, 5e-5)
    assert model.c['merging']
    scheme(model, 0)
    assert len(model.gridtrack) == len(model.dz)
    assert model.dz[0] >= 1e-4
