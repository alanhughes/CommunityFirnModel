'''
The fast copy of a liquid scheme must give the same results as the scheme
itself, bit for bit. The config key liquid_fast_path selects the fast copy.
'''

import h5py
import numpy as np
import pytest

DYE2_FORCING = 'CFM_example_66.5_-46.25.pkl'


def read_results(path):
    '''Return every dataset in an HDF5 file as {name: array}.'''
    datasets = {}
    with h5py.File(path, 'r') as f:
        f.visititems(lambda name, item: datasets.__setitem__(name, item[()])
                     if isinstance(item, h5py.Dataset) else None)
    return datasets


@pytest.mark.regression
@pytest.mark.parametrize('liquid', ['resingledomain'])
def test_fast_path_equals_reference(short_config, liquid):
    # Two years at DYE-2 from 1980, with monthly steps: the scheme runs on the
    # wet steps from 1980.
    results = {}
    for fast_path in (False, True):
        run = short_config(years=2, start_year=1980, liquid=liquid, DFfile=DYE2_FORCING,
                           liquid_fast_path=fast_path)
        run.run()
        results[fast_path] = read_results(run.results_path)

    reference, fast = results[False], results[True]
    assert reference.keys() == fast.keys()
    differ = [name for name in reference
              if reference[name].dtype != fast[name].dtype
              or not np.array_equal(reference[name], fast[name],
                                    equal_nan=reference[name].dtype.kind in 'fc')]
    assert not differ, f'datasets differ: {differ}'
