'''
Short model runs. Each test checks that the model completes a run with one
config combination.
'''

import numpy as np
import pytest


@pytest.mark.conservation
def test_melt_with_sublimation_completes(short_config):
    # SUBLIM true runs the sublimation block, which sets subLWCvol at each step.
    run = short_config(years=2, MELT=True, SUBLIM=True, melt_strict=True)
    run.run()
    assert run.results_path.exists()


@pytest.mark.conservation
def test_melt_without_sublimation_completes(short_config):
    # SUBLIM false skips the sublimation block, so subLWCvol keeps the value
    # that __init__ gives it. See UWGlaciology/CommunityFirnModel#19.
    run = short_config(years=2, MELT=True, SUBLIM=False, melt_strict=True)
    run.run()
    assert run.results_path.exists()


@pytest.mark.conservation
def test_darcy_completes(short_config):
    # The run starts before model year 1980. Before 1980 the darcy branch uses
    # bucket for a wet step, and after it darcyscheme, so the run covers both.
    run = short_config(years=2, liquid='darcy', melt_strict=True)
    run.run()
    assert run.results_path.exists()


@pytest.mark.conservation
def test_darcy_with_early_output_completes(short_config):
    # The first steps are dry. With output from the first step, update_dH
    # reads self.dh_melt at a dry step. See UWGlaciology/CommunityFirnModel#21.
    run = short_config(years=2, liquid='darcy', melt_strict=True, TWriteStart=0.0)
    run.run()
    assert run.results_path.exists()


@pytest.mark.conservation
@pytest.mark.parametrize('liquid', ['prefsnowpack', 'resingledomain'])
@pytest.mark.parametrize('TWriteStart', [None, 0.0], ids=['output_1980', 'output_first_step'])
def test_snowpack_scheme_completes(short_config, liquid, TWriteStart):
    # The run starts at model year 1434 and has dry and wet steps before and
    # after 1980. Before 1980 a wet step uses bucket, and after it the scheme
    # itself. With TWriteStart 0, update_dH reads dh_melt from the first step.
    config_overrides = {} if TWriteStart is None else {'TWriteStart': TWriteStart}
    run = short_config(years=2, liquid=liquid, **config_overrides)
    run.run()
    assert run.results_path.exists()


@pytest.mark.conservation
@pytest.mark.parametrize('liquid', ['prefsnowpack', 'resingledomain'])
def test_snowpack_scheme_keeps_grid_uniform(short_config, liquid):
    # DYE-2 forcing melts whole nodes. The scheme must shift gridtrack with the
    # nodes, or regrid22 merges and splits the wrong nodes. The grid3 and
    # grid23 labels each hold one node thickness (to 1e-5, as bucket gives). The smallest node of the run
    # with the bucket scheme is 0.04 m.
    run = short_config(years=2, liquid=liquid, DFfile='CFM_example_66.5_-46.25.pkl')
    model = run.run()
    assert len(model.gridtrack) == len(model.dz)
    for label in (3, 23):
        dz = model.dz[model.gridtrack == label]
        if dz.size:
            assert np.allclose(dz, dz[0], rtol=1e-5)
    assert model.dz.min() > 1e-3
