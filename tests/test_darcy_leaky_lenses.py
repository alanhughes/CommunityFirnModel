'''
Tests of the leaky ice lenses of darcyscheme (LeakyLenses_darcy, implicit flow step only).

A lens run passes the factor h = exp(-D / L) of the water. The tests run darcyscheme on short
synthetic columns with one lens (or none) in firn at 0 degrees C. The unit tests check the pass
factor of leaky_lens_state and the validator.
'''

import numpy as np
import pytest

import melt
from cfm_testing import SyntheticColumn, example_config
from config_validation import ConfigValidationError, validate_config
from constants import RHO_I, RHO_I_MGM
from darcy_implicit import leaky_lens_state

DAY = 86400.
SLOPE = 0.1
LEAK = {'LeakyLenses_darcy': True, 'LensDecayLength_darcy': 0.05}
LIMITED = {'r2': 1e-10}   # a grain radius of 0.01 mm: K is far below the input, so the rate of node a limits the flow


def lens_column(dz=0.01, lens=0.04, lens_top=0.2, depth=1.2, flux=2e-7, days=2, dt=DAY, r2=2.5e-9,
                lens_rho=917., **config):
    '''
    Rain on firn of 400 kg/m3 at 0 degrees C, with a lens of density lens_rho from depth lens_top
    and a thickness lens. The bottom node is ice. Returns the column and a mask of the nodes below
    the lens. The grain radius is small, so that K limits the flow.
    '''
    n = int(round(depth / dz))
    top = np.arange(n) * dz
    rho = np.full(n, 400.)
    rho[-1] = 917.
    rho[(top >= lens_top - 1e-9) & (top < lens_top + lens - 1e-9)] = lens_rho
    config = {'RhoImp_darcy': 830, 'ThickImp_darcy': 0., 'slope_proxy_darcy': SLOPE,
              'dtsub_implicit_darcy': 1800., 'flow_step_darcy': 'implicit_gravity', **config}
    column = SyntheticColumn(n=n, rho_profile=rho, T_profile=273.15, dz=dz, r2=r2, rain=flux * dt / 0.917,
                             dt=dt, steps=days, config=config)
    return column, top >= lens_top + lens - 1e-9


def run(days=2, **kwargs):
    '''Run the scheme for days calls. Returns the column, the mask below the lens and the total runoff.'''
    column, below = lens_column(days=days, **kwargs)
    runoff = 0.
    for day in range(days):
        melt.darcyscheme(column, day)
        runoff += column.melt_diagnostics['runoff']
    return column, below, runoff


def pass_factor(thickness, decay_length=LEAK['LensDecayLength_darcy']):
    return np.exp(-thickness / decay_length)


### The pass factor ###

@pytest.mark.unit
def test_pass_factor_of_a_run_does_not_depend_on_its_nodes():
    for dz in (np.array([0.02]), np.full(5, 0.004)):
        n = 3 + len(dz) + 3
        lens = np.zeros(n, dtype=bool)
        lens[3:3 + len(dz)] = True
        thickness = np.r_[np.full(3, 0.1), dz, np.full(3, 0.1)]
        leak = leaky_lens_state(lens, thickness, np.full(n, 1. / 0.05))
        assert leak.pass_factor[2] == pytest.approx(pass_factor(0.02))
        assert leak.node_above[2] and leak.node_above.sum() == 1
        assert np.all(np.delete(leak.pass_factor, 2) == 1.)
        assert np.array_equal(leak.in_leaky_run, lens)
        assert leak.lid_pass_factor is None


@pytest.mark.unit
def test_two_runs_have_their_own_pass_factors():
    lens = np.array([0, 0, 1, 1, 0, 1, 0, 0], dtype=bool)
    thickness = np.full(8, 0.01)
    leak = leaky_lens_state(lens, thickness, np.full(8, 100.))
    assert leak.pass_factor[1] == pytest.approx(np.exp(-2.))
    assert leak.pass_factor[4] == pytest.approx(np.exp(-1.))
    assert list(np.flatnonzero(leak.node_above)) == [1, 4]


@pytest.mark.unit
def test_the_decay_length_can_differ_between_nodes():
    lens = np.array([0, 1, 1, 0, 0], dtype=bool)
    inverse = np.array([10., 100., 300., 10., 10.])
    leak = leaky_lens_state(lens, np.full(5, 0.01), inverse)
    assert leak.pass_factor[0] == pytest.approx(np.exp(-0.01 * (100. + 300.)))


### Test 8: the bottom run never leaks ###

@pytest.mark.unit
def test_a_run_at_the_bottom_never_leaks():
    lens = np.array([0, 0, 0, 1, 1], dtype=bool)
    leak = leaky_lens_state(lens, np.full(5, 0.01), np.full(5, 100.))
    assert not leak.node_above.any() and not leak.in_leaky_run.any()
    assert np.all(leak.pass_factor == 1.)
    assert leak.lid_pass_factor is None


@pytest.mark.unit
def test_a_lid_that_reaches_the_bottom_never_leaks():
    leak = leaky_lens_state(np.ones(4, dtype=bool), np.full(4, 0.01), np.full(4, 100.))
    assert leak.lid_pass_factor is None and not leak.in_leaky_run.any()


@pytest.mark.scheme
def test_a_lens_run_at_the_bottom_seals_in_the_scheme():
    results = []
    for config in ({}, LEAK):
        column, below, runoff = run(days=2, lens=0.3, lens_top=0.9, **config)   # the run ends at the ice bottom node
        results.append((column.LWC.copy(), runoff))
    assert np.array_equal(results[0][0], results[1][0]) and results[0][1] == results[1][1]


### Test 1: the sub-step does not matter ###

@pytest.mark.scheme
@pytest.mark.parametrize('lat_runoff', [False, True])
def test_water_that_passes_a_lens_does_not_depend_on_the_substep(lat_runoff):
    passed, lateral = [], []
    for dtsub in (3600., 1800., 900.):
        column, below, runoff = run(lat_runoff_darcy=lat_runoff, dtsub_implicit_darcy=dtsub, **LIMITED, **LEAK)
        passed.append(column.LWC[below].sum())
        lateral.append(runoff)
    assert passed[0] > 0.
    assert passed == pytest.approx([passed[1]] * 3, rel=1e-2)
    assert lateral == pytest.approx([lateral[1]] * 3, rel=1e-2, abs=1e-9)


@pytest.mark.scheme
def test_a_small_pass_factor_limits_the_water_that_passes():
    '''The leak is the limit here: a shorter decay length passes less, and the rest stays above.'''
    passed = []
    for decay_length in (0.2, 0.05, 0.01, 0.002):
        column, below, _ = run(lat_runoff_darcy=False, LeakyLenses_darcy=True, LensDecayLength_darcy=decay_length)
        passed.append(column.LWC[below].sum())
    assert np.all(np.diff(passed) < 0.)


### Test 2: the split of node a between the way down and the lateral runoff ###

@pytest.mark.scheme
@pytest.mark.parametrize('dtsub', [1800., 300.])
def test_down_to_lateral_ratio_is_h_over_slope(dtsub):
    column, below, lateral = run(lat_runoff_darcy=True, dtsub_implicit_darcy=dtsub, **LIMITED, **LEAK)
    h = pass_factor(0.04)
    assert column.LWC[below].sum() / lateral == pytest.approx(h / SLOPE, rel=0.02)


@pytest.mark.scheme
def test_node_a_has_the_rate_h_plus_slope_with_lateral_runoff_and_h_without():
    '''
    One sub-step, no input, a wet node above the lens. The outflow of the node is one solve. With
    lateral runoff the rate is (h + s) K, so the outflow equals that of a run with no lateral runoff
    and the pass factor h + s. The outflow is the water below the lens plus the lateral runoff.
    '''
    h = pass_factor(0.04)
    decay_with_slope = 0.04 / -np.log(h + SLOPE)   # the decay length that gives the pass factor h + s
    outflow = {}
    for lat_runoff, decay_length in ((True, LEAK['LensDecayLength_darcy']), (False, decay_with_slope)):
        column, below = lens_column(flux=0., days=1, dt=1800., lat_runoff_darcy=lat_runoff, **LIMITED, LeakyLenses_darcy=True,
                                    LensDecayLength_darcy=decay_length)
        above_lens = 19
        column.LWC[above_lens] = 0.8 * column.dz[above_lens] * (RHO_I - column.rho[above_lens]) / RHO_I
        before = column.LWC.sum()
        melt.darcyscheme(column, 0)
        lateral = column.melt_diagnostics['runoff']
        outflow[lat_runoff] = column.LWC[below].sum() + lateral
        assert column.LWC.sum() + lateral == pytest.approx(before, rel=1e-9)
        assert column.LWC[below].sum() > 0.
    assert outflow[True] == pytest.approx(outflow[False], rel=1e-6)


### Test 3: the grid does not matter ###

@pytest.mark.scheme
@pytest.mark.parametrize('lat_runoff', [False, True])
def test_a_lens_in_one_node_and_in_five_nodes_passes_the_same_water(lat_runoff):
    results = []
    for dz in (0.02, 0.004):
        column, below, runoff = run(days=6, dz=dz, lens=0.02, lat_runoff_darcy=lat_runoff, **LIMITED, **LEAK)
        results.append((column.LWC[below].sum(), runoff))
    assert results[0][0] == pytest.approx(results[1][0], rel=0.01)
    assert results[0][1] == pytest.approx(results[1][1], rel=0.01, abs=1e-9)


### Test 4: the lid ###

@pytest.mark.scheme
def test_a_lid_passes_h_times_the_input_and_the_rest_runs_off():
    flux, dt = 2e-7, 1800.
    column, _ = lens_column(dz=0.01, lens=0.02, lens_top=0., flux=flux, days=1, dt=dt, **LEAK, lat_runoff_darcy=False)
    melt.darcyscheme(column, 0)
    h = pass_factor(0.02)
    liquid = flux * dt
    assert column.LWC.sum() == pytest.approx(h * liquid, rel=1e-9)
    assert column.melt_diagnostics['runoff'] == pytest.approx((1. - h) * liquid, rel=1e-9)
    assert column.LWC[:2].sum() == 0.   # the lens nodes store no water
    assert column.melt_diagnostics['surface_lid_runoff'] == pytest.approx((1. - h) * liquid, rel=1e-9)


@pytest.mark.scheme
def test_a_sealed_lid_runs_all_the_input_off():
    flux, dt = 2e-7, 1800.
    column, _ = lens_column(dz=0.01, lens=0.02, lens_top=0., flux=flux, days=1, dt=dt, lat_runoff_darcy=False)
    melt.darcyscheme(column, 0)
    assert column.LWC.sum() == 0.
    assert column.melt_diagnostics['runoff'] == pytest.approx(flux * dt, rel=1e-9)


### Test 5: the leak off is the model without the keys ###

@pytest.mark.scheme
@pytest.mark.parametrize('lat_runoff', [False, True])
def test_leak_off_is_the_same_as_no_key(lat_runoff):
    results = []
    for extra in ({}, {'LeakyLenses_darcy': False}, {'LeakyLenses_darcy': False, 'LensDecayLength_darcy': 0.01}):
        column, _, runoff = run(lat_runoff_darcy=lat_runoff, ThickImp_darcy=0.03, **extra)
        results.append((column.LWC.copy(), column.rho.copy(), runoff))
    for other in results[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(results[0][:2], other[:2])) and results[0][2] == other[2]


### Test 6: the extremes ###

@pytest.mark.scheme
def test_a_very_short_decay_length_is_a_closed_lens_with_runoff():
    closed, below_closed, runoff_closed = run(lat_runoff_darcy=True)
    leaky, below_leaky, runoff_leaky = run(lat_runoff_darcy=True, LeakyLenses_darcy=True, LensDecayLength_darcy=1e-6)
    assert closed.LWC[below_closed].sum() == 0.
    assert leaky.LWC[below_leaky].sum() < 1e-9
    assert runoff_leaky == pytest.approx(runoff_closed, rel=1e-4)
    assert leaky.LWC.sum() == pytest.approx(closed.LWC.sum(), rel=1e-4)


@pytest.mark.scheme
def test_a_long_decay_length_passes_the_water_at_the_rate_of_node_a():
    '''h is 1, so with no lateral runoff the lens is a node with no storage. The water above it is the least.'''
    stored_above = []
    for decay_length in (0.05, 1e3):
        column, below, _ = run(lat_runoff_darcy=False, LeakyLenses_darcy=True, LensDecayLength_darcy=decay_length)
        stored_above.append(column.LWC[~below].sum())
    assert stored_above[1] < stored_above[0]
    column, below, runoff = run(lat_runoff_darcy=True, LeakyLenses_darcy=True, LensDecayLength_darcy=1e3)
    assert column.LWC[below].sum() / runoff == pytest.approx(1. / SLOPE, rel=0.02)


### Test 7: the budget ###

@pytest.mark.scheme
@pytest.mark.parametrize('lat_runoff', [False, True])
@pytest.mark.parametrize('lens_top', [0., 0.2])
def test_the_budget_closes_with_the_leak_on(lat_runoff, lens_top):
    column, _ = lens_column(dz=0.01, lens=0.04, lens_top=lens_top, flux=2e-7, days=4, lat_runoff_darcy=lat_runoff,
                            melt_strict=True, **LEAK)
    for day in range(4):
        melt.darcyscheme(column, day)
        diagnostics = column.melt_diagnostics
        assert diagnostics['checks']['budget']['ok']
        assert abs(diagnostics['checks']['budget']['residual']) < 1e-12
        capacity = column.dz * np.maximum((RHO_I - np.minimum(column.rho, 910.)) / RHO_I * RHO_I_MGM - 1e-6, 1e-9)
        assert column.LWC.min() >= 0.
        assert np.all(column.LWC <= capacity + 1e-12)


@pytest.mark.scheme
def test_the_budget_closes_with_melt_cold_firn_and_two_lenses():
    n = 80
    dz = np.r_[np.full(40, 0.005), np.full(40, 0.02)]
    rho = np.full(n, 450.)
    rho[20:26] = 900.
    rho[50:52] = 910.
    rho[-3:] = 917.
    T = np.full(n, 273.15 - 5.)
    T[:5] = 273.15
    config = {'RhoImp_darcy': 830, 'slope_proxy_darcy': 0.05, 'melt_strict': True, 'dtsub_implicit_darcy': 1800.,
              'flow_step_darcy': 'implicit_gravity', **LEAK}
    for lat_runoff in (False, True):
        column = SyntheticColumn(n=n, rho_profile=rho, T_profile=T, dz=dz, r2=(0.7e-3) ** 2, melt=0.03, rain=0.002,
                                 dt=DAY, steps=3, config={**config, 'lat_runoff_darcy': lat_runoff})
        for day in range(3):
            melt.darcyscheme(column, day)
            assert column.melt_diagnostics['checks']['budget']['ok']
            assert column.melt_diagnostics['checks']['cold']['n_wet_cold_layers'] == 0


@pytest.mark.scheme
def test_a_thin_partial_node_merge_works_with_the_leak_on():
    '''The node count stays the same in the sub-step loop, so the array of 1 / L fits the column.'''
    n = 40
    rho = np.full(n, 450.)
    rho[10:12] = 900.
    rho[-2:] = 917.
    column = SyntheticColumn(n=n, rho_profile=rho, T_profile=273.15, dz=0.02, r2=(0.7e-3) ** 2, melt=0.0201, rain=0.,
                             dt=DAY, steps=2, config={'RhoImp_darcy': 830, 'melt_strict': True, 'dtsub_implicit_darcy': 1800.,
                                                      'flow_step_darcy': 'implicit_gravity', 'melt_split_darcy': 'uniform',
                                                      'min_partial_node_dz_darcy': 0.005, **LEAK})
    for day in range(2):
        melt.darcyscheme(column, day)
        assert column.melt_diagnostics['checks']['budget']['ok']


### Test 10: ThickImp_darcy is ignored with the leak on ###

@pytest.mark.scheme
def test_a_thin_dense_run_is_a_lens_with_the_leak_on():
    results = []
    for thick_imp in (0., 0.1):
        column, below, runoff = run(lens=0.02, lat_runoff_darcy=True, ThickImp_darcy=thick_imp, **LEAK)
        results.append((column.LWC.copy(), runoff))
    assert np.array_equal(results[0][0], results[1][0]) and results[0][1] == results[1][1]
    # The lens gets h: with the leak off and ThickImp_darcy 0.1 the thin run is no lens and passes more.
    open_column, open_below, _ = run(lens=0.02, lat_runoff_darcy=True, ThickImp_darcy=0.1)
    assert results[0][0][below].sum() < open_column.LWC[open_below].sum()


### Test 9: the validator ###

LEAK_CONFIG = {'MELT': True, 'liquid': 'darcy', 'LeakyLenses_darcy': True, 'flow_step_darcy': 'implicit_gravity'}


@pytest.mark.unit
@pytest.mark.parametrize('config, message', [
    ({'flow_step_darcy': 'explicit'}, "needs 'flow_step_darcy'"),
    ({'flow_step_darcy': 'explicit', 'lat_runoff_darcy': False}, "needs 'flow_step_darcy'"),
    ({'lat_runoff_darcy': True, 'runoff_method_darcy': 'ZuoOerlemans'}, "needs 'runoff_method_darcy'"),
    ({'LensDecayLength_darcy': 0.}, 'LensDecayLength_darcy'),
    ({'LensDecayLength_darcy': -0.1}, 'LensDecayLength_darcy'),
    ({'LeakyLenses_darcy': 1}, 'LeakyLenses_darcy'),
])
def test_validator_stops_the_run(config, message):
    with pytest.raises(ConfigValidationError, match=message):
        validate_config({**LEAK_CONFIG, **config})


@pytest.mark.unit
def test_validator_accepts_the_supported_combinations():
    for extra in ({'lat_runoff_darcy': False, 'runoff_method_darcy': 'ZuoOerlemans'},
                  {'lat_runoff_darcy': True, 'runoff_method_darcy': 'Darcy'}):
        with pytest.raises(ConfigValidationError) as error:
            validate_config({**LEAK_CONFIG, **extra})
        assert 'Leaky' not in str(error.value) and 'LensDecay' not in str(error.value)


@pytest.mark.unit
@pytest.mark.parametrize('thick_imp, warns', [(0.5, True), (0., False)])
def test_validator_warns_for_thickimp_with_the_leak_on(capsys, thick_imp, warns):
    c = example_config()
    c.update(MELT=True, liquid='darcy', flow_step_darcy='implicit_gravity', LeakyLenses_darcy=True,
             ThickImp_darcy=thick_imp)
    validate_config(c)
    assert ("'ThickImp_darcy' is" in capsys.readouterr().out) is warns


@pytest.mark.scheme
@pytest.mark.parametrize('config, message', [
    ({'flow_step_darcy': 'explicit'}, 'implicit_gravity'),
    ({'lat_runoff_darcy': True, 'runoff_method_darcy': 'ZuoOerlemans'}, 'Darcy'),
    ({'LensDecayLength_darcy': 0.}, 'LensDecayLength_darcy'),
])
def test_the_scheme_stops_for_an_unsupported_setting(config, message):
    column, _ = lens_column(**{**LEAK, **config})
    with pytest.raises(ValueError, match=message):
        melt.darcyscheme(column, 0)
