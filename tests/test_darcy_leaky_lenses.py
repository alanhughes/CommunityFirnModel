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
                lens_rho=917., firn_rho=400., **config):
    '''
    Rain on firn of 400 kg/m3 at 0 degrees C, with a lens of density lens_rho from depth lens_top
    and a thickness lens. The bottom node is ice. Returns the column and a mask of the nodes below
    the lens. The grain radius is small, so that K limits the flow.
    '''
    n = int(round(depth / dz))
    top = np.arange(n) * dz
    rho = np.full(n, firn_rho)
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

def one_substep_with_wet_node(**config):
    '''
    One sub-step of 1800 s, no input, a wet node (80 % of saturation) just above the lens. Returns the
    column, the mask below the lens, the lateral runoff of the call and the index of the wet node.
    '''
    column, below = lens_column(flux=0., days=1, dt=1800., **{**LIMITED, **config})
    wet = 19
    column.LWC[wet] = 0.8 * column.dz[wet] * (RHO_I - column.rho[wet]) / RHO_I
    before = column.LWC.sum()
    melt.darcyscheme(column, 0)
    lateral = column.melt_diagnostics['runoff']
    assert column.LWC.sum() + lateral == pytest.approx(before, rel=1e-9)
    return column, below, lateral, wet


@pytest.mark.scheme
def test_down_to_lateral_ratio_is_h_over_one_minus_h_times_slope():
    '''One sub-step. Node a has the downward rate h K and the lateral rate (1 - h) s K (K_path is below K).'''
    column, below, lateral, _ = one_substep_with_wet_node(lat_runoff_darcy=True, **LEAK)
    h = pass_factor(0.04)
    assert column.LWC[below].sum() / lateral == pytest.approx(h / ((1. - h) * SLOPE), rel=1e-6)


@pytest.mark.scheme
def test_node_a_has_the_rate_h_plus_one_minus_h_slope_with_lateral_runoff():
    '''
    One sub-step. With lateral runoff the outflow of node a is one solve with the rate (h + (1 - h) s) K.
    So it equals the outflow with no lateral runoff and the pass factor h + (1 - h) s (the cap does not act,
    K_path is below K). The outflow is the water below the lens plus the lateral runoff.
    '''
    h = pass_factor(0.04)
    decay_with_slope = 0.04 / -np.log(h + (1. - h) * SLOPE)   # the decay length that gives the pass factor h + (1 - h) s
    outflow = {}
    for lat_runoff, decay_length in ((True, LEAK['LensDecayLength_darcy']), (False, decay_with_slope)):
        column, below, lateral, _ = one_substep_with_wet_node(lat_runoff_darcy=lat_runoff, LeakyLenses_darcy=True,
                                                               LensDecayLength_darcy=decay_length)
        outflow[lat_runoff] = column.LWC[below].sum() + lateral
        assert column.LWC[below].sum() > 0.
    assert outflow[True] == pytest.approx(outflow[False], rel=1e-6)


### The cap and the path conductivity of node a ###

def outflow_of_wet_node(**config):
    '''The water that node a sends down across the lens in one sub-step, with no lateral runoff.'''
    column, below, _, _ = one_substep_with_wet_node(lat_runoff_darcy=False, **config)
    return column.LWC[below].sum()


@pytest.mark.scheme
def test_h_one_drains_node_a_at_its_own_conductivity_for_every_path_density():
    '''The cap: the outflow of node a at h = 1 is that of a node with no lens, even with K_path above K.'''
    column, _, _, wet = one_substep_with_wet_node(lat_runoff_darcy=False, lens_rho=400.)   # no lens
    reference = column.LWC[wet]
    for path_density in (200., 300., 450., 800.):
        column, _, lateral, wet = one_substep_with_wet_node(lat_runoff_darcy=True, LeakyLenses_darcy=True,
                                                            LensDecayLength_darcy=1e12, lens_path_density_darcy=path_density)
        assert lateral == pytest.approx(0., abs=1e-15)
        assert column.LWC[wet] == pytest.approx(reference, rel=1e-9)


@pytest.mark.scheme
def test_a_path_more_conductive_than_node_a_is_capped_at_node_a():
    '''K_path above K (path density 300 against 400): the rate is min(h K_path, K), so at h = 0.5 it is K.'''
    capped = outflow_of_wet_node(LeakyLenses_darcy=True, LensDecayLength_darcy=0.04 / np.log(2.), lens_path_density_darcy=300.)
    full = outflow_of_wet_node(LeakyLenses_darcy=True, LensDecayLength_darcy=1e12, lens_path_density_darcy=300.)
    assert capped == pytest.approx(full, rel=1e-9)
    # a denser path conducts less: the same lens passes less
    assert outflow_of_wet_node(LeakyLenses_darcy=True, LensDecayLength_darcy=0.04 / np.log(2.), lens_path_density_darcy=395.) < capped


@pytest.mark.scheme
def test_a_path_less_conductive_than_node_a_gives_h_times_k_of_node_a():
    '''K_path below K (path density 450 or 800 against 400): the rate is h K, whatever the path density.'''
    results = [outflow_of_wet_node(lens_path_density_darcy=density, **LEAK) for density in (450., 800.)]
    assert results[0] == pytest.approx(results[1], rel=1e-12)
    assert results[0] > 0.


@pytest.mark.scheme
def test_a_dense_node_a_passes_h_times_the_path_conductivity():
    '''
    Node a of 600 kg/m3 is less conductive than paths of 590 or 595 kg/m3. The rate is h K_path while
    that is below K, so a more porous path passes more. A path as dense as node a, or denser, passes h K.
    '''
    config = dict(LeakyLenses_darcy=True, LensDecayLength_darcy=0.2, firn_rho=600.)
    results = [outflow_of_wet_node(lens_path_density_darcy=density, **config) for density in (600., 595., 590.)]
    assert results[0] < results[1] < results[2]
    denser = outflow_of_wet_node(lens_path_density_darcy=900., **config)   # K_path below K: the rate is h K
    assert results[0] == pytest.approx(denser, rel=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize('law, k0', [('Calonne', 5.56e-11), ('power_law', 5.56e-11), ('power_law', 2e-10)])
def test_path_conductivity_follows_the_ksat_law_and_the_grain_size(law, k0):
    from darcy_funcs import hydrconducsat_Calonne, hydrconducsat_power_law
    grain = np.array([1e-4, 5e-4, 1e-3])
    viscosity = 0.001792
    path = melt._ksat_at_density(law, k0, viscosity, grain, 450.)
    if law == 'Calonne':
        assert np.allclose(path, hydrconducsat_Calonne(grain, 450., viscosity))
        assert path[2] > path[0]   # follows the grain size
    else:
        assert np.allclose(path, hydrconducsat_power_law((RHO_I - 450.) / RHO_I, k0, viscosity))
        assert np.allclose(path / hydrconducsat_power_law((RHO_I - 450.) / RHO_I, 5.56e-11, viscosity), k0 / 5.56e-11)


@pytest.mark.unit
def test_path_conductivity_is_capped_at_the_density_limit_of_the_firn():
    grain = np.array([5e-4, 1e-3])
    for law in ('Calonne', 'power_law'):
        capped = melt._ksat_at_density(law, 5.56e-9, 0.001792, grain, 915., rholim_dcy=910.)
        assert np.allclose(capped, melt._ksat_at_density(law, 5.56e-9, 0.001792, grain, 910.))
        assert np.all(capped > melt._ksat_at_density(law, 5.56e-9, 0.001792, grain, 915.))
        # below the limit, or with no limit, the density is used as it is
        assert np.allclose(melt._ksat_at_density(law, 5.56e-9, 0.001792, grain, 450., rholim_dcy=910.),
                           melt._ksat_at_density(law, 5.56e-9, 0.001792, grain, 450.))


@pytest.mark.scheme
def test_path_conductivity_uses_the_grain_size_of_node_a_only():
    '''
    Calonne law, K_path above K of node a, so that K_path sets the rate. The grain size of the other nodes
    changes: the outflow of node a does not. The grain size of node a changes: the outflow changes.
    '''
    def outflow(grain_a, grain_other):
        r2 = np.full(120, grain_other)
        r2[19] = grain_a
        return outflow_of_wet_node(r2=r2, LeakyLenses_darcy=True, LensDecayLength_darcy=0.04 / np.log(1.25),
                                   lens_path_density_darcy=395., Ksat_darcy='Calonne')
    base = outflow(1e-9, 1e-10)
    assert outflow(1e-9, 4e-9) == pytest.approx(base, rel=1e-9)
    assert abs(outflow(2e-9, 1e-10) - base) > 1e-3 * base


def stack_waters(lens_nodes, stack_nodes, bottom_ice=True, **config):
    '''
    Column of 120 nodes of 10 mm with lenses at the node ranges lens_nodes, and a saturated stack (about
    0.98 of saturation) at each node range stack_nodes. No input, grain size so small that the sweep leaves
    the stacks saturated. Returns the water of each stack in the nodes above its node a, after one day.
    '''
    n = 120
    rho = np.full(n, 400.)
    rho[-1] = 917.
    for first, last in lens_nodes:
        rho[first:last] = 917.
    config = {'RhoImp_darcy': 830, 'ThickImp_darcy': 0., 'slope_proxy_darcy': SLOPE, 'lat_runoff_darcy': True,
              'dtsub_implicit_darcy': 1800., 'flow_step_darcy': 'implicit_gravity', **config}
    column = SyntheticColumn(n=n, rho_profile=rho, T_profile=273.15, dz=0.01, r2=1e-13, rain=0., dt=1800., steps=1, config=config)
    for first, last in stack_nodes:
        column.LWC[first:last] = column.dz[first:last] * (RHO_I - column.rho[first:last]) / RHO_I * 0.88
    melt.darcyscheme(column, 0)
    return [column.LWC[first:last - 1].sum() for first, last in stack_nodes]


@pytest.mark.scheme
def test_a_saturated_stack_above_a_leaky_lens_has_the_lateral_rate_times_one_minus_h():
    '''
    A saturated stack above node a keeps the lateral pass, with the rate multiplied by (1 - h). The loss of
    the stack over its loss above a sealed lens is 1 - h, for three decay lengths. At h = 1 the stack is
    as in a column with no lens.
    '''
    lens, stack = [(20, 24)], [(10, 20)]
    reference = stack_waters(lens_nodes=[], stack_nodes=stack)[0]   # no lens
    sealed_loss = reference - stack_waters(lens, stack)[0]
    assert sealed_loss > 0.
    h_one = stack_waters(lens, stack, LeakyLenses_darcy=True, LensDecayLength_darcy=1e12)[0]
    assert h_one == pytest.approx(reference, rel=1e-9)
    for length in (0.2, 0.05, 0.01):
        loss = reference - stack_waters(lens, stack, LeakyLenses_darcy=True, LensDecayLength_darcy=length)[0]
        assert loss / sealed_loss == pytest.approx(1. - pass_factor(0.04, length), abs=1e-3)


@pytest.mark.scheme
def test_each_stack_has_the_factor_of_the_lens_below_it():
    '''
    Two leaky lenses of different thickness, one above the other, and a leaky lens above a sealed bottom run
    (the last nodes). Each saturated stack loses 1 - h of its own lens, and the stack above the sealed run loses
    as much as with the leak off.
    '''
    decay = 0.05
    cases = {'two leaky lenses': dict(lens_nodes=[(40, 44), (80, 82)], stack_nodes=[(30, 40), (70, 80)], thickness=[0.04, 0.02]),
             'leaky lens above a sealed run': dict(lens_nodes=[(40, 44), (100, 120)], stack_nodes=[(30, 40), (90, 100)], thickness=[0.04, None])}
    for case in cases.values():
        lens, stack = case['lens_nodes'], case['stack_nodes']
        reference = stack_waters([], stack)
        sealed_loss = [r - w for r, w in zip(reference, stack_waters(lens, stack))]
        loss = [r - w for r, w in zip(reference, stack_waters(lens, stack, LeakyLenses_darcy=True, LensDecayLength_darcy=decay))]
        for thickness, loss_i, sealed_i in zip(case['thickness'], loss, sealed_loss):
            expected = 1. if thickness is None else 1. - pass_factor(thickness, decay)
            assert loss_i / sealed_i == pytest.approx(expected, abs=1e-3)


### Test 3: the grid does not matter ###

@pytest.mark.scheme
@pytest.mark.parametrize('lat_runoff', [False, True])
def test_a_lens_in_one_node_and_in_five_nodes_passes_the_same_water(lat_runoff):
    '''The firn nodes are the same (10 mm). Only the lens is split: one node of 20 mm, or five of 4 mm.'''
    results = []
    for lens_dz in ([0.02], [0.004] * 5):
        dz = np.r_[np.full(20, 0.01), lens_dz, np.full(100 - 20 - 2 + 1, 0.01)][:]
        n = len(dz)
        rho = np.full(n, 400.)
        rho[20:20 + len(lens_dz)] = 917.
        rho[-1] = 917.
        below = np.arange(n) >= 20 + len(lens_dz)
        column = SyntheticColumn(n=n, rho_profile=rho, T_profile=273.15, dz=dz, r2=LIMITED['r2'], rain=2e-7 * DAY / 0.917,
                                 dt=DAY, steps=2, config={'RhoImp_darcy': 830, 'ThickImp_darcy': 0., 'slope_proxy_darcy': SLOPE,
                                                          'dtsub_implicit_darcy': 1800., 'flow_step_darcy': 'implicit_gravity',
                                                          'lat_runoff_darcy': lat_runoff, **LEAK})
        runoff = 0.
        for day in range(2):
            melt.darcyscheme(column, day)
            runoff += column.melt_diagnostics['runoff']
        results.append((column.LWC[below].sum(), runoff))
    assert results[0][0] > 0.
    assert results[0][0] == pytest.approx(results[1][0], rel=1e-12)
    assert results[0][1] == pytest.approx(results[1][1], rel=1e-12, abs=1e-15)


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
    '''The default is off, and the decay length has no effect with the key off (key absent, false, false with a length).'''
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
def test_a_long_decay_length_has_no_lateral_runoff_and_node_a_drains_at_its_own_rate():
    '''h = 1: no lateral exit at the lens, and the water above it is the least.'''
    stored_above = []
    for decay_length in (0.05, 1e3):
        column, below, _ = run(lat_runoff_darcy=False, LeakyLenses_darcy=True, LensDecayLength_darcy=decay_length)
        stored_above.append(column.LWC[~below].sum())
    assert stored_above[1] < stored_above[0]
    column, below, runoff = run(lat_runoff_darcy=True, LeakyLenses_darcy=True, LensDecayLength_darcy=1e12)
    assert runoff == pytest.approx(0., abs=1e-15)
    assert column.LWC[below].sum() > 0.


### Test 7: the budget ###

@pytest.mark.scheme
@pytest.mark.parametrize('lat_runoff', [False, True])
@pytest.mark.parametrize('lens_top', [0., 0.2])
@pytest.mark.parametrize('capillary', ['none', 'power_law'])
def test_the_budget_closes_with_the_leak_on(lat_runoff, lens_top, capillary):
    column, _ = lens_column(dz=0.01, lens=0.04, lens_top=lens_top, flux=2e-7, days=4, lat_runoff_darcy=lat_runoff,
                            melt_strict=True, capillary_implicit_darcy=capillary, **LEAK)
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
        c = example_config()
        c.update(LEAK_CONFIG, **extra)
        validate_config(c)   # no error


@pytest.mark.unit
@pytest.mark.parametrize('value', [0, -450., 917, 1000., 'dense', True])
def test_validator_stops_a_bad_path_density(value):
    with pytest.raises(ConfigValidationError, match='lens_path_density_darcy'):
        validate_config({**LEAK_CONFIG, 'lens_path_density_darcy': value})


@pytest.mark.unit
def test_validator_accepts_a_path_density(capsys):
    c = example_config()
    c.update(LEAK_CONFIG, lens_path_density_darcy=300, lat_runoff_darcy=True)
    validate_config(c)
    assert 'has no effect' not in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize('key, value', [('lens_path_density_darcy', 450.), ('LensDecayLength_darcy', 0.1)])
def test_validator_warns_for_a_leak_key_with_the_leak_off(capsys, key, value):
    c = example_config()
    c.update(MELT=True, liquid='darcy', **{key: value})
    validate_config(c)
    assert "'{}' has no effect".format(key) in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize('thick_imp, melt_on, warns', [(0.5, True, True), (0., True, False), (0.5, False, False), ('x', True, False)])
def test_validator_warns_for_thickimp_with_the_leak_on(capsys, thick_imp, melt_on, warns):
    c = example_config()
    c.update(MELT=melt_on, liquid='darcy', flow_step_darcy='implicit_gravity', LeakyLenses_darcy=True,
             ThickImp_darcy=thick_imp)
    try:
        validate_config(c)
    except ConfigValidationError:
        pass   # a value of the wrong type may stop the run, but not with a TypeError
    assert ("'ThickImp_darcy' is" in capsys.readouterr().out) is warns


@pytest.mark.scheme
@pytest.mark.parametrize('config, message', [
    ({'flow_step_darcy': 'explicit'}, 'implicit_gravity'),
    ({'lat_runoff_darcy': True, 'runoff_method_darcy': 'ZuoOerlemans'}, 'Darcy'),
    ({'LensDecayLength_darcy': 0.}, 'LensDecayLength_darcy'),
    ({'lens_path_density_darcy': 917.}, 'lens_path_density_darcy'),
    ({'lens_path_density_darcy': 0.}, 'lens_path_density_darcy'),
])
def test_the_scheme_stops_for_an_unsupported_setting(config, message):
    column, _ = lens_column(**{**LEAK, **config})
    with pytest.raises(ValueError, match=message):
        melt.darcyscheme(column, 0)
