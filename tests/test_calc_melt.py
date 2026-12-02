'''Tests for the skin temperature calculation of RCMpkl_to_spin.py:
the calc_melt option of makeSpinFiles, and calcSEB.'''

import numpy as np
import pandas as pd
import pytest

import RCMpkl_to_spin as RCM
from cfm_testing import CFM_MAIN

SBC = 5.67e-8
CP_I = 2097.0
MASS = 400 * 0.05


def _dye2(first, last):
    df = pd.read_pickle(CFM_MAIN / 'CFMinput_example' / 'CFM_example_66.5_-46.25.pkl')
    return df.loc[first:last].copy()


def _positive_root(flux, T_0, dt):
    '''The positive real root of a T^4 + T - (flux dt / (cp m) + T_0) = 0, from np.roots.'''
    a = SBC * dt / (CP_I * MASS)
    roots = np.roots([a, 0, 0, 1, -(flux * dt / (CP_I * MASS) + T_0)])
    return roots[np.isreal(roots) & (roots.real > 0)].real.item()


@pytest.mark.unit
@pytest.mark.parametrize('Tinterp', ['mean', 'weighted'])
def test_calc_melt_gives_a_skin_temperature_and_melt(Tinterp):
    # makeSpinFiles changes the dataframe that it gets, so each call reads a fresh copy.
    # The input is daily, so after the call the dataframe holds the value of each step.
    df = _dye2('1980', '1982')
    reference = _dye2('1980', '1982')
    clim, *_ = RCM.makeSpinFiles(df, melt=True, calc_melt=True, Tinterp=Tinterp,
                                 spin_date_st=1980.0, spin_date_end=1981.0, num_reps=2)
    assert np.all(clim['TSKIN'] <= 273.15)
    assert np.all(clim['SMELT'] >= 0)
    assert np.sum(clim['SMELT']) > 0

    # Compare each step with an independent root. T_0 is the input skin temperature of the step before.
    albedo = reference['ALBEDO'].bfill().ffill()
    flux = reference['SW_d'] * (1 - albedo) + reference['LW_d'] + reference['QH'] + reference['QL']
    T_in = reference['TSKIN'].values
    expected = np.array([min(_positive_root(flux.iloc[k], T_in[max(k - 1, 0)], 86400.0), 273.15)
                         for k in range(len(reference))])
    assert np.any(expected < 273.15)
    np.testing.assert_allclose(df['TSKIN'].values, expected, rtol=1e-6)


@pytest.mark.unit
def test_calcSEB_gives_the_skin_temperature():
    df = _dye2('1980-01-01', '1980-01-05')
    flux = df['SW_d'] * (1 - df['ALBEDO']) + df['LW_d'] + df['QH'] + df['QL']
    zero = pd.Series(0.0, index=df.index)
    T_calc, melt = RCM.calcSEB(flux, zero, zero, zero, df['TSKIN'].values, df.index, 86400.0)
    expected = np.zeros(len(df))
    T_0 = df['TSKIN'].values[0]
    for k in range(len(df)):
        expected[k] = min(_positive_root(flux.iloc[k], T_0, 86400.0), 273.15)
        T_0 = expected[k]
    assert np.all(T_calc != 0)
    np.testing.assert_allclose(T_calc, expected, rtol=1e-6)
    assert np.all(melt >= 0)
