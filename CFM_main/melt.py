#!/usr/bin/env python
from constants import *
import numpy as np
import time
import sys

from diffusion import heatDiff, refreezeDiff
from ModelOutputs import DARCY_SNAPSHOT_OUTPUTS

from darcy_funcs import hydrconducsat_Calonne
from darcy_funcs import hydrconducsat_power_law
from darcy_funcs import vG_Yama_params
from darcy_funcs import phead_vG
from darcy_funcs import krel_vG
from darcy_funcs import krel_power_law
from darcy_funcs import thetae_update
from darcy_funcs import thetaeff_equaliser
from darcy_funcs import dfdg_derivative
from darcy_funcs import runoffZuoOerlemans
from darcy_funcs import runoffDarcy
from darcy_funcs import flux_bisection
from darcy_funcs import flux_newtonraphson
from darcy_implicit import (capillary_implicit_step, capillary_interface_terms, implicit_gravity_sweep,
                            implicit_lateral_runoff, leaky_lens_state, nodes_with_lateral_runoff)

'''
Functions to handle meltwater percolation through the firn column.

Two percolation schemes are provided:

- bucket(): a discrete "bucket" scheme, treating each firn layer as a
  reservoir with a finite storage capacity (refreezing + irreducible
  retention). Computationally efficient; melt is applied as a single
  instantaneous pulse per model time step. See markdown reference doc
  for full details.

- darcyscheme(): a more physically detailed scheme solving for actual
  water flux between layers via an unsaturated Darcy-flow formulation
  (Hirashima et al. 2010), with van Genuchten hydraulic properties and
  its own adaptive internal sub-stepping. Requires the helper functions
  defined in darcy_funcs.py (imported below). See markdown reference doc
  for full details.
'''

class MeltCheckError(RuntimeError):
    '''Raised in strict mode (config key melt_strict) when a water-budget or
    cold-layer check in a meltwater scheme fails.'''
    pass

def _start_diagnostics(self, scheme, iii):
    '''
    Reset self.melt_diagnostics at the start of a scheme call.
    self.melt_diagnostics holds the diagnostics of the last call only: the totals of
    the water budget and one entry in 'checks' for each check.
    '''
    self.melt_diagnostics = {'scheme': scheme, 'step': iii, 'checks': {}}

def _record_check(self, name, ok, **values):
    '''
    Store the result of one check in self.melt_diagnostics['checks'][name].
    If the check failed and self.c['melt_strict'] is True, raise MeltCheckError
    so that the run stops instead of continuing with a wrong result.
    '''
    entry = {'ok': bool(ok)}
    entry.update({k: np.asarray(v).item() for k, v in values.items()}) # numpy scalar -> Python int or float
    self.melt_diagnostics['checks'][name] = entry
    if (not ok) and self.c.get('melt_strict', False):
        raise MeltCheckError(f"{self.melt_diagnostics['scheme']}: check '{name}' failed at step {self.melt_diagnostics['step']}: {entry}")

#############
def _debug_report(debug, label, value):
    """
    Print a labeled diagnostic value if debug output is enabled.

    Used throughout `bucket()` to optionally trace intermediate LWC/runoff
    bookkeeping values (e.g. blocked LWC at various stages) without
    cluttering the main routine with conditional print statements.

    Parameters
    ----------
    debug : bool
        If False, this function does nothing.
    label : str
        Short description of the value being reported.
    value : float
        The diagnostic value to print.
    """
    if debug:
        print(f'  [debug] {label}: {value}')

#########################
### end _debug_report ###
#########################

def _available_pore_space(rho, dz, rho_i=RHO_I, cap_density=RHO_I):
    """
    Compute the pore space available for liquid water storage, capped so
    filling it with water cannot push a layer's density above `cap_density`.

    Implements the "saturated water content" of Eq. 9, Wever et al. (2014)
    (see also discussion in Yamaguchi et al. (2010)).

    Parameters
    ----------
    rho : ndarray
        layer density [kg m-3]. May exceed rho_i (e.g. a hypothetical
        "potential" density after refreezing); such layers get zero porosity.
    dz : ndarray
        layer thickness [m].
    rho_i : float, optional
        Ice density used in phi = (rho_i - rho) / rho_i. Default RHO_I.
        A value fractionally above 917 avoids porosity==0 exactly at
        rho==917 due to floating-point round-off.
    cap_density : float, optional
        Density [kg m-3] beyond which pore space is capped (default RHO_I).

    Returns
    -------
    phivol_av : ndarray
        Available pore space per layer [m].
    """
    phi = np.zeros_like(rho)
    below = rho < rho_i
    phi[below] = (rho_i - rho[below]) / rho_i
    phivol_av = phi * dz * (RHO_I / RHO_W_KGM)

    ilim = np.where(rho + phivol_av * RHO_W_KGM / dz > cap_density)[0]
    if ilim.size > 0:
        phivol_av[ilim] = np.maximum(
            dz[ilim] * (cap_density - rho[ilim]) / RHO_W_KGM, 0.
        )
    return phivol_av
#################################
### end _available_pore_space ###
#################################

def _irreducible_lwc(rho, phivol_av, RhoImp, rho_i=RHO_I,
                      coleou_lesaffre=True, irr_val=0.02):
    """
    Compute the irreducible liquid water content (LWC) each layer can hold
    against gravity drainage.

    Two formulations are supported:

    1. Coléou & Lesaffre (1998), via Langen et al. (2017) Eqs. 3-4:
       irreducible water mass fraction depends on density, then converted
       to a volume fraction of available pore space.
    2. Fixed fraction `irr_val` of available pore space (simpler, user-set).

    layers at or above `RhoImp` (the impermeability density threshold) are
    assigned zero irreducible LWC, since they are treated as solid ice
    lenses incapable of holding retained water.

    Parameters
    ----------
    rho : ndarray
        layer density [kg m-3].
    phivol_av : ndarray
        Available pore space per layer [m] (see `_available_pore_space`).
    RhoImp : float
        Density threshold [kg m-3] above which layers are impermeable.
    rho_i : float, optional
        Ice density [kg m-3]. Default RHO_I.
    coleou_lesaffre : bool, optional
        If True, use the Coléou & Lesaffre (1998) formulation. If False,
        use the fixed fraction `irr_val`. Default True.
    irr_val : float, optional
        Fixed irreducible water fraction of pore space, used only if
        `coleou_lesaffre` is False. Default 0.02.

    Returns
    -------
    LWCirr : ndarray
        Irreducible LWC per layer [m].
    """
    if not coleou_lesaffre:
        LWCirr = irr_val * phivol_av
        LWCirr[rho >= RhoImp] = 0.
        return LWCirr

    wmi = 0.057 * (rho_i - rho) / rho + 0.017
    wmi[rho >= RhoImp] = 0.

    swi       = np.zeros_like(wmi)
    imsk      = rho < rho_i
    swi[imsk] = (wmi[imsk] / (1 - wmi[imsk])) * rho_i * rho[imsk] \
                / (RHO_W_KGM * (rho_i - rho[imsk]))

    LWCirr = phivol_av * swi
    LWCirr[rho >= RhoImp] = 0.
    return LWCirr
############################
### end _irreducible_lwc ###
############################

def _find_impermeable_layers(rho, dz, RhoImp, ThickImp=0., DownToIce=False,
                             force_bottom_impermeable=False):
    """
    Identify impermeable layers (and top-of-lens indices) for percolation
    schemes.

    Three modes, controlled by `DownToIce` and `ThickImp`:

    - DownToIce=True: all layers are permeable until the last layer with
      rho < RhoImp; that layer and everything below it is impermeable
      (water bypasses shallower ice lenses, only trapped once it reaches
      the "ice sheet" proper). `imptop` is the first index of this block.
    - DownToIce=False, ThickImp>0: contiguous runs of layers with
      rho >= RhoImp are ice lenses. A lens is impermeable if its total
      thickness is >= ThickImp, or if it is the bottom-most lens in the
      domain (always impermeable regardless of thickness).
    - DownToIce=False, ThickImp==0: every layer with rho >= RhoImp is
      impermeable, treated as one lens per contiguous run.

    If no layer qualifies as impermeable under any mode, the last layer in the
    domain is forced impermeable so the percolation schemes still have a
    terminating barrier.

    Whether the last layer is *additionally* forced impermeable when other
    layers do qualify differs between the two schemes, and is controlled by
    `force_bottom_impermeable`. See that parameter's description -- bucket()
    passes True, darcyscheme() leaves it False. (claude, 26/09/15: this
    difference is inherited from the pre-3.3 code, where the two schemes had
    separate inline implementations; it is preserved deliberately rather than
    unified, so neither scheme's results change.)

    Parameters
    ----------
    rho : ndarray
        layer density [kg m-3].
    dz : ndarray
        layer thickness [m].
    RhoImp : float
        Density threshold for impermeability [kg m-3].
    ThickImp : float, optional
        Minimum ice-lens thickness [m] for impermeability (ignored if
        DownToIce is True). Default 0.
    DownToIce : bool, optional
        See above. Default False.
    force_bottom_impermeable : bool, optional
        If True, the bottom layer (index len(rho)-1) is added to `imp` even
        when other layers already qualify as impermeable. This reproduces the
        bucket scheme's pre-3.3 behavior, where the bottom node was appended
        unconditionally; it guarantees the invariant that `imp` always
        contains the bottom node, which the storage-capacity scan in bucket()
        relies on (see the unguarded `imp[np.where(imp >= j_scan)[0][0]]`
        lookups). The darcy scheme never did this, so it passes False.
        Default False.

    Returns
    -------
    imp : ndarray of int
        Sorted, unique indices of impermeable layers (always includes the
        last layer in the domain).
    imptop : ndarray of int
        Sorted index of the shallowest layer of each impermeable lens/block.
    """
    nnd = len(rho)

    if DownToIce:
        below_thresh = np.where(rho < RhoImp)[0]
        if below_thresh.size > 0:
            imp = np.arange(below_thresh[-1] + 1, nnd)
        else:
            imp = np.arange(0, nnd)

        imptop = imp[:1] if imp.size > 0 else np.array([], dtype=int)

    else:
        lens_top = np.array([ii for ii in range(1, nnd)
                              if rho[ii] >= RhoImp and rho[ii - 1] < RhoImp])
        lens_bot = np.array([ii for ii in range(0, nnd - 1)
                              if rho[ii] >= RhoImp and rho[ii + 1] < RhoImp])
        if rho[0] >= RhoImp:
            lens_top = np.append(0, lens_top)
        lens_bot = np.append(lens_bot, nnd - 1)

        lens_top = lens_top.astype(int)
        lens_bot = lens_bot.astype(int)

        imp    = np.array([], dtype=int)
        imptop = np.array([], dtype=int)
        for ii in range(len(lens_top)):
            lens_thickness = dz[lens_top[ii]:lens_bot[ii] + 1].sum()
            is_bottom_lens = (ii == len(lens_top) - 1)
            if lens_thickness >= ThickImp or is_bottom_lens:
                imp    = np.append(imp, np.arange(lens_top[ii], lens_bot[ii] + 1))
                imptop = np.append(imptop, lens_top[ii])

    imp     = imp.astype(int)
    imptop  = imptop.astype(int)

    if force_bottom_impermeable and imp.size > 0:
        imp = np.append(imp, nnd - 1)

    if imp.size == 0:
        imp     = np.array([nnd - 1])
        imptop  = imp.copy()

    return np.unique(imp), np.sort(imptop)

###################################
### end _find_impermeable_layers ###
###################################

def leaky_lens_routing(LWCblocked, stcap, dense, dz, decay_length):
    '''
    Route water that is blocked by ice lenses through partially permeable
    lenses (used by bucket when LeakyLenses is True).

    Each dense node (density >= RhoImp) transmits a fraction
    exp(-dz/decay_length) of the water reaching it, so a run of dense nodes
    with total thickness D transmits exp(-D/decay_length) regardless of how
    many nodes it consists of. Transmitted water fills the remaining storage
    capacity of the permeable nodes below, from the top down, until it reaches
    the next dense run, where the same split applies. Water that is not
    transmitted stays blocked in the permeable node directly above the dense
    run (or the surface node if the run starts there). The bottom node always
    blocks, so what reaches it stays in the node above it.

    decay_length -> 0 blocks all water at the first dense node, as ThickImp = 0
    does; a large decay_length lets water pass all lenses.

    (Contributed by Aslak Grinsted, pull request #25.)

    :param LWCblocked: water blocked above an impermeable barrier, per node [m we]
    :param stcap: remaining storage capacity for additional liquid water, per node [m we]
    :param dense: boolean array, True for nodes with density >= RhoImp
    :param dz: node thickness [m]
    :param decay_length: e-folding ice thickness of the transmission [m]

    :return storage: water added to the storage of each node [m we]
    :return blocked: water still blocked, per node [m we]
    '''
    nnd     = len(dz)
    storage = np.zeros(nnd)
    blocked = np.zeros(nnd)
    if decay_length > 0:
        transmission = np.where(dense, np.exp(-dz / decay_length), 1.0) # fraction passed on by each node
    else:
        transmission = np.where(dense, 0.0, 1.0)

    released = np.nonzero(LWCblocked > 0)[0]
    if len(released) == 0:
        return storage, blocked
    last_release = released[-1]

    carry = 0.0                 # water moving down through the column [m we]
    above = max(released[0]-1, 0) # permeable node above the current dense run
    blocked[-1] = LWCblocked[-1] # the bottom node is a barrier itself (as in bucket)
    for kk in range(released[0], nnd-1):
        if dense[kk]:
            carry           += LWCblocked[kk] # excess water inside the lens
            passed           = carry * transmission[kk]
            blocked[above]  += carry - passed
            carry            = passed
        else:
            store        = min(carry, stcap[kk])
            storage[kk] += store
            carry       -= store
            carry       += LWCblocked[kk] # water blocked here is already at the barrier below
            above        = kk
        if carry <= 0 and kk >= last_release:
            break
    blocked[above] += carry # the bottom of the domain blocks what is left

    return storage, blocked
##############################
### end leaky_lens_routing ###
##############################

def bucket(self, iii):
    """
    Route meltwater and rain through the firn column via a bucket-style
    percolation scheme, updating density, temperature, and liquid water
    content (LWC) for one model time step.

    Physical process (in order of operations):
      1. Surface layers are melted according to `self.snowmeltSec[iii]`,
         and the grid is regridded (layers shifted upward, new layers
         appended at the base to retain the same number).
      2. Storage capacity of each layer is computed as the sum of:
           - refreezing capacity (from cold content, limited by pore space)
           - irreducible-retention capacity (Coleou & Lesaffre (1998) or
             fixed-fraction formulation)
      3. Ice lenses are identified as impermeable barriers (by density
         and/or thickness threshold, or via DownToIce mode).
      4. Surface liquid input (melt + rain) is distributed downward into
         available storage capacity until blocked by an impermeable layer
         or storage is exhausted.
      5. LWC in excess of irreducible retention is redistributed into any
         deeper storage capacity, or blocked above impermeable barriers.
      6. Refreezing is applied (in two passes: once after redistribution,
         once more after ponding/runoff, to catch cold content freed up
         by redistribution).
      7. Water blocked by impermeable barriers either ponds in pore space
         above the barrier (if Ponding=True) or runs off; a user-set
         fraction can also run off directly without attempting storage.
      8. Optionally, lateral runoff is applied via the Zuo & Oerlemans
         (1996) parameterization.

    Mass conservation is checked twice (after refreeze pass 1 and after
    refreeze pass 2) and a warning is printed if violated beyond tolerance.

    User-configurable options are read from `self.c`; if missing, defaults
    are used with a warning (see USER CHOICES block below).

    In Zuo and Oerlemans runoff parameterization, surface slope is inferred 
    to be rise/run (m/m, dimensionless). Zuo and Oerlemans (1996) Eq.(22) 
    constants (c1, c2, c3) require a small (~0.001-0.1) dimensionless slope 
    value for the exponential term to behave sensibly; the paper itself 
    doesn't give an explicit formula for computing S, only that "the surface 
    slope S is derived from a fit to the altitude profile along the GIMEX 
    transect" (inferred from differential GPS).
    NOTE: rise/run (m/m) is our best-supported inference from context, not an
    explicitly stated definition in the paper -- treat with appropriate caution.

    Originally coded by Vincent Verjans; edited by Max S.

    Parameters
    ----------
    iii : int
        Current model time step index.

    Returns
    -------
    tuple
        (rho, age, dz, Tz, r2, z, mass, dzn, LWC, meltgridtrack,
         refrozentot, runofftot, dh_melt) — all updated in place on
         `self` and also returned explicitly for the caller to reassign.

    Also sets `self.refrozen`, the refreezing in each layer during this call
    [m we] (the model output 'refrozen'); it sums to `refrozentot`.
    """
    debug = self.c.get('debug_bucket', False)

    ### USER CHOICES ###
    try:
        ColeouLesaffre      = self.c['ColeouLesaffre']
        IrrVal              = self.c['IrrVal'] if not ColeouLesaffre else 0.
        RhoImp              = self.c['RhoImp']
        DownToIce           = self.c['DownToIce']
        ThickImp            = self.c['ThickImp'] if not DownToIce else 0.
        Ponding             = self.c['Ponding']
        DirectRunoff        = self.c['DirectRunoff']
        RunoffZuoOerlemans  = self.c['RunoffZuoOerlemans']
        Slope               = self.c['Slope']
    except KeyError:
        print('You should add the new melt variables to your .json. '
              'See melt.py and example.json. Using defaults.')
        ColeouLesaffre      = True
        IrrVal              = 0.
        RhoImp              = 830.
        DownToIce           = False
        ThickImp            = 0.1
        Ponding             = False
        DirectRunoff        = 0.0
        RunoffZuoOerlemans  = False
        Slope               = 0.1
    
    # read with defaults (outside the try above) so configs without these keys are unaffected
    LeakyLenses     = self.c.get('LeakyLenses', False) and not DownToIce  # ice lenses partially permeable: each node with rho>=RhoImp passes exp(-dz/LensDecayLength) of the water reaching it [True/False]
    LensDecayLength = self.c.get('LensDecayLength', 0.1)                   # (used only if LeakyLenses==True and DownToIce==False) e-folding ice thickness of lens transmission [m]
    if LeakyLenses:
        ThickImp    = 0.  # every dense node is a barrier here; leaky_lens_routing passes part of the blocked water through

    try:
        keep_firnthickness  = self.c['keep_firnthickness']
    except KeyError:
        print("keep_firnthickness not in .json; setting to False")
        keep_firnthickness  = False
    ### END USER CHOICES ###

    _start_diagnostics(self, 'bucket', iii)

    ### Determine mass of melted firn ###
    melt_volume_IE = self.snowmeltSec[iii] * S_PER_YEAR     # [m ie]
    melt_volume_WE = melt_volume_IE * RHO_I_MGM             # [m we]
    melt_mass      = melt_volume_WE * RHO_W_KGM             # [kg]

    # total_liquid_mass_start = np.sum(melt_mass) + np.sum(self.LWC * RHO_W_KGM)

    nnd       = len(self.z)          # number of layers
    rhoi      = RHO_I
    runofftot = 0.              # initialise total runoff [m we]
    mass_sum  = np.cumsum(self.mass)   # cumulative mass [kg]

    ### Melting of surface layers ###
    i_surf_new = np.where(mass_sum > melt_mass)[0][0]   # Index that becomes the new surface node after melting (partially-melted node)
    n_melted   = i_surf_new + 1                                 # number of layers melted

    ### Partially melted layer properties ###
    pm_mass = mass_sum[i_surf_new] - melt_mass      # remaining mass
    pm_dz   = pm_mass / self.rho[i_surf_new]               # remaining thickness
    pm_lwc  = self.LWC[i_surf_new] / self.dz[i_surf_new] * pm_dz  # LWC of the pm layer
    pm_Tz   = T_MELT

    dzo     = self.dz.copy()

    if i_surf_new > 0:
        dh_melt = -1 * (np.sum(dzo[0:i_surf_new]) + (dzo[i_surf_new] - pm_dz))
    else:
        dh_melt = -1 * (dzo[i_surf_new] - pm_dz)
    
    avg_dh_melted = -1 * dh_melt / n_melted

    ### Liquid water input at the surface ###
    liq_input_mass = max(
        melt_mass + (np.sum(self.LWC[0:i_surf_new + 1]) - pm_lwc) * RHO_W_KGM, 0
    )  # avoid negative input due to numerical round-off
    liq_input_vol = liq_input_mass / RHO_W_KGM

    try:
        liq_input_vol = liq_input_vol + self.rainSec[iii] * S_PER_YEAR * RHO_I_MGM  # [m]
    except (AttributeError, IndexError):
        pass  # no rain input provided

    liqmcinit = pm_lwc + np.sum(self.LWC[i_surf_new + 1:]) + liq_input_vol  # mass conservation check
    self.melt_diagnostics['water_in'] = liqmcinit  # [m we]

    ### Regridding ###
    if melt_mass > 0:
        if i_surf_new > 0:
            self.rho        = np.concatenate((self.rho[i_surf_new:-1], self.rho[-1] * np.ones(n_melted)))
            self.bdot_mean  = np.concatenate((self.bdot_mean[i_surf_new:-1], self.bdot_mean[-1] * np.ones(n_melted)))
            self.age        = np.concatenate((self.age[i_surf_new:-1], self.age[-1] * np.ones(n_melted)))
            self.Dcon       = np.concatenate((self.Dcon[i_surf_new:-1], self.Dcon[-1] * np.ones(n_melted)))
            self.compaction = np.concatenate((self.compaction[i_surf_new:-1], np.zeros(n_melted)))
            self.dzn        = np.concatenate((np.zeros(n_melted), self.dz[1:]))[0:self.compboxes]
            if self.r2 is not None:
                self.r2     = np.concatenate((self.r2[i_surf_new:-1], self.r2[-1] * np.ones(n_melted)))
        else:
            self.dzn        = self.dz[0:self.compboxes]  # avoids bug from undefined self.dzn

        self.LWC = np.concatenate(([pm_lwc], self.LWC[i_surf_new + 1:], np.zeros(n_melted - 1)))

        
        if keep_firnthickness:
            nb_th   = np.maximum(avg_dh_melted, self.dz[-1])
            self.dz = np.concatenate(([pm_dz], self.dz[i_surf_new + 1:-1], nb_th * np.ones(n_melted)))
        else:
            self.dz = np.concatenate(([pm_dz], self.dz[i_surf_new + 1:-1], self.dz[-1] * np.ones(n_melted)))

        self.Tz     = np.concatenate(([pm_Tz], self.Tz[i_surf_new + 1:-1], self.Tz[-1] * np.ones(n_melted)))
        self.z      = self.dz.cumsum(axis=0)
        self.z      = np.concatenate(([0], self.z[:-1]))
        self.mass   = self.rho * self.dz

        if self.doublegrid:
            meltgridtrack = np.concatenate((self.gridtrack[i_surf_new:-1], self.gridtrack[-1] * np.ones(n_melted)))
        else:
            meltgridtrack = np.zeros(nnd)
    else:
        meltgridtrack   = self.gridtrack
        self.dzn        = self.dz[0:self.compboxes]
    ### end regridding ###

    ### Calculate excessive LWC (above irreducible holding capacity) ###
    phivol_av   = _available_pore_space(self.rho, self.dz, rho_i=rhoi, cap_density=RHO_I)
    LWCirr      = _irreducible_lwc(self.rho, phivol_av, RhoImp, rho_i=rhoi,
                               coleou_lesaffre=ColeouLesaffre, irr_val=IrrVal)
    LWC_excess  = np.maximum(self.LWC - LWCirr, 0)  # LWC beyond irreducible content [m]

    _debug_report(debug, 'LWC_excess total [kg]', np.sum(LWC_excess) * RHO_W_KGM)
    _debug_report(debug, 'LWC_irr total [kg]', np.sum(LWCirr) * RHO_W_KGM)

    ### Refreezing capacity from cold content, and retention capacity after refreezing ###
    ### 'excess' LWC = beyond irreducible value; 'additional' LWC = beyond what
    ### is currently present, up to the irreducible value.
    ### (In theory, refr_cap should be 0 for layers with existing LWC, except the uppermost.)
    cold_content            = CP_I * self.mass * (T_MELT - self.Tz)       # cold content [J]
    refr_cap_from_cc        = (cold_content / LF_I) / RHO_W_KGM           # refreeze capacity from cold content [m we]
    refr_cap_from_cc_supp   = np.maximum(0, refr_cap_from_cc - self.LWC)  # capacity for LWC beyond what's present [m we]
    refr_cap                = np.minimum(refr_cap_from_cc, phivol_av)     # total refreeze capacity [m we]
    
    LWC_to_ice    = RHO_W_KGM / RHO_I * self.LWC                      # volume existing LWC would take if frozen
    refr_vol_supp = np.maximum(0, phivol_av - LWC_to_ice)             # volume available for additional LWC [m]
    refr_cap_supp = np.minimum(refr_cap_from_cc_supp, refr_vol_supp)  # refreeze capacity for additional LWC [m we]

    ### Potential density/porosity after maximal refreezing, to compute retention capacity ###
    rho_pot       = (self.mass + refr_cap * RHO_W_KGM) / self.dz        # potential density after refreezing [kg m-3]
    phivol_av_pot = _available_pore_space(rho_pot, self.dz, rho_i=rhoi, cap_density=RHO_I)
    LWCirr_pot    = _irreducible_lwc(rho_pot, phivol_av_pot, RhoImp, rho_i=rhoi,
                                   coleou_lesaffre=ColeouLesaffre, irr_val=IrrVal)

    LWC_unf     = np.maximum(0, self.LWC - refr_cap)   # unfrozen LWC remaining after refreeze [m]
    retcap_supp = np.maximum(0, LWCirr_pot - LWC_unf)  # retention capacity for additional LWC [m]
    stcap       = refr_cap_supp + retcap_supp          # total storage capacity for additional LWC [m]

    ### Ice lens algorithm: find impermeable layers ###
    # force_bottom_impermeable=True reproduces the pre-3.3 bucket behavior of
    # appending the bottom node to imp unconditionally (claude, 26/09/15).
    imp, _ = _find_impermeable_layers(self.rho, self.dz, RhoImp,
                                      ThickImp=ThickImp, DownToIce=DownToIce,
                                      force_bottom_impermeable=True)

    stcap[imp] = 0.                 # zero storage capacity for impermeable layers
    stcap_cum  = np.cumsum(stcap)   # cumulative storage capacity

    ### Store surface melt according to stcap of layers from surface to bottom ###
    LWCblocked = np.zeros(nnd)

    if liq_input_vol > 0:
        ### i_in_bot: Bottom-most layer index that receives distributed surface liquid input (either where 
        ###        cumulative storage capacity meets liq_in_vol, or capped by the nearest impermeable barrier)
        if stcap_cum[-1] >= liq_input_vol: # There is room in the column to accomodate all the liquid input
            i_in_bot = np.where(stcap_cum >= liq_input_vol)[0][0]  
        else:
            i_in_bot = nnd - 1  # not enough capacity anywhere; fall through to bottom

        if i_in_bot >= imp[0]: # Impermeable barrier (or lack of pore space) prevents full distribution  
            i_in_bot             = max(0, imp[0] - 1)
            storageinp           = np.concatenate((stcap[0:i_in_bot + 1], np.zeros(nnd - i_in_bot - 1)))
            LWCblocked[i_in_bot] = liq_input_vol - np.sum(storageinp)  # excess water blocked above barrier
        else: # No impermeable barrier reached; distribute by storage capacity
            if i_in_bot == 0:
                storageinp = np.concatenate(([liq_input_vol], np.zeros(nnd - 1)))
            else:
                storageinp = np.concatenate(
                    (stcap[0:i_in_bot], [liq_input_vol - stcap_cum[i_in_bot - 1]], np.zeros(nnd - i_in_bot - 1))
                )
    elif liq_input_vol == 0:
        storageinp = np.zeros(nnd)
    else:
        print('Negative liquid input! Check your inputs. Exiting.')
        sys.exit()

    _debug_report(debug, 'LWCblocked after initial storage (C1) [kg]',
                  np.sum(LWCblocked) * RHO_W_KGM)

    stcap_remaining = stcap - storageinp  # updated storage capacity

    ### Set LWC_excess in impermeable layers as blocked LWC ###
    indsblc             = np.intersect1d(np.where(LWC_excess > 0)[0], imp)
    LWCblocked[indsblc] += LWC_excess[indsblc]
    self.LWC[indsblc]   -= LWC_excess[indsblc]
    LWC_excess[indsblc] = 0.

    _debug_report(debug, 'LWCblocked after excess-in-impermeable transfer (C2) [kg]',
                  np.sum(LWCblocked) * RHO_W_KGM)

    ### Distribute LWC_excess into layers with storage capacity, or block above impermeable barriers ###
    ### j_scan: The moving "cursor" index — starts at the uppermost unprocessed node with excess LWC, 
    ###         and advances downward through the column as each segment is resolved
    ### j_target: The node the current segment's excess LWC is being routed to — either the next node 
    ###           with storage capacity, or the node just above an impermeable barrier if one is hit first
    LWC_redist      = np.copy(self.LWC)  # LWC will be modified by LWC_excess transfers
    storage_excess  = np.zeros(nnd)      # LWC stored in each layer via this redistribution

    if np.any(LWC_excess) > 0:
        tostore     = 0                           # running total of excess LWC awaiting storage/blocking in the current segment
        inds_ex     = np.where(LWC_excess > 0)[0] # layers with excess LWC
        ind_ex_bot  = inds_ex[-1]                 # bottom-most layer with excess LWC
        j_scan      = inds_ex[0]                  # start from uppermost layer with excess LWC

        if np.any(stcap_remaining > 0):
            ind_st_bot = np.where(stcap_remaining > 0)[0][-1]  # bottom-most layer that can still store LWC_excess
        else:
            ind_st_bot = 0

        if np.any(stcap_remaining[1:] > 0) and (ind_st_bot > j_scan): 
            ### There is storage capacity in the column, deeper than j_scan
            ### Loop terminates once all excess layers are processed AND nothing remains to be stored/blocked
            while (j_scan <= ind_ex_bot) or (tostore > 0):
                if (np.where(stcap_remaining[j_scan:] > 0)[0]).size > 0:
                    j_target = j_scan + np.where(stcap_remaining[j_scan:] > 0)[0][0]  # next layer with storage capacity
                else:
                    ### No remaining storage capacity below j_scan: block excess above each
                    ### underlying impermeable barrier (mirrors the "no storage" branch below)
                    inds_ex_deep = inds_ex[inds_ex >= j_scan]
                    
                    for jj2 in inds_ex_deep:
                        matches = np.where(imp >= jj2)[0]
                        if matches.size > 0:
                            j_target = imp[matches[0]] - 1
                        else:
                            _debug_report(True, 'WARNING: no impermeable layer found at/after index', jj2)
                            j_target = nnd - 1
                        
                        LWCblocked[j_target] += LWC_excess[jj2]
                        LWC_redist[jj2]       = LWCirr[jj2]
                    break  # exit the while loop

                ### Compare depth of nearest impermeable barrier at/below j_scan vs. j_target:
                ### if the barrier is deeper than j_target, water can reach j_target unobstructed.
                if imp[np.where(imp >= j_scan)[0][0]] > j_target:
                    ### j_scan and j_target are not separated by an impermeable barrier
                    tostore                           += np.sum(LWC_excess[j_scan:j_target + 1]) # accumulate excess along the way
                    LWC_redist[j_scan:j_target + 1]    = np.minimum(LWC_redist[j_scan:j_target + 1], LWCirr[j_scan:j_target + 1]) # trim excess down to irreducible value
                    storage_excess[j_target]           = min(stcap_remaining[j_target], tostore) # j_target stores as much of tostore as it can hold
                    tostore                           -= storage_excess[j_target] # remainder (if any) carries forward
                    j_scan                             = j_target + 1 # advance scan index past the layer just filled
                    if j_scan >= ind_st_bot:
                        ### No further storage capacity remains in the column: block whatever is left over
                        j_target             = imp[np.where(imp >= j_scan)[0][0]] - 1
                        LWCblocked[j_target] += tostore
                        tostore              = 0.
                else:
                    ### Impermeable barrier exists between j_scan and j_target
                    j_target                         = imp[np.where(imp >= j_scan)[0][0]] - 1 # barrier is redefined as the node just above it
                    tostore                         += np.sum(LWC_excess[j_scan:j_target + 1])
                    LWC_redist[j_scan:j_target + 1]  = np.minimum(LWC_redist[j_scan:j_target + 1], LWCirr[j_scan:j_target + 1]) # all accumulated excess is blocked here, since it can't pass the barrier
                    LWCblocked[j_target]            += tostore
                    tostore                          = 0.
                    
                    if j_target < ind_ex_bot:
                        j_scan = inds_ex[np.where(inds_ex > j_target)[0][0]] # jump to next layer with excess LWC, past the barrier
                    else:
                        j_scan = ind_ex_bot + 1  # all excess layers handled; terminate while loop

            _debug_report(debug, 'LWCblocked after redistribution loop (C3) [kg]',
                          np.sum(LWCblocked) * RHO_W_KGM)
        else:
            # No usable storage capacity in the column: block all excess above nearest barrier
            for j_scan in inds_ex:
                matches = np.where(imp >= j_scan)[0]
                if matches.size > 0:
                    j_target = imp[matches[0]] - 1
                else:
                    _debug_report(True, 'WARNING: no impermeable layer found at/after index', j_scan)
                    j_target = nnd - 1
                
                LWCblocked[j_target] += LWC_excess[j_scan]
                LWC_redist[j_scan]    = LWCirr[j_scan]

            _debug_report(debug, 'LWCblocked, no storage capacity available (C4) [kg]',
                          np.sum(LWCblocked) * RHO_W_KGM)

    ### Combine storage from surface-input distribution (storageinp, Section 3) with
    ### storage from this excess-LWC redistribution (storage_excess) into final LWC profile
    storagetot = storageinp + storage_excess

    ### Partially permeable ice lenses: pass part of the blocked LWC through the lenses ###
    if LeakyLenses and np.any(LWCblocked > 0):
        storage_leaky, LWCblocked = leaky_lens_routing(LWCblocked, stcap_remaining - storage_excess,
                                                       self.rho >= RhoImp, self.dz, LensDecayLength)
        storagetot = storagetot + storage_leaky
    LWC_redist = LWC_redist + storagetot

    ### Refreezing (pass 1) ###
    ### Refreeze either all available liquid (if cold content allows) or as much
    ### as capacity permits. refr_cap already reflects both the energy budget
    ### (cold content) and the physical pore-space limit (Section 2).
    freeze      = np.minimum(LWC_redist, refr_cap)  # refreezing per layer [m we]
    refrozen_layer = freeze.copy()                  # per-layer refreezing this step, both passes [m we]; becomes self.refrozen
    self.mass   = self.mass + RHO_W_KGM * freeze    # update mass [kg]
    self.LWC    = LWC_redist - freeze        # update LWC [m], remaining unfrozen water
    self.rho    = self.mass / self.dz               # update density [kg m-3]
    ### NOTE: dz is unchanged here -- refreezing increases density in place,
    ### consistent with the fixed-volume assumption used throughout this scheme
    ### (see _available_pore_space docstring).

    latheat        = freeze * RHO_W_KGM * LF_I     # latent heat released [J]
    cold_content  -= latheat                       # remaining cold content [J]
    ### Clean up tiny negative cold_content from floating-point round-off
    ### (should be exactly >=0 in theory, since freeze was capped by refr_cap,
    ### which was itself derived from cold_content).
    cold_content[(cold_content < 0) & (cold_content > -1e-9)] = 0  # clean numerical noise

    refrozentot         = np.sum(freeze)                    # total refrozen water [m we]
    deltaT              = cold_content / (CP_I * self.mass) # remaining temperature deficit below T_MELT
    ### Only layers that actually refroze something get a temperature update --
    ### layers with freeze==0 had no phase change, so Tz is left untouched.
    self.Tz[freeze > 0] = T_MELT - deltaT[freeze > 0]

    ### Dry cold-firn sanity check ###
    ### Physically, a layer colder than T_MELT should hold no liquid water --
    ### any LWC there should already have been refrozen above. This check
    ### catches (a) negligible numerical residue, which is zeroed out silently,
    ### and (b) any genuine leftover LWC in a cold layer, which indicates a bug
    ### upstream and is reported for debugging.
    coldlayers = np.where(self.Tz < T_MELT)[0]
    cold_lwc_removed = 0.  # LWC removed from cold layers by the zeroing below [m we]
    if np.all(self.LWC[coldlayers] < 1e-9):
        # Residual LWC is negligible (floating-point noise) -- safe to zero out
        cold_lwc_removed = np.sum(self.LWC[coldlayers])
        self.LWC[coldlayers] = 0.
    n_wet_cold_layers = np.sum(self.LWC[coldlayers] > 0.)
    if n_wet_cold_layers > 0:
        # Genuine problem: some cold layer still holds non-negligible LWC
        # after refreezing. This should not happen -- flag loudly regardless
        # of the debug flag, since it indicates a mass/energy conservation bug.
        print('#############')
        print('Problem: water content in a cold layer (bucket, post-refreeze #1)')
        print(f'iii: {iii}')
        xx = np.where((self.LWC > 0) & (self.Tz < T_MELT))[0]
        print(f'Layer depths: {self.z[xx]}')
        print(f'Layer LWC: {self.LWC[xx]}')
        print(f'Layer T: {self.Tz[xx]}')
        print(f'Layer rho: {self.rho[xx]}')
        print('#############')
    _record_check(self, 'cold_1', n_wet_cold_layers == 0, n_wet_cold_layers=n_wet_cold_layers, cold_lwc_removed=cold_lwc_removed)

    ### Direct runoff of a fraction of blocked LWC (user choice) ###
    ### DirectRunoff represents water assumed to escape laterally immediately,
    ### bypassing any attempt at ponding above the barrier.
    runofftot   = runofftot + DirectRunoff * np.sum(LWCblocked)
    LWCblocked  = (1 - DirectRunoff) * LWCblocked

    _debug_report(debug, 'runofftot after direct-runoff fraction (R1) [kg]',
                  runofftot * RHO_W_KGM)

    if np.any(LWCblocked > 0):
        if Ponding:
            ### Ponding: water blocked above an impermeable ice lens fills
            ### available pore space upward through the firn, forming a
            ### perched saturated zone (a "perched water table")
            phiempty        = self.dz * (rhoi - self.rho) / RHO_W_KGM - self.LWC
            phiempty[imp]   = 0.               # no ponding directly in impermeable layers
            phiempty[self.rho > RhoImp] = 0.   # handles layers that became impermeable via refreezing

            ### Process blocked layers from deepest to shallowest: ponding above
            ### a barrier fills contiguous space upward, so resolving the
            ### deepest barrier first avoids conflicts if multiple blocked
            ### layers are stacked in the same column.
            for kk in np.flip(np.where(LWCblocked > 0)[0]):
                ### Cumulative empty pore space from kk upward, reversed so
                ### index 0 = kk itself, increasing as we go shallower
                phiempty_cumf = np.cumsum(np.flip(phiempty[0:kk + 1]))

                if phiempty_cumf[-1] >= LWCblocked[kk]:
                    ifill = np.where(phiempty_cumf > LWCblocked[kk])[0][0]  # layer[kk-ifill] holds the remainder
                else:
                    ### Not enough pore space even up to the surface: excess runs off
                    ifill           = kk
                    runofftot       = runofftot + LWCblocked[kk] - phiempty_cumf[kk]
                    LWCblocked[kk]  = phiempty_cumf[kk]

                if ifill == 0:
                    ### The blocked layer itself has enough empty space; no need to pond upward
                    self.LWC[kk] += LWCblocked[kk]
                    phiempty[kk] -= LWCblocked[kk]
                else:
                    ### Fill layers [kk-ifill+1, kk] completely (using all their empty space),
                    ### then deposit the remainder into layer kk-ifill
                    self.LWC[kk - ifill + 1:kk + 1] += phiempty[kk - ifill + 1:kk + 1]
                    LWCblocked[kk]                  -= np.sum(phiempty[kk - ifill + 1:kk + 1])
                    phiempty[kk - ifill + 1:kk + 1]  = 0.
                    self.LWC[kk - ifill]            += LWCblocked[kk]
                    phiempty[kk - ifill]            -= LWCblocked[kk]

                    if np.any(self.LWC < 0):
                        self.LWC[self.LWC < 0] = 0.0 # guard against floating-point overshoot

                LWCblocked[kk] = 0. # LWCblocked[kk] fully accommodated (stored or run off)

            _debug_report(debug, 'runofftot after ponding (R2, Ponding=True) [kg]',
                          runofftot * RHO_W_KGM)
            _debug_report(debug, 'LWCblocked after ponding (should be ~0) [kg]',
                          np.sum(LWCblocked) * RHO_W_KGM)
        else:
            ### No ponding: any water blocked above an impermeable barrier
            ### runs off outright, with no attempt to store it as a perched
            ### saturated zone.
            runofftot   = runofftot + np.sum(LWCblocked)
            LWCblocked  = 0 * LWCblocked # LWCblocked fully accounted for (all became runoff)

            _debug_report(debug, 'runofftot after blocked-LWC runoff (R2, Ponding=False) [kg]',
                          runofftot * RHO_W_KGM)

    ### Zuo and Oerlemans (1996) lateral runoff routine ###
    ### Optional additional runoff pathway, applied after refreezing and after
    ### the direct-runoff/ponding logic above. Operates on whatever LWC remains
    ### in self.LWC at this point (already post-refreeze, post-ponding).
    if RunoffZuoOerlemans:
        ### Recompute pore space and irreducible LWC using post-refreezing
        ### self.rho (density has changed since Section 2/4's calculations,
        ### so these are deliberately recomputed here rather than reused).
        phivol_av   = _available_pore_space(self.rho, self.dz, rho_i=rhoi, cap_density=RHO_I)
        LWCirr      = _irreducible_lwc(self.rho, phivol_av, RhoImp, rho_i=rhoi,
                                   coleou_lesaffre=ColeouLesaffre, irr_val=IrrVal)
        LWC_rfZO    = np.maximum(0, self.LWC - LWCirr)  # mobile LWC subject to lateral runoff [m]

        if np.any(LWC_rfZO > 0):
            indsrfZO    = np.where(LWC_rfZO > 0)[0]
            c1zuo       = 1.5 * 24 * 3600    # Zuo & Oerlemans (1996) constant [s]
            c2zuo       = 25. * 24 * 3600    # Zuo & Oerlemans (1996) constant [s]
            c3zuo       = 140.                # Zuo & Oerlemans (1996) constant [/]
            
            ### Characteristic drainage timescale, Eq.(22): steeper Slope -> smaller
            ### tstar -> faster drainage.
            tstar = c1zuo + c2zuo * np.exp(-1 * c3zuo * Slope)

            ### Forward-Euler discretization of the loss term (-W/t*) from the
            ### governing ODE, Eq.(21): dW/dt = Pw - W/t*. This is not a direct
            ### quote of Eq.(21) itself (which describes production + loss for
            ### the accumulated meltwater W); here we only apply the loss term
            ### to the currently mobile LWC over one model timestep.
            rfZO           = np.zeros(nnd)
            rfZO[indsrfZO] = min(self.dt[iii] / tstar, 1.) * LWC_rfZO[indsrfZO]  # [m]; a step longer than tstar removes only the excess (fraction capped at 1)

            self.LWC  = self.LWC - rfZO
            runofftot = runofftot + np.sum(rfZO)

            _debug_report(debug, 'runofftot after Zuo-Oerlemans runoff (R3) [kg]',
                          runofftot * RHO_W_KGM)

    ### Mass conservation check ###
    ### Total liquid water should be conserved across: what remains liquid,
    ### what has refrozen so far, and what has run off, relative to the
    ### liquid input computed near the start of the function (liqmcinit).
    liqmcfinal = np.sum(self.LWC) + refrozentot + runofftot
    if abs(liqmcfinal - liqmcinit) > 1e-3:
        print(f'Mass conservation error (bucket, check 1) at step {iii}\n'
              f'    Init: {liqmcinit} m\n    Final: {liqmcfinal} m')
    _record_check(self, 'budget_1', abs(liqmcfinal - liqmcinit) <= 1e-3, residual=liqmcfinal - liqmcinit, threshold=1e-3)

    ### Refreezing (pass 2) ###
    ### Ponding, direct runoff, and lateral runoff (Sections 6-7) can move LWC
    ### into layers that were not accounted for in refreeze pass 1 (Section 5),
    ### and those layers may still have leftover cold content available. This
    ### second pass catches any additional refreezing made possible by that
    ### redistribution.
    ### NOTE: cap_density was 916.99 in earlier versions. 
    phivol_av = _available_pore_space(self.rho, self.dz, rho_i=rhoi, cap_density=RHO_I)

    ### Cold content is recomputed fresh here (not reused from Section 5's
    ### cold_content, which has already been partially consumed by pass 1).
    cold_content_new      = CP_I * self.mass * (T_MELT - self.Tz)       # cold content [J], post-redistribution
    refr_cap_from_cc_new  = (cold_content_new / LF_I) / RHO_W_KGM       # refreeze capacity from cold content [m we]
    refr_cap_new          = np.minimum(refr_cap_from_cc_new, phivol_av) # total refreeze capacity [m we]

    freeze      = np.maximum(0., np.minimum(self.LWC, refr_cap_new)) # refreezing per layer, this pass [m we]; never negative
    self.mass   = self.mass + RHO_W_KGM * freeze
    self.LWC    = self.LWC - freeze
    self.rho    = self.mass / self.dz

    latheat           = freeze * RHO_W_KGM * LF_I
    cold_content_new -= latheat
    cold_content_new[(cold_content_new < 0) & (cold_content_new > -1e-9)] = 0 # clean numerical noise

    refrozentot         = refrozentot + np.sum(freeze) # running total across both refreeze passes
    refrozen_layer      = refrozen_layer + freeze
    
    deltaT              = cold_content_new / (CP_I * self.mass)
    self.Tz[freeze > 0] = T_MELT - deltaT[freeze > 0] # running total across both refreeze passes  

    ### Dry cold-firn sanity check ###
    ### Same rationale as post-refreeze #1: a layer colder than T_MELT should
    ### hold no liquid water after refreezing. Negligible residue is zeroed
    ### out silently; genuine leftover LWC indicates a conservation bug and is
    ### reported regardless of the debug flag.
    coldlayers = np.where(self.Tz < T_MELT)[0]
    cold_lwc_removed = 0.  # LWC removed from cold layers by the zeroing below [m we]
    if np.all(self.LWC[coldlayers] < 1e-9):
        cold_lwc_removed = np.sum(self.LWC[coldlayers])
        self.LWC[coldlayers] = 0.
    n_wet_cold_layers = np.sum(self.LWC[coldlayers] > 0.)
    if n_wet_cold_layers > 0:
        print('Problem: water content in a cold layer (bucket, post-refreeze #2)')
        xx = np.where((self.LWC > 0) & (self.Tz < T_MELT))[0]
        print(f'Layer depths: {self.z[xx]}')
        print(f'Layer LWC: {self.LWC[xx]}')
        print(f'Layer T: {self.Tz[xx]}')
        print(f'Layer rho: {self.rho[xx]}')
    _record_check(self, 'cold_2', n_wet_cold_layers == 0, n_wet_cold_layers=n_wet_cold_layers, cold_lwc_removed=cold_lwc_removed)

    self.rho[self.rho > RHO_I] = RHO_I  # clip numerical overshoot above ice density

    ### Mass conservation check 2 ###
    ### Final check, using a tighter tolerance than check 1 since this is after
    ### all redistribution, ponding, and refreezing passes are complete.
    liqmcfinal = np.sum(self.LWC) + refrozentot + runofftot
    self.melt_diagnostics['lwc_end']  = np.sum(self.LWC)  # [m we]
    self.melt_diagnostics['refrozen'] = refrozentot       # [m we]
    self.melt_diagnostics['runoff']   = runofftot         # [m we]
    if abs(liqmcfinal - liqmcinit) > 1e-5:
        print(f'Mass conservation error (bucket, check 2) at step {iii}\n'
              f'    Init: {liqmcinit} m\n    Final: {liqmcfinal} m')
    _record_check(self, 'budget_2', abs(liqmcfinal - liqmcinit) <= 1e-5, residual=liqmcfinal - liqmcinit, threshold=1e-5)

    self.refrozen = refrozen_layer   # per-layer refreezing this step [m we] (output 'refrozen'); sums to refrozentot

    return self.rho, self.age, self.dz, self.Tz, self.r2, self.z, self.mass, \
        self.dzn, self.LWC, meltgridtrack, refrozentot, runofftot, dh_melt

##################
### end bucket ###
##################

##########################
_DARCY_DEFAULTS = {
    'dtmin_darcy': 60, 'dtmax_darcy': 3600, 'dtsub_darcy': 60., 'RhoImp_darcy': 873., 'ThickImp_darcy': 0.5,
    'lat_runoff_darcy': True, 'slope_proxy_darcy': 0.02, 'rholim_dcy': 910., 'eps_cvg_darcy': 0.1e-3,
    'runoff_method_darcy': 'Darcy', 'ColeouLesaffre': True, 'IrrVal': 0.02, 'theta_s_factor_darcy': RHO_I_MGM,
    'Ksat_darcy': 'Calonne', 'Ksat_k0_darcy': 5.56e-11, 'viscosity_darcy': 0.001792,
    'krel_darcy': 'vanGenuchten', 'krel_exponent_darcy': 2.,
    'snapshot_fraction_darcy': 0.5, 'flow_step_darcy': 'explicit', 'dtsub_implicit_darcy': 1800.,
    'capillary_implicit_darcy': 'none', 'capillary_pressure_darcy': 700.,
    'melt_split_darcy': 'uniform', 'melt_peak_rate_darcy': 2.8e-7, 'melt_peak_hour_darcy': 12.,
    'conduction_interval_darcy': 'step',
    'min_partial_node_dz_darcy': 0.,   # [m]; 0: off. The melt removal of each sub-step leaves one node partly melted (the partial node, the new node 0). If its thickness is below this value, it merges into the node below.
    'LeakyLenses_darcy': False, 'LensDecayLength_darcy': 0.1,   # leaky ice lenses (implicit flow step only); the length is a placeholder [m]
    'lens_path_density_darcy': 450.,   # [kg m-3]; density of the firn in the paths through a leaky lens (a placeholder, a calibration candidate)
}  # the values the scheme used before these options were configurable (snapshot_fraction_darcy, flow_step_darcy, dtsub_implicit_darcy, capillary_implicit_darcy, capillary_pressure_darcy, melt_split_darcy, melt_peak_rate_darcy, melt_peak_hour_darcy, conduction_interval_darcy, min_partial_node_dz_darcy, LeakyLenses_darcy, LensDecayLength_darcy and lens_path_density_darcy are new)
_KSAT_LAWS_DARCY = ('Calonne', 'power_law')        # values of Ksat_darcy
_KREL_LAWS_DARCY = ('vanGenuchten', 'power_law')   # values of krel_darcy
_FLOW_STEPS_DARCY = ('explicit', 'implicit_gravity')   # values of flow_step_darcy
_CAPILLARY_LAWS_DARCY = ('none', 'power_law')          # values of capillary_implicit_darcy
_MELT_SPLITS_DARCY = ('uniform', 'burst')              # values of melt_split_darcy
_CONDUCTION_INTERVALS_DARCY = ('step', 'substep')      # values of conduction_interval_darcy
_darcy_missing_reported = set()

def _darcy_option(config, key):
    """
    Value of one option of the Darcy scheme: the .json value, or the default in `_DARCY_DEFAULTS`
    if the key is missing (reported once per run for each key, so the others are not affected).
    """
    if key in config:
        return config[key]
    if key not in _darcy_missing_reported:
        _darcy_missing_reported.add(key)
        print(f'"{key}" is not in the .json; the Darcy scheme uses the default {_DARCY_DEFAULTS[key]}. See example.json.')
    return _DARCY_DEFAULTS[key]
### end _darcy_option ###
#########################

def _conduct_with_ghost_node(self, iii, dt, T_surface):
    """
    Run the heat solve of the model for the time dt with a ghost node above node 0.

    What the ghost node is. A node with no mass, in the grid above node 0. Its thickness is 1e-6 of
    the thickness of node 0. Its temperature is T_surface. The heat solvers hold the top node of the
    grid at a fixed temperature (a Dirichlet boundary) and do not solve it. With the ghost node, the
    fixed node is the ghost node. So every real node, node 0 included, is a solved node: it conducts
    heat, and it freezes its water with the latent heat counted, as the deeper nodes do.

    Where it sits. The ghost node ends at the top face of node 0 and is so thin that its centre is
    at that face. The conduction distance from the boundary to the centre of node 0 is then half the
    thickness of node 0 (plus 5e-7 of it). The face conductance is the harmonic mean of the
    conductivities of the two nodes, weighted by distance (_fv_geometry), divided by this distance.
    The ghost node has no water. The solver reads the node positions as it does for any grid: z holds
    the top edge of each node, and the node centre is the middle of its two edges.

    Why the density and the thickness. The ghost node has the density of node 0, so its conductivity
    is of the same size. A density near zero would give a conductivity near zero. That value would
    reach the floor of 1e-12 and would dominate the face. The ghost weight in the mean is about 1e-6,
    so the face conductance equals that of node 0 to about 1e-6. The conductivity of node 0 itself
    can differ from that of the ghost node (the water term, K_ice(T)). The thickness is 1e-6 of
    node 0, not 0, because the solvers divide by dz, and a zero thickness would put two node centres
    at the same place.

    Why it exists. Without the ghost node, node 0 is the fixed node. In the sub-steps of the darcy
    scheme node 0 is the old, wet surface node (with the step setting, node 0 is the new dry snow
    node, and a fixed dry node does no harm). A fixed wet node 0 causes two faults:

    - The solvers freeze all the water of a fixed node that is colder than 0 C, and nothing counts
      the latent heat. The node freezes its water for free.
    - To keep node 0 at the surface value, the code must reset its temperature in each sub-step.
      Each reset takes heat out of node 0, and node 0 acts as a cold store with no limit. This heat
      is larger than the heat through the surface, and it grows when the sub-step gets shorter.

    The ghost node removes both faults and the reset: the surface value is the boundary value, and
    the heat through the surface is the heat that the ghost node gives to node 0.

    How it works. The function puts the ghost node at the front of z, dz, rho, mass, LWC and Tz,
    calls refreezeDiff (if any node has water) or heatDiff, and removes the first element of each
    array. The solvers do not change. Both functions set self.surface_heat_last from the solved
    temperature of the node below the boundary, so it is the heat through the face between the ghost
    node and node 0. Only this function adds a ghost node. The step setting does not call it.

    :param dt: duration of the solve [s]
    :param T_surface: temperature of the ghost node [K], not above the melting point
    :return: heat through the face between the ghost node and node 0 [J m-2], positive into the column
    """
    names = ('z', 'dz', 'rho', 'mass', 'LWC', 'Tz')
    saved = {name: getattr(self, name) for name in names}
    thickness = 1.0e-6 * self.dz[0]                    # thickness of the ghost node [m]
    ghost = {'z': saved['z'][0] - thickness,            # top edge of the ghost node; its bottom edge is z[0]
             'dz': thickness,
             'rho': saved['rho'][0],                    # density of node 0: keeps the conductivity of the ghost node off the 1e-12 floor
             'mass': saved['rho'][0] * thickness,
             'LWC': 0.,                                 # no water: the ghost node never takes part in a phase change
             'Tz': T_surface}
    for name in names:
        setattr(self, name, np.concatenate(([ghost[name]], saved[name])))
    try:
        if np.any(saved['LWC'] > 0.):
            refreezeDiff(self, iii, solver_name=self.melt_solver, dt=dt)
        else:
            heatDiff(self, iii, dt=dt)
    except BaseException:
        for name in names:
            setattr(self, name, saved[name])
        raise
    for name in ('rho', 'mass', 'LWC', 'Tz'):          # remove the ghost node
        setattr(self, name, np.array(getattr(self, name)[1:]))
    self.z = saved['z']
    self.dz = saved['dz']
    return self.surface_heat_last
### end _conduct_with_ghost_node ###


def _conduction_substep(self, iii, dtsub, imp=None, theta_s=None, RhoImp=None):
    """
    Heat conduction over one sub-step of the implicit flow step (conduction_interval_darcy "substep").

    The sub-step is the interval of the solve. The surface value is Ts[iii], capped at the melting
    point. It is the temperature of the ghost node of _conduct_with_ghost_node (see there for what
    the node is and why it is needed). There is no reset of Tz[0]: node 0 is a solved node, so it
    conducts and freezes its water with the latent heat counted.

    The water that the solve freezes (the night freeze) is the signed difference of the water in
    each node. A signed difference closes the water budget even if a solve makes liquid.

    The limit of the pore space. The solvers do not limit the freezing to the pore space: a node can
    freeze more water than its pores hold, and its density goes above that of ice. After the solve,
    the ice that a node froze above its pore space before the solve (the excess) turns back into
    water. The node loses the mass of the excess, and the latent heat of the excess (excess * LF_I)
    lowers its temperature, with the constant specific heat of the solvers (CP_I). The heat of the
    column, with the latent heat of the water counted, does not change. The excess water goes down
    to the first node below with room, as much as each node takes, with room = dz * theta_s - LWC. It
    goes to runoff if the node itself is in imp, if an impermeable node comes first, or if it passes
    the bottom of the column. The energy of the water that moves is its latent heat only, so no heat
    moves with it. The limit is physical: no node is denser than ice.

    Water does not stay liquid in a cold node. When the moved water enters a node with Tz below the
    melting point, the node freezes at once as much of it as it can take: the least of the water, the
    cold content of the node (mass * CP_I * (T_MELT - Tz) / LF_I) and the pore space of the node for
    ice (the ice that keeps its density at or below that of ice, after any freezing earlier in the
    call). The node gets the latent heat of this ice (CP_I metric, the reverse of the correction of
    the excess), so its temperature stays at or below the melting point. The water that remains goes
    on as described above: it is stored as liquid up to the room of the node (read with the density
    after this freezing), and the rest goes to the next node. A cold node that has no cold content or
    no pore space for ice, and no room, lets the water pass. At the bottom of the column, that water
    is runoff. After the pass, a cold node holds no more liquid water than it held before the call.

    After the call, self.conduction_excess_last is (excess [m we], part of the excess that ran off
    [m we]). The caller adds the runoff to its runoff total. self.conduction_excess_refrozen_last is
    the part of the moved excess that froze again in the cold nodes below [m we].

    :param imp: indices (or a boolean mask) of the impermeable nodes of the sub-step. None: no node
    :param theta_s: volumetric water content at saturation of each node, as the flow step reads it.
        None: the porosity times the density of ice in Mg m-3, less 1e-6
    :param RhoImp: density from which a node is impermeable [kg m-3]. None: only imp counts
    :return: (net ice that each node froze [m we]: the water frozen by the solve, less the excess, plus
        the moved excess that froze again in the node, heat through the face between the surface and node 0 [J m-2])
    """
    if self.melt_solver is None:
        raise ValueError('conduction_interval_darcy "substep" needs a meltwater_solver other than "legacy".')
    ncv = len(self.dz)
    LWC_before = np.copy(self.LWC)
    rho_before = np.copy(self.rho)
    pore_ice = RHO_I_MGM * np.maximum(0., (RHO_I - self.rho) / RHO_I) * self.dz * RHO_W_KGM   # ice that fits in the pores before the solve [kg], as refr_pot_v
    surface_heat = _conduct_with_ghost_node(self, iii, dtsub, min(self.Ts[iii], T_MELT))
    self.heat_time_in_scheme = getattr(self, 'heat_time_in_scheme', 0.) + dtsub   # time_evolve() conducts for the rest of the step only
    frozen = (LWC_before - self.LWC)                                      # signed water frozen by the solve [m we]
    excess = np.maximum(0., frozen * RHO_W_KGM - pore_ice) / RHO_W_KGM    # ice above the pore space [m we]
    excess_total, runoff = 0., 0.   # the excess of all nodes, and the part that runs off [m we]
    frozen_below = np.zeros(ncv)    # the moved excess that froze again in the cold nodes it entered [m we]
    if np.any(excess > 0.):
        impermeable = np.zeros(ncv, dtype=bool)
        if imp is not None:
            impermeable[imp] = True
        if theta_s is None:
            theta_s = np.maximum(0., (RHO_I - self.rho) / RHO_I) * RHO_I_MGM - 1e-6
        for i in np.nonzero(excess > 0.)[0]:                             # first pass: correct every node with excess
            ice = excess[i] * RHO_W_KGM                                  # [kg]
            mass_new = self.mass[i] - ice
            self.Tz[i] = T_MELT + (self.mass[i] * CP_I * (self.Tz[i] - T_MELT) - ice * LF_I) / (mass_new * CP_I)
            self.mass[i] = mass_new
            self.rho[i] = mass_new / self.dz[i]
        if RhoImp is not None:
            barrier = impermeable | ((rho_before < RhoImp) & (self.rho >= RhoImp))   # in imp, or a lens that the solve made
        else:
            barrier = impermeable
        pores_now = np.maximum(0., (RHO_I - self.rho) / RHO_I) * RHO_I_MGM - 1e-6   # true pores after the correction
        for i in np.nonzero(excess > 0.)[0]:                             # second pass: move the water down
            remaining = excess[i]                                        # [m we]
            if impermeable[i]:
                runoff += remaining
                remaining = 0.
            k = i + 1
            while remaining > 0.:
                if k >= ncv or barrier[k]:
                    runoff += remaining   # an impermeable node, or the bottom of the column
                    break
                if self.Tz[k] < T_MELT:                                  # a cold node freezes the water it can, at once
                    cold_content = self.mass[k] * CP_I * (T_MELT - self.Tz[k]) / LF_I   # ice that the cold of the node freezes [kg]
                    pore_space = max(0., (RHO_I - self.rho[k]) * self.dz[k])           # ice that the node can still take [kg]
                    ice = min(remaining * RHO_W_KGM, cold_content, pore_space)
                    if ice > 0.:
                        mass_new = self.mass[k] + ice
                        if ice == cold_content:
                            self.Tz[k] = T_MELT                          # the cold content is used up: exactly the melting point
                        else:
                            self.Tz[k] = T_MELT + (self.mass[k] * CP_I * (self.Tz[k] - T_MELT) + ice * LF_I) / (mass_new * CP_I)
                        self.mass[k] = mass_new
                        self.rho[k] = mass_new / self.dz[k]
                        pores_now[k] = max(0., (RHO_I - self.rho[k]) / RHO_I) * RHO_I_MGM - 1e-6
                        frozen_below[k] += ice / RHO_W_KGM
                        remaining = 0. if ice >= remaining * RHO_W_KGM else remaining - ice / RHO_W_KGM
                put = min(remaining, max(0., self.dz[k] * min(theta_s[k], pores_now[k]) - self.LWC[k])) if self.Tz[k] >= T_MELT else 0.   # a cold node stores no liquid
                self.LWC[k] += put
                remaining -= put
                k += 1
        excess_total = np.sum(excess)
    self.conduction_excess_last = (excess_total, runoff)
    self.conduction_excess_refrozen_last = np.sum(frozen_below)
    return frozen - excess + frozen_below, surface_heat
### end _conduction_substep ###

def _ksat_at_density(Ksat_law, Ksat_k0, viscosity, rg, density, rholim_dcy=None):
    '''
    Saturated conductivity [m s-1] at one density [kg m-3], with the Ksat law of darcyscheme, and the
    grain radius rg of each node. It is the conductivity that the paths through a leaky lens have.
    As for the firn nodes, the density is capped at rholim_dcy [kg m-3] when that is given.
    '''
    if rholim_dcy is not None:
        density = min(density, rholim_dcy)
    if Ksat_law == 'Calonne':
        return hydrconducsat_Calonne(rg, density, viscosity)
    return hydrconducsat_power_law((RHO_I - density) / RHO_I, Ksat_k0, viscosity)


def _melt_schedule(melt_mass_tot, timetot, dtsub, peak_rate, peak_hour):
    '''
    Melt mass of each sub-step of the implicit flow step, for the option melt_split_darcy "burst".

    The forcing gives the melt of a step, not when it falls. The rule is a burst at a fixed peak rate:
    the duration is the melt divided by the peak rate. If the peak rate cannot deliver the melt within
    the step, the burst fills the whole step at the mean rate, as the "uniform" option does, and no
    melt is lost.

    The burst lasts a whole number of sub-steps, n = ceil(duration / dtsub), and the sub-steps are not
    cut at the end of the burst. The melt is shared between the n sub-steps in proportion to their
    length, so the rate is the peak rate or a little below it, and the total is exactly the melt of
    the step. The sub-step length and the number of sub-steps do not change. For example, 2.1 mm at
    1 mm/h with sub-steps of 30 min needs 4.2 sub-steps, so it falls in 5 sub-steps at 0.84 mm/h.

    The burst is centred on peak_hour, in hours after the start of the step. The forcing has one value
    for each step, so the clock time of the start of the step is the only thing that is unknown, and
    it depends on the forcing file. A burst that would cross the start or the end of the step is moved
    to fit inside the step. It does not wrap round. The window is the nearest one to peak_hour
    among the windows of n whole sub-steps that fit in the step.

    Known limits: the rate is the peak rate of the radiation melt of an automatic weather station on
    a day with melt (about 1 mm/h at the default). It leaves out the turbulent heat fluxes (foehn)
    and the melt below the surface, which are part of the melt of a regional climate model. So a
    day of such a model melts for longer at this rate, and more days reach the cap. It is not known
    if real days are longer or more intense. Melt from foehn does not follow the afternoon pattern,
    but this rule puts every burst at peak_hour. If the last sub-step is shorter than dtsub and it is
    in the window, the window is a little shorter than n * dtsub, and the rate can be a little above the
    peak rate. All the melt is at the surface, as in the other schemes.

    :param melt_mass_tot: melt of the step [kg]
    :param timetot: length of the step [s]
    :param dtsub: fixed sub-step [s]. The last sub-step is shorter if it does not divide the step.
    :param peak_rate: peak melt rate [m s-1 of water, so kg m-2 s-1 is peak_rate * RHO_W_KGM]
    :param peak_hour: centre of the burst [h after the start of the step]
    :return: the melt mass of each sub-step [kg], an array of ceil(timetot / dtsub) values, and the
        burst window (start, end) in s after the start of the step. The window is None if there is no
        melt. It is (0, timetot) if the burst fills the step.
    '''
    n_substeps = int(np.ceil(timetot / dtsub - 1e-9))
    lengths    = np.full(n_substeps, float(dtsub))
    lengths[-1] = timetot - (n_substeps - 1) * dtsub               # the last sub-step is shorter if dtsub does not divide timetot
    if melt_mass_tot <= 0.:
        return np.zeros(n_substeps), None
    duration = melt_mass_tot / (peak_rate * RHO_W_KGM)             # time that the peak rate needs to give the melt [s]
    if duration >= timetot:
        return (melt_mass_tot / timetot) * lengths, (0., timetot)  # the peak rate cannot give the melt in the step: uniform rule
    n_burst = min(int(np.ceil(duration / dtsub)), n_substeps)       # whole sub-steps of the burst
    boundaries = np.concatenate(([0.], np.cumsum(lengths)))         # start of each sub-step, and the end of the step [s]
    first_choices = np.arange(n_substeps - n_burst + 1)             # the windows that fit in the step: no wrapping
    centres = 0.5 * (boundaries[first_choices] + boundaries[first_choices + n_burst])
    first   = first_choices[np.argmin(np.abs(centres - peak_hour * 3600.))]   # the window nearest to the peak hour
    window_lengths = lengths[first:first + n_burst]
    schedule = np.zeros(n_substeps)
    schedule[first:first + n_burst] = melt_mass_tot * window_lengths / np.sum(window_lengths)
    return schedule, (boundaries[first], boundaries[first + n_burst])
### end _melt_schedule ###
##########################

def _implicit_flow_step(self, liq_input, imptop, imp, ncv, rg, rhodcy, phi, phidcy, theta_s, LWC_i, cp_i, dtsub,
                        Ksat_law, Ksat_k0, viscosity, krel_law, krel_exponent, lat_runoff, slope_proxy,
                        runoff_method, capillary_head=None, leak=None, lens_path_density=None, rholim_dcy=None):
    '''
    One sub-step of the implicit gravity flow of darcyscheme (flow_step_darcy "implicit_gravity").
    It changes self.LWC. The arguments are the quantities of the sub-step in darcyscheme. cp_i is
    the specific heat of ice that the refreezing block of that sub-step uses [J kg-1 K-1].
    capillary_head is h_c = c / (rho_w g) of the capillary step [m], or None for no capillary
    flow. The capillary step runs after the sweep and before the lateral runoff.

    leak is None (every lens seals) or the LensLeak of leaky_lens_state for this sub-step (leaky
    lenses). Then, for each leaky run of lens nodes with pass factor h:

    - The last permeable node above the run (node a) is not blocked. K is its saturated
      conductivity and K_path is the saturated conductivity at the density lens_path_density and the
      grain size of node a (the same Ksat law). The sweep solves its outflow once, with two exits:
      down across the run with the conductivity min(h max(K_path, K), K), and, with lateral runoff,
      sideways with (1 - h) s K, where s is slope_proxy. The relative conductivity of node a
      multiplies both. The share of the outflow that leaves sideways is the lateral rate over the
      sum of the two rates. The rest crosses the run into the next permeable node. At h = 0 the run
      is a seal with lateral runoff. At h = 1 node a drains at K, with no lateral exit, for every
      K_path. The lateral pass after the capillary step does not act on node a, so that the
      lateral exit has no second solve. The saturated stack above node a keeps that pass, with the
      rate multiplied by (1 - h) of the leaky run below the stack.
    - A run at node 0 (the lid) passes the share h of the input of the sub-step into the column.
      The share 1 - h leaves at the surface, as the whole input does for a sealed lid.
    - The capillary step stays closed at every lens node.

    A run that reaches the bottom node is sealed (leaky_lens_state leaves it out).

    Returns
    -------
    runoff0 : float
        Water that leaves at the surface or at the bottom of the column [m we]: the input above a
        lens at the surface, and the water that the column cannot take.
    runoff1 : float
        Lateral runoff of the sub-step [m we].
    solves : int
        Number of root solves of the sweep.
    '''
    if leak is not None and leak.lid_pass_factor is not None:
        runoff0       = (1. - leak.lid_pass_factor) * liq_input   # leaky lens at the surface: the share 1 - h of the input runs off
        surface_input = leak.lid_pass_factor * liq_input
    elif imptop[0] == 0:
        runoff0       = 1 * liq_input   # impermeable lens at the surface: all input runs off
        surface_input = 0.
    else:
        runoff0       = 0.
        surface_input = liq_input

    avG, nvG, mvG = vG_Yama_params(rg, rhodcy)   # van Genuchten shape parameters (alpha, n, m)
    if Ksat_law == 'Calonne':
        bigk_s = hydrconducsat_Calonne(rg, rhodcy, viscosity)         # hydraulic conductivity at saturation [m s-1]
    else:
        bigk_s = hydrconducsat_power_law(phidcy, Ksat_k0, viscosity)  # hydraulic conductivity at saturation [m s-1]
    krel_parameter = mvG if krel_law == 'vanGenuchten' else krel_exponent

    lwc_saturated = self.dz * theta_s                  # water in each node at saturation [m we]
    lwc_capacity  = np.copy(lwc_saturated)             # largest water content of each node [m we]
    lwc_capacity[imp] = self.LWC[imp]                  # no water storage in impermeable ice lenses

    blocked = np.zeros(ncv, dtype=bool)                # nodes with no outflow
    blocked[imp] = True
    blocked[imp[imp > 0] - 1] = True                   # the node above each impermeable node
    blocked[-1] = True                                 # bottom node
    rate = dtsub * bigk_s                              # largest outflow of each node in the sub-step [m]
    passes = lateral_fraction = lateral_sweep = None
    stack_factor = np.ones(ncv)                        # factor on the lateral rate of the saturated stack above a lens
    if leak is not None:
        blocked[leak.node_above] = False               # the node above a leaky run has an outflow of its own
        passes = leak.in_leaky_run
        lateral_sweep = np.zeros(ncv)                  # lateral runoff of the nodes above a leaky run [m]
        ksat_path = np.broadcast_to(_ksat_at_density(Ksat_law, Ksat_k0, viscosity, rg, lens_path_density, rholim_dcy), (ncv,))   # K of the paths through a lens [m s-1]
        ksat_down = np.minimum(leak.pass_factor * np.maximum(ksat_path, bigk_s), bigk_s)   # downward conductivity across the run (h = 1: K of node a)
        ksat_side = (1. - leak.pass_factor) * slope_proxy * bigk_s if lat_runoff else np.zeros(ncv)   # lateral conductivity of node a
        ksat_exit = ksat_down + ksat_side
        rate = np.where(leak.node_above, dtsub * ksat_exit, rate)                              # one solve, two exits
        lateral_fraction = np.divide(ksat_side, ksat_exit, out=np.zeros(ncv), where=leak.node_above & (ksat_exit > 0.))
        # (1 - h) of the leaky run below each node, for the lateral pass of the saturated stack (1 with no leaky run below)
        run_above = imp[imp > 0] - 1
        mark = np.full(ncv, ncv)
        mark[run_above] = run_above
        next_mark = np.minimum.accumulate(mark[::-1])[::-1]   # nearest node at or below, that is the node above a lens run
        factor_at_mark = np.where(leak.node_above, 1. - leak.pass_factor, 1.)
        stack_factor = np.where(next_mark < ncv, factor_at_mark[np.minimum(next_mark, ncv - 1)], 1.)

    # Water that the refreezing block below will freeze in each node: it does not flow on.
    cold_content = cp_i * self.mass * (T_MELT - self.Tz)                    # cold content of nodes [J]
    refr_pot     = np.minimum(cold_content / LF_I,
                              RHO_I_MGM * phi * self.dz * RHO_W_KGM - 1e-6) # same potential as the refreezing block [kg]
    lwc_held     = np.maximum(0., refr_pot) / RHO_W_KGM                     # [m we]

    self.LWC, surface_excess, solves = implicit_gravity_sweep(
        self.LWC, lwc_capacity, LWC_i, lwc_saturated, rate, krel_law, krel_parameter,
        surface_input, blocked, lwc_held, passes, lateral_fraction, lateral_sweep)
    runoff0 = runoff0 + surface_excess   # water that the column cannot take

    if capillary_head is not None:
        closed = np.zeros(ncv, dtype=bool)   # the capillary flow does not pass an impermeable node
        closed[imp] = True
        interface_terms = capillary_interface_terms(bigk_s, self.dz, dtsub, capillary_head)
        self.LWC, surface_excess = capillary_implicit_step(
            self.LWC, LWC_i + lwc_held, lwc_saturated, lwc_capacity, interface_terms, closed)
        runoff0 = runoff0 + surface_excess   # water that the capillary flow pushes out at the surface

    runoff1 = 0.
    if leak is not None:
        runoff1 = np.sum(lateral_sweep)   # lateral runoff of the joint solve of the nodes above leaky runs (zero without lateral runoff)
    if lat_runoff:
        ### Lateral runoff on the state after the sweep and the capillary step. Water that the refreezing freezes, and the
        ### irreducible water, stay in the node.
        lwc_floor     = np.minimum(self.LWC, LWC_i + lwc_held)
        theta_e_after = (self.LWC - LWC_i) / (lwc_saturated - LWC_i)    # effective saturation after the sweep
        runoff_nodes  = nodes_with_lateral_runoff(imptop, theta_e_after, ncv)
        if leak is not None:
            runoff_nodes = runoff_nodes[~leak.node_above[runoff_nodes]]   # their lateral runoff is in the sweep
        runoff_nodes  = runoff_nodes[self.LWC[runoff_nodes] > lwc_floor[runoff_nodes]]
        if runoff_method == 'ZuoOerlemans':
            rfout = runoffZuoOerlemans(dtsub, slope_proxy, np.maximum(0, self.LWC - LWC_i), runoff_nodes)
        elif runoff_method == 'Darcy':
            rfout = implicit_lateral_runoff(self.LWC, LWC_i, lwc_saturated, dtsub * slope_proxy * bigk_s * stack_factor,
                                            krel_law, krel_parameter, runoff_nodes)
        else:
            print(f"Unrecognized runoff_method_darcy: '{runoff_method}'. "
                  "Must be 'ZuoOerlemans' or 'Darcy'. Exiting.")
            sys.exit()
        rfout = np.minimum(rfout, self.LWC - lwc_floor)   # runoff cannot take a node below its floor
        self.LWC = self.LWC - rfout
        runoff1 = runoff1 + np.sum(rfout)

    return runoff0, runoff1, solves
### end _implicit_flow_step ###
######################

def clear_darcy_snapshot(self):
    '''
    Set the snapshot outputs of darcyscheme (output 'darcy_snapshot') to NaN, for a step in which
    darcyscheme does not run: a dry step, or a step before bucket_until_year.
    '''
    for name in DARCY_SNAPSHOT_OUTPUTS:
        setattr(self, name, np.full(len(self.dz), np.nan))
    self.snapshot_time = np.nan
### end clear_darcy_snapshot ###
################################

def darcyscheme(self,iii):
    '''
    Darcy-flow percolation scheme for meltwater routing through firn.

    A more physically detailed alternative to the bucket scheme (`bucket()`),
    this routine solves for actual water flux between adjacent firn layers
    using an unsaturated Darcy-flow formulation, following Hirashima et al.
    (2010), with van Genuchten unsaturated-flow parameters (grain-size- and
    density-dependent, via Yamaguchi et al. and Calonne et al.
    parameterizations) and an upwind/downwind conductivity scheme at layer
    interfaces (Szymkiewicz, 2009).

    Because Darcy flow can require much finer time resolution than a single
    outer model time step to remain numerically stable, this scheme runs its
    own internal adaptive sub-stepping loop, advancing from timer=0 to
    timer=self.dt[iii] in increments of dtsub (bounded by dtmin/dtmax and
    adjusted based on how close the resolved flux came to its equilibrium
    limit each sub-step).

    At each sub-step, in order:
      1. Surface nodes are melted (mass supplied at a constant rate,
         meltflux_mass, over the sub-step; with melt_split_darcy "burst", the
         melt mass of the schedule of that sub-step), and the grid is regridded,
         similar to the surface-melting logic in `bucket()`.
      2. Ice lenses are (re-)identified as impermeable barriers, only when the
         density profile has changed since the last sub-step (a caching
         optimization, since this scan is relatively expensive to repeat
         every sub-step).
      3. Node density is artificially capped at `rholim_dcy` for the purposes
         of flow calculations only, giving ice lenses a small residual
         permeability rather than an abrupt, numerically unstable wall of
         zero porosity. Any leftover LWC in these density-modified nodes is
         forced to run off at the very end of the routine, since their true
         density does not actually support long-term water storage.
      4. Liquid input (melt + rain) for this sub-step is distributed
         downward into available accommodation space at the surface,
         analogous to `bucket()`'s surface-input distribution, but based
         purely on physical pore space rather than combined
         refreeze+retention storage capacity.
      5. Effective saturation, van Genuchten shape parameters, and hydraulic
         conductivity (saturated and relative) are computed for each node.
      6. Nodes that cannot have any downward outflow are identified: dry
         nodes, impermeable nodes, nodes directly above an impermeable
         barrier, and nodes sitting in a fully-saturated column directly
         above a barrier (a perched water table with no remaining pore
         space to push water into via Darcy flux).
      7. For each remaining candidate interface, the limiting flux ("qlim",
         Hirashima et al. 2010 Eq. 20) is solved for iteratively -- an
         analytic first guess (or a warm-started guess from the previous
         sub-step's flux, if flux has been stable), refined via bisection or
         Newton-Raphson depending on how far the initial guess is from
         equilibrium.
      8. The actual water flux transferred this sub-step is computed via an
         exponential relaxation toward the limiting flux (Hirashima et al.
         2010 Eq. 23), applied to update LWC. Lateral runoff is optionally
         computed for water with no downward outflow path.
      9. Refreezing is applied based on each node's cold content and
         available pore volume.
      10. The sub-step size is adapted based on how close the resolved flux
          came to the limiting flux, then clamped to [dtmin, dtmax] and to
          not overshoot the outer model time step.

    Configuration options (read from `self.c`; defaults used with a warning
    if missing -- see USER CHOICES block below):

    dtmin_darcy, dtmax_darcy, dtsub_darcy : float [s]  (explicit flow step only)
        Minimum, maximum, and initial internal sub-step size.
    RhoImp_darcy : float [kg m-3]
        Density threshold above which a node is considered part of an
        impermeable ice lens.
    ThickImp_darcy : float [m]
        Minimum ice-lens thickness required for a lens to be impermeable.
    lat_runoff_darcy : bool
        If True, compute lateral runoff for nodes with available water but
        no downward outflow path.
    slope_proxy_darcy : float [m/m], dimensionless
        Surface slope used in the lateral-runoff parameterization. As with
        `bucket()`'s analogous `Slope` option, this is best understood as a
        dimensionless rise/run value, inferred from context rather than an
        explicit definition in the cited source -- see inline comments near
        its use for details.
    rholim_dcy : float [kg m-3]
        Density cap used only for Darcy flow calculations (not the true
        density), allowing ice lenses some residual permeability rather
        than an abrupt wall of zero porosity. Must be greater than
        RhoImp_darcy.
    ColeouLesaffre, IrrVal : bool, float
        Same meaning and same config keys as in `bucket()` -- governs
        whether irreducible water content is computed via the Coleou &
        Lesaffre (1998) density-based formulation or a fixed pore-space
        fraction. Shared between both percolation schemes for consistency.
    theta_s_factor_darcy : float
        Fraction of the porosity that water can fill at saturation. The default
        is the value of RHO_I_MGM.
    Ksat_darcy : str
        Law for the saturated hydraulic conductivity. "Calonne" (default):
        Calonne et al. (2012), 3 r^2 exp(-0.013 rho) rho_w g / mu, with the
        grain radius. "power_law": k0 phi^3 rho_w g / mu, as in Meyer and
        Hewitt (2017), with no grain size. Both use the capped density
        (`rholim_dcy`). At the default cap of 910 kg m-3, "power_law"
        gives about 1e-10 m s-1 and "Calonne" about 3e-5 m s-1 (radius
        0.5 mm), so a lens is almost closed with "power_law".
    Ksat_k0_darcy : float [m2]
        k0 of the "power_law" option, the permeability at unit porosity.
        Default 5.56e-11 (Shadab et al., 2025, Table 1).
    viscosity_darcy : float [Pa s]
        Dynamic viscosity of water, in both Ksat_darcy options. Default
        1.792e-3, the value at 273.15 K. Meyer and Hewitt (2017) use 1e-3.
    krel_darcy : str
        Law for the relative hydraulic conductivity, a function of the
        effective saturation theta_e. "vanGenuchten" (default): van
        Genuchten-Mualem (Hirashima et al., 2010, Eq. 10). "power_law":
        theta_e^n. The pressure head stays van Genuchten in both cases.
    krel_exponent_darcy : float
        n of the "power_law" option. Default 2 (Meyer and Hewitt, 2017).
    snapshot_fraction_darcy : float
        Read only if `self.darcy_snapshot` is True (the output 'darcy_snapshot').
        The fraction of the step, from 0 to 1, at which the snapshot is taken.
        Default 0.5, the middle of the step.

    flow_step_darcy : str
        "explicit" (default): the limiting-flux scheme described above.
        "implicit_gravity": backward Euler gravity-only flow, swept from the top
        node down (see darcy_implicit.py). Its capillary flow is the option
        capillary_implicit_darcy, which is off by default. The input enters the
        top node of the sweep, the limiting flux is not solved, and the water that the
        refreezing will freeze stays in its node. Lateral runoff is applied after the sweep.
        The sub-step is fixed at dtsub_implicit_darcy (dtsub_darcy, dtmin_darcy and
        dtmax_darcy do not apply), but not beyond the model step.
        Differences from the explicit step in the lateral runoff:
        it applies to the node above each lens, to a saturated stack above it, and to the node
        above the stack, but not to the nodes inside a lens; it does not take a node below its
        irreducible water plus the water that its cold content freezes; and the end-of-step rule
        for capped nodes acts before the refreezing, so held water in a capped node runs off.
        Caution: use a dtsub_implicit_darcy of 3600 s or less. Each sub-step removes its
        melt from the surface first, and then moves its water through the column that is
        left. With a long sub-step (for example one for each model step of a day), melt
        that reaches an ice lens can remove or thin the lens before the water of that
        sub-step moves, and the runoff and the refreezing are then wrong. A message is
        printed once in each run if the sub-step in effect is above 3600 s. In test
        columns the results at 3600 s were within 4 % of those at 60 s.

    dtsub_implicit_darcy : float [s]
        Sub-step of the implicit gravity flow. Default 1800. It is used only with
        flow_step_darcy "implicit_gravity".

    capillary_implicit_darcy : str
        "none" (default): gravity flow only. "power_law": capillary flow after the gravity
        sweep of each sub-step and before the lateral runoff, with the capillary pressure
        p_c = c / S of Meyer and Hewitt (2017). S is the saturation of the mobile water,
        (water - floor) / (saturated - floor). The floor is the irreducible water plus the
        water that the cold content of the node freezes. The step is one linear tridiagonal
        solve for S (backward Euler, no iteration). The capillary flux is -K_sat h_c dS/dz,
        with h_c = c / (rho_w g), where K_sat is the saturated conductivity of the run
        (Ksat_darcy). The conductivity at an interface is the harmonic mean of the two nodes,
        weighted by thickness. A value other than "none" or "power_law" stops the run.
        - An impermeable node exchanges no capillary flow, and nor does a node with no span
          (a floor at or above saturation, for example a very cold node). The surface and the
          bottom of the column have no capillary flow.
        - Sink rule: a node with water below its floor is held at S = 0 in the solve. It
          takes the water that its neighbours give it, and that water pays its floor first.
          Floor pass: if the solve leaves a sink above its floor, the excess (water minus
          floor) goes away from the node that gave it: down if the sink received water from
          above, up if from below. A sink that received water from both sides keeps its
          excess. It pays the floors of the next sinks in that direction, and the water that
          crosses a face is at most the most that the face passes in a sub-step. The walk stops
          at a closed node, an active node, a sink at its floor, the end of the column, or when
          the excess is spent. The water that moves leaves the first sink. This makes the pile
          of water at a wetting front much smaller at sub-steps of 1800 s and 3600 s. It does
          not act when the next node is dry with a floor of zero (IrrVal 0 and ColeouLesaffre
          false).
        - Water above the capacity of a node goes to the node above it, and the water that
          the top node cannot take is surface runoff, as in the gravity sweep. Water does
          not cross an impermeable node or a node with no span: it goes back down in its own
          stretch of nodes.
        - The solve covers only the groups of nodes that have mobile water, with the sinks
          next to them. In dry firn with a floor of zero, a water content of less than 1e-14 m
          that the solve puts in a node that had none is set back to zero.
        - With flow_step_darcy "explicit", the key has no effect. A message is printed once
          in each run. The explicit step always has its own van Genuchten capillary flow.
        - The step uses k_r = S^2. If krel_darcy is not "power_law" with krel_exponent_darcy 2,
          the gravity flow and the capillary flow use different k_r. A message is printed
          once in each run, and the run continues.
        - Caution: K_sat is that of the run. With Ksat_darcy "Calonne" it is about 1700 times
          that of "power_law" at a grain radius of 1 mm (about 0.09 against 5.5e-5 m s-1 at
          400 kg m-3), so the capillary flow is about 1700 times larger. The ratio goes with
          the square of the grain radius.

    melt_split_darcy : str
        How the melt of a step is spread over its sub-steps. "uniform" (default): the same melt in each
        sub-step (the mean rate). "burst": the melt falls in a burst at a fixed peak rate, centred on
        melt_peak_hour_darcy. "burst" needs flow_step_darcy "implicit_gravity". Reasons:
        - The forcing gives the melt of a step, not its duration. At a site such as CI-0 the melt of
          a day comes in a few hours, at about ten times the mean rate of the day. The rate decides
          where the water perches.
        - The duration is the melt divided by melt_peak_rate_darcy. If that is the whole step or
          more, the burst fills the step at the mean rate, and no melt is lost.
        - The burst is a whole number of sub-steps, n = ceil(duration / dtsub), and the rate is the
          melt divided by the length of those sub-steps (the peak rate or a little below). The
          sub-step is not cut, so the sub-step count does not change, and the melt of the step is exact.
        - The explicit step has a thin-node error that a burst makes worse, so the explicit step
          does not take "burst". The implicit step does not have this error.
        - Rain stays uniform over the step.
        See _melt_schedule for the rule and its limits. The window of the burst, in s after the start of
        the step (None if there is no burst), is stored in self.melt_burst_window at each call.
        With "uniform" the result is the same as without the key.

    melt_peak_rate_darcy : float [m s-1 of water]
        Peak melt rate of the burst, above 0. Default 2.8e-7 (1 mm/h). It is the median of the peak
        hourly melt on days with melt, from the radiation-only melt of an automatic weather station at
        CI-0 (2.6e-7), rounded. It is site data. It is read only with melt_split_darcy "burst".

    melt_peak_hour_darcy : float [h]
        Centre of the burst, in hours after the start of the step, from 0 to 24. Default 12. A burst that
        would cross the start or the end of the step is moved to fit in it. The start of the step has
        the clock time of the forcing file, so set the hour for the file. It is read only with
        melt_split_darcy "burst". With heat conduction once for each step, the hour has no effect, only
        the rate does.

    conduction_interval_darcy : str
        The interval of the heat conduction. "step" (default): conduction runs once for the whole model
        step, after the scheme (as in the model without the key). "substep": conduction runs once at the
        end of each implicit sub-step, so a night freeze can act on the water of the same day.
        "substep" needs flow_step_darcy "implicit_gravity" and meltwater_solver "enthalpy" or "ncz"
        (the validator stops other solvers: "ahc" does not count the latent heat of the water that
        freezes, and "decp" uses internal steps that its surface heat record does not match). Details:
        - The order in a sub-step is melt removal, flow, freezing block, conduction. The flow step and
          the freezing block keep their cold-content rule. Conduction freezes more water when it
          removes heat.
        - The surface value is Ts[iii], capped at the melting point, in every sub-step. It is the
          temperature of a ghost node, a node with no mass above node 0 (see _conduct_with_ghost_node).
          The heat solvers hold the ghost node fixed and solve every real node. So node 0 conducts, and
          it freezes its water with the latent heat counted. With the step setting, node 0 is the new
          dry snow node, so the solvers hold it fixed and no ghost node is needed.
        - time_evolve() counts the time that the sub-steps covered (self.heat_time_in_scheme). It
          runs the conduction block only for the rest of the step. If the sub-steps cover the whole
          step, it skips the block.
        - The water that conduction freezes is added to refr_tot and to self.refrozen. The fields
          refrozen_flow, refrozen_conduction and surface_heat of self.melt_diagnostics give the parts
          (surface_heat is the heat through the face between the ghost node and node 0 [J m-2]). With "step" the conduction fields are zero.
        - Conduction cannot freeze more water than the pores of a node hold: no node is denser than
          ice (see _conduction_substep). The ice above the pore space turns back into water. The water
          goes down to the first node below with room (read after the solve, so a node that the solve
          froze to ice has none), or it runs off if an impermeable node comes first. A cold node that
          the water enters freezes as much of it as its cold content and its pore space allow, at once,
          and stores none as liquid (this ice is in refrozen, and self.melt_diagnostics['excess_refrozen_below'] is the total [m we]). A node that the
          solve takes past RhoImp_darcy is impermeable for this water. The runoff is in runofftot. self.melt_diagnostics['excess_from_conduction'] is the
          total [m we] (moved plus runoff), and 'excess_from_conduction_runoff' is the runoff part.
          The check 'density_above_ice' fails if a node is denser than ice by more than 1e-6 kg m-3
          after a conduction call (it raises in each sub-step with melt_strict true).

    min_partial_node_dz_darcy : float [m]
        Default 0 (off). The melt removal of each sub-step melts the top nodes and leaves one node
        partly melted (the partial node, the new node 0). If its thickness is below this value, it
        merges into the node below. 0 turns the merge off. Reason: with conduction_interval_darcy
        "substep", a very thin node 0 freezes into a lens at the surface. Details:
        - The merged node has the sum of the mass, thickness and liquid water of the two nodes, and the
          density mass / thickness. Its temperature keeps the sensible heat of the two nodes. The grain
          size, age, mean accumulation rate and Dcon are mass-weighted means. The compaction and the
          refreezing of the step are sums.
        - The merge moves no mass, water or heat out of the column. The melt, the surface lowering and
          the liquid input of the sub-step do not change. The column keeps its number of nodes.
        - No merge happens if the node below is the bottom node of the column.
        - self.melt_diagnostics['partial_node_merges'] counts the merges in the call.
        - If conduction_interval_darcy is "substep" and the key is 0, the scheme prints a warning once.
        Typical values: 1 mm to 4 mm (about the thickness of new snow).

    LeakyLenses_darcy : bool
        Default False: every ice lens is a seal (water that reaches it runs off sideways or fills the
        firn above). True: a lens passes a part of the water. It needs flow_step_darcy
        "implicit_gravity". With the key on, the scheme sets ThickImp_darcy to 0: every node denser
        than RhoImp_darcy is a lens, and the pass factor handles the thin ones. The pass factor of a
        run of lens nodes (contiguous nodes with a density of RhoImp_darcy or more) is

            h = exp(-D / L),   D = ice thickness of the run,   L = LensDecayLength_darcy,

        so h does not depend on the number of nodes of the run. The scheme computes h again in each
        sub-step from the lenses of that sub-step. A run that reaches the bottom node never leaks.
        What h does is a factor on a flux (a conductance), never a share of the stored water of a
        sub-step, so the water that passes in a day does not depend on the sub-step:
        - The last permeable node above a run (node a) has its own outflow, from its own conductivity
          and water, in the same implicit solve as the other nodes. The lens nodes have no outflow and
          store no water. The water that leaves node a crosses the run and enters the first permeable
          node below it. K is the saturated conductivity of node a, and krel its relative
          conductivity. The downward rate is min(h max(K_path, K), K) krel. K_path is the saturated
          conductivity at the density lens_path_density_darcy and the grain size of node a, with
          the Ksat_darcy law of the run. So h = 0 gives a seal, and h = 1 gives K krel exactly, for
          every K_path. With lat_runoff_darcy true, node a has a second exit with the rate
          (1 - h) s K krel, with s the slope_proxy_darcy. The two exits have one solve. The share of
          the outflow that leaves sideways is the lateral rate over the sum of the two rates. The
          lateral runoff pass after the capillary step does not act on node a. The other nodes of a
          saturated stack above node a keep that pass, with the rate multiplied by (1 - h). The
          solve does not take node a below its irreducible water plus the water that its cold
          content freezes.
        - A run at node 0 (a lid) passes the share h of the input of the sub-step. The surface has no
          store, so the split occurs in the same sub-step. The rest (1 - h) is runoff. A lid that
          reaches the bottom node passes nothing.
        - The capillary step stays closed at every lens node (a lens has no pore space).
        - Water that the permeable nodes below a run cannot take goes up through the run, to node a.
        Needs runoff_method_darcy "Darcy" if lat_runoff_darcy is true.

    LensDecayLength_darcy : float [m]
        Default 0.1. The decay length L of the pass factor of LeakyLenses_darcy. It must be above 0.
        The default is a placeholder, not a calibrated value. L does not have the meaning of the key
        LensDecayLength of bucket. In bucket, exp(-D / L) is the share of the held water that passes
        in one model step. Here it is a factor on a conductance, and the share of the water that
        passes depends on K, on the slope and on the sub-step.

    lens_path_density_darcy : float [kg m-3]
        Default 450. It is used only with LeakyLenses_darcy. The density of the firn in the paths
        through a lens. It sets K_path, the saturated conductivity that a lens passes at h = 1 when
        the node above it is denser (less conductive) than the paths. It must be above 0 and below
        917. The default is a placeholder and a calibration candidate. A wrong value gives wrong
        percolation through the lenses.

    capillary_pressure_darcy : float [Pa]
        The coefficient c of p_c = c / S. Default 700 (gamma / d_p of Meyer and Hewitt, 2017).
        It is one value for the whole column. It is not linked to Ksat_k0_darcy: if you
        change Ksat_k0_darcy, set this value too, if the link matters. It is read only
        with flow_step_darcy "implicit_gravity" and capillary_implicit_darcy "power_law".
        A value of zero or below stops the run.

    With Ksat_darcy and krel_darcy at "power_law", the flux law is that of
    Meyer and Hewitt (2017) only if theta_e is their saturation phi_w/phi.
    That needs ColeouLesaffre false, IrrVal 0 and theta_s_factor_darcy 1
    ("paper settings").

    References
    ----------
    Calonne, N. et al. -- saturated hydraulic conductivity parameterization
        (`hydrconducsat_Calonne`).
    Coleou, C. and Lesaffre, B. (1998). Irreducible water saturation in
        snow. Annals of Glaciology, 26, 64-68.
    Cuffey, K.M. and Paterson, W.S.B. (2010). The Physics of Glaciers, 4th
        ed. -- specific heat of ice parameterization, Eq. 9.1.
    Hirashima, H. et al. (2010). Numerical modeling of liquid water
        movement through layered snow based on new measurements of the
        water retention curve. Cold Regions Science and Technology, 64(2),
        94-103. -- limiting-flux (qlim) formulation, Eqs. 1, 5, 11, 20, 23.
    Szymkiewicz, R. (2009) -- upwind/downwind conductivity selection at
        layer interfaces (implemented as `bigkedg` in this function).
    Yamaguchi, S. et al. (2010, 2012) -- van Genuchten parameter
        parameterization (`vG_Yama_params`) and saturated water content
        discussion.

    Parameters
    ----------
    iii : int
        Current model time step index.

    Returns
    -------
    tuple
        (rho, age, dz, Tz, r2, z, mass, dzn, LWC, meltgridtrack, refr_tot,
         runofftot, dh_melt) -- all updated in place on `self` and also
         returned explicitly for the caller to reassign. Also sets
         `self.refrozen`, the refreezing in each layer during this call
         [m we] (the model output 'refrozen'; refreezing in layers that are
         melted away later in the same call is not included). dh_melt is the
         (<= 0) thickness removed from the top of the column by melt [m],
         the same quantity bucket() returns; update_dH needs it.

        If `self.darcy_snapshot` is True, also sets the snapshot outputs:
        `self.LWC_snapshot`, `self.rho_snapshot`, `self.Tz_snapshot` and
        `self.z_snapshot` (the state of each node partway through the step),
        and `self.snapshot_time` [s from the start of the step]. The snapshot
        is the state at the end of the first sub-step that reaches
        snapshot_fraction_darcy * dt, so snapshot_time can be later by up to
        one sub-step (at most dtmax_darcy). The sub-steps are the same as
        without the snapshot, so the snapshot does not change the run.

        Each call also writes two fields to `self.melt_diagnostics`, with both flow steps:
        'surface_lid_substeps' is the number of sub-steps with an impermeable lens at node 0.
        'surface_lid_runoff' [m we] is the liquid input of those sub-steps.
        A lens at node 0 sends all input of the sub-step to runoff. So a count above 0 shows a
        lid at the surface. A lens under a node 0 that is not a lens is not counted: for example,
        the new snow node of the step over a lens that formed in the step before. The fields
        only read the state.

    Notes
    -----
    Originally coded by Vincent Verjans. As of this documentation pass, the
    configuration options above were newly wired to `self.c` (previously
    hardcoded); two operator-precedence bugs in the flux-solving loop and
    the post-loop sanity checks were identified and corrected (see version
    history / code review notes for details).
    '''

    ticdarcy = time.time()
    _start_diagnostics(self, 'darcy', iii)
    timetot  = self.dt[iii]      # total duration to be covered by the Darcy routine
    dtsub    = 60                # [s] duration of Darcy time steps, adjusted iteratively

    ### USER CHOICES ###
    ### Each option is read on its own: one that is missing from the .json takes its default
    ### (with a message, once per run) and does not change the others.
    dtmin           = _darcy_option(self.c, 'dtmin_darcy')          # [s] minimal time step for the Darcy routine
    dtmax           = _darcy_option(self.c, 'dtmax_darcy')          # [s] maximal time step for the Darcy routine
    dtsub           = _darcy_option(self.c, 'dtsub_darcy')          # [s] starting time step for the Darcy routine
    RhoImp          = _darcy_option(self.c, 'RhoImp_darcy')         # density from which a layer is impermeable [kg m-3]
    ThickImp        = _darcy_option(self.c, 'ThickImp_darcy')       # minimum ice-lens thickness for impermeability [m]
    lat_runoff      = _darcy_option(self.c, 'lat_runoff_darcy')     # compute lateral runoff above impermeable layers [True/False]
    slope_proxy     = _darcy_option(self.c, 'slope_proxy_darcy')    # proxy for the slope [dimensionless]
    rholim_dcy      = _darcy_option(self.c, 'rholim_dcy')           # max density used in Darcy calcs to allow some permeability [kg m-3]
    eps_cvg         = _darcy_option(self.c, 'eps_cvg_darcy')        # convergence criterion for equilibrium head [m]
    runoff_method   = _darcy_option(self.c, 'runoff_method_darcy')  # 'ZuoOerlemans' or 'Darcy'
    ColeouLesaffre  = _darcy_option(self.c, 'ColeouLesaffre')       # reuses the same flag as bucket()
    IrrVal          = _darcy_option(self.c, 'IrrVal') if not ColeouLesaffre else 0.
    theta_s_factor  = _darcy_option(self.c, 'theta_s_factor_darcy') # fraction of the porosity that water can fill at saturation
    Ksat_law        = _darcy_option(self.c, 'Ksat_darcy')           # law for the saturated hydraulic conductivity
    Ksat_k0         = _darcy_option(self.c, 'Ksat_k0_darcy')        # [m2] permeability at unit porosity, power_law only
    viscosity       = _darcy_option(self.c, 'viscosity_darcy')      # [Pa s] dynamic viscosity of water
    krel_law        = _darcy_option(self.c, 'krel_darcy')           # law for the relative hydraulic conductivity
    krel_exponent   = _darcy_option(self.c, 'krel_exponent_darcy')  # exponent of theta_e, power_law only
    flow_step       = _darcy_option(self.c, 'flow_step_darcy')      # 'explicit' (limiting flux) or 'implicit_gravity'
    capillary_law   = _darcy_option(self.c, 'capillary_implicit_darcy')  # 'none' or 'power_law', implicit step only
    melt_split      = _darcy_option(self.c, 'melt_split_darcy')     # 'uniform' or 'burst' (implicit step only)
    leaky_lenses    = _darcy_option(self.c, 'LeakyLenses_darcy')    # lenses pass a part of the water (implicit step only) [True/False]
    lens_path_density = _darcy_option(self.c, 'lens_path_density_darcy')   # [kg m-3] density of the paths through a leaky lens; a placeholder
    lens_decay_length = _darcy_option(self.c, 'LensDecayLength_darcy')   # [m] decay length L of the pass factor exp(-D / L); a placeholder, not calibrated
    ### END USER CHOICES ###
    if leaky_lenses:
        if flow_step != 'implicit_gravity':
            raise ValueError('LeakyLenses_darcy needs flow_step_darcy "implicit_gravity".')
        if lat_runoff and runoff_method != 'Darcy':
            raise ValueError('LeakyLenses_darcy with lat_runoff_darcy true needs runoff_method_darcy "Darcy".')
        if not lens_decay_length > 0:
            raise ValueError(f'LensDecayLength_darcy is {lens_decay_length}. It must be above 0 m.')
        if not 0. < lens_path_density < RHO_I:
            raise ValueError(f'lens_path_density_darcy is {lens_path_density}. It must be above 0 and below {RHO_I} kg m-3.')
        ThickImp = 0.   # every dense node is a lens; the pass factor handles the thin ones
        inverse_decay_length = np.full(len(self.dz), 1. / lens_decay_length)   # 1 / L of each node [m-1]
    if Ksat_law not in _KSAT_LAWS_DARCY:
        raise ValueError(f'Ksat_darcy is "{Ksat_law}". It must be one of {_KSAT_LAWS_DARCY}.')
    if krel_law not in _KREL_LAWS_DARCY:
        raise ValueError(f'krel_darcy is "{krel_law}". It must be one of {_KREL_LAWS_DARCY}.')
    if flow_step not in _FLOW_STEPS_DARCY:
        raise ValueError(f'flow_step_darcy is "{flow_step}". It must be one of {_FLOW_STEPS_DARCY}.')
    if capillary_law not in _CAPILLARY_LAWS_DARCY:
        raise ValueError(f'capillary_implicit_darcy is "{capillary_law}". It must be one of {_CAPILLARY_LAWS_DARCY}.')
    if melt_split not in _MELT_SPLITS_DARCY:
        raise ValueError(f'melt_split_darcy is "{melt_split}". It must be one of {_MELT_SPLITS_DARCY}.')
    if melt_split == 'burst' and flow_step != 'implicit_gravity':
        raise ValueError('melt_split_darcy "burst" needs flow_step_darcy "implicit_gravity".')
    conduction_interval = _darcy_option(self.c, 'conduction_interval_darcy')
    if conduction_interval not in _CONDUCTION_INTERVALS_DARCY:
        raise ValueError(f'conduction_interval_darcy is "{conduction_interval}". It must be one of {_CONDUCTION_INTERVALS_DARCY}.')
    if conduction_interval == 'substep' and flow_step != 'implicit_gravity':
        raise ValueError('conduction_interval_darcy "substep" needs flow_step_darcy "implicit_gravity".')
    conduction_in_loop = (conduction_interval == 'substep')   # conduction in each sub-step of the implicit flow step
    min_partial_node_dz = _darcy_option(self.c, 'min_partial_node_dz_darcy')   # a partial node 0 thinner than this merges into the node below [m]; 0: off
    if isinstance(min_partial_node_dz, bool) or not isinstance(min_partial_node_dz, (int, float)) or min_partial_node_dz < 0:
        raise ValueError(f'min_partial_node_dz_darcy is {min_partial_node_dz!r}. It must be a number of 0 m or more.')
    if conduction_in_loop and min_partial_node_dz == 0 and not getattr(self, 'thin_node_reported', False):
        self.thin_node_reported = True   # the message is printed once in each run
        print('conduction_interval_darcy is "substep" and min_partial_node_dz_darcy is 0: a thin node 0 can freeze '
              'into a lens at the surface (see the key description).')
    implicit_flow = (flow_step == 'implicit_gravity')   # fixed sub-step, implicit gravity flow, no limiting flux
    capillary_head = None   # h_c = c / (rho_w g) of the capillary step [m]; None: no capillary step
    dtsub_fixed = dtsub               # sub-step of the implicit flow step [s]
    if implicit_flow:
        dtsub_fixed = _darcy_option(self.c, 'dtsub_implicit_darcy')   # [s] fixed sub-step of the implicit flow step
        if not dtsub_fixed > 0:
            raise ValueError(f'dtsub_implicit_darcy is {dtsub_fixed}. It must be above 0 s.')
        dtsub = min(dtsub_fixed, timetot)   # the sub-step is fixed, but not beyond the end of the step
        if dtsub > 3600. and not getattr(self, 'implicit_long_substep_reported', False):
            self.implicit_long_substep_reported = True   # the message is printed once in each run
            print(f'dtsub_implicit_darcy is {dtsub:g} s. With a sub-step above 3600 s, the runoff and the '
                  'refreezing can be wrong on days when melt reaches an ice lens. See the docstring of darcyscheme.')
        if capillary_law == 'power_law':
            capillary_pressure = _darcy_option(self.c, 'capillary_pressure_darcy')   # [Pa] c of p_c = c / S
            if not capillary_pressure > 0:
                raise ValueError(f'capillary_pressure_darcy is {capillary_pressure}. It must be above 0 Pa.')
            capillary_head = capillary_pressure / (RHO_W_KGM * GRAVITY)
            if (krel_law != 'power_law' or krel_exponent != 2) and not getattr(self, 'capillary_krel_reported', False):
                self.capillary_krel_reported = True   # the message is printed once in each run
                print('capillary_implicit_darcy is "power_law" with a krel_darcy other than "power_law" with '
                      'krel_exponent_darcy 2. The capillary flow uses k_r = S^2, and the gravity flow uses the '
                      'k_r of the run. See the docstring of darcyscheme.')
    elif capillary_law != 'none' and not getattr(self, 'capillary_explicit_reported', False):
        self.capillary_explicit_reported = True   # the message is printed once in each run
        print(f'capillary_implicit_darcy is "{capillary_law}" with flow_step_darcy "explicit". '
              'The key has no effect with the explicit flow step.')
    n_substeps  = 0   # number of sub-steps in this call
    idle_substeps = 0   # number of sub-steps of the implicit flow step with no liquid input and no node above its irreducible water
    root_solves = 0   # number of root solves of the implicit flow step
    surface_lid_substeps = 0   # number of sub-steps with an impermeable lens at node 0 (all input runs off)
    surface_lid_runoff = 0.   # liquid input of those sub-steps [m we]
    snapshot_at = None   # time in the step at which the snapshot outputs are taken [s]; None: no snapshot
    if getattr(self, 'darcy_snapshot', False):
        snapshot_fraction = _darcy_option(self.c, 'snapshot_fraction_darcy')
        if not 0. <= snapshot_fraction <= 1.:
            raise ValueError(f'snapshot_fraction_darcy is {snapshot_fraction}. It must be from 0 to 1.')
        snapshot_at = snapshot_fraction * timetot

    ### Surface fluxes ###
    melt_mass_tot = self.snowmeltSec[iii] * S_PER_YEAR * RHO_I       # total melt over the Darcy routine [kg]
    meltflux_mass = melt_mass_tot / timetot                          # melt flux throughout the Darcy routine [kg s-1]
    burst_schedule = None                                            # melt mass of each sub-step [kg]; None: uniform melt
    self.melt_burst_window = None                                    # burst window [s after the start of the step]; None: no burst
    if melt_split == 'burst':
        melt_peak_rate = _darcy_option(self.c, 'melt_peak_rate_darcy')   # [m s-1 of water]
        melt_peak_hour = _darcy_option(self.c, 'melt_peak_hour_darcy')   # [h after the start of the step]
        if not melt_peak_rate > 0:
            raise ValueError(f'melt_peak_rate_darcy is {melt_peak_rate}. It must be above 0 m s-1.')
        if not 0. <= melt_peak_hour <= 24.:
            raise ValueError(f'melt_peak_hour_darcy is {melt_peak_hour}. It must be from 0 to 24 h.')
        burst_schedule, self.melt_burst_window = _melt_schedule(melt_mass_tot, timetot, dtsub, melt_peak_rate, melt_peak_hour)
    try:
        rain_vol_tot = self.rainSec[iii] * S_PER_YEAR * RHO_I_MGM    # total rain [m we]
    except (AttributeError, IndexError):
        rain_vol_tot = 0.
    rainflux_vol = rain_vol_tot / timetot   # rain flux throughout the Darcy routine [m we s-1]

    ### Firn variables ###
    ncv            = len(self.z)         # number of nodes (number of control volumes)
    initial_lwc    = np.copy(self.LWC)   # LWC before Darcy scheme
    phi            = (RHO_I-self.rho)/RHO_I  # update porosity
    phi            = np.maximum(0,phi)   # avoid numerical errors of very small negative phi
    cp_i           = 152.5+7.122*self.Tz # specific heat of ice [J kg-1 K-1] Cuffey and Paterson 2010 (9.1)
    rg             = np.sqrt(self.r2)    # grain radius [m]
    runofftot      = 0.                  # total runoff over the entire Darcy routine
    dh_melt        = 0.                  # surface lowering from melt removal over the routine [m] (<= 0), as in bucket()
    refr_tot       = 0.                  # total refreezing over the entire Darcy routine
    refr_layer     = np.zeros(ncv)       # per-layer refreezing over the routine [m we] (follows the grid when melt removes nodes)
    refr_conduction = 0.                 # part of refr_tot that froze in the conduction of the sub-steps [m we]
    surface_heat   = 0.                  # heat through the face between the ghost node and node 0, summed over the conduction calls [J m-2]
    partial_node_merges = 0              # number of partial nodes 0 merged into the node below
    excess_conduction = 0.               # ice that the conduction solve froze above the pore space and gave back as water [m we]
    excess_conduction_runoff = 0.        # part of excess_conduction that ran off [m we]
    excess_conduction_refrozen = 0.      # part of excess_conduction that froze again in the cold nodes it entered [m we]
    density_above_ice = False            # True if a node was denser than ice after a conduction call
    max_density_conduction = 0.          # largest density after the conduction calls [kg m-3]
    dltz           = np.append(self.dz[0:-1]/2+self.dz[1:]/2,self.dz[-1]/2) # distance between centres of nodes

    if self.doublegrid: #if we have doublegrid: need to adjust gridtrack
        meltgridtrack  = np.copy(self.gridtrack) #prepare gridtrack adjusted for melting
    elif self.doublegrid==False:
        meltgridtrack = np.zeros_like(self.dz) # just return a zero array

    timer      = 0                  # timer of the Darcy routine
    rho_lens0  = np.copy(self.rho)  # initialise rho used for lenses at the Darcy time step
    glwflux_d2 = np.zeros(ncv-1)    # glw flux computed at Darcy step -2
    glwflux_d1 = np.zeros(ncv-1)    # glw flux computed at Darcy step -1
    if RhoImp>rholim_dcy:
        print('RhoImp must be below rholim_dcy in Darcy scheme, exiting')
        sys.exit()

    while timer < timetot:  
        n_substeps += 1
        ### Melt upper nodes ###
        if burst_schedule is not None:
            meltstep_mass = burst_schedule[n_substeps - 1] if n_substeps <= len(burst_schedule) else 0.   # melt mass of this sub-step [kg]
            melt_this_substep = meltstep_mass > 0
        else:
            melt_this_substep = meltflux_mass > 0
        if melt_this_substep:
            if burst_schedule is None:
                meltstep_mass = meltflux_mass * dtsub         # melt mass over dtsub time interval [kg]
            mass_sum      = np.cumsum(self.mass)              # depth-cumulated mass (local; not self.mass_sum)
            ind1          = np.where(mass_sum >= meltstep_mass)[0][0]  # bottom-most node affected by melt
            pm_mass       = mass_sum[ind1] - meltstep_mass     # mass of partially melted node
            pm_dz         = pm_mass / self.rho[ind1]           # thickness of partially melted node
            dh_melt      -= np.sum(self.dz[0:ind1 + 1]) - pm_dz  # thickness removed from the top this sub-step
            pm_lwc        = self.LWC[ind1] / self.dz[ind1] * pm_dz  # LWC of partially melted node
            lwc_p         = np.sum(self.LWC[0:ind1 + 1]) - pm_lwc  # LWC of melted firn contributing to percolation
            n_mlt         = ind1 + 1                           # number of nodes melted, including the partial node

            if 0. < min_partial_node_dz and pm_dz < min_partial_node_dz and ind1 + 2 < ncv:
                # The partial node is thinner than the limit: merge it into the node below (node ind1 + 1).
                # The merged node takes the place of the partial node in the removal below, so the removal
                # runs as if the melt had ended in node ind1 + 1 with nothing melted from it. No mass,
                # water or heat leaves the column, and dh_melt and lwc_p stay as they are.
                partial_node_merges += 1
                self.dz, self.rho, self.LWC, self.Tz, self.r2, self.age, self.bdot_mean, self.Dcon, self.compaction = (
                    np.array(a) for a in (self.dz, self.rho, self.LWC, self.Tz, self.r2, self.age, self.bdot_mean, self.Dcon, self.compaction))   # copies: the merge changes node ind1 + 1 only
                refr_layer = np.array(refr_layer)
                j       = ind1 + 1                                 # the node below the partial node
                mass_j  = self.mass[j]
                mass_m  = pm_mass + mass_j
                w0, w1  = pm_mass / mass_m, mass_j / mass_m        # mass weights
                # Temperature: the sensible heat of ice (the integral of the specific heat of ice, 152.5 + 7.122 T) is kept.
                # With T in K relative to the melting point, h(T) = 152.5 (T - T_MELT) + 7.122 / 2 (T^2 - T_MELT^2).
                h_m = w0 * (152.5 * (self.Tz[ind1] - T_MELT) + 7.122 / 2 * (self.Tz[ind1] ** 2 - T_MELT ** 2)) \
                    + w1 * (152.5 * (self.Tz[j] - T_MELT) + 7.122 / 2 * (self.Tz[j] ** 2 - T_MELT ** 2))   # sensible heat per kg
                a_q, b_q, c_q = 7.122 / 2, 152.5, -(h_m + 152.5 * T_MELT + 7.122 / 2 * T_MELT ** 2)
                Tz_m = (-b_q + np.sqrt(b_q ** 2 - 4 * a_q * c_q)) / (2 * a_q)   # root of a T^2 + b T + c = 0 near 250 K
                self.Tz[j]        = Tz_m
                for name in ('r2', 'age', 'bdot_mean', 'Dcon'):    # mass-weighted mean
                    arr = getattr(self, name)
                    arr[j] = w0 * arr[ind1] + w1 * arr[j]
                self.compaction[j] = self.compaction[ind1] + self.compaction[j]   # sums
                refr_layer[j]      = refr_layer[ind1] + refr_layer[j]
                self.dz[j]  = pm_dz + self.dz[j]
                self.rho[j] = mass_m / self.dz[j]
                self.LWC[j] = pm_lwc + self.LWC[j]
                pm_dz   = self.dz[j]                               # the head of the new column is the merged node
                pm_lwc  = self.LWC[j]
                ind1    = j
                n_mlt   = ind1 + 1

            self.dz  = np.concatenate(([pm_dz], self.dz[ind1 + 1:-1], self.dz[-1] * np.ones(n_mlt)))
            self.dzn = np.concatenate((np.zeros(n_mlt), self.dz[1:]))
            self.dzn = self.dzn[0:self.compboxes]
            self.z   = np.cumsum(self.dz)
            self.z   = np.append(0, self.z[0:-1])
            dltz     = np.append(self.dz[0:-1] / 2 + self.dz[1:] / 2, self.dz[-1] / 2)  # distance between node centres
            self.rho = np.append(self.rho[ind1:-1], self.rho[-1] * np.ones(n_mlt))
            phi      = (RHO_I - self.rho) / RHO_I              # update porosity
            phi      = np.maximum(0, phi)                      # avoid numerical errors from very small negative phi
            self.mass = self.dz * self.rho
            self.age  = np.append(self.age[ind1:-1], self.age[-1] * np.ones(n_mlt))
            self.LWC  = np.concatenate(([pm_lwc], self.LWC[ind1 + 1:], np.zeros(n_mlt - 1)))
            self.compaction = np.concatenate((self.compaction[ind1:-1], np.zeros(n_mlt)))
            self.bdot_mean = np.append(self.bdot_mean[ind1:-1], self.bdot_mean[-1] * np.ones(n_mlt))
            self.Dcon = np.append(self.Dcon[ind1:-1], self.Dcon[-1] * np.ones(n_mlt))
            refr_layer = np.concatenate((refr_layer[ind1:-1], [refr_layer[-1]], np.zeros(n_mlt - 1)))  # the bottom node stays, so it keeps its value; the new nodes have none
            self.Tz   = np.append(self.Tz[ind1:-1], self.Tz[-1] * np.ones(n_mlt))
            cp_i      = 152.5 + 7.122 * self.Tz                # specific heat of ice [J kg-1 K-1] (Cuffey & Paterson 2010, Eq. 9.1)
            self.r2   = np.append(self.r2[ind1:-1], self.r2[-1] * np.ones(n_mlt))
            rg        = np.sqrt(self.r2)                       # grain radius [m]

            if self.doublegrid:
                meltgridtrack = np.concatenate((meltgridtrack[ind1:-1], meltgridtrack[-1] * np.ones(n_mlt)))

            # Liquid water input at the surface node
            liq_input = meltstep_mass / RHO_W_KGM + lwc_p + rainflux_vol * dtsub  # [m we]

        else:
            # Only rain as liquid water input; no melting this sub-step
            n_mlt         = 0
            self.dzn      = self.dz[0:self.compboxes]
            liq_input     = rainflux_vol * dtsub  # [m we]
            meltstep_mass = 0.
         
        ### Spot ice lenses and evaluate their thickness ###
        if timer == 0 or (n_mlt > 1 or self.rho[0] >= RhoImp
                           or len(rho_lens0[rho_lens0 >= RhoImp]) != len(self.rho[self.rho >= RhoImp])):
            # Only re-run the (relatively expensive) lens-detection scan when the
            # density profile has changed since the last sub-step, or on the
            # first sub-step. Otherwise, reuse imp/imptop from the previous sub-step.
            imp, imptop = _find_impermeable_layers(self.rho, self.dz, RhoImp, ThickImp=ThickImp, DownToIce=False)

        rho_lens0 = np.copy(self.rho)  # rho snapshot used to detect lens-distribution changes at the next sub-step

        leak = None   # None: every lens seals
        if leaky_lenses:
            lens_nodes = np.zeros(ncv, dtype=bool)
            lens_nodes[imp] = True
            leak = leaky_lens_state(lens_nodes, self.dz, inverse_decay_length)   # from the lenses of this sub-step

        if imptop[0] == 0:   # impermeable lens at node 0: the flow step sends the input to runoff (all of it, or the share 1 - h of a leaky lid); the count only reads the state
            surface_lid_substeps += 1
            surface_lid_runoff += liq_input if (leak is None or leak.lid_pass_factor is None) else (1. - leak.lid_pass_factor) * liq_input

        ### Define all Darcy-scheme variables ###
        rhodcy = np.minimum(self.rho, rholim_dcy)   # cap density to allow residual percolation through ice lenses
        rhomod = np.where(self.rho != rhodcy)[0]    # nodes whose density was modified for flow purposes only
        phidcy = (RHO_I - rhodcy) / RHO_I           # porosity computed using the capped (rhodcy) density

        theta_w = self.LWC / self.dz                # volumetric water content

        # Available pore space and irreducible LWC, computed via the same
        # helpers used in bucket(), for consistency between percolation schemes.
        phivol_av_dcy = _available_pore_space(rhodcy, self.dz, rho_i=RHO_I, cap_density=RHO_I)
        LWC_i = _irreducible_lwc(rhodcy, phivol_av_dcy, RhoImp, rho_i=RHO_I,
                                  coleou_lesaffre=ColeouLesaffre, irr_val=IrrVal)

        theta_s = phidcy * theta_s_factor           # theta at saturation (Yamaguchi 2010: ~10% pore space filled with air)
        theta_s = theta_s - 1e-6                     # numerical adjustment to avoid rho slightly above RHO_I
        theta_s[theta_s < 1e-6] = 1e-9               # zero porosity in ice layers can cause numerical problems

        theta_i = LWC_i / self.dz                    # irreducible water content as a volumetric fraction
        theta_i = np.minimum(theta_i, theta_s - 1e-9)  # limited to available porosity (numerical safety)
        theta_i[self.rho >= RhoImp] = 0.             # zero irreducible water content for ice lenses

        LWC_i = theta_i * self.dz                    # recompute LWC_i after the theta_s-based clamp above

        LWCav = np.maximum(0, self.LWC - LWC_i)      # LWC available for water flow
        if implicit_flow and liq_input == 0. and not np.any(self.LWC > LWC_i):
            idle_substeps += 1   # the count only reads the state
        LWCacm = self.dz * theta_s - self.LWC        # extra LWC that can be accommodated in each layer
        LWCacm[imp] = 0.                             # no water storage in impermeable ice lenses

        if not implicit_flow:
            ### Distribute liquid water input at the surface into available accommodation space ###
            nodes_with_capacity = np.where(np.cumsum(LWCacm) >= liq_input)[0]   # nodes down to which the column can hold all the input
            i_input_bottom = nodes_with_capacity[0] if nodes_with_capacity.size > 0 else ncv - 1   # deepest node receiving liquid input; if the column cannot hold the input, the excess runs off below

            if i_input_bottom >= imptop[0]:
                # Input would reach an impermeable lens: cap distribution to the node just above it
                i_input_bottom = imptop[0] - 1

            if i_input_bottom == -1:
                # Impermeable lens sits right at the surface: all input runs off immediately
                runoff0 = 1 * liq_input
            elif i_input_bottom == 0:
                # Only the surface node receives input, limited by its accommodation space
                self.LWC[0] = self.LWC[0] + min(liq_input, LWCacm[0])
                runoff0 = liq_input - min(liq_input, LWCacm[0])   # input not accommodated by the surface node runs off
            elif i_input_bottom > 0:
                # Nodes [0:i_input_bottom] are filled completely; node i_input_bottom takes the remainder
                liq_input_remaining = liq_input - np.cumsum(LWCacm)[i_input_bottom - 1]
                self.LWC[0:i_input_bottom] = self.LWC[0:i_input_bottom] + LWCacm[0:i_input_bottom]
                self.LWC[i_input_bottom] = self.LWC[i_input_bottom] + min(liq_input_remaining, LWCacm[i_input_bottom])
                runoff0 = liq_input_remaining - min(liq_input_remaining, LWCacm[i_input_bottom])

            ### Recompute volumetric water content and accommodation space to reflect the updated LWC
            theta_w = self.LWC / self.dz
            LWCav = np.maximum(0, self.LWC - LWC_i)      # LWC available for water flow
            LWCacm = self.dz * theta_s - self.LWC        # remaining accommodation space per node
            LWCacm[imp] = 0.                              # no water storage in impermeable ice lenses
        
            ### Effective water saturation, Hirashima (2010) Eq. (5) -- rescales
            ### volumetric water content onto a 0-1 scale between the irreducible
            ### content (theta_i, "0") and saturated content (theta_s, "1").
            theta_e = (theta_w - theta_i) / (theta_s - theta_i)
            stab_e  = 1e-9                                  # stabilization bound for theta_e
            theta_e = np.maximum(stab_e, theta_e)            # avoid non-positive effective saturation
            theta_e = np.minimum(1 - stab_e, theta_e)        # avoid effective saturation equal to 1

            avG, nvG, mvG = vG_Yama_params(rg, rhodcy)       # van Genuchten shape parameters (alpha, n, m)
            if Ksat_law == 'Calonne':
                bigk_s = hydrconducsat_Calonne(rg, rhodcy, viscosity)            # hydraulic conductivity at saturation [m s-1]
            else:
                bigk_s = hydrconducsat_power_law(phidcy, Ksat_k0, viscosity)     # hydraulic conductivity at saturation [m s-1]
            if krel_law == 'vanGenuchten':
                bigk_r = krel_vG(mvG, theta_e)                   # relative hydraulic conductivity
            else:
                bigk_r = krel_power_law(theta_e, krel_exponent)  # relative hydraulic conductivity
            bigk   = bigk_r * bigk_s                          # hydraulic conductivity, Hirashima (2010) Eq. (11) [m s-1]
            bigk_d = np.append(bigk[1:], 0)                  # hydraulic conductivity staggered down (next node's value)

            hd    = phead_vG(avG, nvG, mvG, theta_e)          # pressure head [m]
            dlthd = np.append(np.diff(hd), 0)                 # head difference between node and underlying node
            dhdz  = dlthd / dltz                              # d(head)/d(z); positive => absolute head increases downward

            ### Upwind/downwind conductivity selection at each interface, following
            ### Szymkiewicz (2009) Eq. (3c): the sign of the *total* head gradient
            ### (pressure head gradient + gravity, i.e. dhdz+1) determines whether
            ### flow is driven downward (use the upper node's conductivity, bigk)
            ### or upward against gravity (use the lower node's conductivity, bigk_d).
            ### This avoids the numerical instability of a naive central-conductivity
            ### scheme. Note: Szymkiewicz (2009) defines potential head as negative;
            ### what matters here is only the sign of q in their Eq. (1).
            bigkedg = np.zeros(ncv)
            bigkedg[dhdz + 1 >= 0] = bigk[dhdz + 1 >= 0]      # downward total-head gradient
            bigkedg[dhdz + 1 < 0]  = bigk_d[dhdz + 1 < 0]     # upward total-head gradient

            ### Determine flow at interfaces of volumes, following Hirashima et al. (2010) ###
            ## Detect all nodes that cannot have outflow ##
            indsdry = np.where(theta_e <= 1e-3)[0]   # essentially dry nodes: no mobile water, no outflow possible

            if np.any(theta_e > 1e-3):
                i0dry = np.where(theta_e > 1e-3)[0][-1] + 1   # depth below which all nodes are dry
            else:
                i0dry = 1   # only surface influx in the surface node

            imp_d = imp - 1   # nodes with an impermeable volume directly below them (also blocked from outflow)

            ## Find continuous saturated stacks directly above an impermeable boundary ##
            # A node sitting in a fully-saturated (theta_e >= 0.95) column immediately
            # above an ice lens has no available pore space to push water further into
            # via Darcy flux -- physically, this is a perched water table that has
            # already filled up to that point. Any additional water reaching these
            # nodes must be handled via ponding/lateral runoff elsewhere, not through
            # the normal flux solver below.
            satnofl = []   # indices of nodes in a saturated, no-outflow stack above a lens

            for lens_top_idx in imptop:                 # check above each impermeable lens
                if lens_top_idx <= i0dry:                # only relevant where water is percolating
                    i_scan_up = lens_top_idx - 1         # start just above the lens
                    reached_surface = (i_scan_up < 0)    # already at the surface?

                    # Walk upward while each node remains fully saturated
                    while (not reached_surface) and theta_e[i_scan_up] >= 0.95:
                        satnofl.append(i_scan_up)
                        i_scan_up -= 1
                        if i_scan_up < 0:
                            reached_surface = True   # surface reached; terminate the scan

            satnofl = np.array(satnofl)     # convert to array
            satnofl_d = satnofl - 1         # nodes directly above a saturated-no-outflow node (also blocked)

            # i00: all node indices that must have zero outflow --
            # dry nodes, impermeable nodes, nodes just above an impermeable barrier,
            # nodes just above a saturated-no-outflow stack, and the domain's bottom boundary.
            i00 = np.unique(np.concatenate((indsdry, imp, imp_d, satnofl_d, [ncv - 1]))).astype(int)

            # i11: candidate nodes (within the wet region, 0 to i0dry) that CAN have
            # outflow > 0 -- everything not excluded by i00. These are passed to the
            # iterative flux solver below.
            i11 = [ii for ii in range(i0dry) if ii not in i00]

            ### Iterative guesses to determine qlim of Hirashima et al. (2010) ###
            glw      = np.zeros(ncv - 1)      # guess of downward-transported LWC at each interface (qlim in Hirashima 2010)
            glwc     = np.copy(self.LWC)      # working LWC profile, updated as glw is resolved interface-by-interface
            glwcacm  = np.copy(LWCacm)        # working accommodation space, updated alongside glwc
            gtheta_e = np.copy(theta_e)       # working effective saturation, updated alongside glwc
            ghd      = np.zeros(ncv - 1)      # working pressure head, updated alongside glwc

            # Resolve interfaces bottom-up: solving the deepest interface first, then
            # updating glwc/glwcacm, ensures each shallower interface's calculation
            # already reflects the flux decisions made below it.
            for j1 in np.flip(i11):
                # qlim must equalize hd[j1] and hd[j1+1], assuming inflow from j1-1 has not yet occurred
                inds11 = np.array([j1, j1 + 1])   # indices on each side of the interface of interest

                # --- Initial guess for glw[j1] ---
                # Defensive abs() on the right-hand side guards against a slightly
                # negative flux arising from numerical round-off (e.g. glwcacm
                # marginally negative); fluxes are otherwise non-negative by design.
                if timer == 0 or abs(glwflux_d1[j1] - glwflux_d2[j1]) > 0.1 * abs(glwflux_d1[j1]):
                    # Flux has changed significantly since the last sub-step (not in
                    # steady state): guess via the analytic saturation-equalizer.
                    glw[j1] = thetaeff_equaliser(theta_i[inds11], theta_s[inds11], glwc[inds11], self.dz[inds11])
                    glw[j1] = max(glw[j1], 0)                                    # avoid negative guess values
                    glw[j1] = min(glw[j1], min(LWCav[j1], glwcacm[j1 + 1]))      # cannot exceed available/accommodatable LWC
                else:
                    # Flux is stable: warm-start from the previous sub-step's flux rate
                    glw[j1] = dtsub * glwflux_d1[j1]
                    glw[j1] = min(glw[j1], min(LWCav[j1], glwcacm[j1 + 1]))

                # --- Refine the guess and evaluate the equilibrium residual ---
                gtheta_e[inds11] = thetae_update(glw[j1], theta_i[inds11], theta_s[inds11], glwc[inds11], self.dz[inds11])
                ghd[inds11] = phead_vG(avG[inds11], nvG[inds11], mvG[inds11], gtheta_e[inds11])   # pressure head [m]
                f_eq = ghd[j1] - ghd[j1 + 1] - dltz[j1]   # Hirashima (2010) Eq. (20), evaluated at this interface

                if abs(f_eq) > 1.:
                    # Guess is far from equilibrium: use the more robust bisection method
                    glw[j1] = flux_bisection(glw[j1], LWCav[inds11], glwcacm[inds11], theta_i[inds11], theta_s[inds11],
                                              glwc[inds11], self.dz[inds11], avG[inds11], nvG[inds11],
                                              mvG[inds11], eps_cvg)
                else:
                    # Guess is close to equilibrium: use the faster-converging Newton-Raphson method
                    glw[j1] = flux_newtonraphson(glw[j1], LWCav[inds11], glwcacm[inds11], theta_i[inds11], theta_s[inds11],
                                                  glwc[inds11], self.dz[inds11], avG[inds11], nvG[inds11],
                                                  mvG[inds11], eps_cvg)

                # Update the working LWC profile and accommodation space to reflect
                # this interface's resolved flux, before moving to the interface above.
                glwc = self.LWC + np.append(0, glw) - np.append(glw, 0)
                glwcacm = self.dz * theta_s - glwc
                glwcacm[imp] = 0.   # no water storage in impermeable ice lenses

            glwflux_d2 = np.copy(glwflux_d1)   # shift: previous "last step" flux becomes "two steps ago"
            glwflux_d1 = glw / dtsub           # save this sub-step's resolved flux, for use as next step's warm-start
        
            ### Compute the water fluxes ###
            qlim = np.append(glw, 0)          # limiting flux at each interface, Hirashima (2010) Eq. (20) [m] (0 outflow from last node)
            q0   = bigkedg * (dhdz + 1)       # instantaneous Darcy flux under current conditions, Hirashima (2010) Eq. (1) [m s-1]
            ifl  = np.logical_and(qlim > 1e-20, q0 > 1e-20)   # interfaces with meaningful (non-zero) flow

            qstep = np.zeros(ncv)             # total flux transferred over this sub-step, per interface
            # Exponential relaxation toward the equilibrium-limiting flux qlim, following
            # Hirashima (2010) Eq. (23). This avoids overshooting equilibrium that a naive
            # q0*dtsub estimate could produce, without requiring an infinitesimally small
            # sub-step.
            qstep[ifl] = qlim[ifl] * (1 - np.exp(-dtsub * q0[ifl] / qlim[ifl]))   # [m we]
            qstep[-1] = 0                      # lower boundary condition: no outflow from the last node
            qstep = np.minimum(qstep, LWCav)   # safety clamp: flow cannot exceed available water

            lwcin  = np.append(0., qstep[0:-1])   # inflow to each node (no upper boundary flux into the surface node)
            lwcout = np.copy(qstep)               # outflow from each node [m we]

            if lat_runoff:
                ### Lateral runoff for water that is available but has no downward outflow
                ### path (sitting directly above an impermeable barrier or a saturated,
                ### no-outflow stack).
                ii_rf = np.concatenate((imp_d, satnofl_d)).astype(int)
                ii_rf = np.intersect1d(ii_rf, np.where(LWCav > 0)[0])

                if runoff_method == 'ZuoOerlemans':
                    rfout = runoffZuoOerlemans(dtsub, slope_proxy, LWCav, ii_rf)
                elif runoff_method == 'Darcy':
                    rfout = runoffDarcy(dtsub, slope_proxy, bigk, ii_rf)
                else:
                    print(f"Unrecognized runoff_method_darcy: '{runoff_method}'. "
                          "Must be 'ZuoOerlemans' or 'Darcy'. Exiting.")
                    sys.exit()

                rfout = np.minimum(rfout, LWCav - lwcout) # runoff cannot push total outflow beyond LWCav
                lwcout += rfout
                runoff1 = np.sum(rfout) # total lateral (non-surface) runoff this sub-step [m we]
            else:
                runoff1 = 0.        

            self.LWC = self.LWC + lwcin - lwcout
        else:
            runoff0, runoff1, solves = _implicit_flow_step(
                self, liq_input, imptop, imp, ncv, rg, rhodcy, phi, phidcy, theta_s, LWC_i, cp_i, dtsub,
                Ksat_law, Ksat_k0, viscosity, krel_law, krel_exponent, lat_runoff, slope_proxy, runoff_method,
                capillary_head, leak=leak, lens_path_density=lens_path_density, rholim_dcy=rholim_dcy)
            root_solves += solves

            ifl = np.zeros(ncv, dtype=bool)   # no limiting flux: the sub-step adaptation below does not apply

        if timer + dtsub == timetot or (implicit_flow and timer + dtsub >= timetot - 1e-6):
            # At the very end of the Darcy routine: any LWC remaining in nodes whose
            # density was artificially capped (rhomod, Section 4) must run off, since
            # their true density does not actually support holding that water -- the
            # earlier permeability relaxation was a numerical convenience for flow
            # calculations only, not a physical storage allowance.
            runoff1 = runoff1 + np.sum(self.LWC[rhomod])
            self.LWC[rhomod] = 0.

        runofftot = runofftot + runoff0 + runoff1   # accumulate surface-input runoff + this sub-step's outflow runoff
        
        ### Refreezing ###
        cold_content = cp_i * self.mass * (T_MELT - self.Tz)          # cold content of nodes [J]
        refr_pot_ht  = cold_content / LF_I                             # refreezing potential from cold content [kg]
        refr_pot_v   = RHO_I_MGM * phi * self.dz * RHO_W_KGM - 1e-6    # refreezing potential from available volume [kg] (numerical safety margin)
        refr_pot     = np.minimum(refr_pot_ht, refr_pot_v)             # refreezing potential per node [kg]

        refr = np.minimum(self.LWC * RHO_W_KGM, refr_pot)              # refreezing per node [kg]
        refr[refr < 0] = 0                                              # avoid negative refreezing

        self.LWC  = np.maximum(0, self.LWC - refr / RHO_W_KGM)         # liquid mass loss [m we] (avoids numerical rounding errors)
        self.mass = self.mass + refr                                    # solid mass gain [kg]
        self.rho  = self.mass / self.dz                                 # update density [kg m-3]
        phi       = (RHO_I - self.rho) / RHO_I                          # update porosity
        phi       = np.maximum(0, phi)                                  # avoid numerical errors from very small negative phi

        latheat      = refr * LF_I                                      # latent heat released by refreezing [J]
        cold_content = cold_content - latheat                           # remaining cold content [J]
        self.Tz      = T_MELT - cold_content / (cp_i * self.mass)       # updated node temperatures [K]
        cp_i         = 152.5 + 7.122 * self.Tz                          # specific heat of ice [J kg-1 K-1] (Cuffey & Paterson 2010, Eq. 9.1)

        refr_tot = refr_tot + np.sum(refr) / RHO_W_KGM                  # accumulate total refreezing [m we]
        refr_layer = refr_layer + refr / RHO_W_KGM                      # and per layer [m we]

        if conduction_in_loop:
            ### Conduction ###
            # The order in a sub-step is flow, freeze, conduction. This is the order of the model
            # step with conduction_interval_darcy "step" (the scheme, then conduction). The two settings
            # differ in the interval, and in the boundary: with "step" it is at the centre of the new
            # snow node, with "substep" at the top face of node 0 (the ghost node). Both freezing rules stay. The flow step needs
            # its cold-content rule: the sweep uses it to stop water in a cold node, and conduction
            # cannot bring back water that has passed a cold node. The two rules do not freeze the
            # same water twice, because each brings a node to balance (dry and cold, or wet at the
            # melting point). Conduction freezes more water only when it removes heat (the night
            # freeze). The freeze block above uses cp_i(Tz), and the heat solve uses its own heat
            # capacity, so the two differ by 1 to 2 % in the heat of the freezing.
            refr_cond_layer, surface_heat_call = _conduction_substep(self, iii, dtsub, imp, theta_s, RhoImp)
            excess_call, excess_runoff_call = self.conduction_excess_last   # the water that the solve froze above the pore space (see _conduction_substep)
            excess_conduction = excess_conduction + excess_call
            excess_conduction_runoff = excess_conduction_runoff + excess_runoff_call
            excess_conduction_refrozen = excess_conduction_refrozen + self.conduction_excess_refrozen_last
            runofftot  = runofftot + excess_runoff_call
            refr_conduction = refr_conduction + np.sum(refr_cond_layer)
            refr_tot   = refr_tot + np.sum(refr_cond_layer)                 # signed, so that the water budget closes
            refr_layer = refr_layer + refr_cond_layer
            surface_heat = surface_heat + surface_heat_call
            phi  = np.maximum(0, (RHO_I - self.rho) / RHO_I)                # the solve changed rho and Tz: update the state that the next sub-step reads
            cp_i = 152.5 + 7.122 * self.Tz
            max_density_conduction = max(max_density_conduction, np.max(self.rho))
            if np.max(self.rho) > RHO_I + 1e-6:
                density_above_ice = True
                _record_check(self, 'density_above_ice', False, max_density=max_density_conduction, tolerance=1e-6)   # raises in strict mode

        timer = timer + dtsub   # advance the sub-step timer

        if snapshot_at is not None and timer >= snapshot_at:
            # Snapshot outputs: the state at the end of the first sub-step that reaches snapshot_at.
            # The sub-step lengths do not change, so the snapshot does not change the run.
            self.LWC_snapshot, self.rho_snapshot = np.copy(self.LWC), np.copy(self.rho)
            self.Tz_snapshot, self.z_snapshot    = np.copy(self.Tz), np.copy(self.z)
            self.snapshot_time = timer
            snapshot_at = None

        ### Adapt the sub-step size ###
        if np.any(ifl):
            qratio = max(qstep[ifl] / qlim[ifl])   # largest ratio of actual to limiting flux, among flowing interfaces
        else:
            qratio = 0.   # no interface had outflow > 0

        if qratio < 0.25:
            dtsub = 1.25 * dtsub   # flow well below the limit: grow the sub-step
        if qratio > 0.75:
            dtsub = 0.75 * dtsub   # flow near/at the limit: shrink the sub-step to avoid overshoot

        dtsub = max(dtsub, dtmin)             # keep sub-step within configured bounds
        dtsub = min(dtsub, dtmax)
        dtsub = min(dtsub, timetot - timer)   # ensure the final sub-step lands exactly on timetot
        if implicit_flow:
            dtsub = min(dtsub_fixed, timetot - timer)   # fixed sub-step
        
    ### Sanity checks ###
    ### Water balance check: total liquid remaining + total refrozen + total
    ### runoff should equal the total input (melt + initial LWC + rain).
    water_balance_residual = (
        np.sum(self.LWC) + refr_tot + runofftot
        - (melt_mass_tot / RHO_W_KGM + np.sum(initial_lwc) + rain_vol_tot)
    )
    if abs(water_balance_residual) > 1e-12:
        print('Liquid water loss/gain, amount:', water_balance_residual)
    self.melt_diagnostics['water_in'] = melt_mass_tot / RHO_W_KGM + np.sum(initial_lwc) + rain_vol_tot  # [m we]
    self.melt_diagnostics['lwc_end']  = np.sum(self.LWC)  # [m we]
    self.melt_diagnostics['refrozen'] = refr_tot          # [m we]
    self.melt_diagnostics['refrozen_flow']       = refr_tot - refr_conduction   # [m we] froze in the flow step and the freezing block
    self.melt_diagnostics['refrozen_conduction'] = refr_conduction              # [m we] froze in the conduction of the sub-steps (the night freeze)
    self.melt_diagnostics['surface_heat'] = surface_heat  # [J m-2]
    self.melt_diagnostics['runoff']   = runofftot         # [m we]
    self.melt_diagnostics['substeps'] = n_substeps
    self.melt_diagnostics['surface_lid_substeps'] = surface_lid_substeps   # sub-steps with a lens at node 0
    self.melt_diagnostics['surface_lid_runoff'] = surface_lid_runoff       # [m we] liquid input of those sub-steps
    self.melt_diagnostics['partial_node_merges'] = partial_node_merges   # partial nodes 0 that merged into the node below
    self.melt_diagnostics['excess_from_conduction'] = excess_conduction  # [m we] ice that the conduction solve froze above the pore space (moved down plus runoff)
    self.melt_diagnostics['excess_from_conduction_runoff'] = excess_conduction_runoff   # [m we] part of it that ran off
    self.melt_diagnostics['excess_refrozen_below'] = excess_conduction_refrozen   # [m we] part of it that froze again in the cold nodes below (counted in refrozen)
    if implicit_flow:
        self.melt_diagnostics['root_solves'] = root_solves
        self.melt_diagnostics['idle_substeps'] = idle_substeps
    _record_check(self, 'budget', abs(water_balance_residual) <= 1e-12, residual=water_balance_residual, threshold=1e-12)
    if conduction_in_loop:
        _record_check(self, 'density_above_ice', not density_above_ice, max_density=max_density_conduction, tolerance=1e-6)   # no node denser than ice after a conduction call

    if np.any(self.Tz > T_MELT):
        print('Max Tz:', np.max(self.Tz))

    ### Check cold layers are dry ###
    coldlayers = np.where(self.Tz < T_MELT)[0]
    cold_lwc_removed = 0.  # LWC removed from cold layers by the zeroing below [m we]
    if np.all(self.LWC[coldlayers] < 1e-9):
        cold_lwc_removed = np.sum(self.LWC[coldlayers])
        self.LWC[coldlayers] = 0.
    n_wet_cold_layers = np.sum(self.LWC[coldlayers] > 0.)
    if n_wet_cold_layers > 0:
        print('Problem: water content in a cold layer')
    _record_check(self, 'cold', n_wet_cold_layers == 0, n_wet_cold_layers=n_wet_cold_layers, cold_lwc_removed=cold_lwc_removed)

    if time.time() - ticdarcy >= 10:
        print(f'{iii} CFM time: {self.modeltime[iii]}')
        print(f'Darcy scheme run time: {np.around(time.time() - ticdarcy, 2)}')

    self.refrozen = refr_layer   # per-layer refreezing this step [m we] (output 'refrozen')

    return self.rho, self.age, self.dz, self.Tz, self.r2, self.z, self.mass, \
        self.dzn, self.LWC, meltgridtrack, refr_tot, runofftot, dh_melt

#######################
### end darcyscheme ###
#######################