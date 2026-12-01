#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
config_validation.py
====================

Validation of the .json run-configuration dictionary for the Community Firn
Model. The goal is to fail fast with a single, clear message when a
configuration is missing a required key or uses an invalid option value,
rather than surfacing a cryptic KeyError deep inside a model run.

The validator is called once from ``FirnDensityNoSpin.__init__`` immediately
after the config is loaded; because that dictionary is passed on to
``FirnDensitySpin``, a single call covers the whole run.

Behavior:
  * ERROR (raises ConfigValidationError) on missing required keys, unmet
    conditional requirements, and invalid option values.
  * WARNING (printed, run continues) on unrecognized keys, which are usually
    typos.

Allowed option values are held here (authoritative, matching the densification
schemes in physics.py and docs/running/json.rst). They are deliberately NOT
read from the ``*_options`` helper arrays in example.json, because those have
drifted from the code (e.g. physRho_options omits GSFC2020, which is the scheme
used by run_CFM_example.py).

This module uses only the standard library so it can be imported anywhere
without creating circular imports.
'''

import sys


class ConfigValidationError(Exception):
    '''Raised when the run configuration has one or more fatal problems.'''
    pass


# Keys that are read without a default guard anywhere in the model and so must
# always be present.
REQUIRED_KEYS = [
    'physRho',
    'isoDiff',
    'stpsPerYear',
    'H',
    'HbaseSpin',
    'resultsFolder',
    'InputFileFolder',
    'physGrain',
    'heatDiff',
    'outputs',
    'bdot_type',
    'spinup_climate_type',
]


# Authoritative allowed values for keys that select among a fixed set of
# options. For scalar keys the value must be in the set; for the list-valued
# keys (outputs, iso) each element must be in the set.
ALLOWED_VALUES = {
    'physRho': {
        'HLdynamic', 'HLSigfus', 'Li2004', 'Li2011', 'Li2015',
        'Helsen2008', 'Arthern2010S', 'Arthern2010T', 'Simonsen2013',
        'Ligtenberg2011', 'Barnola1991', 'Morris2014', 'KuipersMunneke2015',
        'Brils2022', 'Veldhuijsen2023', 'Goujon2003', 'Breant2017',
        'Crocus', 'GSFC2020', 'MaxSP',
    },
    'bdot_type': {'instant', 'mean', 'stress'},
    'conductivity': {
        'Schwander', 'Yen_fixed', 'Yen_var', 'Anderson', 'Yen_b', 'Sturm',
        'VanDusen', 'Schwerdtfeger', 'Riche', 'Jiawen', 'mix',
        'Calonne2011', 'Calonne2019',
    },
    'GrGrowPhysics': {'Arthern', 'Katsushima'},
    'input_type': {'csv', 'dataframe'},
    'int_type': {'nearest', 'linear'},
    'liquid': {
        'bucket', 'darcy', 'resingledomain', 'prefsnowpack',
        # accepted aliases for the Verjans bucket variant
        'bucketVV', 'percolation_bucket',
    },
    'spinup_climate_type': {'mean', 'initial'},
    'srho_type': {'userinput', 'param', 'noise', 'Brils22'},
    'albedo_method': {'prescribed', 'gardner_sharp', 'greuell_konzelmann'},
    'vapor_atmosphere': {'air', 'CO2'},
    'timesetup': {'exact', 'interp', 'retmip'},
    'SeasonalThemi': {'north', 'south'},
    # list-valued keys (checked per element)
    'outputs': {
        'density', 'depth', 'temperature', 'age', 'Dcon', 'bdot_mean',
        'climate', 'compaction', 'grainsize', 'temp_Hx', 'isotopes', 'BCO',
        'DIPc', 'DIP', 'LWC', 'gasses', 'PLWC_mem', 'viscosity', 'runoff',
        'refrozen', 'meltoutputs', 'albedo', 'darcy_snapshot',
    },
    'iso': {'d18O', 'dD', 'NoDiffusion'},
    'meltwater_solver': {'enthalpy', 'ahc', 'decp', 'ncz', 'legacy'},
    'Ksat_darcy': {'Calonne', 'power_law'},
    'krel_darcy': {'vanGenuchten', 'power_law'},
    'flow_step_darcy': {'explicit', 'implicit_gravity'},
    'capillary_implicit_darcy': {'none', 'power_law'},
    'melt_split_darcy': {'uniform', 'burst'},
    'conduction_interval_darcy': {'step', 'substep'},
}

# Optional keys that must be a boolean.
BOOLEAN_KEYS = ('step_timing', 'LeakyLenses_darcy')

# Keys that hold lists whose elements are validated against ALLOWED_VALUES.
LIST_VALUED_KEYS = {'outputs', 'iso'}

# The 'liquid' schemes whose melt removal does not read 'keep_firnthickness'.
LIQUID_IGNORES_KEEP_FIRNTHICKNESS = {'darcy', 'resingledomain', 'prefsnowpack'}


# Keys the model no longer reads, mapped to the message shown when one is
# found. These are recognized (so they are not reported as typos) but flagged,
# because silently ignoring them can change the physics of a run. Handling of
# the value itself lives at the point of use -- e.g. FirnDensityNoSpin.__init__
# migrates a lone 'LWC_heat' onto meltwater_solver='legacy'.
# claude, 26/09/11
DEPRECATED_KEYS = {
    'LWC_heat': ("replaced by 'meltwater_solver'; if 'meltwater_solver' is "
                 "absent the run falls back to the 'legacy' solver to "
                 "reproduce the old numerics, otherwise 'LWC_heat' is ignored"),
}


# Every configuration key the model recognizes. Used only to warn about
# unknown keys (likely typos), so it does not need to be exhaustive to be
# safe -- a missing entry only costs a spurious warning. Built from the keys
# documented in docs/running/json.rst, the example .json files, and keys that
# are injected at runtime by scripts such as run_CFM_example.py.
KNOWN_KEYS = {
    # core / IO
    'InputFileFolder', 'InputFileNameTemp', 'InputFileNamebdot',
    'InputFileNamemelt', 'InputFileNameRain', 'InputFileNameSublim',
    'InputFileNameIso', 'InputFileNamerho', 'InputFileNameStrain',
    'ManualTFilename', 'forcingFileName', 'resultsFolder', 'resultsFileName',
    'spinFileName', 'initfirnFile', 'initprofile', 'input_type',
    'DFresample', 'DFfile',
    # physics selection
    'physRho', 'MELT', 'RAIN', 'ReehCorrectedT', 'FirnAir', 'AirConfigName',
    'SUBLIM', 'bdm_sublim',
    # time / writing
    'TWriteInt', 'TWriteStart', 'int_type', 'timesetup',
    # seasonal cycle
    'SeasonalTcycle', 'SeasonalThemi', 'coreless', 'TAmp',
    # grain size
    'physGrain', 'calcGrainSize', 'GrGrowPhysics', 'r2s0',
    # heat
    'heatDiff', 'conductivity', 'LWCheat', 'LWCcorr_subdt',
    'correct_therm_prop',
    # surface density
    'variable_srho', 'srho_type', 'rhos0', 'random_seed', 'cfm_version', 'cfm_git',
    # spin up / domain
    'AutoSpinUpTime', 'yearSpin', 'stpsPerYear', 'stpsPerYearSpin',
    'H', 'HbaseSpin', 'D_surf', 'bdot_type', 'iceblock', 'iceblock_rho',
    # outputs / grid
    'grid_outputs', 'grid_output_res', 'grid_output_max_depth', 'isoDiff', 'iso', 'spacewriteint',
    'outputs', 'output_bits', 'truncate_outputs',
    'doublegrid', 'nodestocombine', 'multnodestocombine', 'grid1bottom',
    'grid2bottom',
    # strain / divergence
    'strain', 'horizontal_divergence', 'strain_softening', 'residual_strain', 'strain_rate_const',
    'tuning_bias_correction', 'InputFileNamedudx',
    # climate
    'spinup_climate_type', 'manual_climate', 'deepT', 'bdot_long',
    'manual_iceout', 'iceout', 'QMorris', 'THist',
    # melt / liquid water
    'liquid', 'merging', 'merge_min', 'LWCcorrect', 'ColeouLesaffre',
    'IrrVal', 'RhoImp', 'ThickImp', 'LeakyLenses', 'LensDecayLength', 'DownToIce', 'Ponding', 'DirectRunoff',
    'RunoffZuoOerlemans', 'Slope', 'melt_strict', 'keep_firnthickness', 'meltwater_solver', 'meltwater_solver_options',
    'bucket_until_year', 'step_timing',
    'debug_bucket', 'IceMeltFactor', 'IceMeltRho',
    # darcy
    'dtmin_darcy', 'dtmax_darcy', 'dtsub_darcy', 'RhoImp_darcy', 'ThickImp_darcy',
    'lat_runoff_darcy', 'slope_proxy_darcy', 'rholim_dcy', 'eps_cvg_darcy',
    'runoff_method_darcy', 'theta_s_factor_darcy',
    'Ksat_darcy', 'Ksat_k0_darcy', 'viscosity_darcy', 'krel_darcy', 'krel_exponent_darcy',
    'snapshot_fraction_darcy', 'flow_step_darcy', 'dtsub_implicit_darcy',
    'capillary_implicit_darcy', 'capillary_pressure_darcy',
    'melt_split_darcy', 'melt_peak_rate_darcy', 'melt_peak_hour_darcy', 'conduction_interval_darcy',
    'min_partial_node_dz_darcy', 'LeakyLenses_darcy', 'LensDecayLength_darcy', 'lens_path_density_darcy',
    # SEB
    'SEB', 'SEB_TL_thick', 'albedo_method', 'albedo_factor', 'albedo_snow', 'albedo_ice', 'albedo_rho_snow',
    'albedo_rho_ice', 'albedo_carbon', 'albedo_cloud_tau', 'albedo_grain_depth', 'albedo_latitude', 'albedo_longitude',
    'SEB_turb_method', 'SEB_roughness_mode', 'SEB_z0m', 'SEB_z0h', 'SEB_z0q',
    'SEB_z_ref_wind', 'SEB_z_ref_T', 'SEB_z_ref_q',
    # stage zero snow
    'stage_zero', 'snow_model', 's_zero_rho',
    # misc / measurement
    'manualT', 'no_densification', 'vaporTransport', 'vapor_atmosphere', 'vapor_yosida_factor', 'vapor_tortuosity_b', 'vapor_min_thickness', 'vapor_latent_heat', 'vapor_surface_exchange', 'rad_pen', 'site_pressure',
    'spinUpdate', 'spinUpdateDate', 'DIPhorizon', 'NewSpin',
    # run metadata / site (injected by run scripts)
    'runID', 'lat_int', 'lon_int', 'lat_val', 'lon_val', 'runid', 'x_val', 'y_val', 'runloc', 'quad', 'x_int', 'y_int', 'resultspath'
}


# Conditional requirements: (predicate, [keys required when predicate True],
# human-readable reason). Predicates read from the config dict with .get so a
# missing controlling key is treated as its default.
CONDITIONAL_REQUIREMENTS = [
    (lambda c: c.get('input_type', 'csv') == 'dataframe',
     ['DFfile', 'DFresample'],
     "input_type is 'dataframe'"),
    (lambda c: c.get('MELT'),
     ['liquid'],
     "MELT is enabled"),
    (lambda c: (c.get('variable_srho') and c.get('srho_type') == 'userinput'
                and c.get('input_type', 'csv') == 'csv'),
     ['InputFileNamerho'],
     "variable_srho is True with srho_type 'userinput' (csv input)"),
    (lambda c: c.get('manualT'),
     ['ManualTFilename'],
     "manualT is enabled"),
    (lambda c: c.get('isoDiff'),
     ['iso'],
     "isoDiff is enabled"),
    (lambda c: c.get('isoDiff') and c.get('input_type', 'csv') == 'csv',
     ['InputFileNameIso'],
     "isoDiff is enabled (csv input)"),
    (lambda c: c.get('FirnAir'),
     ['AirConfigName'],
     "FirnAir is enabled"),
    (lambda c: c.get('SEB') and c.get('albedo_method') == 'greuell_konzelmann',
     ['albedo_snow', 'albedo_ice'],
     "albedo_method is 'greuell_konzelmann'"),
    (lambda c: c.get('SEB') and c.get('albedo_method') == 'gardner_sharp' and 'lat_val' not in c,
     ['albedo_latitude'],
     "albedo_method is 'gardner_sharp' (and 'lat_val' is not given)"),
]


def _is_helper_key(key):
    '''Helper arrays such as ``physRho_options`` are not real config keys.'''
    return key.endswith('_options') or key == 'isoOptions'


def validate_config(c, config_path=None):
    '''
    Validate a CFM run-configuration dictionary.

    :param c: the configuration dictionary (parsed from the .json file).
    :param config_path: optional path to the source .json, used only to make
        error/warning messages more informative.

    Prints a warning for each unrecognized key, and when 'MELT' and
    'keep_firnthickness' are true with a 'liquid' scheme that ignores the key in
    its melt removal. Then raises
    ConfigValidationError (once, listing every problem found) if any required
    key is missing, a conditional requirement is unmet, or an option value is
    invalid. Returns None when the configuration is valid.

    One setting is corrected in place: if 'SEB' is true and 'MELT' is false,
    'MELT' is set to true (with a warning), because the surface energy balance
    computes melt.
    '''
    errors = []
    warnings = []

    # 1. Required keys.
    for key in REQUIRED_KEYS:
        if key not in c:
            errors.append("missing required key '{}'".format(key))

    # 2. Conditional requirements.
    for predicate, required, reason in CONDITIONAL_REQUIREMENTS:
        if predicate(c):
            for key in required:
                if key not in c:
                    errors.append(
                        "key '{}' is required when {}".format(key, reason))

    # 3 & 4. Allowed option values (scalar and list-valued).
    for key, allowed in ALLOWED_VALUES.items():
        if key not in c:
            continue
        value = c[key]
        allowed_str = ', '.join(repr(v) for v in sorted(allowed))
        if key in LIST_VALUED_KEYS:
            if not isinstance(value, (list, tuple)):
                errors.append(
                    "key '{}' should be a list; got {!r}".format(key, value))
                continue
            for element in value:
                if element not in allowed:
                    errors.append(
                        "invalid value {!r} in '{}'; allowed values are: {}"
                        .format(element, key, allowed_str))
        else:
            if value not in allowed:
                errors.append(
                    "invalid value {!r} for '{}'; allowed values are: {}"
                    .format(value, key, allowed_str))

    # 3b. Optional boolean keys.
    for key in BOOLEAN_KEYS:
        if key in c and not isinstance(c[key], bool):
            errors.append("key '{}' should be true or false; got {!r}".format(key, c[key]))

    # 3c. Options of the melt split of the darcy scheme.
    # The burst needs the implicit flow step. The check applies only when the darcy scheme runs.
    if (c.get('MELT') and c.get('liquid') == 'darcy' and c.get('melt_split_darcy') == 'burst'
            and c.get('flow_step_darcy', 'explicit') != 'implicit_gravity'):
        errors.append("'melt_split_darcy' is 'burst', which needs 'flow_step_darcy' to be 'implicit_gravity'")
    if 'melt_peak_rate_darcy' in c:
        rate = c['melt_peak_rate_darcy']
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not rate > 0:
            errors.append("key 'melt_peak_rate_darcy' should be a number above 0 (m/s of water); got {!r}".format(rate))
    if 'melt_peak_hour_darcy' in c:
        hour = c['melt_peak_hour_darcy']
        if isinstance(hour, bool) or not isinstance(hour, (int, float)) or not 0 <= hour <= 24:
            errors.append("key 'melt_peak_hour_darcy' should be a number from 0 to 24 (hours after the start of the step); got {!r}".format(hour))

    # 3c2. Merge of a thin partial node 0 (melt removal of the darcy scheme).
    # The melt removal of each sub-step melts the top nodes and leaves one node partly melted (the
    # partial node, the new node 0). If its thickness [m] is below this value, it merges into the
    # node below. 0 (default) turns the merge off. Reason: with conduction_interval_darcy 'substep',
    # a very thin node 0 freezes into a lens at the surface. The scheme warns if the key is 0 and
    # conduction_interval_darcy is 'substep'.
    if 'min_partial_node_dz_darcy' in c:
        dz_min = c['min_partial_node_dz_darcy']
        if isinstance(dz_min, bool) or not isinstance(dz_min, (int, float)) or not dz_min >= 0:
            errors.append("key 'min_partial_node_dz_darcy' should be a number of 0 or more (m; 0 is off); got {!r}".format(dz_min))

    # 3c3. Leaky ice lenses of the darcy scheme. A lens passes a part of the water: a factor exp(-D / L)
    # on a conductance, with D the ice thickness of the lens and L = 'LensDecayLength_darcy'. The factor
    # exists only in the implicit flow step. With lateral runoff, the node above the lens has one joint
    # solve for the two exits, and that needs the 'Darcy' runoff (a conductivity, not the time scale of
    # 'ZuoOerlemans'). The checks apply only when the darcy scheme runs.
    if 'LensDecayLength_darcy' in c:
        decay_length = c['LensDecayLength_darcy']
        if isinstance(decay_length, bool) or not isinstance(decay_length, (int, float)) or not decay_length > 0:
            errors.append("key 'LensDecayLength_darcy' should be a number above 0 (m); got {!r}".format(decay_length))
    if 'lens_path_density_darcy' in c:
        path_density = c['lens_path_density_darcy']
        if isinstance(path_density, bool) or not isinstance(path_density, (int, float)) or not 0 < path_density < 917:
            errors.append("key 'lens_path_density_darcy' should be a number above 0 and below 917 (kg m-3); got {!r}".format(path_density))
    if c.get('MELT') and c.get('liquid') == 'darcy' and c.get('LeakyLenses_darcy') is True:
        if c.get('flow_step_darcy', 'explicit') != 'implicit_gravity':
            errors.append("'LeakyLenses_darcy' is true, which needs 'flow_step_darcy' to be 'implicit_gravity'")
        if c.get('lat_runoff_darcy', True) and c.get('runoff_method_darcy', 'Darcy') != 'Darcy':
            errors.append("'LeakyLenses_darcy' and 'lat_runoff_darcy' are true, which needs 'runoff_method_darcy' to be 'Darcy'; "
                          "got {!r}. With 'ZuoOerlemans' the runoff is a time scale, not a conductivity, so the joint solve "
                          "of the node above the lens does not fit.".format(c['runoff_method_darcy']))

    # 3d. Conduction in each sub-step of the darcy scheme.
    # Conduction in the sub-steps needs the implicit flow step (the explicit sub-step can be 60 s or less,
    # and thin nodes affect it). The heat solve must be on and driven by the model (not manualT, and
    # heatDiff true). The surface energy balance sets Ts and the melt, and its surface heat term is
    # not yet reliable, so the key does not run with SEB. Only the solvers 'enthalpy' and 'ncz' of
    # refreezeDiff are allowed (see the error text for the reason).
    if c.get('conduction_interval_darcy') == 'substep':
        if c.get('flow_step_darcy', 'explicit') != 'implicit_gravity':
            errors.append("'conduction_interval_darcy' is 'substep', which needs 'flow_step_darcy' to be 'implicit_gravity'")
        if c.get('manualT'):
            errors.append("'conduction_interval_darcy' is 'substep', which does not work with 'manualT' true")
        if not c.get('heatDiff'):
            errors.append("'conduction_interval_darcy' is 'substep', which needs 'heatDiff' to be true")
        if c.get('SEB', False):
            errors.append("'conduction_interval_darcy' is 'substep', which does not work with 'SEB' true")
        solver = c.get('meltwater_solver', 'legacy' if 'LWC_heat' in c else 'enthalpy')   # a lone 'LWC_heat' runs as 'legacy'
        if solver not in ('enthalpy', 'ncz'):
            errors.append("'conduction_interval_darcy' is 'substep', which needs 'meltwater_solver' to be 'enthalpy' or 'ncz'; "
                          "got {!r}. 'ahc' does not count the latent heat of the water that freezes. 'decp' uses internal "
                          "steps, and its surface heat record does not match them. 'legacy' has no ghost node solve.".format(solver))

    # 5. Deprecated and unknown keys -> warnings only.
    # claude, 26/09/11: deprecated keys are checked first so they are not
    # mislabeled as typos.
    for key in c:
        if _is_helper_key(key):
            continue
        if key in DEPRECATED_KEYS:
            warnings.append(
                "deprecated key '{}': {}".format(key, DEPRECATED_KEYS[key]))
        elif key not in KNOWN_KEYS:
            warnings.append(
                "unrecognized key '{}' (possible typo?); it will be ignored"
                .format(key))

    # 6. Options that have no effect with the selected settings -> warnings only.
    # The surface energy balance computes melt, which would be discarded with MELT false:
    # MELT is switched on (in the dictionary, so the model uses it too).
    if c.get('SEB', False) and not c.get('MELT', False):
        c['MELT'] = True
        warnings.append(
            "'SEB' is true but 'MELT' is false: the surface energy balance computes melt, "
            "which would be discarded. Switching 'MELT' to true.")

    if c.get('LeakyLenses', False):
        if c.get('MELT', False) and c.get('liquid', 'bucket') != 'bucket':
            warnings.append(
                "'LeakyLenses' is only used by the bucket scheme; it has no effect "
                "with liquid = {!r}".format(c['liquid']))
        elif c.get('DownToIce', False):
            warnings.append(
                "'LeakyLenses' is ignored when 'DownToIce' is true")

    if c.get('LeakyLenses_darcy') is True:
        if c.get('MELT', False) and c.get('liquid', 'bucket') != 'darcy':
            warnings.append(
                "'LeakyLenses_darcy' is only used by the darcy scheme; it has no effect "
                "with liquid = {!r}".format(c.get('liquid', 'bucket')))
        else:
            thick_imp = c.get('ThickImp_darcy', 0)
            if (c.get('MELT', False) and c.get('liquid') == 'darcy' and isinstance(thick_imp, (int, float))
                    and not isinstance(thick_imp, bool) and thick_imp > 0):
                warnings.append(
                    "'ThickImp_darcy' is {!r}, but 'LeakyLenses_darcy' is true: the scheme ignores it and uses 0 "
                    "(every node denser than 'RhoImp_darcy' is a lens, and the pass factor handles the thin ones)"
                    .format(thick_imp))
    else:
        for key in ('LensDecayLength_darcy', 'lens_path_density_darcy'):
            if key in c:
                warnings.append("'{}' has no effect when 'LeakyLenses_darcy' is not true".format(key))

    if c.get('IceMeltFactor', 1.0) != 1.0:
        if not c.get('MELT', False):
            warnings.append("'IceMeltFactor' has no effect when 'MELT' is false")
        elif c.get('SEB', False):
            warnings.append(
                "'IceMeltFactor' is not used when 'SEB' is true (the surface energy balance "
                "uses the albedo)")

    if (c.get('SEB', False) and c.get('SEB_turb_method', 'prescribed') in ('bulk_richardson', 'monin_obukhov')
            and not c.get('SUBLIM', True)):
        warnings.append(
            "'SUBLIM' is false but 'SEB_turb_method' is '{}': the latent heat flux is part of the energy "
            "balance, but the sublimation or deposition that goes with it is not applied to the firn. "
            "Set 'SUBLIM' to true.".format(c['SEB_turb_method']))

    # 7. A key that the selected scheme ignores -> warning only.
    if (c.get('MELT') and c.get('keep_firnthickness')
            and c.get('liquid') in LIQUID_IGNORES_KEEP_FIRNTHICKNESS):
        warnings.append(
            "'keep_firnthickness' is true, but the melt removal of the '{}' "
            "scheme ignores it: the new bottom nodes take the thickness of "
            "the bottom node. Sublimation and any step that uses 'bucket' "
            "still follow the key".format(c['liquid']))

    src = " in {}".format(config_path) if config_path else ""

    for w in warnings:
        print("CFM config WARNING{}: {}".format(src, w))

    if errors:
        lines = ["Invalid CFM configuration{}:".format(src)]
        for i, e in enumerate(errors, 1):
            lines.append("  {}. {}".format(i, e))
        lines.append("Please fix the configuration and re-run. See the "
                     "documentation for the .json configuration file.")
        raise ConfigValidationError("\n".join(lines))


if __name__ == '__main__':
    # Standalone linter: `python config_validation.py <config.json>`
    if len(sys.argv) < 2:
        print("usage: python config_validation.py <config.json>")
        sys.exit(2)
    path = sys.argv[1]
    from config_loader import load_config
    _c = load_config(path)
    try:
        validate_config(_c, config_path=path)
    except ConfigValidationError as err:
        print(err)
        sys.exit(1)
    print("{}: configuration is valid.".format(path))
