# CFM test suite

Run the tests from the repository root:

```bash
pip install -r requirements.txt
python -m pytest
```

## Markers

Each test has one marker. Select a group with `-m`, for example `python -m pytest -m "unit or scheme"`. `pytest.ini` lists the markers.

| Marker | What it tests | Run time |
|---|---|---|
| `unit` | Single functions and equations | Seconds |
| `scheme` | One meltwater scheme on a synthetic column | Seconds |
| `conservation` | Mass and energy budgets over a short model run | Minutes |

## Fixtures

`conftest.py` gives these fixtures. The helpers are in `cfm_testing.py`.

- `synthetic_column`: makes a small firn column with the state attributes that the meltwater schemes read. Call a scheme on it directly, for example `melt.bucket(column, 0)`.
- `short_config`: makes a short model run from `example_df.json`, with the forcing cut to a few years and the output in a temporary folder. Call `.run()` to run it.

The CFM modules in `CFM_main/` are flat scripts, not an installable package. As a temporary workaround, the tests put `CFM_main/` on `sys.path` and run in that folder.

## Restart test

`test_restart.py` runs a model for 12 years and saves a snapshot in the spin file (`spinUpdate`). It restarts from a copy of the spin file. It compares every output dataset after the snapshot, and the state at the end of the run, with no tolerance (bit for bit). One `bucket` case restarts with 3.5 years of forcing left, less than the 10-year window of the rolling means of the surface temperature and the accumulation rate. Dataset `DIP` is compared without its cumulative columns (they restart at zero) and without the dH values of its first row (the model writes zero there). A second test removes the restart datasets from the spin file and checks that the restart still runs and uses the mean steps per year of its own part of the record. A third test checks that `read_restart_value` returns nothing for a time that is not the snapshot time.

## Input reader test

`test_read_input.py` writes a small csv file with a UTF-8 byte-order mark, and the same file without it. It checks that `read_input` gives the same years and values for both.

## Skin temperature test

`test_calc_melt.py` has two tests. The first calls `makeSpinFiles` with `calc_melt=True` on a short slice of the daily DYE-2 example forcing, for `Tinterp` `mean` and `weighted`. It checks that `TSKIN` is at most 273.15 K, that `SMELT` is not negative and has a positive sum, and that `TSKIN` agrees with an independent root (`np.roots`) of the same quartic at each step. The second calls `calcSEB` on five days of the same forcing. It checks that `TcalcH` is not zero and agrees with the independent root at each step.

## Snowpack scheme melt tests

`test_snowpack_melt_grid.py` builds a model from `example_df.json` (`doublegrid` and `merging` true), sets the melt of the first step, and calls `resingledomain` and `prefflow` directly, for each scheme. The first test melts two nodes and half of a third. It checks that the returned `gridtrack` is the old one shifted by the number of nodes that melted, with the label of the bottom node added at the bottom. The second test leaves 5e-5 m of the surface node. It checks that the call finishes, that the surface node is merged to at least 1e-4 m, and that `gridtrack` and `dz` have the same length.

`test_snowpack_scheme_keeps_grid_uniform` in `test_short_runs.py` runs two years of the DYE-2 forcing, which melts whole nodes, with each scheme. It checks that `gridtrack` and `dz` have the same length, that the nodes of the labels 3 and 23 have one thickness (to 1e-5, as with `bucket`), and that no node is thinner than 1 mm.
