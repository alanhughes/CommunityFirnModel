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
| `regression` | A change that must not change the results: two runs that must be equal bit for bit | Minutes |

## Fixtures

`conftest.py` gives these fixtures. The helpers are in `cfm_testing.py`.

- `synthetic_column`: makes a small firn column with the state attributes that the meltwater schemes read. Call a scheme on it directly, for example `melt.bucket(column, 0)`.
- `short_config`: makes a short model run from `example_df.json`, with the forcing cut to a few years and the output in a temporary folder. Call `.run()` to run it.

## Fast path of a liquid scheme

The config key `liquid_fast_path` selects a fast copy of a liquid scheme (`re_snowpack_fast.py` for `resingledomain`). The copy must give the same results as the scheme bit for bit.

- `test_liquid_fast_path.py` (`regression`) runs two years at DYE-2 with the key `false` and `true`, and compares all datasets of `CFMresults.hdf5`.
- `CFM_main/replay_liquid_dump.py` does the same check on single calls saved from long runs. Its docstring gives the usage. A baseline from `record` is valid only on the machine that made it.

The CFM modules in `CFM_main/` are flat scripts, not an installable package. As a temporary workaround, the tests put `CFM_main/` on `sys.path` and run in that folder.
