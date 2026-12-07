"""
The point-estimated baseline in 08_compare_results.py must be the GP fitted by
04_gp_point_estimation.py (as the thesis describes), not a fallback to the restart
runs of 06_restart_sensitivity.py.
"""

import importlib
import json
import os

import numpy as np
import pandas as pd

from conftest import write_synthetic_inputs

point_gp = importlib.import_module("04_gp_point_estimation")
compare = importlib.import_module("08_compare_results")

DATE = "2024-01-24"


def test_08_loads_the_fit_written_by_04(tmp_path):
    proc_dir, prior_dir = str(tmp_path / "processed"), str(tmp_path / "surfaces")
    diag_dir, tables_dir = str(tmp_path / "diagnostics"), str(tmp_path / "tables")
    write_synthetic_inputs(proc_dir, prior_dir, DATE)

    point_gp.run_point_gp(DATE, proc_dir=proc_dir, prior_dir=prior_dir, out_dir=diag_dir)
    with open(os.path.join(diag_dir, f"point_gp_{DATE}.json")) as f:
        fitted = json.load(f)

    loaded = compare.load_point_params(DATE, prior_dir=prior_dir, tables_dir=tables_dir)

    assert loaded is not None
    var_f, ell_k, ell_t, var_n, source = loaded
    assert source == "04_gp_point_estimation"
    np.testing.assert_allclose([var_f, ell_k, ell_t, var_n],
                               [fitted["variance_f"], fitted["ell_k"], fitted["ell_t"], fitted["variance_n"]])


def test_04_fit_is_preferred_over_restart_runs(tmp_path):
    prior_dir, tables_dir = tmp_path / "surfaces", tmp_path / "tables"
    prior_dir.mkdir()
    tables_dir.mkdir()
    np.savez(prior_dir / f"point_fit_{DATE}.npz", var_f=1.1, ell_k=0.9, ell_t=1.3, var_n=1e-4)
    pd.DataFrame([{"seed": 0, "variance": 5.0, "ell_k": 0.01, "ell_t": 0.02, "noise": 1e-5, "lml": 10.0}]
                 ).to_csv(tables_dir / f"restart_runs_{DATE}.csv", index=False)

    var_f, ell_k, ell_t, var_n, source = compare.load_point_params(
        DATE, prior_dir=str(prior_dir), tables_dir=str(tables_dir))

    assert source == "04_gp_point_estimation"
    np.testing.assert_allclose([var_f, ell_k, ell_t, var_n], [1.1, 0.9, 1.3, 1e-4])
