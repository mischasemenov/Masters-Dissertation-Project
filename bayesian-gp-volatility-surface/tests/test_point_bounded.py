"""
04_gp_point_estimation.py --bounded fits the point GP with the same length-scale
ranges as the Uniform priors in 07_gp_hmc.py (ell_k in [1, 3], ell_t in [0.2, 1.5]),
so the point GP and HMC can be compared under the same constraint.
The bounded fit must not overwrite the unbounded one.
"""

import importlib
import os

import numpy as np

from conftest import write_synthetic_inputs

point_gp = importlib.import_module("04_gp_point_estimation")

DATE = "2024-01-24"


def _setup(tmp_path):
    proc_dir, prior_dir = str(tmp_path / "processed"), str(tmp_path / "surfaces")
    diag_dir = str(tmp_path / "diagnostics")
    write_synthetic_inputs(proc_dir, prior_dir, DATE)
    return proc_dir, prior_dir, diag_dir


def test_bounded_fit_stays_within_hmc_prior_ranges(tmp_path):
    proc_dir, prior_dir, diag_dir = _setup(tmp_path)

    point_gp.run_point_gp(DATE, proc_dir=proc_dir, prior_dir=prior_dir, out_dir=diag_dir, bounded=True)

    fit = np.load(os.path.join(prior_dir, f"point_fit_bounded_{DATE}.npz"))
    assert fit["ell_k"] >= 1.0
    assert 0.2 <= fit["ell_t"] <= 1.5


def test_bounded_fit_does_not_overwrite_unbounded_fit(tmp_path):
    proc_dir, prior_dir, diag_dir = _setup(tmp_path)
    npz_path = os.path.join(prior_dir, f"point_fit_{DATE}.npz")
    json_path = os.path.join(diag_dir, f"point_gp_{DATE}.json")

    point_gp.run_point_gp(DATE, proc_dir=proc_dir, prior_dir=prior_dir, out_dir=diag_dir)
    with open(npz_path, "rb") as f_npz, open(json_path) as f_json:
        unbounded_npz, unbounded_json = f_npz.read(), f_json.read()

    point_gp.run_point_gp(DATE, proc_dir=proc_dir, prior_dir=prior_dir, out_dir=diag_dir, bounded=True)

    with open(npz_path, "rb") as f_npz, open(json_path) as f_json:
        assert f_npz.read() == unbounded_npz
        assert f_json.read() == unbounded_json
