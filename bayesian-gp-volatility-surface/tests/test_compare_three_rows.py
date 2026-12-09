"""
08_compare_results.py must report three rows per date, in this order:
unbounded point GP, bounded point GP (HMC prior ranges), Bayesian HMC GP.
"""

import importlib
import json
import os

import numpy as np

from conftest import write_synthetic_inputs

point_gp = importlib.import_module("04_gp_point_estimation")
compare = importlib.import_module("08_compare_results")

DATE = "2024-01-24"
METHODS = ["Point-Estimated GP", "Point-Estimated GP (Bounded)", "Bayesian HMC GP"]
METRICS = ["OOS_RMSE_IV", "Calendar_Violations", "Butterfly_BL_Violations"]


def _setup(tmp_path, fit_bounded=True):
    dirs = {name: str(tmp_path / name) for name in ("processed", "surfaces", "diagnostics", "tables")}
    write_synthetic_inputs(dirs["processed"], dirs["surfaces"], DATE)
    point_gp.run_point_gp(DATE, proc_dir=dirs["processed"], prior_dir=dirs["surfaces"], out_dir=dirs["diagnostics"])
    if fit_bounded:
        point_gp.run_point_gp(DATE, proc_dir=dirs["processed"], prior_dir=dirs["surfaces"],
                              out_dir=dirs["diagnostics"], bounded=True)
    # a few stand-in posterior draws inside the HMC prior ranges
    np.savez(os.path.join(dirs["diagnostics"], f"hmc_samples_{DATE}.npz"),
             ell_k=np.array([1.1, 1.3, 1.5, 1.2]), ell_t=np.array([1.0, 1.2, 1.4, 1.1]),
             log_sigma_f=np.zeros(4), log_sigma_n=np.full(4, -2.0))
    return dirs


def _compare(dirs):
    return compare.compare_methods(DATE, proc_dir=dirs["processed"], prior_dir=dirs["surfaces"],
                                   hmc_dir=dirs["diagnostics"], tables_dir=dirs["tables"])


def test_three_rows_per_date_in_order(tmp_path):
    dirs = _setup(tmp_path)

    df = _compare(dirs)

    assert list(df["Method"]) == METHODS
    assert list(df["Date"]) == [DATE] * 3
    assert np.isfinite(df[METRICS].to_numpy(dtype=float)).all()


def test_each_point_row_uses_its_own_fit(tmp_path):
    dirs = _setup(tmp_path)

    df = _compare(dirs).set_index("Method")

    for method, name in [("Point-Estimated GP", "point_gp"), ("Point-Estimated GP (Bounded)", "point_gp_bounded")]:
        with open(os.path.join(dirs["diagnostics"], f"{name}_{DATE}.json")) as f:
            expected_rmse = json.load(f)["rmse_iv"]
        np.testing.assert_allclose(df.loc[method, "OOS_RMSE_IV"], expected_rmse, rtol=1e-6)


def test_missing_bounded_fit_gives_empty_bounded_row(tmp_path):
    dirs = _setup(tmp_path, fit_bounded=False)

    df = _compare(dirs).set_index("Method")

    assert list(df.index) == METHODS
    assert df.loc["Point-Estimated GP (Bounded)", METRICS].isna().all()
    assert df.loc[["Point-Estimated GP", "Bayesian HMC GP"], METRICS].notna().all().all()
