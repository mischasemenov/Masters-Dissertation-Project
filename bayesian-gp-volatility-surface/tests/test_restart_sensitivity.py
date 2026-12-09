"""
06_restart_sensitivity.py must be reproducible: running it twice on the same data
must give the same restart table, so restart-instability results can be checked.
"""

import importlib

import pandas as pd

from conftest import write_synthetic_inputs

restarts = importlib.import_module("06_restart_sensitivity")

DATE = "2024-01-24"


def _run(tmp_path, name):
    proc_dir, prior_dir = str(tmp_path / name / "processed"), str(tmp_path / name / "surfaces")
    out_dir = str(tmp_path / name / "tables")
    write_synthetic_inputs(proc_dir, prior_dir, DATE)
    restarts.run_restart_sensitivity(DATE, n_runs=3, proc_dir=proc_dir, prior_dir=prior_dir, out_dir=out_dir)
    return pd.read_csv(f"{out_dir}/restart_runs_{DATE}.csv")


def test_restart_runs_are_reproducible(tmp_path):
    first = _run(tmp_path, "first")
    second = _run(tmp_path, "second")

    pd.testing.assert_frame_equal(first, second, check_exact=True)
