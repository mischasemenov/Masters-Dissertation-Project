"""
HMC predictions must use the same noise model the posterior was sampled under.

07_gp_hmc.py fits y ~ N(0, K + (sigma_n^2 + jitter) I). If 08_compare_results.py
predicts with a larger diagonal term, the HMC surfaces get extra smoothing that the
posterior does not justify and the point GP does not receive.
"""

import ast
import importlib
import inspect
import os

import numpy as np
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

from conftest import CODE_DIR

compare = importlib.import_module("08_compare_results")


def _default_jitter_in_07():
    """Read exact_gp_model's default jitter from 07_gp_hmc.py without importing it
    (importing it reconfigures JAX devices)."""
    with open(os.path.join(CODE_DIR, "07_gp_hmc.py")) as f:
        tree = ast.parse(f.read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "exact_gp_model")
    names = [a.arg for a in fn.args.args]
    defaults = dict(zip(names[-len(fn.args.defaults):], fn.args.defaults))
    return ast.literal_eval(defaults["jitter"])


def test_prediction_jitter_matches_fitting_jitter():
    predict_default = inspect.signature(compare.predict_gp).parameters["jitter"].default
    assert predict_default == _default_jitter_in_07()


def test_predict_gp_matches_reference_posterior_mean():
    rng = np.random.default_rng(0)
    X_train = rng.standard_normal((40, 2))
    y_train = np.sin(X_train[:, 0]) + 0.5 * X_train[:, 1] + 0.01 * rng.standard_normal(40)
    X_eval = rng.standard_normal((15, 2))

    ell_k, ell_t, var_f = 1.2, 1.4, 1.0
    var_n = np.exp(-5.0) ** 2  # prior median of sigma_n^2 in 07_gp_hmc.py (~4.5e-5)
    fit_jitter = _default_jitter_in_07()

    # Independent reference: sklearn's Matern 5/2 and a plain linear solve.
    kernel = ConstantKernel(var_f) * Matern(length_scale=[ell_k, ell_t], nu=2.5)
    K = kernel(X_train) + (var_n + fit_jitter) * np.eye(len(X_train))
    expected = kernel(X_eval, X_train) @ np.linalg.solve(K, y_train)

    got = np.asarray(compare.predict_gp(X_train, y_train, X_eval, ell_k, ell_t, var_f, var_n))

    np.testing.assert_allclose(got, expected, rtol=1e-7, atol=1e-9)
