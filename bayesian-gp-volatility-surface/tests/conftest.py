import os
import sys

import numpy as np

# The pipeline scripts import each other by module name (e.g. "03_prior_model"),
# so the code folder must be importable.
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)


def write_synthetic_inputs(proc_dir, prior_dir, date):
    """A small design matrix and prior fit in the format 02 and 03 write."""
    rng = np.random.default_rng(1)
    n = 60
    k = rng.uniform(-0.2, 0.2, n)
    T = rng.choice([0.04, 0.08, 0.25, 0.49], n)
    iv = 0.2 + 0.3 * k ** 2 - 0.1 * k + 0.005 * rng.standard_normal(n)
    X = np.column_stack([k, T])
    idx = rng.permutation(n)
    os.makedirs(proc_dir)
    os.makedirs(prior_dir)
    np.savez(os.path.join(proc_dir, f"design_matrix_{date}.npz"),
             X_raw=X, iv_raw=iv, w_raw=iv ** 2 * T,
             train_idx=idx[:48], test_idx=idx[48:], spot=4800.0)
    np.savez(os.path.join(prior_dir, f"prior_fit_{date}.npz"),
             params=np.array([0.04, 0.1, -0.02]))
