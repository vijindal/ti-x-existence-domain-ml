"""
utils.py

Shared utilities for the Ti-X existence domain pipeline.
Import with: from utils import load_pickle, save_pickle, ensure_dir,
             predict_copt_grid, predict_cxta_grid, build_3class_codes,
             classify_topology, COLORS
"""

import os
import pickle
import numpy as np

# ---------------------------------------------------------------------------
# Colour palette (consistent across all figures)
# ---------------------------------------------------------------------------
COLORS = {
    "SI":        "#4878CF",
    "UNCERTAIN": "#cccccc",
    "MO":        "#f28e2b",
}

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------------
# Grid prediction helpers
# ---------------------------------------------------------------------------
def predict_copt_grid(model, scaler, L0b, L1b_fixed=0.0, L2b_fixed=0.0,
                      return_std=False):
    """
    Predict T_copt over a 1-D L0b grid.
    Returns mean array (n,1); if return_std=True returns (mean, std) both (n,1).
    """
    X = np.column_stack([
        L0b,
        np.full(len(L0b), L1b_fixed),
        np.full(len(L0b), L2b_fixed),
    ])
    Xs = scaler.transform(X)
    if return_std:
        mean, std = model.predict(Xs, return_std=True)
        return mean.reshape(-1, 1), std.reshape(-1, 1)
    return model.predict(Xs).reshape(-1, 1)


def predict_cxta_grid(model, scaler, L0a, L0b, L1b_fixed=0.0, L2b_fixed=0.0,
                      return_std=False):
    """
    Predict T_beta over a 2-D (L0b x L0a) meshgrid.
    Returns mean array (n_L0b, n_L0a); if return_std=True returns (mean, std).
    """
    L0a_mesh, L0b_mesh = np.meshgrid(L0a, L0b)
    X = np.column_stack([
        L0b_mesh.ravel(),
        np.full(L0b_mesh.size, L1b_fixed),
        np.full(L0b_mesh.size, L2b_fixed),
        L0a_mesh.ravel(),
    ])
    Xs = scaler.transform(X)
    n_L0b, n_L0a = len(L0b), len(L0a)
    if return_std:
        mean, std = model.predict(Xs, return_std=True)
        return mean.reshape(n_L0b, n_L0a), std.reshape(n_L0b, n_L0a)
    return model.predict(Xs).reshape(n_L0b, n_L0a)


# ---------------------------------------------------------------------------
# Topology classification
# ---------------------------------------------------------------------------
def classify_topology(t_copt, t_beta):
    """Two-class rule: MO if T_copt > T_beta, else SI."""
    return "MO" if t_copt > t_beta else "SI"


def build_3class_codes(tc_mean, tc_std, tb_mean, tb_std):
    """
    Three-class GPR topology codes:
      2 = MO        (gap >= band)
      0 = SI        (gap <= -band)
      1 = UNCERTAIN (|gap| < band)
    where gap = tc_mean - tb_mean, band = 2 * sqrt(sigma_copt^2 + sigma_beta^2).
    tc_mean shape: (n,1) or (n,n); tb_mean shape: (n,n). Broadcasting handles both.
    """
    gap  = tc_mean - tb_mean
    band = 2.0 * np.sqrt(tc_std**2 + tb_std**2)
    return np.where(gap >= band, 2,
           np.where(gap <= -band, 0, 1)).astype(int)
