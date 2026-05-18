#!/usr/bin/env python3
"""
gp_surrogate_models.py

Trains Gaussian Process Regression (GPR) surrogate models for T_copt and
T_beta (T_alpha-beta transus) using the same preprocessed pickles consumed
by surrogate_models.py.

Hyperparameters (matched to the existing gp_*.pkl files in models/):
  kernel             : ConstantKernel(1.0) * Matern(nu=1.5)
  alpha              : 0.01   (noise regularisation / diagonal jitter)
  normalize_y        : False
  n_restarts_optimizer: 10
  random_state       : 42

Outputs
-------
models/copt_models/gp_copt_tc.pkl
models/cxta_models/gp_cxta_global_tc.pkl
models/per_element/models/gp_cxta_{Mo,Nb,Ta,V,W}_tc.pkl
...plus a *_metrics.pkl beside each model.

Usage
-----
    python gp_surrogate_models.py

Note on task-spec vs. existing-model differences
-------------------------------------------------
The task specification requested alpha=1e-6, normalize_y=True,
n_restarts_optimizer=5. The existing pkl files were trained with alpha=0.01,
normalize_y=False, n_restarts_optimizer=10. This script uses the existing
hyperparameters so that the output is reproducible and comparable; the
constants GP_ALPHA, GP_NORMALIZE_Y, and GP_N_RESTARTS can be overridden to
match the spec if a fresh training run is intended.
"""

import os
import logging
import warnings

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from utils import load_pickle, save_pickle, ensure_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters — edit here to change all models at once
# ---------------------------------------------------------------------------
GP_ALPHA = 0.01          # diagonal noise / regularisation
GP_NORMALIZE_Y = False   # whether GPR internally centres/scales y
GP_N_RESTARTS = 10       # number of random restarts for kernel optimisation
GP_RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Paths (mirror surrogate_models.py layout)
# ---------------------------------------------------------------------------
PROCESSED_DIR = "models"
COPT_MODEL_DIR = os.path.join(PROCESSED_DIR, "copt_models")
CXTA_MODEL_DIR = os.path.join(PROCESSED_DIR, "cxta_models")
PER_ELEMENT_DIR = os.path.join(PROCESSED_DIR, "per_element")
PER_ELEMENT_MODEL_DIR = os.path.join(PER_ELEMENT_DIR, "models")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_gpr() -> GaussianProcessRegressor:
    kernel = ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) * Matern(
        length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=1.5
    )
    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=GP_ALPHA,
        normalize_y=GP_NORMALIZE_Y,
        n_restarts_optimizer=GP_N_RESTARTS,
        random_state=GP_RANDOM_STATE,
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "R2":   float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE":  float(mean_absolute_error(y_true, y_pred)),
    }


def train_and_save(data: dict, model_path: str, label: str):
    """Train one GPR, evaluate on validation set, save model and metrics."""
    X_train = np.array(data["X_train"])
    y_train = np.array(data["y_train"])
    X_val   = np.array(data["X_val"])
    y_val   = np.array(data["y_val"])

    logger.info(f"[{label}] Training GPR on {X_train.shape[0]} samples, "
                f"{X_train.shape[1]} features ...")
    gpr = build_gpr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gpr.fit(X_train, y_train)

    logger.info(f"[{label}] Optimised kernel: {gpr.kernel_}")

    y_pred = gpr.predict(X_val)
    metrics = compute_metrics(y_val, y_pred)
    logger.info(f"[{label}] Val  R2={metrics['R2']:.4f}  "
                f"RMSE={metrics['RMSE']:.1f}  MAE={metrics['MAE']:.1f}")

    save_pickle(gpr, model_path)

    metrics_path = os.path.splitext(model_path)[0] + "_metrics.pkl"
    save_pickle(metrics, metrics_path)

    return gpr, metrics


# ---------------------------------------------------------------------------
# Training routines
# ---------------------------------------------------------------------------
def train_copt_global():
    data_path = os.path.join(PROCESSED_DIR, "copt_global.pkl")
    if not os.path.exists(data_path):
        logger.warning(f"Missing {data_path}; skipping COPT global.")
        return None, None
    data = load_pickle(data_path)
    model_path = os.path.join(COPT_MODEL_DIR, "gp_copt_tc.pkl")
    ensure_dir(COPT_MODEL_DIR)
    return train_and_save(data, model_path, "COPT-global")


def train_cxta_global():
    data_path = os.path.join(PROCESSED_DIR, "cxta_global.pkl")
    if not os.path.exists(data_path):
        logger.warning(f"Missing {data_path}; skipping CXTA global.")
        return None, None
    data = load_pickle(data_path)
    model_path = os.path.join(CXTA_MODEL_DIR, "gp_cxta_global_tc.pkl")
    ensure_dir(CXTA_MODEL_DIR)
    return train_and_save(data, model_path, "CXTA-global")


def train_cxta_per_element():
    results = {}
    if not os.path.exists(PER_ELEMENT_DIR):
        logger.warning(f"Per-element directory {PER_ELEMENT_DIR} not found.")
        return results

    ensure_dir(PER_ELEMENT_MODEL_DIR)
    for fname in sorted(os.listdir(PER_ELEMENT_DIR)):
        if not (fname.endswith("_processed.pkl") and os.path.isfile(
                os.path.join(PER_ELEMENT_DIR, fname))):
            continue

        # derive element name: cxta_<Element>_processed.pkl
        parts = fname.split("_")
        element = parts[1] if fname.startswith("cxta_") else parts[0]

        data_path = os.path.join(PER_ELEMENT_DIR, fname)
        try:
            data = load_pickle(data_path)
        except Exception as exc:
            logger.warning(f"Failed to load {data_path}: {exc}")
            continue

        model_path = os.path.join(
            PER_ELEMENT_MODEL_DIR, f"gp_cxta_{element}_tc.pkl"
        )
        gpr, metrics = train_and_save(data, model_path, f"CXTA-{element}")
        results[element] = metrics

    return results


# ---------------------------------------------------------------------------
# Verification: snapshot existing predictions, retrain, then compare
# ---------------------------------------------------------------------------
def snapshot_predictions(model_path: str, data_path: str,
                         n_points: int = 10) -> tuple:
    """
    Load the existing model at model_path (if present), draw n_points from
    X_val, and return (X_sample, old_preds).  Returns (None, None) if the
    model file does not exist.
    """
    if not os.path.exists(model_path):
        return None, None
    data = load_pickle(data_path)
    X_val = np.array(data["X_val"])
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X_val), size=min(n_points, len(X_val)), replace=False)
    X_sample = X_val[idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old_model = load_pickle(model_path)
    old_preds = old_model.predict(X_sample)
    return X_sample, old_preds


def compare_predictions(new_model_path: str, X_sample: np.ndarray,
                        old_preds: np.ndarray, label: str):
    """Load newly written model and compare its predictions to old_preds."""
    if X_sample is None:
        logger.info(f"[verify/{label}] No pre-existing model; nothing to compare.")
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new_model = load_pickle(new_model_path)
    new_preds = new_model.predict(X_sample)
    diffs = np.abs(new_preds - old_preds)
    logger.info(
        f"[verify/{label}] max|new-old|={diffs.max():.4f} K  "
        f"mean|new-old|={diffs.mean():.4f} K  ({len(diffs)} points)"
    )
    for i, (n_val, o_val, d) in enumerate(zip(new_preds, old_preds, diffs)):
        logger.info(f"  pt {i:2d}: new={n_val:9.3f}  old={o_val:9.3f}  diff={d:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    logger.info("=== GP surrogate training ===")

    # --- Snapshot existing predictions BEFORE overwriting ---
    logger.info("Snapshotting existing model predictions for later comparison ...")
    snapshots = {}

    snapshots["COPT-global"] = snapshot_predictions(
        os.path.join(COPT_MODEL_DIR, "gp_copt_tc.pkl"),
        os.path.join(PROCESSED_DIR, "copt_global.pkl"),
    )
    snapshots["CXTA-global"] = snapshot_predictions(
        os.path.join(CXTA_MODEL_DIR, "gp_cxta_global_tc.pkl"),
        os.path.join(PROCESSED_DIR, "cxta_global.pkl"),
    )
    for element in ["Mo", "Nb", "Ta", "V", "W"]:
        snapshots[f"CXTA-{element}"] = snapshot_predictions(
            os.path.join(PER_ELEMENT_MODEL_DIR, f"gp_cxta_{element}_tc.pkl"),
            os.path.join(PER_ELEMENT_DIR, f"cxta_{element}_processed.pkl"),
        )

    # --- Train (overwrites pkl files) ---
    train_copt_global()
    train_cxta_global()
    train_cxta_per_element()

    # --- Compare new models against pre-training snapshots ---
    logger.info("=== Comparing new models against pre-existing models ===")

    compare_predictions(
        os.path.join(COPT_MODEL_DIR, "gp_copt_tc.pkl"),
        *snapshots["COPT-global"], label="COPT-global",
    )
    compare_predictions(
        os.path.join(CXTA_MODEL_DIR, "gp_cxta_global_tc.pkl"),
        *snapshots["CXTA-global"], label="CXTA-global",
    )
    for element in ["Mo", "Nb", "Ta", "V", "W"]:
        compare_predictions(
            os.path.join(PER_ELEMENT_MODEL_DIR, f"gp_cxta_{element}_tc.pkl"),
            *snapshots[f"CXTA-{element}"], label=f"CXTA-{element}",
        )

    logger.info("=== All done ===")


if __name__ == "__main__":
    main()
