#!/usr/bin/env python3
"""
extract_methodology_stats.py

Extracts all quantitative information required for writing the
Methodology section of the Ti–X existence-domain ML paper.
Modified for Surrogate Models (XGBoost + GPR).
"""

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

PROCESSED = Path(r"C:\Users\admin\Dropbox\Proj\2-gibbs-cvm\Drafts\ed\models")

# --------------------------------------------------
# Utilities
# --------------------------------------------------
def load_pickle(p):
    with open(p, "rb") as f:
        return pickle.load(f)

def metrics(y_true, y_pred):
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
    }

# --------------------------------------------------
# 1. Dataset & topology statistics
# --------------------------------------------------
def dataset_stats():
    csv_path = PROCESSED / "full_with_topology.csv"
    if not csv_path.exists(): return
    df = pd.read_csv(csv_path)

    print("\n=== DATASET STATISTICS ===")
    print(f"Total retained samples: {len(df)}")
    print("\nPer-element counts:")
    print(df["element1"].value_counts())
    print("\nTopology counts:")
    print(df["topology"].value_counts())

    if "L0_a_grid" in df.columns and "l0_a" in df.columns:
        step = np.unique((df["L0_a_grid"] - df["l0_a"]).abs())
        print("\nGrid resolution inferred (J/mol):", np.unique(step))

# --------------------------------------------------
# 2. Train / validation / test splits
# --------------------------------------------------
def split_stats():
    print("\n=== TRAIN / VAL / TEST SPLITS ===")
    for name in ["copt_global.pkl", "cxta_global.pkl"]:
        p = PROCESSED / name
        if not p.exists(): continue
        data = load_pickle(p)
        print(f"\n{name}")
        print("  Features:", data["X_train"].shape[1])
        print("  Train:", len(data["X_train"]))
        print("  Val  :", len(data["X_val"]))
        # Handle cases where test set might not exist in all bundles
        if "X_test" in data:
            print("  Test :", len(data["X_test"]))

# --------------------------------------------------
# 3. Model performance (Updated for GPR + XGB)
# --------------------------------------------------
def model_performance():
    print("\n=== MODEL PERFORMANCE ===")

    # global models
    for task in ["copt", "cxta"]:
        data_pkl = PROCESSED / f"{task}_global.pkl"
        if not data_pkl.exists(): continue
        data = load_pickle(data_pkl)
        Xv, yv = data["X_val"], data["y_val"]

        model_dir = PROCESSED / f"{task}_models"
        if not model_dir.exists(): continue

        for model_file in model_dir.iterdir():
            # Skip non-pickles and metrics files
            if model_file.suffix != ".pkl" or "_metrics" in model_file.name:
                continue

            print(f"\n{model_file.name}")
            try:
                model = load_pickle(model_file)
                ypred = model.predict(Xv)
                
                # Check if GPR (has kernel_) or XGB
                if hasattr(model, "kernel_"):
                     print(f"  [Type]: Gaussian Process")
                     print(f"  [Optimized Kernel]: {model.kernel_}")
                else:
                     print(f"  [Type]: XGBoost")

                print("  " + str(metrics(yv, ypred)))
            except Exception as e:
                print(f"  Error loading/predicting: {e}")

# --------------------------------------------------
# 4. Model Hyperparameters (Merged GPR + XGB)
# --------------------------------------------------
def model_hyperparams():
    print("\n=== MODEL HYPERPARAMETERS ===")

    for model_dir in ["copt_models", "cxta_models", "per_element/models"]:
        path = PROCESSED / model_dir
        if not path.exists(): continue

        for f in path.iterdir():
            if f.suffix == ".pkl" and "_metrics" not in f.name:
                model = load_pickle(f)
                
                # XGBoost Params
                if hasattr(model, "get_params"):
                    print(f"\n[XGB] {f.name}")
                    params = model.get_params()
                    for k in ["n_estimators", "max_depth", "learning_rate"]:
                        if k in params: print(f"  {k}: {params[k]}")
                
                # GPR Params
                elif hasattr(model, "kernel_"):
                    print(f"\n[GPR] {f.name}")
                    print(f"  Kernel: {model.kernel_}")
                    print(f"  Alpha (Noise): {model.alpha}")
                    if hasattr(model, "log_marginal_likelihood_value_"):
                         print(f"  LML: {model.log_marginal_likelihood_value_:.2f}")

# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    dataset_stats()
    split_stats()
    model_performance()
    model_hyperparams()