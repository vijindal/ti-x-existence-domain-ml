"""
regenerate_fig1_fig2_units.py

Regenerates Figure 1 (T_beta parity, XGBoost + GPR) and Figure 2
(T_alphabeta parity, XGBoost + GPR, pooled across all 5 Ti-X systems)
with unit-bearing axis labels, addressing reviewer Comment 10
("add units to your axis labels").

Faithfully reproduces the original plot_parity() style from
scripts/interpretation.py (figsize=(5,5), alpha=0.6 scatter, dashed
black y=x line, no title) -- confirmed against results/COPT_all/
parity_COPT_all_model1.png, which matches the manuscript figure's look
except for the axis label text ("Actual" -> "Reference (K)") and the
title (removed to match the manuscript, which has no in-plot title).

Uses the actual held-out validation sets (X_val/y_val) and the same
trained models (xgb_*_tc.pkl, gp_*_tc.pkl) used everywhere else in the
paper -- not the older nn_*.keras comparison pipeline in results/COPT_all
and results/CXTA_all, which is a stale model2 (neural net) comparison.

Outputs: results/Fig1_Tbeta_parity.png, results/Fig2_Talphabeta_parity.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from utils import load_pickle

ELEMENTS = ["Mo", "Nb", "Ta", "V", "W"]


def metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, rmse


def parity_panel(ax, y_true, y_pred):
    """Matches plot_parity() in scripts/interpretation.py, minus title."""
    ax.scatter(y_true, y_pred, alpha=0.6)
    mn = min(np.nanmin(y_true), np.nanmin(y_pred))
    mx = max(np.nanmax(y_true), np.nanmax(y_pred))
    ax.plot([mn, mx], [mn, mx], "--", color="k")
    ax.set_xlabel("Reference (K)")
    ax.set_ylabel("Predicted (K)")


def make_fig1():
    data = load_pickle("models/copt_global.pkl")
    # X_val is already standardized (stored post-scaler.transform) -- do not scale again.
    X_val, y_val = data["X_val"], data["y_val"]

    xgb_model = load_pickle("models/copt_models/xgb_copt_tc.pkl")
    gp_model = load_pickle("models/copt_models/gp_copt_tc.pkl")

    y_xgb = xgb_model.predict(X_val)
    y_gp = gp_model.predict(X_val)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    parity_panel(axes[0], y_val, y_xgb)
    parity_panel(axes[1], y_val, y_gp)
    plt.tight_layout()
    plt.savefig("results/Fig1_Tbeta_parity.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: results/Fig1_Tbeta_parity.png")

    r2, rmse = metrics(y_val, y_xgb)
    print(f"  (a) XGBoost: R2={r2:.4f}, RMSE={rmse:.1f} K")
    r2, rmse = metrics(y_val, y_gp)
    print(f"  (b) GPR:     R2={r2:.4f}, RMSE={rmse:.1f} K")


def make_fig2():
    y_val_all, y_xgb_all, y_gp_all = [], [], []

    for elem in ELEMENTS:
        data = load_pickle(f"models/per_element/cxta_{elem}_processed.pkl")
        # X_val is already standardized (stored post-scaler.transform) -- do not scale again.
        X_val, y_val = data["X_val"], data["y_val"]

        xgb_model = load_pickle(f"models/per_element/models/xgb_cxta_{elem}_tc.pkl")
        gp_model = load_pickle(f"models/per_element/models/gp_cxta_{elem}_tc.pkl")

        y_val_all.append(y_val)
        y_xgb_all.append(xgb_model.predict(X_val))
        y_gp_all.append(gp_model.predict(X_val))

    y_val_all = np.concatenate(y_val_all)
    y_xgb_all = np.concatenate(y_xgb_all)
    y_gp_all = np.concatenate(y_gp_all)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    parity_panel(axes[0], y_val_all, y_xgb_all)
    parity_panel(axes[1], y_val_all, y_gp_all)
    plt.tight_layout()
    plt.savefig("results/Fig2_Talphabeta_parity.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: results/Fig2_Talphabeta_parity.png")

    r2, rmse = metrics(y_val_all, y_xgb_all)
    print(f"  (a) XGBoost: R2={r2:.4f}, RMSE={rmse:.1f} K")
    r2, rmse = metrics(y_val_all, y_gp_all)
    print(f"  (b) GPR:     R2={r2:.4f}, RMSE={rmse:.1f} K")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
