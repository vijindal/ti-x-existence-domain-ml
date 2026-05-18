"""
existence_domain_maps_pub.py

Generates publication-ready existence-domain maps for all five Ti-X systems
plus the global map, optimised for display as small panels in a figure table.

Design choices:
- Large fonts throughout (suitable when panel is ~5 cm wide in print)
- Plain ASCII axis labels and tick labels — no LaTeX, no symbols
- No figure titles, no colorbars, no captions
- Tick values expressed in units of 1000 J/mol (e.g. 10, 20, 30...)
- Axis labels: "L0b (kJ/mol)" and "L0a (kJ/mol)"
- Two colours only: SI (blue) and MO (orange)
- Both XGBoost and GPR maps generated

Outputs: results/existence_maps_pub/
    xgb_Ti-Mo.png  xgb_Ti-Nb.png  ...  xgb_GLOBAL.png
    gp_Ti-Mo.png   gp_Ti-Nb.png   ...  gp_GLOBAL.png
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import load_pickle, ensure_dir, predict_copt_grid, predict_cxta_grid, COLORS

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR = "models"
OUT_DIR       = "results/existence_maps_pub"
ensure_dir(OUT_DIR)

ELEMENTS   = ["Mo", "Nb", "Ta", "V", "W"]
SURROGATES = ["xgb", "gp"]

# Grid: 101 points from 0 to 50000 J/mol
L0A = np.linspace(0, 50000, 101)   # x-axis: L0_alpha
L0B = np.linspace(0, 50000, 101)   # y-axis: L0_beta
FIXED_L1B = 0.0
FIXED_L2B = 0.0

COLOR_SI = COLORS["SI"]
COLOR_MO = COLORS["MO"]

# ---------------------------------------------------------------------------
# Font sizes — large enough to read in a small panel
# ---------------------------------------------------------------------------
FS_LABEL  = 16   # axis label
FS_TICK   = 14   # tick numbers
FIG_SIZE  = (4.2, 3.8)   # inches per panel
DPI       = 300

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def predict_copt(model, scaler):
    return predict_copt_grid(model, scaler, L0B, FIXED_L1B, FIXED_L2B)


def predict_cxta(model, scaler):
    return predict_cxta_grid(model, scaler, L0A, L0B, FIXED_L1B, FIXED_L2B)


def topology_map(tcopt_col, tbeta_grid):
    """1 = MO, 0 = SI."""
    return (tcopt_col > tbeta_grid).astype(int)


def save_map(Z, outpath):
    """
    Plot and save a single existence-domain map.
    Z: (n_L0B, n_L0A) integer array, 1=MO, 0=SI.
    Axes in kJ/mol ticks; large fonts; no title; no colorbar.
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    ax.contourf(
        L0A / 1000, L0B / 1000, Z,
        levels=[-0.5, 0.5, 1.5],
        colors=[COLOR_SI, COLOR_MO],
        alpha=0.88,
    )

    # Axis labels — plain text
    ax.set_xlabel("L0a (kJ/mol)", fontsize=FS_LABEL, labelpad=4)
    ax.set_ylabel("L0b (kJ/mol)", fontsize=FS_LABEL, labelpad=4)

    # Ticks: 0, 10, 20, 30, 40, 50
    ticks = [0, 10, 20, 30, 40, 50]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(axis="both", labelsize=FS_TICK)

    ax.set_xlim(0, 50)
    ax.set_ylim(0, 50)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
for surr in SURROGATES:
    print(f"\n--- {surr.upper()} maps ---")

    # Load global COPT model
    copt_data  = load_pickle(f"{PROCESSED_DIR}/copt_global.pkl")
    copt_model = load_pickle(f"{PROCESSED_DIR}/copt_models/{surr}_copt_tc.pkl")
    tcopt = predict_copt(copt_model, copt_data["scaler"])  # (101, 1)

    tbeta_all = []

    for elem in ELEMENTS:
        pe_data  = load_pickle(f"{PROCESSED_DIR}/per_element/cxta_{elem}_processed.pkl")
        pe_model = load_pickle(f"{PROCESSED_DIR}/per_element/models/{surr}_cxta_{elem}_tc.pkl")
        tbeta    = predict_cxta(pe_model, pe_data["scaler"])   # (101, 101)
        tbeta_all.append(tbeta)

        Z = topology_map(tcopt, tbeta)
        save_map(Z, os.path.join(OUT_DIR, f"{surr}_Ti-{elem}.png"))

    # Global averaged map
    tbeta_avg = np.mean(tbeta_all, axis=0)
    Z_global  = topology_map(tcopt, tbeta_avg)
    save_map(Z_global, os.path.join(OUT_DIR, f"{surr}_GLOBAL.png"))

print("\nDone.")
