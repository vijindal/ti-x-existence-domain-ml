"""
fig7_combined.py

Generates Figure 7 panels for publication:
  - 5 per-element figures: GPR three-class background + validation overlay
  - 1 overall figure: GPR three-class background only (no validation points)

Source data:
  - Ground-truth validation: validation_groundtruth_final_v2.csv (12 entries)
  - Models: GPR per-element CXTA + GPR global COPT

Design:
  - Large fonts (labels 15pt, ticks 13pt) for small-panel readability
  - Plain ASCII labels — no LaTeX, no symbols
  - Axes in kJ/mol (ticks 0,10,20,30,40,50)
  - Three regions: SI (blue), UNCERTAIN (grey hatched), MO (orange)
  - Validation markers: circle=SI reported, square=MO reported
                        filled green=correct, filled red=incorrect
  - Minimal annotations: author + year only, leader lines
  - No figure titles, no percentage legends

Outputs: results/fig7/
  Ti-Mo.png  Ti-Nb.png  Ti-Ta.png  Ti-V.png  Ti-W.png  GLOBAL.png
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from utils import (load_pickle, ensure_dir, predict_copt_grid,
                   predict_cxta_grid, build_3class_codes, COLORS)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE     = r"c:\Users\admin\Dropbox\Proj\2-gibbs-cvm\Drafts\ed"
PROC     = os.path.join(BASE, "models")
VAL_CSV  = os.path.join(BASE, "data", "experimental",
                         "validation_groundtruth_final_v2.csv")
OUT_DIR  = os.path.join(BASE, "results", "fig7")
ensure_dir(OUT_DIR)

ELEMENTS = ["Mo", "Nb", "Ta", "V", "W"]

# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------
N      = 101
L0A    = np.linspace(0, 50000, N)   # x-axis: L0_alpha
L0B    = np.linspace(0, 50000, N)   # y-axis: L0_beta
FL1B   = 0.0
FL2B   = 0.0

# ---------------------------------------------------------------------------
# Fonts / style
# ---------------------------------------------------------------------------
FS_LABEL = 15
FS_TICK  = 13
FS_ANNO  = 9
FIG_SIZE = (5.0, 4.5)
DPI      = 300

COLOR_SI  = COLORS["SI"]
COLOR_MO  = COLORS["MO"]
COLOR_UNC = COLORS["UNCERTAIN"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def predict_copt_gp(scaler, model):
    return predict_copt_grid(model, scaler, L0B, FL1B, FL2B, return_std=True)


def predict_cxta_gp(scaler, model):
    return predict_cxta_grid(model, scaler, L0A, L0B, FL1B, FL2B, return_std=True)


def three_class_grid(copt_mean, copt_std, cxta_mean, cxta_std):
    return build_3class_codes(copt_mean, copt_std, cxta_mean, cxta_std)


def short_label(ref):
    """Extract 'Surname YYYY' from reference string."""
    import re
    # Known mappings
    maps = [
        ("Saunders",   "Saunders 1998"),
        ("Zhang",      "Zhang 2001"),
        ("Hari Kumar", "Hari Kumar 1994"),
        ("Ansara",     "Ansara 1998"),
        ("Shim",       "Shim 1996"),
        ("Barzilai",   "Barzilai 2016"),
        ("Ghosh",      "Ghosh 2002"),
        ("Jonsson",    "Jonsson 1996"),
        ("COST 507",   "COST-507"),
        ("Cost 507",   "COST-507"),
    ]
    for key, label in maps:
        if key in str(ref):
            return label
    # fallback: first word + 4-digit year
    m = re.search(r'(\w+)[,\s].*?(\d{4})', str(ref))
    if m:
        return m.group(1) + ' ' + m.group(2)
    return str(ref)[:15]


# ---------------------------------------------------------------------------
# Plot one panel
# ---------------------------------------------------------------------------
def plot_panel(codes, val_df, outpath):
    """
    codes: (N,N) int array 0=SI,1=UNC,2=MO  (axes: x=L0A, y=L0B)
    val_df: DataFrame rows for this element (may be None for GLOBAL)
    """
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    # Background regions
    ax.contourf(L0A/1000, L0B/1000, codes,
                levels=[-0.5, 0.5, 1.5, 2.5],
                colors=[COLOR_SI, COLOR_UNC, COLOR_MO], alpha=0.80)

    # Hatch for uncertain band
    unc_mask = np.where(codes == 1, 1.0, np.nan)
    ax.contourf(L0A/1000, L0B/1000, unc_mask,
                levels=[0.5, 1.5], colors="none", hatches=["////"])

    # Region boundaries
    ax.contour(L0A/1000, L0B/1000, codes,
               levels=[0.5, 1.5], colors="black",
               linewidths=0.7, linestyles="--")

    # Per-point annotation offsets to avoid label overlap (keyed by short label)
    OFFSET_OVERRIDES = {
        # Nb cluster: three points at (13-14, 9-14) — fan them out
        "Saunders 1998": ( 4,  5),   # up-right
        "Zhang 2001":    ( 4, -5),   # down-right
        "Hari Kumar 1994": (-4, -5), # down-left
        # V cluster: COST-507 and Ghosh 2002 close together
        "COST-507":  ( 4,  5),   # up-right
        "Ghosh 2002": (-4, -5),  # down-left
    }

    # Validation points
    if val_df is not None and len(val_df) > 0:
        for _, row in val_df.iterrows():
            x = float(row["l0_a"]) / 1000
            y = float(row["l0_b"]) / 1000
            correct = bool(row["correct"])
            reported = str(row["reported_topology_norm"]).strip().upper()

            # Clamp to plot area
            x_p = float(np.clip(x, 0.5, 49.5))
            y_p = float(np.clip(y, 0.5, 49.5))

            marker = "o" if reported == "SI" else "s"
            fc     = "#2ca02c" if correct else "#d62728"

            ax.scatter(x_p, y_p, marker=marker, s=70,
                       c=fc, edgecolors="white",
                       linewidths=0.8, zorder=6)

            lbl = short_label(row.get("reference", ""))
            # Use per-point override if available, else generic quadrant offset
            if lbl in OFFSET_OVERRIDES:
                dx, dy = OFFSET_OVERRIDES[lbl]
            else:
                dx = 3 if x_p < 30 else -3
                dy = 3 if y_p < 35 else -4
            ax.annotate(lbl,
                        xy=(x_p, y_p),
                        xytext=(x_p + dx, y_p + dy),
                        fontsize=FS_ANNO,
                        ha="left" if dx > 0 else "right",
                        va="center",
                        arrowprops=dict(arrowstyle="-",
                                        color="#333333",
                                        lw=0.6,
                                        shrinkA=3, shrinkB=2),
                        bbox=dict(boxstyle="round,pad=0.15",
                                  fc="white", ec="#aaaaaa",
                                  lw=0.4, alpha=0.85),
                        zorder=7)

    # Axes
    ticks = [0, 10, 20, 30, 40, 50]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_xlim(0, 50); ax.set_ylim(0, 50)
    ax.set_xlabel("L0a (kJ/mol)", fontsize=FS_LABEL, labelpad=4)
    ax.set_ylabel("L0b (kJ/mol)", fontsize=FS_LABEL, labelpad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: " + outpath)


# ---------------------------------------------------------------------------
# Load validation data
# ---------------------------------------------------------------------------
val = pd.read_csv(VAL_CSV)
val.columns = val.columns.str.strip().str.lower()

# ---------------------------------------------------------------------------
# Load COPT GPR model (shared)
# ---------------------------------------------------------------------------
print("Loading COPT GPR model...")
copt_data  = load_pickle(os.path.join(PROC, "copt_global.pkl"))
copt_model = load_pickle(os.path.join(PROC, "copt_models", "gp_copt_tc.pkl"))
copt_mean, copt_std = predict_copt_gp(copt_data["scaler"], copt_model)

# ---------------------------------------------------------------------------
# Per-element figures
# ---------------------------------------------------------------------------
all_codes = []

for elem in ELEMENTS:
    print("Ti-" + elem + "...")
    pe_data  = load_pickle(os.path.join(PROC, "per_element",
                                      "cxta_" + elem + "_processed.pkl"))
    pe_model = load_pickle(os.path.join(PROC, "per_element", "models",
                                      "gp_cxta_" + elem + "_tc.pkl"))
    cxta_mean, cxta_std = predict_cxta_gp(pe_data["scaler"], pe_model)
    codes = three_class_grid(copt_mean, copt_std, cxta_mean, cxta_std)
    all_codes.append(codes)

    # Filter validation rows for this element
    elem_val = val[val["element"].str.strip().str.upper() == elem.upper()].copy()

    outpath = os.path.join(OUT_DIR, "Ti-" + elem + ".png")
    plot_panel(codes, elem_val, outpath)

# ---------------------------------------------------------------------------
# Global figure (median of per-element codes, no validation points)
# ---------------------------------------------------------------------------
print("GLOBAL...")
stacked = np.stack(all_codes, axis=0)
global_codes = np.round(np.median(stacked, axis=0)).astype(int)
plot_panel(global_codes, None, os.path.join(OUT_DIR, "GLOBAL.png"))

print("\nDone. All figures saved to " + OUT_DIR)
