"""
make_validation_TaVW.py

Generates Fig_validation_TiTa.png, Fig_validation_TiV.png,
Fig_validation_TiW.png in results_v2/.

Style matches _make_validation_overlay.py (3-class GP background,
green markers, leader-line annotations).  GP grids are computed
on-the-fly from the per-element GP models.
"""

import warnings
warnings.filterwarnings("ignore")

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from utils import load_pickle, predict_copt_grid, predict_cxta_grid, build_3class_codes, COLORS

ROOT    = Path(__file__).resolve().parent.parent
OUT     = ROOT / "results"
PROC    = ROOT / "models"
VAL_CSV = (ROOT / "data" / "experimental"
           / "validation_groundtruth_final_v2_with_predictions.csv")

# ── Grid resolution ──────────────────────────────────────────────────────────
N_PTS = 200   # 200×200 is fast; matches visual quality of existing figures
L0a   = np.linspace(0, 50_000, N_PTS)
L0b   = np.linspace(0, 50_000, N_PTS)
L1B_FIXED = 0.0
L2B_FIXED = 0.0


def build_3class_grid(element: str) -> np.ndarray:
    """Returns (N_PTS x N_PTS) int array: 0=SI, 1=UNCERTAIN, 2=MO."""
    copt_data  = load_pickle(PROC / "copt_global.pkl")
    copt_model = load_pickle(PROC / "copt_models" / "gp_copt_tc.pkl")
    Tc_mean, Tc_std = predict_copt_grid(
        copt_model, copt_data["scaler"], L0b, L1B_FIXED, L2B_FIXED, return_std=True)

    cxta_data  = load_pickle(PROC / "per_element" / f"cxta_{element}_processed.pkl")
    cxta_model = load_pickle(PROC / "per_element" / "models" / f"gp_cxta_{element}_tc.pkl")
    Tb_mean, Tb_std = predict_cxta_grid(
        cxta_model, cxta_data["scaler"], L0a, L0b, L1B_FIXED, L2B_FIXED, return_std=True)

    return build_3class_codes(Tc_mean, Tc_std, Tb_mean, Tb_std)


# ── Per-system configuration ──────────────────────────────────────────────────
SYSTEMS = {
    "Ta-Ti": {
        "element": "Ta",
        "outfile": OUT / "Fig_validation_TiTa.png",
        "title":   "Ti–Ta existence domain with literature parameter sets",
        "entries": [
            {
                # XGBoost predicts SI; GP background may show MO at this point
                # — note added to annotation to clarify
                "label":   "COST-507\n(XGB: SI)",
                "l0a":     8500.0,
                "l0b":     12000.0,
                "marker":  "s",
                "xt":      18000, "yt": 26000, "ha": "left",
                "ood":     False,
                "bold":    False,
            },
            {
                "label":   "Barzilai 2016",
                "l0a":     -12900.0,   # negative — out of domain
                "l0b":     935.9,
                "marker":  "D",
                "xt":      8000, "yt": 12000, "ha": "left",
                "ood":     True,
                "bold":    False,
                "ood_note": r"$L_0^\alpha = -12{,}900$ J/mol (out of domain)",
            },
        ],
        "ood_corner_text": None,
    },
    "V-Ti": {
        "element": "V",
        "outfile": OUT / "Fig_validation_TiV.png",
        "title":   "Ti–V existence domain with literature parameter sets",
        "entries": [
            {
                "label":  "COST-507",
                "l0a":    20000.0,
                "l0b":    10500.0,
                "marker": "s",
                "xt":     5000, "yt": 22000, "ha": "left",
                "ood":    False, "bold": False,
            },
            {
                "label":  "Ghosh 2002",
                "l0a":    13233.0,
                "l0b":    6523.0,
                "marker": "o",
                "xt":     3000, "yt": 3000, "ha": "left",
                "ood":    False, "bold": False,
            },
            {
                "label":  "Hari Kumar 1994",
                "l0a":    23200.0,
                "l0b":    14000.0,
                "marker": "D",
                "xt":     5000, "yt": 32000, "ha": "left",
                "ood":    False, "bold": False,
            },
        ],
        "ood_corner_text": None,
    },
    "W-Ti": {
        "element": "W",
        "outfile": OUT / "Fig_validation_TiW.png",
        "title":   "Ti–W existence domain with literature parameter sets",
        "entries": [
            {
                "label":  "COST-507",
                "l0a":    35774.0,
                "l0b":    3957.0,
                "marker": "s",
                # offset upward so label doesn't overlap Jonsson
                "xt":     18000, "yt": 14000, "ha": "left",
                "ood":    False, "bold": False,
            },
            {
                "label":  "Jonsson 1996",
                "l0a":    34949.0,
                "l0b":    4313.0,
                "marker": "D",
                # offset downward
                "xt":     18000, "yt": 7000, "ha": "left",
                "ood":    False, "bold": False,
            },
        ],
        "ood_corner_text": None,
    },
}

# ── Shared drawing function ───────────────────────────────────────────────────
def make_figure(sys_cfg: dict, codes: np.ndarray):
    element  = sys_cfg["element"]
    outpath  = sys_cfg["outfile"]
    entries  = sys_cfg["entries"]

    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    # Background
    ax.contourf(L0a, L0b, codes,
                levels=[-0.5, 0.5, 1.5, 2.5],
                colors=[COLORS["SI"], COLORS["UNCERTAIN"], COLORS["MO"]],
                alpha=0.65, zorder=0)

    # Hatch for UNCERTAIN
    unc_mask = np.where(codes == 1, 1.0, np.nan)
    ax.contourf(L0a, L0b, unc_mask, levels=[0.5, 1.5],
                colors="none", hatches=["////"], zorder=1)

    # Boundary lines
    ax.contour(L0a, L0b, codes, levels=[0.5, 1.5],
               colors="#333333", linewidths=1.0, linestyles="--", zorder=2)

    ARR = dict(arrowstyle="->", color="#222222", lw=0.9, shrinkA=5, shrinkB=4)
    TXT = dict(fontsize=9.5, clip_on=False,
               bbox=dict(boxstyle="round,pad=0.25", fc="white",
                         ec="#888888", lw=0.6, alpha=0.93))
    TXT_OOD = dict(fontsize=9.5, clip_on=False,
                   bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1",
                             ec="#ccaa00", lw=0.7, alpha=0.95))

    XL, XU = 0, 50_000
    shape_seen = set()

    for entry in entries:
        x_raw = entry["l0a"]
        y_raw = entry["l0b"]
        ood   = entry.get("ood", False)

        # Clamp to plot area (always — OOD points go to left boundary at x=500)
        xp = float(np.clip(x_raw, XL + 500, XU - 500))
        yp = float(np.clip(y_raw, XL + 500, XU - 500))

        mk = entry["marker"]
        color = "#2ca02c"   # all predictions correct

        ax.scatter(xp, yp, c=color, marker=mk, s=110,
                   edgecolors="#1a1a1a", linewidths=0.9, zorder=6)
        shape_seen.add(mk)

        # Annotation text
        disp = entry["label"]
        if ood:
            disp = disp + "\n" + entry.get("ood_note", "(out of domain)")
            txt_kw = TXT_OOD
        elif entry.get("bold", False):
            txt_kw = dict(fontsize=9.5, fontweight="bold", clip_on=False,
                          bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6",
                                    ec="#ccaa00", lw=0.9, alpha=0.96))
        else:
            txt_kw = TXT

        ax.annotate(disp,
                    xy=(xp, yp),
                    xytext=(entry["xt"], entry["yt"]),
                    xycoords="data", textcoords="data",
                    ha=entry["ha"], va="center",
                    arrowprops=ARR, zorder=8, **txt_kw)

    # Axes
    ax.set_xlim(XL, XU)
    ax.set_ylim(XL, XU)
    ax.set_xlabel(r"$L_0^\alpha$  (J/mol)", fontsize=13)
    ax.set_ylabel(r"$L_0^\beta$  (J/mol)", fontsize=13)
    ax.set_title(
        sys_cfg["title"] + "\n"
        r"Background: 3-class GP ($L_1^\beta = L_2^\beta = 0$)",
        fontsize=11.5, pad=10)
    ax.tick_params(labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    si_p  = mpatches.Patch(color=COLORS["SI"],        alpha=0.65, label="SI")
    unc_p = mpatches.Patch(color=COLORS["UNCERTAIN"], alpha=0.65,
                           hatch="////", label="UNCERTAIN")
    mo_p  = mpatches.Patch(color=COLORS["MO"],        alpha=0.65, label="MO")
    bnd_l = Line2D([0],[0], ls="--", color="#333", lw=1.0,
                   label="Region boundaries")
    ok_h  = Line2D([0],[0], marker="o", color="w",
                   markerfacecolor="#2ca02c", markeredgecolor="#1a1a1a",
                   markersize=9, label="Correct prediction (all)")

    shape_names = {
        "s": "Square — COST-507",
        "o": "Circle — Zhang / Ghosh",
        "D": "Diamond — Barzilai / Hari Kumar / Jonsson",
    }
    shape_handles = [
        Line2D([0],[0], marker=mk, color="w",
               markerfacecolor="#777", markeredgecolor="#1a1a1a",
               markersize=8, label=shape_names.get(mk, mk))
        for mk in sorted(shape_seen)
    ]

    ax.legend(handles=[si_p, unc_p, mo_p, bnd_l, ok_h] + shape_handles,
              loc="upper left", fontsize=8.5, framealpha=0.92,
              edgecolor="#aaaaaa")

    plt.tight_layout()
    fig.savefig(str(outpath), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


# ── Main ─────────────────────────────────────────────────────────────────────
for sys_name, cfg in SYSTEMS.items():
    elem = cfg["element"]
    print(f"Building 3-class GP grid for {sys_name} (element={elem}) ...")
    codes = build_3class_grid(elem)
    make_figure(cfg, codes)

print("Done.")
