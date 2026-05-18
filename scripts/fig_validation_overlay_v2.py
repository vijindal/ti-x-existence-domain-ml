#!/usr/bin/env python3
"""
fig_validation_overlay_v2.py

Improved version of the Ti-Nb existence-domain validation figure.
All six requested improvements applied:
  1. Leader-line annotations (arrowprops) so every label is readable
  2. No "?" labels — every reference mapped to a clean "Surname YYYY" string
  3. No dashed rectangle
  4. Uniform marker size (s=100) for all scatter points
  5. Figure note below axes: OOD marker explanation
  6. Updated title

Output: Fig_validation_overlay_v2.png  (project root)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from utils import load_pickle

# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE    = r"C:\Users\admin\Dropbox\Proj\2-gibbs-cvm\Drafts\ed"
VAL_CSV = os.path.join(BASE, "data", "experimental",
                        "validation_results_with_predictions.csv")
PROC    = os.path.join(BASE, "models")
OUT_FIG = os.path.join(BASE, "Fig_validation_overlay_v2.png")

# ------------------------------------------------------------------ #
# Training-range bounds (same as v1)
# ------------------------------------------------------------------ #
L0_MIN, L0_MAX = -15_000, 50_000

# ------------------------------------------------------------------ #
# Existence-domain grid definition
# ------------------------------------------------------------------ #
L0_ALPHA      = np.linspace(0, 50_000, 101)   # x-axis: L0_alpha
L0_BETA       = np.linspace(0, 50_000, 101)   # y-axis: L0_beta
L1_BETA_FIXED = 0.0
L2_BETA_FIXED = 0.0

ELEMENT = "Nb"

# ------------------------------------------------------------------ #
# Hardcoded clean label table for every Nb-Ti reference string.
# Key = substring unique to each reference; value = "Surname YYYY".
# This avoids regex guessing and eliminates all "?" labels.
# ------------------------------------------------------------------ #
LABEL_MAP = {
    "Murray, J.L. The Nb":          "Murray 1981",
    "Kaufman, L., & Bernstein":     "Kaufman 1970",
    "Murray: Phase Diagrams of Binary Titanium": "Murray 1987",
    "Zhang, H. Liu, and Z. Jin":    "Zhang 2001",
    "Thakur":                       "Thakur et al.",
    "Hari Kumar":                   "Hari Kumar 1994",
    "Peng et al":                   "Peng 2020",
    "Saunders, System Nb-Ti":       "Saunders 1998",
    "Hu, Y Jiang":                  "Hu 2018",
    "Uesugi":                       "Uesugi 2013",
    "COST 507":                     "COST507",
}

def clean_label(ref: str) -> str:
    if not isinstance(ref, str):
        return "Unknown"
    for key, label in LABEL_MAP.items():
        if key in ref:
            return label
    # Fallback: shouldn't happen for Nb-Ti set
    return ref[:25].strip()


# ------------------------------------------------------------------ #
# Manually tuned annotation offsets for every data point.
# Key = (round(l0_a), round(l0_b)) in J/mol.
# Value = (text_x, text_y) in axes data-units for xytext,
#         plus ha (horizontal alignment).
# Points sharing coordinates get a combined label — only one entry needed.
# ------------------------------------------------------------------ #
# Coordinates (from data audit):
#   (13075, 13075)  Kaufman 1970      — WRONG
#   (10200,  5200)  Murray 1987       — correct
#   (11742, 13045)  Zhang 2001        — WRONG
#   (-1657,  -765)  Thakur et al.     — correct  (clamped to 0,0 area)
#   (  682,   310)  Thakur et al.     — correct  (same label, nearby)
#   (13150,  8900)  Hari Kumar 1994   — correct
#   (13600, 14000)  Peng 2020         — WRONG  \  same coordinate
#                   Saunders 1998     — correct  |
#                   COST507           — correct  /
#   (16800, 13045)  Hu 2018           — WRONG
#   ( 3000, -6600)  Uesugi 2013       — correct (below x-axis; clamped)
#
# OOD (Murray 1981):
#   l0_a = 2 500 000  => plotted at x = 49 500 (right edge)
#   l0_b = -4 716 000 => plotted at y =     500 (bottom edge)

# ANNO values: (xt, yt, ha, textcoords)
# textcoords="data"         -> xt,yt are J/mol axes values
# textcoords="offset points"-> xt,yt are pixel offsets from the marker
ANNO = {
    # Thakur (-1657,-765) clamped → same label as (1000,0), suppressed by dedup
    (     0,      0):  (-5000, 6000, "right", "data"),
    # Thakur (682,310): low-left label box
    (  1000,      0):  (-5000, 6000, "right", "data"),
    # Uesugi 2013 (3000,-6600 clamped to y≈200): high label, different column
    (  3000,      0):  ( 9000, 6000, "left",  "data"),
    # Murray 1987 (10200,5200)
    ( 10000,   5000):  ( 1000, 11000, "left",  "data"),
    # Zhang 2001 (11742,13045)
    ( 12000,  13000):  (23000,  8000, "left",  "data"),
    # Hari Kumar 1994 (13150,8900)
    ( 13000,   9000):  ( 1000, 18000, "left",  "data"),
    # Kaufman 1970 (13075,13075)
    ( 13000,  13000):  (22000, 20000, "left",  "data"),
    # Peng 2020 / Saunders 1998 / COST507 (13600,14000)
    ( 14000,  14000):  (26000, 23000, "left",  "data"),
    # Hu 2018 (16800,13045)
    ( 17000,  13000):  (28000,  7000, "left",  "data"),
    # OOD Murray 1981 — marker placed at (49500,500)
    ( 49500,    500):  (31000,  8000, "left",  "data"),
}


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
load_pkl = load_pickle


def load_and_split(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    in_range = (
        df["l0_b"].between(L0_MIN, L0_MAX) &
        df["l0_a"].between(L0_MIN, L0_MAX)
    )
    return df, df[in_range].copy(), df[~in_range].copy()


def accuracy(df):
    n = len(df)
    if n == 0:
        return 0.0, 0, 0
    c = int(df["correct"].sum())
    return c / n, c, n


# ------------------------------------------------------------------ #
# Build existence-domain topology grid
# ------------------------------------------------------------------ #
def build_topology_grid():
    copt_data   = load_pkl(os.path.join(PROC, "copt_global.pkl"))
    copt_model  = load_pkl(os.path.join(PROC, "copt_models", "xgb_copt_tc.pkl"))
    copt_scaler = copt_data["scaler"]

    X_copt = np.column_stack([
        L0_BETA,
        np.full(len(L0_BETA), L1_BETA_FIXED),
        np.full(len(L0_BETA), L2_BETA_FIXED),
    ])
    Tcopt = copt_model.predict(copt_scaler.transform(X_copt)).reshape(-1, 1)

    cxta_data   = load_pkl(os.path.join(PROC, "per_element", f"cxta_{ELEMENT}_processed.pkl"))
    cxta_model  = load_pkl(os.path.join(PROC, "per_element", "models", f"xgb_cxta_{ELEMENT}_tc.pkl"))
    cxta_scaler = cxta_data["scaler"]

    L0A_mesh, L0B_mesh = np.meshgrid(L0_ALPHA, L0_BETA)
    X_cxta = np.column_stack([
        L0B_mesh.ravel(),
        np.full(L0B_mesh.size, L1_BETA_FIXED),
        np.full(L0B_mesh.size, L2_BETA_FIXED),
        L0A_mesh.ravel(),
    ])
    Tbeta = cxta_model.predict(cxta_scaler.transform(X_cxta)).reshape(len(L0_BETA), len(L0_ALPHA))

    return (Tcopt > Tbeta).astype(int)   # 1=MO, 0=SI


# ------------------------------------------------------------------ #
# Figure
# ------------------------------------------------------------------ #
def make_figure(group_a: pd.DataFrame, group_b: pd.DataFrame, topology_grid):
    MARKER_S    = 100          # uniform size for all markers
    ARROW_KW    = dict(        # leader-line style
        arrowstyle="-",
        color="#333333",
        lw=0.8,
        shrinkA=4, shrinkB=2,
    )
    LABEL_KW    = dict(
        fontsize=9,
        clip_on=False,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#aaaaaa",
                  lw=0.5, alpha=0.90),
    )

    xmin, xmax = L0_ALPHA[0], L0_ALPHA[-1]
    ymin, ymax = L0_BETA[0],  L0_BETA[-1]

    fig, ax = plt.subplots(figsize=(9, 8))

    # ---- Background ----
    ax.contourf(
        L0_ALPHA, L0_BETA, topology_grid,
        levels=[-0.5, 0.5, 1.5],
        colors=["#AEC6E8", "#F5C5A3"],
        alpha=0.80,
    )
    ax.contour(
        L0_ALPHA, L0_BETA, topology_grid,
        levels=[0.5],
        colors=["#444444"], linewidths=1.2, linestyles="-",
    )

    # ---- Collect per-cluster data ----
    # cluster key: rounded to nearest 500 J/mol
    clusters = {}   # key -> {x, y, labels:[], correct_list:[]}

    for _, row in group_a.iterrows():
        x   = float(row["l0_a"])
        y   = float(row["l0_b"])
        # clamp negative coords to edge so they appear on plot
        x_p = float(np.clip(x, xmin + 200, xmax - 200))
        y_p = float(np.clip(y, ymin + 200, ymax - 200))
        lbl = clean_label(str(row.get("reference", "")))
        ok  = bool(row["correct"])
        key = (round(x / 1000) * 1000, round(y / 1000) * 1000)
        if key not in clusters:
            clusters[key] = {"x": x_p, "y": y_p, "labels": [], "correct": []}
        clusters[key]["labels"].append(lbl)
        clusters[key]["correct"].append(ok)

    # Plot in-range markers + annotations
    plotted_keys = set()
    for _, row in group_a.iterrows():
        x   = float(np.clip(float(row["l0_a"]), xmin + 200, xmax - 200))
        y   = float(np.clip(float(row["l0_b"]), ymin + 200, ymax - 200))
        ok  = bool(row["correct"])
        color = "#2ca02c" if ok else "#d62728"
        ax.scatter(x, y, c=color, marker="o", s=MARKER_S, zorder=5,
                   edgecolors="black", linewidths=0.7)

    # One annotation arrow per cluster.
    # If two clusters share an identical label set AND identical xytext target,
    # draw only the one whose key appears first (skip duplicates).
    used_labels = set()   # track (combined_label, xt, yt) already drawn

    for key, info in clusters.items():
        x_pt, y_pt = info["x"], info["y"]

        # Build deduplicated label, marking wrong ones with *
        seen = {}
        for lbl, ok in zip(info["labels"], info["correct"]):
            if lbl not in seen:
                seen[lbl] = ok
        label_lines = [("*" if not ok else "") + lbl for lbl, ok in seen.items()]
        combined = "\n".join(label_lines)

        # Look up manual offset; fall back to a simple right-offset
        if key in ANNO:
            xt, yt, ha, tcoords = ANNO[key]
        else:
            xt, yt, ha, tcoords = x_pt + 3000, y_pt + 3000, "left", "data"

        # Skip if we already drew this exact label at this exact text position
        dedup_key = (combined, xt, yt)
        if dedup_key in used_labels:
            continue
        used_labels.add(dedup_key)

        ax.annotate(
            combined,
            xy=(x_pt, y_pt),
            xytext=(xt, yt),
            xycoords="data", textcoords=tcoords,
            ha=ha, va="center",
            arrowprops=ARROW_KW,
            **LABEL_KW,
        )

    # ---- OOD marker (Murray 1981) ----
    # True coords: l0_a=2 500 000, l0_b=-4 716 000 — both far outside.
    # Place the triangle near the right-bottom corner of the plot.
    x_ood = xmax - 500
    y_ood = ymin + 500
    ax.scatter(x_ood, y_ood, c="#888888", marker="^", s=MARKER_S, zorder=6,
               edgecolors="black", linewidths=0.7)

    ood_key = (round(x_ood / 500) * 500, round(y_ood / 500) * 500)
    if ood_key in ANNO:
        xt_ood, yt_ood, ha_ood, tcoords_ood = ANNO[ood_key]
    else:
        xt_ood, yt_ood, ha_ood, tcoords_ood = x_ood - 15000, y_ood + 6000, "left", "data"

    ax.annotate(
        "Murray 1981",
        xy=(x_ood, y_ood),
        xytext=(xt_ood, yt_ood),
        xycoords="data", textcoords=tcoords_ood,
        ha=ha_ood, va="center",
        color="#444444",
        arrowprops=ARROW_KW,
        **LABEL_KW,
    )

    # ---- Axes ----
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"$L_0^\alpha$  (J/mol)", fontsize=12)
    ax.set_ylabel(r"$L_0^\beta$  (J/mol)", fontsize=12)
    ax.set_title(
        "Ti–Nb existence domain with literature parameter validation\n"
        r"(XGBoost surrogate, $L_1^\beta = L_2^\beta = 0$)",
        fontsize=11, pad=10,
    )
    ax.tick_params(labelsize=10)

    # ---- Legend ----
    si_patch    = mpatches.Patch(color="#AEC6E8", alpha=0.80, label="SI (surrogate)")
    mo_patch    = mpatches.Patch(color="#F5C5A3", alpha=0.80, label="MO (surrogate)")
    correct_dot = Line2D([0], [0], marker="o", color="w",
                         markerfacecolor="#2ca02c", markeredgecolor="black",
                         markersize=10, label="Correct prediction")
    wrong_dot   = Line2D([0], [0], marker="o", color="w",
                         markerfacecolor="#d62728", markeredgecolor="black",
                         markersize=10, label="Incorrect prediction")
    ood_handle  = Line2D([0], [0], marker="^", color="w",
                         markerfacecolor="#888888", markeredgecolor="black",
                         markersize=10, label="Out-of-distribution")
    ax.legend(
        handles=[si_patch, mo_patch, correct_dot, wrong_dot, ood_handle],
        loc="upper left", fontsize=9, framealpha=0.90,
        edgecolor="#aaaaaa",
    )

    # ---- Figure note (below axes) ----
    fig.text(
        0.5, 0.01,
        "Gray triangle = Murray 1981 (out-of-distribution, "
        r"$L_0^\alpha \approx 2.5\times10^6$ J/mol; plotted at plot boundary)",
        ha="center", va="bottom", fontsize=8, color="#444444",
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])   # leave room for figure note
    plt.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUT_FIG}")


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #
def main():
    df, group_a, group_b = load_and_split(VAL_CSV)

    acc_a, c_a, n_a   = accuracy(group_a)
    acc_b, c_b, n_b   = accuracy(group_b)
    acc_all, c_all, n_all = accuracy(df)

    print("\n" + "=" * 55)
    print("  VALIDATION ACCURACY REPORT")
    print("=" * 55)
    print(f"  Training range: {L0_MIN:,} <= L0_b <= {L0_MAX:,}")
    print(f"                  {L0_MIN:,} <= L0_a <= {L0_MAX:,}  (J/mol)")
    print("-" * 55)
    print(f"  Group A (in-range) : {c_a}/{n_a}  =>  {acc_a*100:.1f}%")
    print(f"  Group B (OOD)      : {c_b}/{n_b}  =>  {acc_b*100:.1f}%")
    print(f"  Overall            : {c_all}/{n_all}  =>  {acc_all*100:.1f}%")
    print("=" * 55)

    print("\nBuilding existence-domain grid (Nb-Ti, XGBoost)...")
    topology = build_topology_grid()

    nb_a = group_a[group_a["system"] == "Nb-Ti"]
    nb_b = group_b[group_b["system"] == "Nb-Ti"]
    make_figure(nb_a, nb_b, topology)


if __name__ == "__main__":
    main()
