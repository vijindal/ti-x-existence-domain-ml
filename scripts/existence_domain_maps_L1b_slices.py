"""
existence_domain_maps_L1b_slices.py

Supplementary existence-domain maps at nonzero fixed L1_beta, addressing
reviewer comment on why only the L1_beta = L2_beta = 0 slice is shown.
Generates XGBoost-based maps (consistent with the primary existence-domain
figure) for L1_beta = 10,000 and 20,000 J/mol, for all five Ti-X systems
plus the global averaged map.

Outputs: results/existence_maps_pub/L1b_slices/
    xgb_Ti-Mo_L1b10000.png ... xgb_GLOBAL_L1b20000.png
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import load_pickle, ensure_dir, predict_copt_grid, predict_cxta_grid, COLORS

warnings.filterwarnings("ignore")

PROCESSED_DIR = "models"
OUT_DIR       = "results/existence_maps_pub/L1b_slices"
ensure_dir(OUT_DIR)

ELEMENTS   = ["Mo", "Nb", "Ta", "V", "W"]
SURROGATE  = "xgb"
L1B_VALUES = [10000.0, 20000.0]

L0A = np.linspace(0, 50000, 101)
L0B = np.linspace(0, 50000, 101)
FIXED_L2B = 0.0

COLOR_SI = COLORS["SI"]
COLOR_MO = COLORS["MO"]

FS_LABEL = 16
FS_TICK  = 14
FIG_SIZE = (4.2, 3.8)
DPI      = 300


def topology_map(tcopt_col, tbeta_grid):
    return (tcopt_col > tbeta_grid).astype(int)


def save_map(Z, outpath, l1b):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.contourf(
        L0A / 1000, L0B / 1000, Z,
        levels=[-0.5, 0.5, 1.5],
        colors=[COLOR_SI, COLOR_MO],
        alpha=0.88,
    )
    ax.set_xlabel("L0a (kJ/mol)", fontsize=FS_LABEL, labelpad=4)
    ax.set_ylabel("L0b (kJ/mol)", fontsize=FS_LABEL, labelpad=4)
    ticks = [0, 10, 20, 30, 40, 50]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 50)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(f"L1b = {l1b/1000:.0f} kJ/mol", fontsize=FS_TICK)
    plt.tight_layout()
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


def main():
    copt_data  = load_pickle(f"{PROCESSED_DIR}/copt_global.pkl")
    copt_model = load_pickle(f"{PROCESSED_DIR}/copt_models/{SURROGATE}_copt_tc.pkl")

    for l1b in L1B_VALUES:
        print(f"\n--- L1_beta = {l1b} J/mol ---")
        tcopt = predict_copt_grid(copt_model, copt_data["scaler"], L0B, l1b, FIXED_L2B)

        tbeta_all = []
        for elem in ELEMENTS:
            pe_data  = load_pickle(f"{PROCESSED_DIR}/per_element/cxta_{elem}_processed.pkl")
            pe_model = load_pickle(f"{PROCESSED_DIR}/per_element/models/{SURROGATE}_cxta_{elem}_tc.pkl")
            tbeta    = predict_cxta_grid(pe_model, pe_data["scaler"], L0A, L0B, l1b, FIXED_L2B)
            tbeta_all.append(tbeta)

            Z = topology_map(tcopt, tbeta)
            save_map(Z, os.path.join(OUT_DIR, f"{SURROGATE}_Ti-{elem}_L1b{int(l1b)}.png"), l1b)

        tbeta_avg = np.mean(tbeta_all, axis=0)
        Z_global  = topology_map(tcopt, tbeta_avg)
        save_map(Z_global, os.path.join(OUT_DIR, f"{SURROGATE}_GLOBAL_L1b{int(l1b)}.png"), l1b)

    print("\nDone.")


if __name__ == "__main__":
    main()
