"""
surrogate_disagreement_analysis.py

Quantifies XGBoost vs GPR two-class topology disagreement over the mapped
parameter space, and how much of that disagreement is captured by the GPR
three-class uncertain band.

Written to address Reviewer 1 (point 2), JPED-26-05-3094.R1: "What happens
when the mean predictions do not agree? What is the usefulness of your
uncertainty estimate from the GPR for an XGBoost prediction if both
surrogates confidently assign different class labels?"

Uses the identical grid, fixed parameters and band definition as
existence_domain_maps_pub.py and utils.build_3class_codes, so the numbers
are directly comparable with Figures 4-6 and Table 2.

Outputs: results/surrogate_disagreement.csv  (+ console summary)
"""

import os
import warnings
import numpy as np
from utils import (load_pickle, ensure_dir, predict_copt_grid,
                   predict_cxta_grid, build_3class_codes)

warnings.filterwarnings("ignore")

PROCESSED_DIR = "models"
OUT_DIR = "results"
ensure_dir(OUT_DIR)

ELEMENTS = ["Mo", "Nb", "Ta", "V", "W"]

# Identical grid to existence_domain_maps_pub.py
L0A = np.linspace(0, 50000, 101)   # x-axis: L0_alpha
L0B = np.linspace(0, 50000, 101)   # y-axis: L0_beta
FIXED_L1B = 0.0
FIXED_L2B = 0.0


def topology_map(tcopt_col, tbeta_grid):
    """1 = MO, 0 = SI. Matches existence_domain_maps_pub.topology_map."""
    return (tcopt_col > tbeta_grid).astype(int)


# ---------------------------------------------------------------------------
# Global COPT predictions: XGB mean, GPR mean + std
# ---------------------------------------------------------------------------
copt_data = load_pickle(f"{PROCESSED_DIR}/copt_global.pkl")
copt_scaler = copt_data["scaler"]

xgb_copt = load_pickle(f"{PROCESSED_DIR}/copt_models/xgb_copt_tc.pkl")
gp_copt = load_pickle(f"{PROCESSED_DIR}/copt_models/gp_copt_tc.pkl")

tc_xgb = predict_copt_grid(xgb_copt, copt_scaler, L0B, FIXED_L1B, FIXED_L2B)
tc_gp, tc_gp_std = predict_copt_grid(gp_copt, copt_scaler, L0B,
                                     FIXED_L1B, FIXED_L2B, return_std=True)

rows = []
tb_xgb_all, tb_gp_all, tb_gp_std_all = [], [], []

for elem in ELEMENTS:
    pe_data = load_pickle(f"{PROCESSED_DIR}/per_element/cxta_{elem}_processed.pkl")
    scaler = pe_data["scaler"]

    xgb_m = load_pickle(f"{PROCESSED_DIR}/per_element/models/xgb_cxta_{elem}_tc.pkl")
    gp_m = load_pickle(f"{PROCESSED_DIR}/per_element/models/gp_cxta_{elem}_tc.pkl")

    tb_xgb = predict_cxta_grid(xgb_m, scaler, L0A, L0B, FIXED_L1B, FIXED_L2B)
    tb_gp, tb_gp_std = predict_cxta_grid(gp_m, scaler, L0A, L0B,
                                         FIXED_L1B, FIXED_L2B, return_std=True)

    tb_xgb_all.append(tb_xgb)
    tb_gp_all.append(tb_gp)
    tb_gp_std_all.append(tb_gp_std)

    # Two-class maps from each surrogate family, independently
    Z_xgb = topology_map(tc_xgb, tb_xgb)
    Z_gp = topology_map(tc_gp, tb_gp)

    # GPR three-class codes (2=MO, 1=UNCERTAIN, 0=SI)
    codes = build_3class_codes(tc_gp, tc_gp_std, tb_gp, tb_gp_std)
    uncertain = (codes == 1)

    disagree = (Z_xgb != Z_gp)
    n = disagree.size
    n_dis = int(disagree.sum())
    n_unc = int(uncertain.sum())
    n_dis_in_band = int((disagree & uncertain).sum())
    n_dis_out_band = n_dis - n_dis_in_band

    # Temperature-gap magnitude where the two families disagree outside the band
    gap_gp = np.abs(tc_gp - tb_gp)
    out_mask = disagree & ~uncertain
    med_gap_out = float(np.median(gap_gp[out_mask])) if out_mask.any() else float("nan")

    rows.append({
        "system": f"Ti-{elem}",
        "pct_disagree": 100.0 * n_dis / n,
        "pct_uncertain_band": 100.0 * n_unc / n,
        "pct_disagree_in_band": 100.0 * n_dis_in_band / n,
        "pct_disagree_out_band": 100.0 * n_dis_out_band / n,
        "frac_of_disagree_in_band": (100.0 * n_dis_in_band / n_dis) if n_dis else float("nan"),
        "median_gap_K_disagree_out_band": med_gap_out,
    })

# ---------------------------------------------------------------------------
# Global averaged map (same aggregation as the paper: mean T_beta across systems)
# ---------------------------------------------------------------------------
tb_xgb_avg = np.mean(tb_xgb_all, axis=0)
tb_gp_avg = np.mean(tb_gp_all, axis=0)
# Independent per-element GPs: variance of the mean adds in quadrature / n
tb_gp_std_avg = np.sqrt(np.sum(np.square(tb_gp_std_all), axis=0)) / len(ELEMENTS)

Z_xgb_g = topology_map(tc_xgb, tb_xgb_avg)
Z_gp_g = topology_map(tc_gp, tb_gp_avg)
codes_g = build_3class_codes(tc_gp, tc_gp_std, tb_gp_avg, tb_gp_std_avg)
unc_g = (codes_g == 1)
dis_g = (Z_xgb_g != Z_gp_g)

n = dis_g.size
n_dis = int(dis_g.sum())
n_in = int((dis_g & unc_g).sum())
gap_g = np.abs(tc_gp - tb_gp_avg)
out_mask_g = dis_g & ~unc_g
med_gap_out_g = float(np.median(gap_g[out_mask_g])) if out_mask_g.any() else float("nan")

rows.append({
    "system": "Global",
    "pct_disagree": 100.0 * n_dis / n,
    "pct_uncertain_band": 100.0 * int(unc_g.sum()) / n,
    "pct_disagree_in_band": 100.0 * n_in / n,
    "pct_disagree_out_band": 100.0 * (n_dis - n_in) / n,
    "frac_of_disagree_in_band": (100.0 * n_in / n_dis) if n_dis else float("nan"),
    "median_gap_K_disagree_out_band": med_gap_out_g,
})

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
hdr = (f"{'System':<9}{'Disagree%':>11}{'Band%':>8}{'Dis&Band%':>11}"
       f"{'DisOutBand%':>13}{'%DisInBand':>12}{'MedGapOut(K)':>14}")
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(f"{r['system']:<9}{r['pct_disagree']:>11.2f}{r['pct_uncertain_band']:>8.2f}"
          f"{r['pct_disagree_in_band']:>11.2f}{r['pct_disagree_out_band']:>13.2f}"
          f"{r['frac_of_disagree_in_band']:>12.1f}{r['median_gap_K_disagree_out_band']:>14.1f}")

out_csv = os.path.join(OUT_DIR, "surrogate_disagreement.csv")
with open(out_csv, "w", encoding="utf-8") as f:
    keys = list(rows[0].keys())
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k])
                         for k in keys) + "\n")
print(f"\nSaved: {out_csv}")
