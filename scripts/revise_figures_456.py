"""
revise_figures_456.py

Revision of Figures 4, 5 and 6 for JPED-26-05-3094.R1, plus the supporting
quantitative tables.

Scientific hierarchy enforced here:
  1. XGBoost is the primary predictive surrogate (Figure 4).
  2. Literature topology validation is evaluated with XGBoost (Figure 4 markers).
  3. GPR is an independent probabilistic surrogate (Figure 5).
  4. GPR uncertainty is intrinsic to GPR; it is never presented as an
     uncertainty on the XGBoost classification.
  5. XGBoost-GPR disagreement is a separate cross-surrogate sensitivity
     measure (Figure 6).

Nothing is retrained. Models, scalers, grid, fixed L1b/L2b and the topology
definition are loaded/used exactly as in existence_domain_maps_pub.py
(Figures 4-5) and utils.build_3class_codes (Figure 6). The original scripts
are left untouched; this file only adds new outputs.

Outputs (results/):
    Fig4_XGBoost_validation.png / .pdf
    Fig5_GPR_maps.png / .pdf
    Fig6_uncertainty_disagreement_A.png / .pdf
    Fig6_uncertainty_disagreement_B.png / .pdf
    xgb_validation_final.csv
    gpr_validation_final.csv
    xgb_gpr_summary_final.csv
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from utils import (load_pickle, ensure_dir, predict_copt_grid,
                   predict_cxta_grid, build_3class_codes, COLORS)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "models"
OUT = ROOT / "results"
ensure_dir(str(OUT))

ELEMENTS = ["Mo", "Nb", "Ta", "V", "W"]

# Identical to existence_domain_maps_pub.py -- do not change
L0A = np.linspace(0, 50000, 101)
L0B = np.linspace(0, 50000, 101)
FIXED_L1B = 0.0
FIXED_L2B = 0.0

# Plotting domain (kJ/mol) -- fixed, never expanded for out-of-range points
PLOT_LO, PLOT_HI = 0.0, 50.0

VAL_CSV = OUT / "xgb_gpr_validation_points.csv"

# Typography consistent with existence_domain_maps_pub.py
FS_LABEL = 13
FS_TICK = 11
FS_TITLE = 12
DPI = 400

CD_COLOR = "#c62828"      # cross-surrogate disagreement
BND_COLOR = "#111111"     # GPR mean boundary

# Marker encoding for REPORTED topology (not correct/incorrect)
MK_SI = "o"
MK_MO = "^"


def topology_map(tcopt, tbeta):
    """1 = MO, 0 = SI. Matches existence_domain_maps_pub.topology_map."""
    return (tcopt > tbeta).astype(int)


def style(ax, title=None):
    ax.set_xlabel("L0a (kJ/mol)", fontsize=FS_LABEL, labelpad=3)
    ax.set_ylabel("L0b (kJ/mol)", fontsize=FS_LABEL, labelpad=3)
    ticks = [0, 10, 20, 30, 40, 50]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.set_xlim(PLOT_LO, PLOT_HI)
    ax.set_ylim(PLOT_LO, PLOT_HI)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title, fontsize=FS_TITLE, pad=5)


def save(fig, stem):
    for ext in ("png", "pdf"):
        p = OUT / f"{stem}.{ext}"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        print(f"  saved {p}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Grid predictions -- global COPT model, per-element CXTA models
# ---------------------------------------------------------------------------
copt_data = load_pickle(PROC / "copt_global.pkl")
copt_scaler = copt_data["scaler"]
xgb_copt = load_pickle(PROC / "copt_models" / "xgb_copt_tc.pkl")
gp_copt = load_pickle(PROC / "copt_models" / "gp_copt_tc.pkl")

tc_xgb = predict_copt_grid(xgb_copt, copt_scaler, L0B, FIXED_L1B, FIXED_L2B)
tc_gp, tc_gp_std = predict_copt_grid(gp_copt, copt_scaler, L0B,
                                     FIXED_L1B, FIXED_L2B, return_std=True)

G = {}
tb_xgb_all, tb_gp_all = [], []
for elem in ELEMENTS:
    pe = load_pickle(PROC / "per_element" / f"cxta_{elem}_processed.pkl")
    sc = pe["scaler"]
    xm = load_pickle(PROC / "per_element" / "models" / f"xgb_cxta_{elem}_tc.pkl")
    gm = load_pickle(PROC / "per_element" / "models" / f"gp_cxta_{elem}_tc.pkl")

    tb_x = predict_cxta_grid(xm, sc, L0A, L0B, FIXED_L1B, FIXED_L2B)
    tb_g, tb_g_s = predict_cxta_grid(gm, sc, L0A, L0B, FIXED_L1B, FIXED_L2B,
                                     return_std=True)
    tb_xgb_all.append(tb_x)
    tb_gp_all.append(tb_g)

    Z_xgb = topology_map(np.broadcast_to(tc_xgb, tb_x.shape), tb_x)
    Z_gp = topology_map(np.broadcast_to(tc_gp, tb_g.shape), tb_g)
    codes = build_3class_codes(tc_gp, tc_gp_std, tb_g, tb_g_s)

    G[f"Ti-{elem}"] = dict(
        Z_xgb=Z_xgb, Z_gp=Z_gp, codes=codes,
        disagree=(Z_xgb != Z_gp),
        confident_disagree=(Z_xgb != Z_gp) & (codes != 1),
    )

# Global averaged panel: mean T_alpha-beta, exactly as Figures 4f/5f.
# NOTE: no GPR sigma is defined for this panel in the original methodology,
# so the global panel appears in Figures 4 and 5 only, never in Figure 6.
tb_xgb_avg = np.mean(tb_xgb_all, axis=0)
tb_gp_avg = np.mean(tb_gp_all, axis=0)
G["Global"] = dict(
    Z_xgb=topology_map(np.broadcast_to(tc_xgb, tb_xgb_avg.shape), tb_xgb_avg),
    Z_gp=topology_map(np.broadcast_to(tc_gp, tb_gp_avg.shape), tb_gp_avg),
    codes=None, disagree=None, confident_disagree=None,
)

xk, yk = L0A / 1000.0, L0B / 1000.0
PANELS6 = [f"Ti-{e}" for e in ELEMENTS] + ["Global"]
LETTERS = "abcdef"

# ---------------------------------------------------------------------------
# Validation points
# ---------------------------------------------------------------------------
val = pd.read_csv(VAL_CSV)

SHORT_REF = {
    0: "Saunders 1998 (COST-507)", 1: "Zhang 2001", 2: "Hari Kumar 1994",
    3: "Ansara 1998 (COST-507)", 4: "Shim 1996",
    5: "COST-507 (Saunders)", 6: "Barzilai 2016",
    7: "COST-507", 8: "Ghosh 2002", 9: "Hari Kumar 1994",
    10: "COST-507", 11: "Jonsson 1996",
}
val["short_ref"] = [SHORT_REF[i] for i in range(len(val))]
val["panel"] = "Ti-" + val["system"].str.split("-").str[0]
val["L0_alpha_kJ"] = val["L0_alpha"] / 1000.0
val["L0_beta_kJ"] = val["L0_beta"] / 1000.0
val["visible_in_Fig4"] = (
    val["L0_alpha_kJ"].between(PLOT_LO, PLOT_HI)
    & val["L0_beta_kJ"].between(PLOT_LO, PLOT_HI))

# ===========================================================================
# FIGURE 4 -- XGBoost existence domains + literature validation points
# ===========================================================================
print("\nFigure 4 ...")
fig, axes = plt.subplots(2, 3, figsize=(14.4, 9.2))
for k, (ax, name) in enumerate(zip(axes.ravel(), PANELS6)):
    ax.contourf(xk, yk, G[name]["Z_xgb"], levels=[-0.5, 0.5, 1.5],
                colors=[COLORS["SI"], COLORS["MO"]], alpha=0.88, zorder=0)

    sub = val[(val.panel == name) & val.visible_in_Fig4]
    for _, r in sub.iterrows():
        ax.scatter(r.L0_alpha_kJ, r.L0_beta_kJ,
                   marker=(MK_SI if r.reported_topology == "SI" else MK_MO),
                   s=115, facecolor="white", edgecolor="#111111",
                   linewidths=1.6, zorder=5)

    n_tot = int((val.panel == name).sum())
    n_vis = len(sub)
    extra = "" if n_tot == 0 else f"   ({n_vis}/{n_tot} shown)"
    style(ax, f"({LETTERS[k]}) {name}{extra}")

handles = [
    mpatches.Patch(color=COLORS["SI"], alpha=0.88, label="XGBoost SI domain"),
    mpatches.Patch(color=COLORS["MO"], alpha=0.88, label="XGBoost MO domain"),
    Line2D([0], [0], marker=MK_SI, color="none", markerfacecolor="white",
           markeredgecolor="#111111", markeredgewidth=1.6, markersize=11,
           label="Reported SI (published assessment)"),
    Line2D([0], [0], marker=MK_MO, color="none", markerfacecolor="white",
           markeredgecolor="#111111", markeredgewidth=1.6, markersize=11,
           label="Reported MO (published assessment)"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11,
           frameon=False, bbox_to_anchor=(0.5, -0.012))
plt.tight_layout(rect=[0, 0.045, 1, 1])
save(fig, "Fig4_XGBoost_validation")

# ===========================================================================
# FIGURE 5 -- GPR mean two-class maps, unchanged in definition, no markers
# ===========================================================================
print("\nFigure 5 ...")
fig, axes = plt.subplots(2, 3, figsize=(14.4, 9.2))
for k, (ax, name) in enumerate(zip(axes.ravel(), PANELS6)):
    ax.contourf(xk, yk, G[name]["Z_gp"], levels=[-0.5, 0.5, 1.5],
                colors=[COLORS["SI"], COLORS["MO"]], alpha=0.88, zorder=0)
    style(ax, f"({LETTERS[k]}) {name}")

handles = [
    mpatches.Patch(color=COLORS["SI"], alpha=0.88, label="GPR SI domain"),
    mpatches.Patch(color=COLORS["MO"], alpha=0.88, label="GPR MO domain"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=11,
           frameon=False, bbox_to_anchor=(0.5, -0.012))
plt.tight_layout(rect=[0, 0.04, 1, 1])
save(fig, "Fig5_GPR_maps")

# ===========================================================================
# FIGURE 6 -- two candidate designs, five Ti-X panels only (no global panel,
# because no GPR sigma for the averaged map exists in the original methodology)
# ===========================================================================
PANELS5 = [f"Ti-{e}" for e in ELEMENTS]


def fig6(option):
    """option 'A': all disagreement shown. option 'B': confident only."""
    fig, axes = plt.subplots(1, 5, figsize=(23.0, 4.9))
    for k, (ax, name) in enumerate(zip(axes, PANELS5)):
        d = G[name]
        ax.contourf(xk, yk, d["Z_xgb"], levels=[-0.5, 0.5, 1.5],
                    colors=[COLORS["SI"], COLORS["MO"]], alpha=0.42, zorder=0)

        if option == "A":
            # every disagreeing cell, regardless of GPR confidence
            mask = d["disagree"]
            lbl_pct = 100.0 * mask.sum() / mask.size
            ax.contourf(xk, yk, np.where(mask, 1.0, np.nan), levels=[0.5, 1.5],
                        colors=[CD_COLOR], alpha=0.55, zorder=2)
            ax.contour(xk, yk, mask.astype(float), levels=[0.5],
                       colors=[CD_COLOR], linewidths=1.1, zorder=3)
        else:
            # only cells where GPR is confident AND labels differ
            mask = d["confident_disagree"]
            lbl_pct = 100.0 * mask.sum() / mask.size
            ax.contourf(xk, yk, np.where(mask, 1.0, np.nan), levels=[0.5, 1.5],
                        colors=[CD_COLOR], alpha=0.62, zorder=2)

        # GPR intrinsic +-2 sigma uncertain band
        unc = np.where(d["codes"] == 1, 1.0, np.nan)
        ax.contourf(xk, yk, unc, levels=[0.5, 1.5], colors="none",
                    hatches=["/////"], zorder=4)
        ax.contour(xk, yk, (d["codes"] == 1).astype(float), levels=[0.5],
                   colors="#444444", linewidths=0.8, linestyles=":", zorder=5)

        # GPR mean SI-MO boundary, Delta_GPR = 0
        ax.contour(xk, yk, d["Z_gp"], levels=[0.5], colors=[BND_COLOR],
                   linewidths=2.2, zorder=6)

        tag = "disagreement" if option == "A" else "confident disagreement"
        style(ax, f"({LETTERS[k]}) {name}\n{tag}: {lbl_pct:.1f}% of domain")
        if k:
            ax.set_ylabel("")

    dis_lbl = (r"XGB $\neq$ GPR (all disagreement)" if option == "A"
               else r"XGB $\neq$ GPR with $|\Delta_{GPR}| \geq 2\sigma_{comb}$")
    handles = [
        mpatches.Patch(color=COLORS["SI"], alpha=0.42, label="XGBoost SI"),
        mpatches.Patch(color=COLORS["MO"], alpha=0.42, label="XGBoost MO"),
        Line2D([0], [0], color=BND_COLOR, lw=2.2,
               label=r"GPR mean boundary ($\Delta_{GPR}=0$)"),
        mpatches.Patch(facecolor="white", edgecolor="#444444", hatch="/////",
                       label=r"GPR uncertain band ($|\Delta_{GPR}| < 2\sigma_{comb}$)"),
        mpatches.Patch(color=CD_COLOR, alpha=0.62, label=dis_lbl),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=12,
               frameon=False, bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, f"Fig6_uncertainty_disagreement_{option}")


print("\nFigure 6 candidates ...")
fig6("A")
fig6("B")

# ===========================================================================
# TASK 4 -- XGBoost validation table
# ===========================================================================
xv = val[["system", "short_ref", "reference", "L0_beta", "L0_alpha",
          "L1_beta", "L2_beta", "reported_topology", "XGB_class",
          "XGB_T_beta_c", "XGB_T_alpha_beta", "XGB_Delta",
          "visible_in_Fig4"]].copy()
xv["correct"] = np.where(xv.XGB_class == xv.reported_topology, "Yes", "No")
xv["visible_in_Fig4"] = np.where(xv.visible_in_Fig4, "Yes", "No")
xv.to_csv(OUT / "xgb_validation_final.csv", index=False)

n_ok = int((xv.correct == "Yes").sum())
n_vis = int((xv.visible_in_Fig4 == "Yes").sum())

# ===========================================================================
# TASK 5 -- GPR validation table
# ===========================================================================
gv = val[["system", "short_ref", "reference", "L0_beta", "L0_alpha",
          "reported_topology", "GPR_mean_class", "GPR_3class",
          "GPR_Delta", "GPR_sigma_combined"]].copy()
gv["GPR_agrees_with_literature"] = np.where(
    gv.GPR_mean_class == gv.reported_topology, "Yes", "No")
gv.to_csv(OUT / "gpr_validation_final.csv", index=False)

n_gpr_ok = int((gv.GPR_agrees_with_literature == "Yes").sum())
mismatch = gv[gv.GPR_agrees_with_literature == "No"]

# ===========================================================================
# TASK 6 -- five-system agreement statistics + pooled counts
# ===========================================================================
rows = []
tot_pts = tot_agree = tot_dis = tot_in = tot_out = 0
for name in PANELS5:
    d = G[name]
    n = d["Z_xgb"].size
    n_dis = int(d["disagree"].sum())
    n_in = int((d["disagree"] & (d["codes"] == 1)).sum())
    n_out = n_dis - n_in
    n_ag = n - n_dis
    tot_pts += n; tot_agree += n_ag; tot_dis += n_dis
    tot_in += n_in; tot_out += n_out
    rows.append({
        "system": name, "grid_points": n,
        "n_agree": n_ag, "pct_agree": 100.0 * n_ag / n,
        "n_disagree": n_dis, "pct_disagree": 100.0 * n_dis / n,
        "n_disagree_in_band": n_in,
        "pct_domain_disagree_in_band": 100.0 * n_in / n,
        "n_confident_disagree": n_out,
        "pct_domain_confident_disagree": 100.0 * n_out / n,
        "pct_of_disagreements_outside_band": 100.0 * n_out / n_dis,
    })

# Pooled from actual counts, not by averaging percentages
rows.append({
    "system": "POOLED (5 systems)", "grid_points": tot_pts,
    "n_agree": tot_agree, "pct_agree": 100.0 * tot_agree / tot_pts,
    "n_disagree": tot_dis, "pct_disagree": 100.0 * tot_dis / tot_pts,
    "n_disagree_in_band": tot_in,
    "pct_domain_disagree_in_band": 100.0 * tot_in / tot_pts,
    "n_confident_disagree": tot_out,
    "pct_domain_confident_disagree": 100.0 * tot_out / tot_pts,
    "pct_of_disagreements_outside_band": 100.0 * tot_out / tot_dis,
})
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "xgb_gpr_summary_final.csv", index=False)

# ---------------------------------------------------------------------------
pd.set_option("display.width", 250)
print("\n===== XGBoost validation =====")
print(xv[["system", "short_ref", "L0_beta", "L0_alpha", "reported_topology",
          "XGB_class", "correct", "visible_in_Fig4"]].to_string(index=False))
print(f"\nXGBoost correct: {n_ok}/{len(xv)}   visible in Figure 4: {n_vis}/{len(xv)}")

print("\n===== GPR validation =====")
print(gv[["system", "short_ref", "reported_topology", "GPR_mean_class",
          "GPR_3class", "GPR_Delta", "GPR_sigma_combined",
          "GPR_agrees_with_literature"]].to_string(index=False))
print(f"\nGPR mean correct: {n_gpr_ok}/{len(gv)}")
if len(mismatch):
    for _, m in mismatch.iterrows():
        print(f"  mismatch: {m.system} {m.short_ref} "
              f"reported={m.reported_topology} GPR={m.GPR_mean_class} "
              f"Delta={m.GPR_Delta:.1f} K, 2sigma={2*m.GPR_sigma_combined:.1f} K")

print("\n===== Five-system agreement =====")
print(summary[["system", "grid_points", "pct_agree", "pct_disagree",
               "pct_domain_disagree_in_band", "pct_domain_confident_disagree",
               "pct_of_disagreements_outside_band"]].to_string(index=False))
print("\nDone.")
