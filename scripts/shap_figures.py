"""
shap_figures.py

Generates three publication-ready SHAP figures using pred_contribs (native
XGBoost TreeSHAP). All labels are plain ASCII text — no symbols, no
superscripts, no subscripts, no figure titles, no captions.

Figure 4a: Beeswarm — global COPT model (T_beta_c)
Figure 4b: Beeswarm — global CXTA model (T_alpha-beta), element dummies hidden
Figure 4c: Grouped bar — per-element CXTA models, one bar cluster per system

Outputs saved to results/shap/
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import xgboost as xgb
from utils import load_pickle

warnings.filterwarnings("ignore")

OUT_DIR = "results/shap"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Plain-text feature labels (no symbols, no super/subscripts)
# ---------------------------------------------------------------------------
COPT_LABELS  = ["L0b", "L1b", "L2b"]
CXTA_LABELS  = ["L0b", "L1b", "L2b", "L0a"]   # element dummies excluded
ELEM_LABELS  = ["L0b", "L1b", "L2b", "L0a"]
ELEMENTS     = ["Mo", "Nb", "Ta", "V", "W"]

FONT = {"family": "sans-serif", "size": 11}
matplotlib.rc("font", **FONT)


# ---------------------------------------------------------------------------
# Helper: compute SHAP via pred_contribs
# ---------------------------------------------------------------------------
def get_shap(model, X, n_features):
    """Return (n_samples, n_features) SHAP array via pred_contribs."""
    booster = model.get_booster()
    dmat = xgb.DMatrix(X, feature_names=[f"f{i}" for i in range(X.shape[1])])
    contribs = booster.predict(dmat, pred_contribs=True)
    return contribs[:, :n_features]          # drop bias column


# ---------------------------------------------------------------------------
# Beeswarm helper
# ---------------------------------------------------------------------------
def bin_dots_vertically(sv, n_bins=50, row_height=0.8):
    """
    Bin dots along x (SHAP axis) and stack them vertically within each bin,
    centred on the row. Returns y-offsets for each dot.
    """
    bins = np.linspace(sv.min() - 1e-9, sv.max() + 1e-9, n_bins + 1)
    bin_idx = np.digitize(sv, bins) - 1
    y_off = np.zeros(len(sv))
    dot_diameter = row_height / n_bins  # approximate spacing unit
    for b in range(n_bins):
        mask = bin_idx == b
        count = mask.sum()
        if count == 0:
            continue
        # stack symmetrically around 0
        offsets = (np.arange(count) - (count - 1) / 2.0) * dot_diameter * 1.8
        # cap so dots stay within row bounds
        offsets = np.clip(offsets, -row_height / 2, row_height / 2)
        y_off[mask] = offsets
    return y_off


def beeswarm(ax, shap_vals, X_raw, labels, cmap="coolwarm"):
    """
    Horizontal beeswarm: one row per feature, dots coloured by feature value.
    Dots are binned and stacked vertically (standard SHAP representation).
    Features ordered bottom-to-top by mean |SHAP| (highest at top).
    """
    n_feat = shap_vals.shape[1]
    order  = np.argsort(np.mean(np.abs(shap_vals), axis=0))   # low→high (bottom→top)

    norm = plt.Normalize(vmin=0, vmax=1)
    cmap_obj = matplotlib.colormaps[cmap]

    for row, fi in enumerate(order):
        sv   = shap_vals[:, fi]
        feat = X_raw[:, fi]

        # normalise feature values to [0,1] for colouring
        fmin, fmax = feat.min(), feat.max()
        feat_norm  = (feat - fmin) / (fmax - fmin + 1e-12)

        # bin-and-stack vertical offsets
        y_off = bin_dots_vertically(sv, n_bins=60, row_height=0.75)

        colors = cmap_obj(norm(feat_norm))
        ax.scatter(sv, row + y_off, c=colors, s=8, alpha=0.7,
                   linewidths=0, zorder=2)

    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([labels[order[i]] for i in range(n_feat)], fontsize=11)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("SHAP value (K)", fontsize=11)
    ax.tick_params(axis="x", labelsize=10)
    ax.grid(axis="x", linewidth=0.4, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # colourbar — plain labels
    sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["low", "high"], fontsize=9)
    cb.ax.set_ylabel("Feature value", fontsize=9, labelpad=4)


# ---------------------------------------------------------------------------
# Figure 4a — COPT beeswarm
# ---------------------------------------------------------------------------
print("Figure 4a: COPT beeswarm ...")
copt_data  = load_pickle("models/copt_global.pkl")
copt_model = load_pickle("models/copt_models/xgb_copt_tc.pkl")

X_copt = np.array(copt_data["X_val"])
sv_copt = get_shap(copt_model, X_copt, n_features=3)

fig, ax = plt.subplots(figsize=(5.5, 2.8))
beeswarm(ax, sv_copt, X_copt, COPT_LABELS)
plt.tight_layout()
out4a = os.path.join(OUT_DIR, "fig4a_shap_copt.png")
fig.savefig(out4a, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {out4a}")


# ---------------------------------------------------------------------------
# Figure 4b — CXTA global beeswarm (numeric features only, no element dummies)
# ---------------------------------------------------------------------------
print("Figure 4b: CXTA global beeswarm ...")
cxta_data  = load_pickle("models/cxta_global.pkl")
cxta_model = load_pickle("models/cxta_models/xgb_cxta_global_tc.pkl")

X_cxta = np.array(cxta_data["X_val"])
# full pred_contribs (9 features: 4 numeric + 5 element dummies)
sv_cxta_full = get_shap(cxta_model, X_cxta, n_features=X_cxta.shape[1])
# keep only first 4 (L0b, L1b, L2b, L0a)
sv_cxta = sv_cxta_full[:, :4]
X_cxta_num = X_cxta[:, :4]

fig, ax = plt.subplots(figsize=(5.5, 3.2))
beeswarm(ax, sv_cxta, X_cxta_num, CXTA_LABELS)
plt.tight_layout()
out4b = os.path.join(OUT_DIR, "fig4b_shap_cxta_global.png")
fig.savefig(out4b, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {out4b}")


# ---------------------------------------------------------------------------
# Figure 4c — Per-element grouped bar: mean |SHAP| per feature per system
# ---------------------------------------------------------------------------
print("Figure 4c: Per-element grouped bar ...")

mean_abs = {}   # elem -> array of 4 values [L0b, L1b, L2b, L0a]
for elem in ELEMENTS:
    d = load_pickle(f"models/per_element/cxta_{elem}_processed.pkl")
    m = load_pickle(f"models/per_element/models/xgb_cxta_{elem}_tc.pkl")
    X = np.array(d["X_val"])
    sv = get_shap(m, X, n_features=4)
    mean_abs[elem] = np.mean(np.abs(sv), axis=0)   # shape (4,)

n_elem  = len(ELEMENTS)
n_feat  = 4
x       = np.arange(n_elem)
width   = 0.18
offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * width

# colours: distinct, colourblind-friendly
colors = ["#4878CF", "#D65F5F", "#B2B2B2", "#6ACC65"]

fig, ax = plt.subplots(figsize=(6.5, 3.8))

for fi, (label, color, offset) in enumerate(zip(ELEM_LABELS, colors, offsets)):
    vals = [mean_abs[elem][fi] for elem in ELEMENTS]
    bars = ax.bar(x + offset, vals, width, label=label,
                  color=color, edgecolor="white", linewidth=0.5)

ax.set_xticks(x)
ax.set_xticklabels([f"Ti-{e}" for e in ELEMENTS], fontsize=11)
ax.set_ylabel("Mean absolute SHAP value (K)", fontsize=11)
ax.tick_params(axis="y", labelsize=10)
ax.legend(title="Feature", fontsize=9, title_fontsize=9,
          frameon=False, loc="upper left")
ax.grid(axis="y", linewidth=0.4, alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim(bottom=0)

plt.tight_layout()
out4c = os.path.join(OUT_DIR, "fig4c_shap_per_element.png")
fig.savefig(out4c, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {out4c}")

print("\nDone. All three figures saved to", OUT_DIR)
